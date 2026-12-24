"""The resumable run queue: copy, encode or remux, guard, verify and deliver, file by file.

Files are taken PENDING first, then RETRY, biggest estimated saving first. For each one the
sources are copied to scratch (the next file is prefetched in the background meanwhile), the
original is re-checked against its state record, and then:

* encode: CRF search, a projected saving under ``min_saving`` leaves the file alone; otherwise
  full encode, mux of the new video with the source's untouched streams, the VMAF window guard
  and `verify_output`;
* remux only: mkvmerge with the sources and no new video (every source video stream survives);
* multi-part: the parts are appended into one combined file first, which is then
  decided, encoded or delivered like a single file.

A file whose subtitle is still WANTED waits for the resolver and is skipped (counted in the
summary) unless ``include_unresolved`` is set. A FOUND subtitle is checked against its cache file
before the video is copied, staged as a private copy in the file's scratch folder and added by
mkvmerge as one last track on both the remux and the encode path; `verify_output` then insists on
exactly that one new English track. A cache file that is gone or changed sends the file to RETRY
and the subtitle back to WANTED. A remux whose only change is the subtitle is delivered even
though it is not smaller.
A single file that was queued as a remux for its subtitle alone and has none by the time it runs
(the cache went stale and the lookup found nothing, or ``include_unresolved``) is decided again
without one: it is left alone or flagged, and nothing is delivered.

A verified output is moved to the completed folder and recorded in ``manifest.csv``; scratch is
released after every file, whatever happened. The library is never written: every output path
lives under ``scratch_dir`` or ``completed_dir``, and a run refuses to start if any of them is
under ``library_root``.

The stages are injectable through `Pipeline`; its defaults are the real implementations.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import logging
import math
import os
import re
import shutil
import sqlite3
import subprocess  # nosec B404
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from video_cleaner import encode, logarchive, planning, quality
from video_cleaner.config import Settings
from video_cleaner.consolefmt import Level, gib
from video_cleaner.decide import Action, decide
from video_cleaner.encode import CrfSearchResult, EncodeError
from video_cleaner.instancelock import instance_lock, lock_path_for
from video_cleaner.logging_setup import printable, redact
from video_cleaner.manifest import (
    ManifestEntry,
    ManifestError,
    check_unchanged,
    completed_path_for,
    read_manifest,
    write_manifest,
)
from video_cleaner.multipart import find_part_groups
from video_cleaner.mux import NewVideo, SubtitleInput, build_mux_cmd
from video_cleaner.paths import (
    OutputInLibrary,
    is_under,
    name_key,
    name_under,
    outputs_outside_library,
    path_key,
    record_key,
)
from video_cleaner.probe import MediaInfo, ProbeError, probe
from video_cleaner.progress import Progress, Reporter, report_done
from video_cleaner.quality import VmafError
from video_cleaner.scratch import (
    MARKER_NAME,
    CopyResult,
    Prefetcher,
    ScratchFull,
    ScratchManager,
    ScratchNotOurs,
    SourceChanged,
    copy_with_progress,
    is_tool_scratch,
    prepare_tool_scratch,
)
from video_cleaner.state import (
    IN_PROGRESS,
    FileRecord,
    StaleRecord,
    State,
    StateError,
    Status,
    SubtitleRecord,
    SubtitleStatus,
)
from video_cleaner.subtitles.stage import (
    SubtitleCacheStale,
    check_cached_subtitle,
    stage_subtitle,
)
from video_cleaner.tools import (
    ToolFailed,
    ToolNotFound,
    ToolOutputError,
    Tools,
    mkvmerge_parser,
    run_tool,
)
from video_cleaner.verify import VerifyResult, verify_output

_log = logging.getLogger(__name__)

STOP_SCRATCH_FULL = "scratch full"
STOP_LIBRARY_UNREACHABLE = "library unreachable"
STOP_MANIFEST_UNREADABLE = "manifest unreadable"
STOP_MANIFEST_NOT_WRITABLE = "manifest not writable"
STOP_COMPLETED_NOT_WRITABLE = "completed folder not writable"
STALE_NOTE = "source changed"
# A FOUND subtitle whose cache file is gone, moved or changed: the file waits for a new one.
SUBTITLE_STALE_NOTE = "subtitle cache missing or changed"
# A file that fails this many runs (tool failure, I/O error) is flagged instead of retried.
MAX_ATTEMPTS = 3
MANIFEST_NAME = "manifest.csv"
# A delivery in flight: ``<target>.part`` in the completed folder (targets are always .mkv).
DELIVERY_SUFFIX = ".part"
_DELIVERY_GLOB = "*.mkv" + DELIVERY_SUFFIX
RECOVERED_NOTE = "recovered after an interrupted delivery"
# A single file queued as a remux only for its subtitle, whose subtitle is no longer there.
SUBTITLE_GONE_NOTE = "subtitle no longer available; nothing left to do for this file"
# mkvmerge exits 1 for warnings (the output is fine) and 2 for errors.
MKVMERGE_ERROR_EXIT = 2

_HHMM = re.compile(r"(\d{1,2}):(\d{2})")
# Names this module (and the Prefetcher, and calibration) create in the tool scratch folder;
# the startup sweep removes every one of them and touches nothing else.
_COPY_NAME = re.compile(r"[0-9a-f]{8}-.+")
_WORK_NAME = re.compile(r"work-[0-9a-f]{12}|calibration")


class PlanNotAcknowledged(Exception):
    """`run` was asked for before the plan was acknowledged."""


class CalibrationNotApproved(Exception):
    """`run` was asked for before a calibration was approved (or the approval no longer fits)."""


class RunRefused(Exception):
    """The configuration would make the run write under the library root."""


class _SourceStale(Exception):
    """The original changed (or vanished from a reachable library) since it was planned."""


class _Refused(Exception):
    """The file cannot be delivered safely; it is flagged with this reason."""


class _SubtitleStale(Exception):
    """The cache file of the file's FOUND subtitle is gone or changed; the file is retried."""


class _ManifestTrouble(Exception):
    """The manifest cannot be read or written: no file can be delivered, so the run stops."""


# --- pipeline ------------------------------------------------------------------------------


def _run_mkvmerge(
    tools: Tools,
    cmd: Sequence[str],
    output: Path,
    reporter: Reporter,
    cwd: Path | None = None,
) -> None:
    log = output.with_name(output.name + ".stderr.log")
    result = run_tool(
        cmd,
        label=f"mkvmerge {output.name}",
        reporter=reporter,
        parser=mkvmerge_parser,
        stderr_log=log,
        cwd=cwd,
        check=False,
    )
    if result.returncode >= MKVMERGE_ERROR_EXIT:
        cmd_text = redact(subprocess.list2cmdline([str(part) for part in cmd]))
        raise ToolFailed(result.returncode, cmd_text, log)
    if result.returncode != 0:
        _log.info("mkvmerge finished with warnings (exit %d) for %s", result.returncode, output)


def append_parts(tools: Tools, parts: Sequence[Path], output: Path, reporter: Reporter) -> None:
    """mkvmerge-append *parts* into *output* (no new video: every stream is kept)."""
    _run_mkvmerge(tools, build_mux_cmd(tools, output, parts, None), output, reporter)


def mux(
    tools: Tools,
    sources: Sequence[Path],
    new_video: NewVideo | None,
    output: Path,
    reporter: Reporter,
    subtitle: SubtitleInput | None = None,
) -> None:
    """mkvmerge *sources* (with *new_video* swapped in and *subtitle* added, when given)."""
    cmd = build_mux_cmd(tools, output, sources, new_video, subtitle)
    cwd = None if new_video is None else new_video.folder
    _run_mkvmerge(tools, cmd, output, reporter, cwd)


# The post-encode guard scores this many windows of this length.
GUARD_WINDOW_COUNT = 4
GUARD_WINDOW_S = 20.0


def guard_window_scores(
    tools: Tools,
    source: MediaInfo,
    output: Path,
    settings: Settings,
    workdir: Path,
    reporter: Reporter,
) -> Sequence[float]:
    """VMAF of each guard window of the muxed *output* against *source* (the scratch copy).

    `encode.sample_windows` picks up to `GUARD_WINDOW_COUNT` windows of about
    `GUARD_WINDOW_S` (fewer and shorter for a short film); the same window of both files is
    scored with `quality.vmaf_mean`. One score per window, for `quality.evaluate_guard`.
    """
    spans = encode.sample_windows(source.duration_s, GUARD_WINDOW_COUNT, GUARD_WINDOW_S)
    scores: list[float] = []
    for index, (start, length) in enumerate(spans, start=1):
        reporter.stage(f"quality guard window {index}/{len(spans)}: {output.name}")
        scores.append(
            quality.vmaf_mean(
                tools,
                output,
                source.path,
                workdir,
                reporter,
                reference_start_s=start,
                reference_length_s=length,
                distorted_start_s=start,
                distorted_length_s=length,
            )
        )
    _log.info("%s: guard VMAF per window %s", output.name, ", ".join(f"{v:.2f}" for v in scores))
    return scores


@dataclass
class Pipeline:
    """The stages `run_queue` calls; tests replace them with fakes.

    ``copy`` is the foreground copy. The background copy of the next file is done by the
    Prefetcher that ``prefetcher`` builds (its own cancellable copy loop); tests that must not
    copy for real inject a different ``prefetcher`` here.
    """

    copy: Callable[[Path, Path, Reporter], CopyResult] = copy_with_progress
    search_crf: Callable[[MediaInfo, Tools, Settings, Path, Reporter], CrfSearchResult] = (
        encode.search_crf
    )
    encode_full: Callable[[MediaInfo, Tools, Settings, int, Path, Reporter], None] = (
        encode.encode_full
    )
    append_parts: Callable[[Tools, Sequence[Path], Path, Reporter], None] = append_parts
    mux: Callable[
        [Tools, Sequence[Path], NewVideo | None, Path, Reporter, SubtitleInput | None], None
    ] = mux
    window_scores: Callable[[Tools, MediaInfo, Path, Settings, Path, Reporter], Sequence[float]] = (
        guard_window_scores
    )
    verify: Callable[..., VerifyResult] = verify_output
    probe: Callable[[Path, Tools, Reporter], MediaInfo] = probe
    prefetcher: Callable[[ScratchManager, Reporter], Prefetcher] = Prefetcher


# --- deadline and summary ------------------------------------------------------------------


@dataclass(frozen=True)
class RunSummary:
    completed: int
    left_alone: int
    flagged: int
    retry: int
    bytes_saved: int
    stopped_by_deadline: bool
    stop_reason: str = ""
    # Queued files skipped because their subtitle is still WANTED (see `include_unresolved`).
    waiting_on_subtitles: int = 0
    # Queued files this run left alone because they changed after it started (a subtitle was
    # found for them, or the plan was updated): the plan they were acknowledged under is gone.
    changed_since_start: int = 0

    @property
    def outcome(self) -> str:
        """Why the run ended, in words."""
        if self.stop_reason:
            return self.stop_reason
        return "stop time reached" if self.stopped_by_deadline else "queue finished"


def deadline_from(until: str | None, max_hours: float | None, now: datetime) -> datetime | None:
    """When the run must stop starting new files; None for no limit.

    *until* is a wall-clock ``HH:MM`` that rolls to the next day when it is not after *now*;
    *max_hours* counts from *now*. With both, the earlier wins. Raises ValueError for a
    malformed time or a non-positive or non-finite number of hours.
    """
    candidates: list[datetime] = []
    if until is not None:
        match = _HHMM.fullmatch(until)
        hour, minute = (int(match.group(1)), int(match.group(2))) if match else (-1, -1)
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"--until must be HH:MM between 00:00 and 23:59, got {until!r}")
        at = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if at <= now:
            at += timedelta(days=1)
        candidates.append(at)
    if max_hours is not None:
        if not (math.isfinite(max_hours) and max_hours > 0):
            raise ValueError(f"--max-hours must be a positive number of hours, got {max_hours!r}")
        candidates.append(now + timedelta(hours=max_hours))
    return min(candidates) if candidates else None


# --- helpers -------------------------------------------------------------------------------


def _clean(note: str) -> str:
    """A note SQLite can store even if a file name carries undecodable bytes."""
    return note.encode("utf-8", "backslashreplace").decode("utf-8")


# Console level of a file's final line; a status not listed here (left_alone) is plain INFO.
_FINISH_LEVELS = {Status.COMPLETED: Level.OK, Status.FLAGGED: Level.WARN, Status.RETRY: Level.WARN}


class _BackgroundReporter:
    """Reporter for the background prefetch: never touches the console, logs at DEBUG."""

    def stage(self, label: str) -> None:
        _log.debug("prefetch: %s", label)

    def update(self, p: Progress) -> None:
        pass

    def heartbeat(self, label: str, elapsed_s: float) -> None:
        pass

    def file_done(self, summary: str, level: Level = Level.INFO) -> None:
        _log.debug("prefetch: %s", summary)


@dataclass
class _Outcome:
    status: Status
    note: str
    bytes_saved: int = 0
    # A RETRY the file itself caused (not a stop condition such as a full scratch).
    attempt: bool = False


@dataclass
class _Work:
    """Scratch owned by the file in progress, released whatever happens."""

    workdir: Path
    reserved: list[Path] = field(default_factory=list)


@dataclass
class _FileJob:
    """What `_work` has prepared for one file: the inputs of the remux and delivery steps."""

    rec: FileRecord
    sources: Sequence[Path]
    expected: Sequence[tuple[int, float]]
    source: Path  # the scratch copy (or the combined file of a multi-part group)
    info: MediaInfo  # the probe of `source`
    target: Path
    work: _Work
    subtitle: SubtitleInput | None
    verify_args: dict[str, Any]


def _delivery_part(target: Path) -> Path:
    return target.with_name(target.name + DELIVERY_SUFFIX)


def refuse_outputs_in_library(settings: Settings) -> None:
    """Raise `RunRefused` if anything a run writes would land under the library root, or if
    the library root lies inside a folder a run writes to or cleans
    (`paths.outputs_outside_library`)."""
    try:
        outputs_outside_library(settings)
    except OutputInLibrary as exc:
        raise RunRefused(str(exc)) from None


def apply_calibration(settings: Settings, state: State) -> Settings:
    """*settings* with the approved ``vmaf_target`` and ``crf_max``.

    Raises `CalibrationNotApproved` when nothing was approved, when the approved ceiling is
    below the configured ``crf_min``, or when the approved VMAF target is below
    ``guard_mean_floor`` (the guard would reject every encode); the last two mean the config
    changed after the approval.
    """
    approved = state.calibration()
    if approved is None:
        raise CalibrationNotApproved(
            "no calibration has been approved: run `calibrate --samples N`, review the table "
            "and approve it with `calibrate --approve --vmaf-target X --crf-max Y`"
        )
    vmaf_target, crf_max = approved
    if crf_max < settings.crf_min:
        raise CalibrationNotApproved(
            f"the approved crf_max {crf_max} is below the configured crf_min "
            f"{settings.crf_min}: approve the calibration again with `calibrate --approve`"
        )
    if vmaf_target < settings.guard_mean_floor:
        raise CalibrationNotApproved(
            f"the approved vmaf_target {vmaf_target:g} is below the configured guard_mean_floor "
            f"{settings.guard_mean_floor:g}: the quality guard would reject every encode; "
            "approve the calibration again with `calibrate --approve`"
        )
    return dataclasses.replace(settings, vmaf_target=vmaf_target, crf_max=crf_max)


# --- before a run ----------------------------------------------------------------------------


def library_spelling(only: Path, root: Path) -> Path:
    """*only* spelled the way the records are (under *root*, the library), resolved once.

    `--path` may name the library through an alias (a mapped drive for the share); the
    records use the library root's spelling. Resolving here, once, keeps the per-record
    scope test string-only (no NAS round trip per record).
    """
    if is_under(only, root):
        relative = os.path.relpath(path_key(only), path_key(root))
        return root if relative == os.curdir else root / relative
    return only


def usable_scratch(settings: Settings) -> Path:
    """The tool's own scratch folder, created if needed; `RunRefused` if it cannot be used."""
    try:
        return prepare_tool_scratch(settings.scratch_dir)
    except ScratchNotOurs as exc:
        raise RunRefused(str(exc)) from None
    except OSError as exc:
        raise RunRefused(f"cannot use the scratch folder {settings.scratch_dir}: {exc}") from exc


def _manifest_entries(manifest: Path) -> list[ManifestEntry]:
    try:
        return read_manifest(manifest)
    except FileNotFoundError:
        return []
    except (ManifestError, OSError) as exc:
        raise _ManifestTrouble(f"{STOP_MANIFEST_UNREADABLE}: {exc}") from exc


def delivery_problem(settings: Settings) -> str:
    """Before any copy: can results be delivered at all? Returns a stop reason or ""."""
    folder = settings.completed_dir
    manifest = folder / MANIFEST_NAME
    try:
        folder.mkdir(parents=True, exist_ok=True)
        fd, probe_name = tempfile.mkstemp(dir=folder, prefix=".write-check-")
        os.close(fd)
        os.unlink(probe_name)
    except OSError as exc:
        return f"{STOP_COMPLETED_NOT_WRITABLE}: {exc}"
    try:
        _manifest_entries(manifest)
    except _ManifestTrouble as exc:
        return str(exc)
    if manifest.exists():
        try:
            # Opening for append changes nothing but fails if the file is locked/read-only.
            with open(manifest, "a", encoding="utf-8"):
                pass
        except OSError as exc:
            return f"{STOP_MANIFEST_NOT_WRITABLE}: {exc}"
    return ""


@contextmanager
def recorded_end(state: State, interrupted: str = "interrupted") -> Iterator[None]:
    """Record (`State.last_run`) that the block was interrupted or failed, so that `status`
    never shows an older success instead."""
    try:
        yield
    except KeyboardInterrupt:
        state.record_last_run(interrupted)
        raise
    except Exception as exc:
        with contextlib.suppress(sqlite3.Error, StateError):  # never mask the original error
            state.record_last_run(f"failed: {printable(exc, 200)}")
        raise


# --- the run -------------------------------------------------------------------------------


class _Runner:
    def __init__(
        self,
        settings: Settings,
        tools: Tools,
        state: State,
        reporter: Reporter,
        pipeline: Pipeline,
        deadline: datetime | None,
        only: Path | None,
        now: Callable[[], datetime],
        include_unresolved: bool = False,
        acknowledged: str | None = None,
    ) -> None:
        self.include_unresolved = include_unresolved
        self.settings = settings
        self.tools = tools
        self.state = state
        # The files this run may process: the queued ones as they are now, each with whether its
        # subtitle was FOUND. A `subs resolve` beside the run may change files later; those
        # changes were not acknowledged. The plan hash is checked again right after the snapshot
        # (the early check in `run_queue` came before the lock): a file that changed in between
        # is in the snapshot but not in the acknowledged plan, so the run is refused.
        found = self._found()
        self.start: dict[tuple[str, int, float], bool] = {
            record_key(r): record_key(r) in found
            for r in state.records(Status.PENDING, Status.RETRY)
        }
        if (
            acknowledged is not None
            and planning.plan_hash(planning.build_plan(state)) != acknowledged
        ):
            raise PlanNotAcknowledged(planning.PLAN_CHANGED)
        self.reporter = reporter
        self.pipeline = pipeline
        self.deadline = deadline
        self.only = only
        self.scope = None if only is None else library_spelling(only, settings.library_root)
        self.now = now
        self.scratch_root = usable_scratch(settings)
        self.scratch = ScratchManager(self.scratch_root, settings.scratch_cap_bytes)
        self.prefetcher = pipeline.prefetcher(self.scratch, _BackgroundReporter())
        self.prefetched: Path | None = None
        self.attempted: set[tuple[str, int, float]] = set()
        self.claims: dict[str, list[Path]] = {}
        self.counts = dict.fromkeys(
            (Status.COMPLETED, Status.LEFT_ALONE, Status.FLAGGED, Status.RETRY), 0
        )
        self.bytes_saved = 0

    # -- selection ------------------------------------------------------------------------

    def in_scope(self, rec: FileRecord) -> bool:
        if self.scope is None:
            return True
        return any(name_under(p, self.scope) for p in (rec.path, *rec.parts))

    def _waiting(self) -> frozenset[tuple[str, int, float]]:
        """Keys of the files whose subtitle is still WANTED, none when they run regardless."""
        if self.include_unresolved:
            return frozenset()
        return frozenset(record_key(sub) for sub in self.state.wanted_subtitles())

    def _found(self) -> frozenset[tuple[str, int, float]]:
        """Keys of the files whose subtitle is FOUND."""
        return frozenset(
            record_key(sub) for sub in self.state.subtitles_with_status(SubtitleStatus.FOUND)
        )

    def _changed(
        self, key: tuple[str, int, float], found: frozenset[tuple[str, int, float]]
    ) -> bool:
        """Whether the file at *key* is not what the run started with: it was not queued then,
        or its subtitle was not FOUND then and is now. A file that was FOUND at the start stays
        as it is, whatever happens to its cache (the stale-cache path handles that)."""
        was_found = self.start.get(key)
        return was_found is None or (not was_found and key in found)

    def _wanted(
        self,
        rec: FileRecord,
        waiting: frozenset[tuple[str, int, float]],
        found: frozenset[tuple[str, int, float]],
    ) -> bool:
        key = record_key(rec)
        return (
            rec.decision in planning.WORK_DECISIONS
            and key not in self.attempted
            and key not in waiting
            and not self._changed(key, found)
            and self.in_scope(rec)
        )

    def _count_changed(self) -> int:
        """Queued files (in scope, not yet tried) this run skipped because they changed."""
        found = self._found()
        count = 0
        for rec in self.state.records(Status.PENDING, Status.RETRY):
            key = record_key(rec)
            if (
                rec.decision in planning.WORK_DECISIONS
                and key not in self.attempted
                and self.in_scope(rec)
                and self._changed(key, found)
            ):
                count += 1
        return count

    def _count_waiting(self) -> int:
        """Queued files (pending or retry, in scope) this run skipped for their subtitle.

        A file that was tried and downgraded to WANTED during the run is not one of them.
        """
        waiting = self._waiting()
        if not waiting:
            return 0
        keys = (
            record_key(rec)
            for rec in self.state.records(Status.PENDING, Status.RETRY)
            if rec.decision in planning.WORK_DECISIONS and self.in_scope(rec)
        )
        return sum(1 for key in keys if key in waiting and key not in self.attempted)

    def _next(self) -> FileRecord | None:
        waiting = self._waiting()
        found = self._found()
        records = self.state.records(Status.PENDING, Status.RETRY)
        queue = planning.queue_order(r for r in records if self._wanted(r, waiting, found))
        return queue[0] if queue else None

    # -- targets and collisions -----------------------------------------------------------

    def _target(self, rec: FileRecord) -> Path:
        if not rec.parts:
            return completed_path_for(self.settings, rec.path)
        groups = find_part_groups(list(rec.parts))
        if len(groups) != 1 or len(groups[0].parts) != len(rec.parts):
            raise _Refused(f"the parts of {rec.path} no longer form one multi-part group")
        return completed_path_for(self.settings, rec.parts[0], new_name=groups[0].output_name)

    def claim_targets(self) -> None:
        """Map every planned output name to the records that would write it."""
        for rec in self.state.records(Status.PENDING, Status.RETRY, Status.COMPLETED):
            if rec.decision not in planning.WORK_DECISIONS:
                continue
            try:
                target = self._target(rec)
            except (ValueError, _Refused):
                continue  # flagged with the reason when the record comes up
            self.claims.setdefault(name_key(target), []).append(rec.path)

    def _library_twin(self, rec: FileRecord, target: Path) -> Path | None:
        """The library file that *target* would later replace, unless it is one of *rec*'s own.

        The completed folder mirrors the library, so ``completed/a/Film.mkv`` stands for
        ``library/a/Film.mkv``; an unrelated file there must not be overwritten one day.
        """
        relative = target.relative_to(self.settings.completed_dir)
        folder = self.settings.library_root / relative.parent
        try:
            names = os.listdir(folder)
        except OSError:
            return None
        wanted = name_key(folder / relative.name)
        own = {name_key(p) for p in (rec.path, *rec.parts)}
        for name in names:
            twin = folder / name
            if name_key(twin) == wanted and wanted not in own:
                return twin
        return None

    def _precheck(self, rec: FileRecord) -> Path:
        """The completed path for *rec*; raises `_Refused` if delivering there is unsafe."""
        try:
            target = self._target(rec)
        except ValueError as exc:
            raise _Refused(str(exc)) from None
        others = [
            p for p in self.claims.get(name_key(target), []) if name_key(p) != name_key(rec.path)
        ]
        if others:
            raise _Refused(f"output name collides with {', '.join(str(p) for p in others)}")
        twin = self._library_twin(rec, target)
        if twin is not None:
            raise _Refused(f"output name collides with {twin}")
        if target.exists():
            raise _Refused(f"output {target} already exists in the completed folder")
        return target

    # -- status ---------------------------------------------------------------------------

    def _set(self, rec: FileRecord, status: Status, note: str = "") -> None:
        """Advance *rec*; raises `StaleRecord` if it is no longer the live record."""
        self.state.set_status(rec.path, status, _clean(note), size=rec.size, mtime=rec.mtime)
        self.reporter.stage(f"{status.value}: {rec.path.name}")

    def _finish(self, rec: FileRecord, outcome: _Outcome) -> None:
        if outcome.attempt and rec.attempts + 1 >= MAX_ATTEMPTS:
            outcome = _Outcome(
                Status.FLAGGED, f"failed {MAX_ATTEMPTS} times; last: {outcome.note}", attempt=True
            )
        try:
            self.state.set_status(
                rec.path,
                outcome.status,
                _clean(outcome.note),
                size=rec.size,
                mtime=rec.mtime,
                count_attempt=outcome.attempt,
            )
        except StaleRecord:
            _log.warning("%s: record superseded; outcome %s dropped", rec.path, outcome.status)
            return
        if outcome.status in self.counts:
            self.counts[outcome.status] += 1
        self.bytes_saved += outcome.bytes_saved
        detail = f" ({outcome.note})" if outcome.note else ""
        report_done(
            _log,
            self.reporter,
            f"{rec.path.name}: {outcome.status.value}{detail}",
            _FINISH_LEVELS.get(outcome.status, Level.INFO),
            log_text=f"{rec.path}: {outcome.status.value}{detail}",
            log_level=logging.INFO,
        )

    # -- scratch --------------------------------------------------------------------------

    def _library_reachable(self) -> bool:
        return os.path.isdir(self.settings.library_root)

    def _reserve(self, size: int, path: Path, work: _Work) -> None:
        if not self.scratch.reserve(size, path):
            raise ScratchFull(
                f"no room in scratch for {path.name} ({size} bytes, cap "
                f"{self.settings.scratch_cap_bytes} bytes)"
            )
        work.reserved.append(path)

    def _copy(self, src: Path, size: int, work: _Work) -> Path:
        if self.prefetched is not None and name_key(self.prefetched) == name_key(src):
            self.prefetched = None
            self.reporter.stage(f"waiting for prefetch: {src.name}")
            result = self.prefetcher.result()
            work.reserved.append(result.dest)
            return result.dest
        dest = self.prefetcher.dest_for(src)
        self._reserve(size, dest, work)
        self.reporter.stage(f"copy: {src.name}")
        self.pipeline.copy(src, dest, self.reporter)
        return dest

    def _start_prefetch(self) -> None:
        if self.prefetched is not None:
            return
        if self.deadline is not None and self.now() >= self.deadline:
            return  # nothing more will start
        nxt = self._next()
        if nxt is None:
            return
        try:
            self._precheck(nxt)
        except _Refused:
            return
        sub = self._found_subtitle(nxt)
        if sub is not None:
            try:
                check_cached_subtitle(sub, self.settings)
            except SubtitleCacheStale:
                return  # reported and downgraded when its turn comes; nothing is copied for it
        src = (nxt.parts or (nxt.path,))[0]
        self.prefetcher.start(src)
        self.prefetched = src

    def drop_prefetch(self) -> None:
        if self.prefetched is not None:
            self.prefetched = None
            self.prefetcher.cancel()

    def _release(self, work: _Work) -> None:
        for path in work.reserved:
            try:
                self.scratch.release(path)
            except OSError as exc:
                _log.warning("could not remove scratch file %s: %s", path, exc)
        try:
            shutil.rmtree(work.workdir)
        except FileNotFoundError:
            pass
        except OSError as exc:
            _log.warning("could not remove scratch folder %s: %s", work.workdir, exc)

    def sweep(self) -> None:
        """Remove everything a killed run left in the tool scratch folder (and nothing else).

        Copies (partial or whole: a kept copy is never reused), work folders and calibration
        work all go. A folder without the tool's marker is never swept.
        """
        root = self.scratch_root
        if not is_tool_scratch(root):  # pragma: no cover - prepare_tool_scratch marks it
            _log.warning("not sweeping %s: it lacks %s", root, MARKER_NAME)
            return
        for entry in os.scandir(root):
            try:
                if entry.is_dir(follow_symlinks=False):
                    if _WORK_NAME.fullmatch(entry.name):
                        shutil.rmtree(entry.path)
                        _log.info("removed leftover scratch folder %s", entry.path)
                elif _COPY_NAME.fullmatch(entry.name):
                    os.unlink(entry.path)
                    _log.info("removed leftover scratch file %s", entry.path)
            except OSError as exc:
                _log.warning("could not remove leftover %s: %s", entry.path, exc)

    @property
    def _manifest_path(self) -> Path:
        return self.settings.completed_dir / MANIFEST_NAME

    def _read_manifest(self) -> list[ManifestEntry]:
        return _manifest_entries(self._manifest_path)

    def _drop_manifest_row(self, target: Path) -> None:
        """Remove *target*'s row again after its delivery failed (best effort)."""
        try:
            entries = self._read_manifest()
            write_manifest(
                self._manifest_path,
                [e for e in entries if name_key(e.completed) != name_key(target)],
            )
        except (_ManifestTrouble, ManifestError, OSError) as exc:
            _log.warning("could not remove the manifest row of %s: %s", target, exc)

    def _recover(self, entry: ManifestEntry) -> None:
        """Mark the record of a delivered *entry* COMPLETED if a killed run left it unfinished."""
        rec = self.state.get(entry.original[0])
        if rec is None or rec.status not in (Status.RETRY, *IN_PROGRESS):
            return
        if (rec.size, rec.mtime) != (entry.original_sizes[0], entry.original_mtimes[0]):
            return
        try:
            if entry.completed.stat().st_size != entry.completed_size:
                return
        except OSError:
            return
        saved = sum(entry.original_sizes) - entry.completed_size
        note = f"{entry.action}: saved {saved} bytes ({RECOVERED_NOTE})"
        self._finish(rec, _Outcome(Status.COMPLETED, note, saved))

    def _delivery_interrupted(self, entry: ManifestEntry) -> bool:
        """True if a killed run left the record of exactly this *entry*'s original unfinished.

        Only then is a row without a file a half-made delivery. Any other state (completed, an
        overwritten and re-surveyed original with a new key, no record) means the row is history.
        """
        rec = self.state.get(entry.original[0])
        return (
            rec is not None
            and (rec.size, rec.mtime) == (entry.original_sizes[0], entry.original_mtimes[0])
            and rec.status in (Status.RETRY, *IN_PROGRESS)
        )

    def reconcile(self) -> str:
        """Repair what a run killed during delivery left behind. Returns a stop reason or "".

        A manifest row whose target is missing but whose ``.part`` exists gets the rename
        finished; a row with neither file is dropped only when the record of exactly that original
        (same path, size and mtime) was left in progress or RETRY by a killed run; any other row
        is history (a delivery the owner moved away, or an original overwritten and re-surveyed);
        a delivered target whose record a killed run
        left in progress or RETRY is marked COMPLETED; and a ``*.mkv.part`` with no row is
        removed. Nothing else in the completed folder is touched.
        """
        try:
            entries = self._read_manifest()
        except _ManifestTrouble as exc:
            return str(exc)
        kept: list[ManifestEntry] = []
        for entry in entries:
            target = entry.completed
            part = _delivery_part(target)
            if not target.exists() and part.exists():
                try:
                    os.rename(part, target)
                    _log.info("finished the interrupted delivery of %s", target)
                except OSError as exc:
                    _log.warning("could not finish the delivery of %s: %s", target, exc)
            if target.exists() or part.exists() or not self._delivery_interrupted(entry):
                kept.append(entry)
            else:
                _log.warning("dropped the manifest row of %s: no output was delivered", target)
        if len(kept) != len(entries):
            try:
                write_manifest(self._manifest_path, kept)
            except (ManifestError, OSError) as exc:
                return f"{STOP_MANIFEST_NOT_WRITABLE}: {exc}"
        for entry in kept:
            if entry.completed.exists():
                self._recover(entry)
        delivered = {name_key(e.completed) for e in kept}
        for part in self.settings.completed_dir.rglob(_DELIVERY_GLOB):
            if name_key(part.with_name(part.name[: -len(DELIVERY_SUFFIX)])) in delivered:
                continue
            try:
                part.unlink()
                _log.info("removed unfinished delivery %s", part)
            except OSError as exc:
                _log.warning("could not remove unfinished delivery %s: %s", part, exc)
        return ""

    def _keep_tool_log(self, log: Path | None) -> Path | None:
        """Copy a failed tool's stderr log out of scratch (which is about to be released)."""
        if log is None or not log.is_file() or not is_under(log, self.settings.scratch_dir):
            return log
        stamp = f"{self.now():%Y%m%d-%H%M%S}"
        tag = hashlib.sha1(str(log).encode("utf-8", "surrogatepass"), usedforsecurity=False)
        name = log.name if log.name.endswith(".log") else log.name + ".log"
        kept = self.settings.log_dir / f"run-{stamp}-{tag.hexdigest()[:8]}-{name}"
        try:
            self.settings.log_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(log, kept)
        except OSError as exc:
            _log.warning("could not keep tool log %s: %s", log, exc)
            return None
        return kept

    # -- one file -------------------------------------------------------------------------

    def _expected(self, rec: FileRecord, sources: Sequence[Path]) -> list[tuple[int, float]]:
        """The (size, mtime) each source had when it was planned.

        A multi-part member with no live record (missing, or STALE: it changed since the
        survey) raises `_SourceStale`: its planned bytes are unknown, and a fresh stat would
        silently accept bytes nobody planned.
        """
        out: list[tuple[int, float]] = []
        for src in sources:
            if name_key(src) == name_key(rec.path):
                out.append((rec.size, rec.mtime))
                continue
            member = self.state.get(src)
            if member is None or member.status is Status.STALE:
                state = "missing" if member is None else "stale"
                raise _SourceStale(f"part {src} has no live survey record ({state})")
            out.append((member.size, member.mtime))
        return out

    def _assert_unchanged(
        self, sources: Sequence[Path], expected: Sequence[tuple[int, float]]
    ) -> None:
        for src, (size, mtime) in zip(sources, expected, strict=True):
            try:
                st = os.stat(src)
            except (FileNotFoundError, NotADirectoryError):
                if not self._library_reachable():
                    raise
                raise _SourceStale(f"{src} is gone") from None
            if (st.st_size, st.st_mtime) != (size, mtime):
                raise _SourceStale(
                    f"{src}: size {size} -> {st.st_size}, mtime {mtime} -> {st.st_mtime}"
                )

    def _still_live(self, rec: FileRecord) -> None:
        live = self.state.get(rec.path)
        same = live is not None and (live.size, live.mtime) == (rec.size, rec.mtime)
        if live is None or live.status is Status.STALE or not same:
            raise StaleRecord(f"{rec.path} was re-planned during the run")

    def _found_subtitle(self, rec: FileRecord) -> SubtitleRecord | None:
        """The FOUND subtitle record of *rec*, or None (no row, or any other status)."""
        sub = self.state.subtitle(rec.path, rec.size, rec.mtime)
        return sub if sub is not None and sub.status is SubtitleStatus.FOUND else None

    def _subtitle_gone(self, sub: SubtitleRecord, exc: SubtitleCacheStale) -> _SubtitleStale:
        """Send the subtitle back to WANTED (keeping what was tried) and say why."""
        _log.warning("%s: %s; the subtitle is looked up again", printable(sub.path, 300), exc)
        self.state.downgrade_stale_subtitle(
            sub.path, sub.size, sub.mtime, f"{SUBTITLE_STALE_NOTE}: {exc}"
        )
        return _SubtitleStale(str(exc))

    def _stage_subtitle(self, sub: SubtitleRecord, workdir: Path) -> SubtitleInput:
        """The private copy of the cached subtitle for the mux; see `stage_subtitle`."""
        try:
            return stage_subtitle(sub, self.settings, workdir)
        except SubtitleCacheStale as exc:
            raise self._subtitle_gone(sub, exc) from None
        except ValueError as exc:
            raise _Refused(f"the stored subtitle cannot be used: {exc}") from None

    def _deliver(
        self,
        rec: FileRecord,
        sources: Sequence[Path],
        expected: Sequence[tuple[int, float]],
        output: Path,
        target: Path,
        *,
        action: str,
        crf: int | None,
        vmaf: tuple[float, float] | None,
        subtitle: SubtitleInput | None = None,
    ) -> _Outcome:
        completed_size = output.stat().st_size
        entry = ManifestEntry(
            original=tuple(sources),
            original_sizes=tuple(size for size, _ in expected),
            original_mtimes=tuple(mtime for _, mtime in expected),
            completed=target,
            completed_size=completed_size,
            vmaf_mean=None if vmaf is None else vmaf[0],
            vmaf_worst=None if vmaf is None else vmaf[1],
            crf=crf,
            verified=True,
            action=action,
            subtitle="" if subtitle is None else subtitle.title,
        )
        # Second line of defence: the original may have changed during the encode.
        if not check_unchanged(entry):
            if not self._library_reachable():
                raise OSError(f"library root {self.settings.library_root} is unreachable")
            raise _SourceStale(f"{rec.path} changed during processing")
        self._still_live(rec)

        manifest_path = self._manifest_path
        entries = self._read_manifest()
        key = name_key(target)
        if any(name_key(e.completed) == key for e in entries):
            raise _Refused(f"output {target} is already in the manifest")
        if target.exists():
            raise _Refused(f"output {target} already exists in the completed folder")

        # Crash-safe order: output -> <target>.part, manifest row, then
        # rename .part -> target. A kill at any point is repaired by `reconcile` at the next
        # start: a .part without a row is removed, a row whose .part is still there is finished.
        # Cleanup below runs for errors only; a kill leaves exactly that state behind.
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = _delivery_part(target)
        tmp.unlink(missing_ok=True)  # an orphan of ours (reconcile normally removed it)
        try:
            shutil.move(output, tmp)  # a rename on one volume, copy and delete across volumes
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        try:
            write_manifest(manifest_path, [*entries, entry])
        except Exception as exc:
            tmp.unlink(missing_ok=True)  # no output without its manifest row
            if isinstance(exc, ManifestError | OSError):
                raise _ManifestTrouble(f"{STOP_MANIFEST_NOT_WRITABLE}: {exc}") from exc
            raise
        try:
            # os.rename refuses an existing target on Windows: delivery never overwrites.
            os.rename(tmp, target)
        except OSError as exc:
            _log.error("%s: delivered as %s but not renamed: %s", rec.path, tmp, exc)
            self._drop_manifest_row(target)
            tmp.unlink(missing_ok=True)
            raise _Refused(f"output {target} could not be put in place: {exc}") from exc
        saved = sum(entry.original_sizes) - completed_size
        added = "" if subtitle is None else f" with subtitle {subtitle.title!r}"
        return _Outcome(Status.COMPLETED, f"{action}{added}: saved {saved} bytes", saved)

    def _remux_and_deliver(self, job: _FileJob) -> _Outcome:
        """Remux (and add the subtitle, when there is one), verify and deliver.

        The one exception: a multi-part group without a subtitle is already remuxed by the
        append. A remux is never size-gated, so a subtitle-only remux is delivered although it
        is not smaller.
        """
        s, tools, rep, pipe = self.settings, self.tools, self.reporter, self.pipeline
        rec, work, subtitle = job.rec, job.work, job.subtitle
        if rec.parts and subtitle is None:
            output = job.source  # the append already is the remux
        else:
            self._set(rec, Status.MUXING)
            output = work.workdir / job.target.name
            size = job.verify_args["original_size"]
            # the subtitle is not in the estimate: leave room for the largest one allowed
            margin = 0 if subtitle is None else s.subtitle_max_bytes
            self._reserve((rec.size if size is None else size) + margin, output, work)
            pipe.mux(tools, [job.source], None, output, rep, subtitle)
        self._set(rec, Status.VERIFYING)
        verdict = pipe.verify(tools, job.info, output, rep, encoded=False, **job.verify_args)
        if not verdict.ok:
            return _Outcome(Status.FLAGGED, f"verify failed: {verdict.reason}")
        return self._deliver(
            rec,
            job.sources,
            job.expected,
            output,
            job.target,
            action="remux",
            crf=None,
            vmaf=None,
            subtitle=subtitle,
        )

    def _remux_without_subtitle(self, info: MediaInfo) -> _Outcome | None:
        """The end of a single file that was queued as a remux and has no subtitle to mux.

        Such a file was a remux only for its subtitle (a plain remux is never planned for a
        single file), and it has none now: its cache went stale and the lookup found nothing,
        or the run takes it without waiting (`--include-unresolved`). It is decided again
        without a subtitle: a file that needs no remux is left alone, one the decision engine
        flags keeps its reasons, and nothing is delivered. None when it is still a remux or
        an encode (the plan stands). A multi-part join is not decided here.
        """
        again = decide(info, self.settings, needs_subs=False, multipart=False)
        if again.action is Action.FLAG:
            return _Outcome(Status.FLAGGED, "; ".join(again.reasons))
        if again.action is Action.LEAVE_ALONE:
            return _Outcome(Status.LEFT_ALONE, SUBTITLE_GONE_NOTE)
        return None

    def _encode_abandoned(self, job: _FileJob, why: str, drop: tuple[Path, ...] = ()) -> _Outcome:
        """The encode is not worth keeping: leave the file alone, or, when a found subtitle is
        waiting to be delivered, deliver a subtitle-only remux of the original instead.

        *drop* are the scratch files of the abandoned encode (its output and encoded video);
        they are removed first so the remux has the space and the output name to itself.
        """
        if job.subtitle is None:
            return _Outcome(Status.LEFT_ALONE, why)
        for path in drop:
            self.scratch.release(path)
            if path in job.work.reserved:
                job.work.reserved.remove(path)
        _log.info("%s: %s; delivering a subtitle-only remux instead", job.rec.path, why)
        outcome = self._remux_and_deliver(job)
        note = f"{why}; subtitle-only remux instead: {outcome.note}"
        return dataclasses.replace(outcome, note=note)

    def _work(self, rec: FileRecord, target: Path, work: _Work) -> _Outcome:
        s, tools, rep, pipe = self.settings, self.tools, self.reporter, self.pipeline
        sub = self._found_subtitle(rec)
        if sub is not None:
            try:
                check_cached_subtitle(sub, s)  # before anything is copied from the library
            except SubtitleCacheStale as exc:
                raise self._subtitle_gone(sub, exc) from None
        self._set(rec, Status.QUEUED)
        self._set(rec, Status.COPYING)
        sources = list(rec.parts) or [rec.path]
        expected = self._expected(rec, sources)
        copies = [
            self._copy(src, size, work) for src, (size, _) in zip(sources, expected, strict=True)
        ]
        self._assert_unchanged(sources, expected)
        self._start_prefetch()
        work.workdir.mkdir(parents=True, exist_ok=True)
        subtitle = None if sub is None else self._stage_subtitle(sub, work.workdir)

        duration_s: float | None = None
        original_size: int | None = None
        if rec.parts:
            combined = work.workdir / "combined.mkv"
            original_size = sum(size for size, _ in expected)
            self._reserve(original_size, combined, work)
            rep.stage(f"append parts: {rec.path.name}")
            pipe.append_parts(tools, copies, combined, rep)
            duration_s = sum(pipe.probe(c, tools, rep).duration_s for c in copies)
            info = pipe.probe(combined, tools, rep)
            decision = decide(info, s, needs_subs=subtitle is not None, multipart=True)
            if decision.action is Action.FLAG:
                return _Outcome(Status.FLAGGED, "; ".join(decision.reasons))
            source = combined
            action = Action.ENCODE if decision.encode else Action.REMUX
        else:
            info = pipe.probe(copies[0], tools, rep)
            source = copies[0]
            action = Action(rec.decision)
            if action is Action.REMUX and subtitle is None:
                ended = self._remux_without_subtitle(info)
                if ended is not None:
                    return ended

        verify_args: dict[str, Any] = {
            "min_saving": s.min_saving,
            "original_duration_s": duration_s,
            "original_size": original_size,
        }
        if subtitle is not None:
            verify_args["expected_new_subtitles"] = 1
            verify_args["expected_subtitle_title"] = subtitle.title
        job = _FileJob(rec, sources, expected, source, info, target, work, subtitle, verify_args)
        if action is Action.REMUX:
            return self._remux_and_deliver(job)

        self._set(rec, Status.ENCODING)
        search = pipe.search_crf(info, tools, s, work.workdir, rep)
        if search.projected_saving < s.min_saving:
            return self._encode_abandoned(
                job,
                f"projected saving {search.projected_saving:.1%} at CRF {search.crf} is below "
                f"the minimum {s.min_saving:.0%}",
            )
        # Both are estimated at the original's size: an encode is never kept if it is bigger.
        estimate = original_size if original_size is not None else rec.size
        encoded = work.workdir / "video.mkv"
        self._reserve(estimate, encoded, work)
        pipe.encode_full(info, tools, s, search.crf, encoded, rep)
        self._set(rec, Status.MUXING)
        output = work.workdir / target.name
        self._reserve(estimate, output, work)
        pipe.mux(tools, [source], NewVideo((encoded,)), output, rep, subtitle)
        self._set(rec, Status.VERIFYING)
        scores = pipe.window_scores(tools, info, output, s, work.workdir, rep)
        guard = quality.evaluate_guard(scores, s.guard_mean_floor, s.guard_worst_floor)
        if not guard.ok:
            return self._encode_abandoned(
                job, f"quality guard failed: {guard.reason}", drop=(output, encoded)
            )
        verdict = pipe.verify(tools, info, output, rep, encoded=True, **verify_args)
        if not verdict.ok:
            if verdict.too_large:
                return self._encode_abandoned(
                    job, f"output not kept: {verdict.reason}", drop=(output, encoded)
                )
            return _Outcome(Status.FLAGGED, f"verify failed: {verdict.reason}")
        return self._deliver(
            rec,
            sources,
            expected,
            output,
            target,
            action="encode",
            crf=search.crf,
            vmaf=(guard.mean, guard.worst),
            subtitle=subtitle,
        )

    def process(self, rec: FileRecord) -> str:
        """Handle one record; returns a stop reason, or "" to carry on with the next file."""
        self.attempted.add(record_key(rec))
        sources = rec.parts or (rec.path,)
        if self.prefetched is not None and name_key(self.prefetched) not in {
            name_key(p) for p in sources
        }:
            self.drop_prefetch()
        try:
            target = self._precheck(rec)
        except _Refused as exc:
            self._finish(rec, _Outcome(Status.FLAGGED, str(exc)))
            return ""
        digest = hashlib.sha1(
            f"{rec.path}|{rec.size}|{rec.mtime}".encode("utf-8", "surrogatepass"),
            usedforsecurity=False,
        ).hexdigest()[:12]
        work = _Work(workdir=self.scratch_root / f"work-{digest}")
        try:
            outcome = self._work(rec, target, work)
        except (_SourceStale, SourceChanged) as exc:
            _log.warning("%s: %s; result discarded", rec.path, exc)
            outcome = _Outcome(Status.STALE, STALE_NOTE)
        except StaleRecord as exc:
            _log.warning("%s; result discarded", exc)
            return ""
        except _SubtitleStale:
            outcome = _Outcome(Status.RETRY, SUBTITLE_STALE_NOTE)
        except _Refused as exc:
            outcome = _Outcome(Status.FLAGGED, str(exc))
        except ScratchFull as exc:
            self._finish(rec, _Outcome(Status.RETRY, f"scratch full: {exc}"))
            return STOP_SCRATCH_FULL
        except _ManifestTrouble as exc:
            self._finish(rec, _Outcome(Status.RETRY, str(exc)))
            return str(exc)
        except ToolNotFound as exc:
            self._finish(rec, _Outcome(Status.RETRY, str(exc)))
            return f"tool not found: {exc.name}"
        except ToolOutputError as exc:
            outcome = _Outcome(Status.RETRY, f"tool output handling failed: {exc}", attempt=True)
        except ToolFailed as exc:
            kept = self._keep_tool_log(exc.log_path)
            where = f"; log {kept}" if kept is not None else ""
            outcome = _Outcome(
                Status.RETRY, f"tool failed with exit code {exc.returncode}{where}", attempt=True
            )
        except (EncodeError, VmafError) as exc:
            outcome = _Outcome(Status.FLAGGED, str(exc))
        except ProbeError as exc:
            outcome = _Outcome(Status.FLAGGED, str(exc))
        except OSError as exc:
            if not self._library_reachable():
                self._finish(rec, _Outcome(Status.RETRY, f"library unreachable: {exc}"))
                return STOP_LIBRARY_UNREACHABLE
            outcome = _Outcome(Status.RETRY, f"I/O error: {exc}", attempt=True)
        except Exception as exc:
            _log.exception("%s: unexpected error", rec.path)
            outcome = _Outcome(Status.FLAGGED, f"{type(exc).__name__}: {exc}")
        finally:
            self._release(work)
        self._finish(rec, outcome)
        return ""

    def summary(self, stopped_by_deadline: bool, stop_reason: str) -> RunSummary:
        return RunSummary(
            completed=self.counts[Status.COMPLETED],
            left_alone=self.counts[Status.LEFT_ALONE],
            flagged=self.counts[Status.FLAGGED],
            retry=self.counts[Status.RETRY],
            bytes_saved=self.bytes_saved,
            stopped_by_deadline=stopped_by_deadline,
            stop_reason=stop_reason,
            waiting_on_subtitles=self._count_waiting(),
            changed_since_start=self._count_changed(),
        )

    def records(self) -> Iterator[FileRecord]:
        while (rec := self._next()) is not None:
            yield rec


def run_queue(
    settings: Settings,
    tools: Tools,
    state: State,
    reporter: Reporter,
    *,
    deadline: datetime | None,
    only: Path | None = None,
    now: Callable[[], datetime] = datetime.now,
    pipeline: Pipeline | None = None,
    current_log: Path | None = None,
    include_unresolved: bool = False,
    lock_held: bool = False,
) -> RunSummary:
    """Work through the queue until it is empty, the deadline passes or a stop condition hits.

    A file whose subtitle lookup is still WANTED is skipped and counted in
    ``RunSummary.waiting_on_subtitles``; with *include_unresolved* it runs without a subtitle.

    Raises `PlanNotAcknowledged` before touching anything if the plan was not acknowledged or
    the current plan (`planning.plan_hash`) differs from the acknowledged one,
    `CalibrationNotApproved` if no calibration was approved (or the approved CRF ceiling is now
    below the configured ``crf_min``) and `RunRefused` if an output location is under the
    library root. The approved VMAF target and CRF ceiling replace the configured ones for the
    whole run. Raises `AlreadyRunning` (before resetting, sweeping or copying anything) while
    another run or calibration holds the single-instance lock. The deadline is checked
    before each file; the file in progress always finishes. KeyboardInterrupt leaves the
    current record in its in-progress status (the next run retries it), cleans its scratch and
    propagates. How the run ended is recorded (`State.last_run`). *lock_held*: the caller holds
    the single-instance lock already.
    """
    pipeline = pipeline or Pipeline()
    acknowledged = state.plan_acknowledged()
    if acknowledged is None:
        raise PlanNotAcknowledged(
            "the plan has not been acknowledged: review and acknowledge it with `plan` first"
        )
    if planning.plan_hash(planning.build_plan(state)) != acknowledged:
        raise PlanNotAcknowledged(planning.PLAN_CHANGED)
    settings = apply_calibration(settings, state)
    refuse_outputs_in_library(settings)
    with (
        instance_lock(lock_path_for(settings.state_db), held=lock_held),
        recorded_end(state),
    ):
        summary = _run_locked(
            settings,
            tools,
            state,
            reporter,
            pipeline,
            deadline,
            only,
            now,
            current_log,
            include_unresolved,
            acknowledged,
        )
        state.record_last_run(
            f"{summary.outcome}; completed {summary.completed}, saved {gib(summary.bytes_saved)}"
        )
        return summary


def _run_locked(
    settings: Settings,
    tools: Tools,
    state: State,
    reporter: Reporter,
    pipeline: Pipeline,
    deadline: datetime | None,
    only: Path | None,
    now: Callable[[], datetime],
    current_log: Path | None,
    include_unresolved: bool,
    acknowledged: str,
) -> RunSummary:
    """The body of `run_queue`, run while this process holds the single-instance lock.

    *acknowledged* is the plan hash the early check passed; the runner checks it once more when
    it takes its snapshot of the queue."""
    reset = state.reset_in_progress()
    if reset:
        _log.info("%d file(s) left in progress by an earlier run were reset to retry", reset)
    removed = logarchive.archive_old_logs(settings.log_dir, exclude=current_log)
    if removed:
        _log.info("archived %d old log file(s)", len(removed))

    runner = _Runner(
        settings,
        tools,
        state,
        reporter,
        pipeline,
        deadline,
        only,
        now,
        include_unresolved,
        acknowledged,
    )
    if only is not None and not any(runner.in_scope(r) for r in state.records()):
        reason = f"no surveyed files under {only}: run `survey --root {only}`, `plan`, `plan --ack`"
        _log.error("run stopped before any file: %s", reason)
        return runner.summary(False, reason)
    runner.sweep()
    if not os.path.isdir(settings.library_root):
        _log.error("library root %s is unreachable; nothing started", settings.library_root)
        return runner.summary(False, STOP_LIBRARY_UNREACHABLE)
    problem = delivery_problem(settings) or runner.reconcile()
    if problem:
        _log.error("run stopped before any file: %s", problem)
        return runner.summary(False, problem)
    runner.claim_targets()

    stopped_by_deadline = False
    stop_reason = ""
    try:
        for rec in runner.records():
            if deadline is not None and now() >= deadline:
                stopped_by_deadline = True
                _log.info("deadline %s reached; stopping before %s", deadline, rec.path)
                break
            stop_reason = runner.process(rec)
            if stop_reason:
                _log.warning("run stopped: %s", stop_reason)
                break
    finally:
        runner.drop_prefetch()
    return runner.summary(stopped_by_deadline, stop_reason)
