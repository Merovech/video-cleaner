"""The resumable run queue: copy, encode or remux, guard, verify and deliver, file by file.

Files are taken PAUSED first, then PENDING, then RETRY, biggest estimated saving first. For each
one the sources are copied to scratch (the next file is prefetched in the background meanwhile),
the original is re-checked against its state record, and then:

* encode: CRF search, a projected saving under ``min_saving`` leaves the file alone; otherwise
  full encode (in pieces when the film allows that, see `pieces`), mux of the new video with the
  source's untouched streams, the VMAF window guard and `verify_output`;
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

The stop time and Ctrl+C end a run at any point but during a delivery (`stopping`). The file in
progress becomes PAUSED, and its encoded pieces stay in scratch for the next run; a crash is found
and treated the same way when the next run starts. The copy of an original stays until its file is
done with (delivered, left alone, flagged or stale), however many runs that takes, unless scratch
is full.

A verified output is moved to the completed folder and recorded in ``manifest.csv``; scratch is
released after every file that is done with. The library is never written:
every output path lives under ``scratch_dir`` or ``completed_dir``, and a run refuses to start if
any of them is under ``library_root``.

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
import signal
import sqlite3
import subprocess  # nosec B404
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any

from video_cleaner import encode, logarchive, pieces, planning, quality, stopping
from video_cleaner.config import Settings
from video_cleaner.consolefmt import Level, gib
from video_cleaner.decide import Action, decide
from video_cleaner.encode import CrfSearchResult, EncodeError
from video_cleaner.frametimes import just_before_frame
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
    is_link_like,
    is_under,
    name_key,
    name_under,
    outputs_outside_library,
    path_key,
    record_key,
)
from video_cleaner.pieces import Checkpoint, Encoded, NoMatch, Timeline
from video_cleaner.probe import MediaInfo, ProbeError, probe
from video_cleaner.progress import Progress, Reporter, report_done
from video_cleaner.quality import VmafError
from video_cleaner.scratch import (
    MARKER_NAME,
    CopyResult,
    DiskFull,
    Prefetcher,
    ScratchFull,
    ScratchManager,
    ScratchNotOurs,
    SourceChanged,
    copy_with_progress,
    is_kept_copy,
    is_tool_scratch,
    prepare_tool_scratch,
    record_path,
    tool_scratch,
)
from video_cleaner.shared import SharedList, SharedListError, has_copy, open_list
from video_cleaner.state import (
    IN_PROGRESS,
    WAITING,
    FileRecord,
    StaleRecord,
    State,
    StateError,
    Status,
    SubtitleRecord,
    SubtitleStatus,
)
from video_cleaner.stopping import StopRequested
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
from video_cleaner.verify import Timing, VerifyResult, verify_output

_log = logging.getLogger(__name__)

STOP_SCRATCH_FULL = "scratch full"
STOP_DISK_FULL = "the disk is full; make room on it, for example by moving finished films out of"
STOP_LIBRARY_UNREACHABLE = "library unreachable"
STOP_MANIFEST_UNREADABLE = "manifest unreadable"
STOP_MANIFEST_NOT_WRITABLE = "manifest not writable"
STOP_COMPLETED_NOT_WRITABLE = "completed folder not writable"
STALE_NOTE = "source changed"
# A FOUND subtitle whose cache file is gone, moved or changed: the file waits for a new one.
SUBTITLE_STALE_NOTE = "subtitle cache missing or changed"
# A file that was stopped before anything of it was encoded.
NOTHING_YET = "nothing encoded yet"
_ENCODED = re.compile(r"\d+% encoded")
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
# In a file's work folder: the encoded pieces and their checkpoint, all that a paused file keeps.
PIECES_FOLDER = "pieces"
# How long the end of a run waits for the background copy to notice it is not wanted any more.
_PREFETCH_STOP_S = 5.0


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


# A window at a point where the encode was carried on starts this much before it.
_JOINT_LEAD_S = 1.0
# Two encodes of the same window differ by less than this; a wrong picture costs far more.
_JOINT_TOLERANCE = 1.0


def guard_window_scores(
    tools: Tools,
    source: MediaInfo,
    output: Path,
    settings: Settings,
    workdir: Path,
    reporter: Reporter,
    spans: Sequence[tuple[float, float]] | None = None,
) -> Sequence[float]:
    """VMAF of each guard window of the muxed *output* against *source* (the scratch copy).

    *spans* are the windows, (start, length) counted from the start of *source*. Without them
    they are the `encode.guard_windows`, which the CRF search has sampled too. The same window
    of both files is scored with `quality.vmaf_mean`, from just before a frame, so that both start
    with the same one. One score per window, for `quality.evaluate_guard`.
    """
    if spans is None:
        spans = encode.guard_windows(source.duration_s)
    # ffmpeg counts from where a file starts, which an added subtitle can make earlier. A frame has
    # its time of a Matroska source in the output too; of any other, its time from the start.
    moved_s = -probe(output, tools, reporter).start_s
    if pieces.is_matroska(source):
        moved_s += source.start_s
    scores: list[float] = []
    for index, (start, length) in enumerate(spans, start=1):
        reporter.stage(f"quality guard window {index}/{len(spans)}: {output.name}")
        in_file = just_before_frame(tools, source.path, start + source.start_s, reporter)
        start = in_file - source.start_s
        scores.append(
            quality.vmaf_mean(
                tools,
                output,
                source.path,
                workdir,
                reporter,
                reference_start_s=start,
                reference_length_s=length,
                distorted_start_s=max(0.0, start + moved_s),
                distorted_length_s=length,
            )
        )
    _log.info("%s: guard VMAF per window %s", output.name, ", ".join(f"{v:.2f}" for v in scores))
    return scores


def straight_window_scores(
    tools: Tools,
    source: MediaInfo,
    crf: int,
    settings: Settings,
    workdir: Path,
    reporter: Reporter,
    spans: Sequence[tuple[float, float]],
) -> Sequence[float]:
    """VMAF of each of *spans* of *source*, encoded for itself at *crf*: what an encode that was
    never stopped looks like there."""
    windows = [encode.Window(start, length, source_bytes=0) for start, length in spans]
    made = encode.encode_windows(tools, settings, source.path, crf, windows, workdir, reporter)
    return [
        quality.vmaf_mean(
            tools,
            window.encoded,
            source.path,
            workdir,
            reporter,
            reference_start_s=window.start_s,
            reference_length_s=window.length_s,
        )
        for window in made
    ]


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
    window_scores: Callable[..., Sequence[float]] = guard_window_scores
    straight_scores: Callable[..., Sequence[float]] = straight_window_scores
    verify: Callable[..., VerifyResult] = verify_output
    probe: Callable[[Path, Tools, Reporter], MediaInfo] = probe
    prefetcher: Callable[[ScratchManager, Reporter], Prefetcher] = Prefetcher
    timeline: Callable[[Tools, MediaInfo, MediaInfo, Reporter], Timeline] = pieces.timeline
    encode_pieces: Callable[
        [Tools, MediaInfo, Timeline, Checkpoint, Path, Settings, Reporter], Encoded
    ] = pieces.encode_pieces
    ffmpeg_version: Callable[[Tools, Reporter], str] = pieces.ffmpeg_version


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
    # Queued files that another machine has taken (see `shared`).
    left_to_others: int = 0

    @property
    def outcome(self) -> str:
        """Why the run ended, in words."""
        if self.stop_reason:
            return self.stop_reason
        return "stop time reached" if self.stopped_by_deadline else "queue finished"


def deadline_from(until: str | None, max_hours: float | None, now: datetime) -> datetime | None:
    """When the run must stop; None for no limit.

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
    # A failure the file itself caused (not a stop condition such as a full scratch).
    attempt: bool = False
    # A RETRY that carries on with the encoded pieces when its turn comes, as a PAUSED does.
    keep: bool = False

    @property
    def keeps_pieces(self) -> bool:
        return self.keep or self.status is Status.PAUSED

    @property
    def keeps_copies(self) -> bool:
        """The file has another turn coming."""
        return self.status in WAITING


@dataclass
class _Work:
    """Scratch owned by the file in progress, released whatever happens (a paused file keeps
    its `pieces`, and one that is not done with its `copies`)."""

    workdir: Path
    copies: tuple[Path, ...]  # where the copies of its original (all parts of it) are, or would be
    reserved: list[Path] = field(default_factory=list)

    @property
    def pieces(self) -> Path:
        return self.workdir / PIECES_FOLDER

    def output(self, target: Path) -> Path:
        """Where the output is written: in a folder of its own, as a film can have any name,
        and so that of another file in `workdir` too."""
        folder = self.workdir / "output"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / target.name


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

    @property
    def size(self) -> int:
        """The bytes of the original, all parts of it: no output that is kept is bigger."""
        return sum(size for size, _ in self.expected)


def _work_folder(settings: Settings, rec: FileRecord) -> Path:
    """The scratch folder of exactly this original: another size or mtime gives another one."""
    digest = hashlib.sha1(
        f"{rec.path}|{rec.size}|{rec.mtime}".encode("utf-8", "surrogatepass"),
        usedforsecurity=False,
    )
    return tool_scratch(settings.scratch_dir) / f"work-{digest.hexdigest()[:12]}"


def _clear_work_folder(folder: Path, keep_pieces: bool) -> None:
    """Remove *folder*, or everything in it but the pieces. Missing is fine; what a link in its
    place leads to is not ours, and stays (OSError)."""
    if not folder.is_dir():
        return
    if is_link_like(folder):
        raise OSError(f"{folder} is a link")
    if not keep_pieces:
        shutil.rmtree(folder)
        return
    for entry in os.scandir(folder):
        if entry.name == PIECES_FOLDER:
            continue
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path)
        else:
            os.unlink(entry.path)


def _joint_spans(resumed_at_s: Sequence[float], duration_s: float) -> list[tuple[float, float]]:
    """The guard windows, (start, length), that show the points where an encode was carried on."""
    starts = [max(0.0, at - _JOINT_LEAD_S) for at in resumed_at_s]
    return [
        (
            round(start, 3),
            round(max(_JOINT_LEAD_S, min(encode.GUARD_WINDOW_S, duration_s - start)), 3),
        )
        for start in starts
    ]


def _starts_over(why: str) -> _Outcome:
    """A resumed encode that turned out wrong says nothing about the film: it gets another try,
    without the pieces."""
    return _Outcome(Status.RETRY, f"the resumed encode starts over: {why}", attempt=True)


def _encoded_so_far(share: float) -> str:
    return f"{int(share * 100)}% encoded"


def _encoded_before(rec: FileRecord) -> str:
    """What *rec*, as it was when its turn came, says of its encode ("40% encoded"), or ""."""
    found = _ENCODED.match(rec.note)
    return found[0] if found else ""


class _HeldCtrlC:
    """Lets a delivery finish: from `begin` to the end of the block Ctrl+C is only noted, and
    then raised. (The stop time cannot cut a delivery, nothing in it asks for that.)"""

    def __init__(self) -> None:
        self._active = False
        self._before: Any = None
        self._pressed = False

    def begin(self) -> None:
        # Python delivers signals to the main thread, and lets only that one change handlers.
        if self._active or threading.current_thread() is not threading.main_thread():
            return
        self._before = signal.signal(signal.SIGINT, self._note)
        self._active = True

    def _note(self, _signum: int, _frame: FrameType | None) -> None:
        self._pressed = True
        _log.warning("interrupted; the delivery is finished first")

    def __enter__(self) -> _HeldCtrlC:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if not self._active:
            return
        signal.signal(signal.SIGINT, signal.SIG_DFL if self._before is None else self._before)
        if self._pressed and exc is None:
            raise KeyboardInterrupt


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
            record_key(r): record_key(r) in found for r in state.records(*WAITING)
        }
        if (
            acknowledged is not None
            and planning.plan_hash(planning.build_plan(state)) != acknowledged
        ):
            raise PlanNotAcknowledged(planning.PLAN_CHANGED)
        self.reporter = reporter
        self.pipeline = pipeline
        self.only = only
        self.scope = None if only is None else library_spelling(only, settings.library_root)
        self.now = now
        self.scratch_root = usable_scratch(settings)
        self.scratch = ScratchManager(self.scratch_root, settings.scratch_cap_bytes)
        self.prefetcher = pipeline.prefetcher(self.scratch, _BackgroundReporter())
        self.prefetched: Path | None = None
        self.attempted: set[tuple[str, int, float]] = set()
        self.claims: dict[str, list[Path]] = {}
        self.shared: SharedList | None = None  # None: this machine works alone
        self.elsewhere: set[tuple[str, int, float]] = set()  # what another machine has
        self.ctrl_c = _HeldCtrlC()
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
            and key not in self.elsewhere
            and key not in waiting
            and not self._changed(key, found)
            and self.in_scope(rec)
        )

    def _count_changed(self) -> int:
        """Queued files (in scope, not yet tried) this run skipped because they changed."""
        found = self._found()
        count = 0
        for rec in self.state.records(*WAITING):
            key = record_key(rec)
            if (
                rec.decision in planning.WORK_DECISIONS
                and key not in self.attempted
                and key not in self.elsewhere
                and self.in_scope(rec)
                and self._changed(key, found)
            ):
                count += 1
        return count

    def _count_waiting(self) -> int:
        """Queued files (in scope) this run skipped for their subtitle.

        A file that was tried and downgraded to WANTED during the run is not one of them.
        """
        waiting = self._waiting()
        if not waiting:
            return 0
        keys = (
            record_key(rec)
            for rec in self.state.records(*WAITING)
            if rec.decision in planning.WORK_DECISIONS and self.in_scope(rec)
        )
        return sum(
            1
            for key in keys
            if key in waiting and key not in self.attempted and key not in self.elsewhere
        )

    def _count_elsewhere(self) -> int:
        """Queued files (in scope) that another machine has."""
        return sum(
            record_key(rec) in self.elsewhere and self.in_scope(rec)
            for rec in self.state.records(*WAITING)
        )

    def _next(self) -> FileRecord | None:
        """The file to work on next, or to copy ahead. It is this machine's from here on: no
        other one copies it. Raises `SharedListError` when that cannot be found out."""
        waiting = self._waiting()
        found = self._found()
        records = self.state.records(*WAITING)
        queue = planning.queue_order(r for r in records if self._wanted(r, waiting, found))
        return next((rec for rec in queue if self._take(rec)), None)

    # -- other machines -------------------------------------------------------------------

    def _take(self, rec: FileRecord) -> bool:
        """Whether *rec* is this machine's, now or already."""
        if self.shared is None:
            return True
        entry = self.shared.take(rec)
        if not entry.mine:
            self.elsewhere.add(record_key(rec))
            _log.info("%s: left to %s", rec.path, entry.owner)
        return entry.mine

    def join_others(self) -> str:
        """Find out what other machines have, and tell them what this one has. What is kept in
        scratch of a film that another machine has goes. Returns a stop reason or ""."""
        try:
            self.shared = open_list(self.settings, self.state)
            if self.shared is None:
                return ""
            adopted = self.shared.adopt(self.state, lambda rec: has_copy(self.scratch_root, rec))
            self.elsewhere.update(self.shared.elsewhere(self.state))
        except SharedListError as exc:
            return str(exc)
        for rec, entry in adopted.lost:
            _log.warning(
                "%s: begun here (%s), but it is left to %s, which has taken it",
                rec.path,
                rec.note or rec.status.value,
                entry.owner,
            )
            for copy in filter(is_kept_copy, self._copies(rec)):
                try:
                    self.scratch.release(copy)
                except OSError as exc:
                    _log.warning("could not remove scratch file %s: %s", copy, exc)
        return ""

    def _tell_finished(self, rec: FileRecord) -> None:
        if self.shared is None:
            return
        try:
            self.shared.finish(rec)
        except SharedListError as exc:
            _log.warning("%s: noted as finished at the next start: %s", rec.path, exc)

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
        for rec in self.state.records(*WAITING, Status.COMPLETED):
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

    def _set(self, rec: FileRecord, status: Status) -> None:
        """Advance *rec*; raises `StaleRecord` if it is no longer the live record. The note keeps
        how far the encode was before, so that after a crash it shows whether it got further."""
        note = _encoded_before(rec)
        self.state.set_status(rec.path, status, note, size=rec.size, mtime=rec.mtime)
        self.reporter.stage(f"{status.value}: {rec.path.name}")

    @staticmethod
    def _final(rec: FileRecord, outcome: _Outcome) -> _Outcome:
        """*outcome*, or FLAGGED if it is one failure too many."""
        if not outcome.attempt or rec.attempts + 1 < MAX_ATTEMPTS:
            return outcome
        note = f"failed {MAX_ATTEMPTS} times; last: {outcome.note}"
        return _Outcome(Status.FLAGGED, note, attempt=True)

    def _finish(self, rec: FileRecord, outcome: _Outcome) -> None:
        outcome = self._final(rec, outcome)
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
        if outcome.status not in WAITING:
            self._tell_finished(rec)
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
        reserved = self.scratch.reserve(size, path)
        if not reserved and self._drop_kept_copies(work.copies):
            reserved = self.scratch.reserve(size, path)
        if not reserved and self.prefetched is not None:
            _log.info("scratch is full: the copy of the next file is given up for now")
            self.drop_prefetch()
            reserved = self.scratch.reserve(size, path)
        if not reserved and not self.scratch.disk_has_room(size, path):
            free = gib(self.scratch.disk_free())
            raise DiskFull(f"no room on the disk for {path.name} ({gib(size)}; {free} free)")
        if not reserved:
            raise ScratchFull(
                f"no room in scratch for {path.name} ({size} bytes, cap "
                f"{self.settings.scratch_cap_bytes} bytes)"
            )
        work.reserved.append(path)

    def _copy(self, src: Path, size: int, work: _Work) -> Path:
        if self.prefetched is not None and name_key(self.prefetched) == name_key(src):
            self.reporter.stage(f"waiting for prefetch: {src.name}")
            try:
                result = self.prefetcher.result()
            except ScratchFull as exc:
                self.prefetched = None
                _log.info("%s is copied now, the prefetch had no room: %s", src.name, exc)
            except Exception:
                self.prefetched = None
                raise  # (after a stop it is still in flight: `drop_prefetch` ends it)
            else:
                self.prefetched = None
                work.reserved.append(result.dest)
                return result.dest
        dest = self.prefetcher.dest_for(src)
        self._reserve(size, dest, work)
        self.pipeline.copy(src, dest, self.reporter)
        return dest

    def _copies(self, rec: FileRecord) -> tuple[Path, ...]:
        return tuple(self.prefetcher.dest_for(src) for src in rec.parts or (rec.path,))

    def _copies_needed(self) -> set[Path]:
        """Where the copies of all files that are not done with are, or would be."""
        return {copy for rec in self.state.records(*WAITING) for copy in self._copies(rec)}

    def _work_for(self, rec: FileRecord) -> _Work:
        return _Work(_work_folder(self.settings, rec), self._copies(rec))

    def _drop_kept_copies(self, but: Sequence[Path] = ()) -> bool:
        """Remove the copies kept for later, but for those at *but* and the one that is being
        prefetched. True if there were any."""
        busy = {*but, self._prefetching()}
        dropped = False
        for path in list(self.scratch_root.iterdir()):
            if _COPY_NAME.fullmatch(path.name) and path not in busy and is_kept_copy(path):
                try:
                    self.scratch.release(path)
                except OSError as exc:
                    _log.warning("could not remove scratch file %s: %s", path, exc)
                    continue
                _log.info("scratch is full: removed %s, it is copied again when needed", path)
                dropped = True
        return dropped

    def _prefetching(self) -> Path | None:
        """Where the copy is that is made in the background and was not collected yet."""
        return None if self.prefetched is None else self.prefetcher.dest_for(self.prefetched)

    def _start_prefetch(self) -> None:
        if self.prefetched is not None:
            return
        try:
            nxt = self._next()
        except SharedListError as exc:  # the file in progress can be finished without it
            _log.warning("the next file is not copied ahead: %s", exc)
            return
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

    def drop_prefetch(self, timeout: float | None = None, *, keep: bool = False) -> None:
        """End the prefetch. With *keep*, its copy stays if it is whole and still needed."""
        if self.prefetched is not None:
            keep = keep and self._prefetching() in self._copies_needed()
            # (a stop can end the wait: then it is still ours)
            self.prefetcher.cancel(timeout, keep=keep)
            self.prefetched = None

    def _unreserve(self, path: Path, work: _Work, *, remove: bool) -> None:
        """Give back the reservation of *path*, and the file or folder too with *remove*."""
        if remove:
            self.scratch.release(path)
        else:
            self.scratch.keep(path)
        if path in work.reserved:
            work.reserved.remove(path)

    def _release(
        self, work: _Work, *, keep_pieces: bool = False, keep_copies: bool = False
    ) -> None:
        kept = (*((work.pieces,) if keep_pieces else ()), *(work.copies if keep_copies else ()))
        for path in dict.fromkeys((*work.reserved, *work.copies)):
            if path == self._prefetching():
                continue  # it may be in use; `drop_prefetch` sees to it
            try:
                self._unreserve(path, work, remove=path not in kept)
            except OSError as exc:
                _log.warning("could not remove scratch file %s: %s", path, exc)
        try:
            _clear_work_folder(work.workdir, keep_pieces)
        except OSError as exc:
            _log.warning("could not remove scratch folder %s: %s", work.workdir, exc)

    def sweep(self) -> None:
        """Remove everything a killed run left in the tool scratch folder (and nothing else).

        Copies, work folders and calibration work all go; only the pieces of files that can be
        carried on with stay, and the whole copies of files that are not done with. A folder
        without the tool's marker is never swept.
        """
        unfinished = {
            _work_folder(self.settings, rec).name
            for rec in self.state.records(Status.PAUSED, Status.RETRY)
        }
        needed = {
            name
            for copy in self._copies_needed()
            if is_kept_copy(copy)
            for name in (copy.name, record_path(copy).name)
        }
        root = self.scratch_root
        if not is_tool_scratch(root):  # pragma: no cover - prepare_tool_scratch marks it
            _log.warning("not sweeping %s: it lacks %s", root, MARKER_NAME)
            return
        for entry in os.scandir(root):
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name in unfinished:
                        _clear_work_folder(Path(entry.path), keep_pieces=True)
                    elif _WORK_NAME.fullmatch(entry.name):
                        shutil.rmtree(entry.path)
                        _log.info("removed leftover scratch folder %s", entry.path)
                elif _COPY_NAME.fullmatch(entry.name) and entry.name not in needed:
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
        if rec is None or rec.status not in (Status.PAUSED, Status.RETRY, *IN_PROGRESS):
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
        self._release(self._work_for(rec))  # its copy, and its pieces if it was paused

    def _delivery_interrupted(self, entry: ManifestEntry) -> bool:
        """True if a killed run left the record of exactly this *entry*'s original unfinished.

        Only then is a row without a file a half-made delivery. Any other state (completed, an
        overwritten and re-surveyed original with a new key, no record) means the row is history.
        """
        rec = self.state.get(entry.original[0])
        return (
            rec is not None
            and (rec.size, rec.mtime) == (entry.original_sizes[0], entry.original_mtimes[0])
            and rec.status in (Status.PAUSED, Status.RETRY, *IN_PROGRESS)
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
        self.ctrl_c.begin()  # until the record says that it was delivered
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
            output = work.output(job.target)
            # the subtitle is not in the estimate: leave room for the largest one allowed
            margin = 0 if subtitle is None else s.subtitle_max_bytes
            self._reserve(job.size + margin, output, work)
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

    def _checkpoint(self, job: _FileJob) -> Checkpoint:
        """What a stopped encode of this file left to carry on from, or a new start: the CRF."""
        s, tools, rep, pipe = self.settings, self.tools, self.reporter, self.pipeline
        rec, folder = job.rec, job.work.pieces
        key = pieces.Key(
            sources=tuple(job.expected),
            preset=s.preset,
            vmaf_target=s.vmaf_target,
            crf_min=s.crf_min,
            crf_max=s.crf_max,
            ffmpeg=pipe.ffmpeg_version(tools, rep),
        )
        saved, why = pieces.load(folder, key)
        if saved is not None:
            return saved
        if not why and _encoded_before(rec):
            why = "what was encoded is gone"
        if why:
            report_done(_log, rep, f"{rec.path.name}: the encode starts over: {why}", Level.WARN)
        folder.mkdir(parents=True, exist_ok=True)
        pieces.forget(folder)
        search = pipe.search_crf(job.info, tools, s, job.work.workdir, rep)
        saved = Checkpoint(key, search.crf, search.projected_saving, job.info.duration_s)
        pieces.save(folder, saved)
        return saved

    def _placed(self, job: _FileJob) -> MediaInfo:
        """The file whose times the output gets: the source, or for an MP4 a remux of all of it
        (see `pieces.timeline`)."""
        if pieces.is_matroska(job.info) or not pieces.can_resume(job.info):
            return job.info
        whole = job.work.workdir / "source.mkv"
        self._reserve(job.size, whole, job.work)
        self.reporter.stage(f"remux: {job.rec.path.name}")
        self.pipeline.mux(self.tools, [job.source], None, whole, self.reporter, None)
        return self.pipeline.probe(whole, self.tools, self.reporter)

    def _encode(self, job: _FileJob, line: Timeline, saved: Checkpoint) -> Encoded:
        """The encoded video: in pieces when the film allows that, else in one pass (then
        without `Encoded.times`)."""
        s, tools, rep, pipe = self.settings, self.tools, self.reporter, self.pipeline
        name, work, folder = job.rec.path.name, job.work, job.work.pieces
        why = saved.no_resume or line.reason
        if line.frames is not None and not saved.no_resume:
            self._reserve(job.size, folder, work)
            try:
                return pipe.encode_pieces(tools, job.info, line, saved, folder, s, rep)
            except NoMatch as exc:
                why = str(exc)
            report_done(_log, rep, f"{name}: {why}; it is encoded again, in one pass", Level.WARN)
            again = dataclasses.replace(
                saved, runs=(), encoded=False, own_times=False, no_resume=why
            )
            pieces.save(folder, again)
            pieces.remove_pieces(folder)
            self._unreserve(folder, work, remove=False)
        _log.info("%s is encoded in one pass; after a stop it starts over: %s", name, why)
        encoded = work.workdir / "video.mkv"
        self._reserve(job.size, encoded, work)
        pipe.encode_full(job.info, tools, s, saved.crf, encoded, rep)
        return Encoded(NewVideo((encoded,), delay_ms=round(line.delay_s * 1000)), (), ())

    def _worse_where_resumed(
        self, source: MediaInfo, made: Encoded, crf: int, output: Path, workdir: Path
    ) -> str:
        """What is wrong with the picture where the encode was carried on, or "".

        A window under the floor is compared with the same window encoded without a stop: a hard
        scene is under it either way, and then the film is not at fault."""
        s, pipe, tools, rep = self.settings, self.pipeline, self.tools, self.reporter
        spans = _joint_spans(made.resumed_at_s, source.duration_s)
        if not spans:
            return ""
        scores = pipe.window_scores(tools, source, output, s, workdir, rep, spans)
        low = [(v, span) for v, span in zip(scores, spans, strict=True) if v < s.guard_worst_floor]
        if not low:
            return ""
        straight = pipe.straight_scores(
            tools, source, crf, s, workdir, rep, [span for _, span in low]
        )
        for (score, (start, _)), usual in zip(low, straight, strict=True):
            _log.info("window at %.0f s: VMAF %.2f, without a stop %.2f", start, score, usual)
            if score < usual - _JOINT_TOLERANCE:
                return f"VMAF {score:.2f} at {start:.0f} s, but {usual:.2f} without a stop"
        return ""

    def _encode_and_deliver(self, job: _FileJob) -> _Outcome:
        s, tools, rep, pipe = self.settings, self.tools, self.reporter, self.pipeline
        rec, work = job.rec, job.work
        self._set(rec, Status.ENCODING)
        saved = self._checkpoint(job)
        if saved.given_up:
            return self._encode_abandoned(job, saved, saved.given_up)
        if saved.projected_saving < s.min_saving:
            return self._encode_abandoned(
                job,
                saved,
                f"projected saving {saved.projected_saving:.1%} at CRF {saved.crf} is below "
                f"the minimum {s.min_saving:.0%}",
            )
        line = pipe.timeline(tools, job.info, self._placed(job), rep)
        made = self._encode(job, line, saved)

        self._set(rec, Status.MUXING)
        output = work.output(job.target)
        self._reserve(job.size, output, work)
        pipe.mux(tools, [line.source.path], made.video, output, rep, job.subtitle)

        self._set(rec, Status.VERIFYING)
        worse = self._worse_where_resumed(line.source, made, saved.crf, output, work.workdir)
        if worse:
            return _starts_over(f"quality where it was carried on: {worse}")
        scores = pipe.window_scores(tools, line.source, output, s, work.workdir, rep)
        guard = quality.evaluate_guard(scores, s.guard_mean_floor, s.guard_worst_floor)
        if not guard.ok:
            return self._encode_abandoned(job, saved, f"quality guard failed: {guard.reason}")
        timing = Timing(made.times, line.source) if made.times else None
        verdict = pipe.verify(
            tools, job.info, output, rep, encoded=True, timing=timing, **job.verify_args
        )
        if verdict.too_large:
            return self._encode_abandoned(job, saved, f"output not kept: {verdict.reason}")
        if not verdict.ok:
            why = f"verify failed: {verdict.reason}"
            return _starts_over(why) if made.resumed_at_s else _Outcome(Status.FLAGGED, why)
        return self._deliver(
            rec,
            job.sources,
            job.expected,
            output,
            job.target,
            action="encode",
            crf=saved.crf,
            vmaf=(guard.mean, guard.worst),
            subtitle=job.subtitle,
        )

    def _encode_abandoned(self, job: _FileJob, saved: Checkpoint, why: str) -> _Outcome:
        """The encode is not worth keeping: leave the file alone, or, when a found subtitle is
        waiting to be delivered, deliver a subtitle-only remux of the original instead.

        The files of the abandoned encode are removed first, so the remux has the space and the
        output name to itself; the checkpoint remembers why, so that after a stop during the
        remux nothing is encoded again.
        """
        if job.subtitle is None:
            return _Outcome(Status.LEFT_ALONE, why)
        work = job.work
        pieces.save(work.pieces, dataclasses.replace(saved, runs=(), encoded=False, given_up=why))
        pieces.remove_pieces(work.pieces)
        for path in list(work.reserved):
            if is_under(path, work.workdir) and path != job.source:
                self._unreserve(path, work, remove=path != work.pieces)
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
        return self._encode_and_deliver(job)

    def _put_off(self, work: _Work, why: str, *, attempt: bool = False) -> _Outcome:
        """The outcome for a file that is not finished: PAUSED if there is something to carry on
        from. *attempt*: it is the file's own failure."""
        share = pieces.saved_share(work.pieces)
        if share:
            note = f"{_encoded_so_far(share)}, {why}"
            return _Outcome(Status.PAUSED, note, attempt=attempt)
        return _Outcome(Status.RETRY, why, attempt=attempt)

    def _no_room(self, rec: FileRecord, work: _Work, why: str) -> _Outcome:
        """The outcome for a file that scratch is too full for."""
        outcome = self._put_off(work, why)
        so_far = _encoded_before(rec)
        if so_far and outcome.note.startswith(so_far):
            # It got no further than the last time. That can go on for ever, so the others come
            # first now; what is encoded stays.
            return dataclasses.replace(outcome, status=Status.RETRY, keep=True)
        return outcome

    def _stopped(self, rec: FileRecord, work: _Work) -> _Outcome:
        """The outcome for the file that a stop (the stop time, Ctrl+C) came in the middle of."""
        outcome = self._put_off(work, f"stopped {self.now():%Y-%m-%d %H:%M}")
        if outcome.status is Status.PAUSED:
            return outcome
        if not (rec.status is Status.PAUSED and rec.note.startswith(NOTHING_YET)):
            return _Outcome(Status.PAUSED, f"{NOTHING_YET}, {outcome.note}")
        # A film that needs more time than there is between two stops, and cannot be carried on
        # with, would keep all others waiting for ever.
        _log.warning("%s: stopped twice with nothing to carry on from", rec.path)
        why = "stopped twice before it was finished; the other files come first now"
        return _Outcome(Status.RETRY, why, keep=True)  # (the CRF)

    def _tool_failed(self, rec: FileRecord, work: _Work, why: str) -> _Outcome:
        """The outcome for a file that a tool failed on: the encode is carried on with once, as
        the disk or the memory may have been full. After that it starts over, as the pieces may
        be what the tool cannot cope with."""
        if rec.attempts:
            return _Outcome(Status.RETRY, why, attempt=True)
        return self._put_off(work, why, attempt=True)

    def process(self, rec: FileRecord) -> str:
        """Handle one record; returns a stop reason, or "" to carry on with the next file.

        `StopRequested` and KeyboardInterrupt are passed on once the file is PAUSED, or, when
        they come during its delivery, once that is done."""
        with _HeldCtrlC() as self.ctrl_c:
            return self._process(rec)

    def _process(self, rec: FileRecord) -> str:
        self.attempted.add(record_key(rec))
        sources = rec.parts or (rec.path,)
        if self.prefetched is not None and name_key(self.prefetched) not in {
            name_key(p) for p in sources
        }:
            self.drop_prefetch(keep=True)
        if rec.status is Status.PAUSED or _encoded_before(rec):
            report_done(_log, self.reporter, f"Resuming: {rec.path.name} ({rec.note})")
        work = self._work_for(rec)
        try:
            target = self._precheck(rec)
        except _Refused as exc:
            self._release(work)
            self._finish(rec, _Outcome(Status.FLAGGED, str(exc)))
            return ""
        outcome: _Outcome | None = None
        stop = ""
        try:
            outcome = self._work(rec, target, work)
        except (StopRequested, KeyboardInterrupt):
            outcome = self._stopped(rec, work)
            self._finish(rec, outcome)
            raise
        except (_SourceStale, SourceChanged) as exc:
            _log.warning("%s: %s; result discarded", rec.path, exc)
            outcome = _Outcome(Status.STALE, STALE_NOTE)
        except StaleRecord as exc:
            _log.warning("%s; result discarded", exc)
            outcome = _Outcome(Status.STALE, STALE_NOTE)  # (nothing is written to the record)
            return ""
        except _SubtitleStale:
            outcome = self._put_off(work, SUBTITLE_STALE_NOTE)
        except _Refused as exc:
            outcome = _Outcome(Status.FLAGGED, str(exc))
        except ScratchFull as exc:
            outcome = self._no_room(rec, work, f"scratch full: {exc}")
            stop = STOP_SCRATCH_FULL
            if isinstance(exc, DiskFull):
                stop = f"{STOP_DISK_FULL} {self.settings.completed_dir}: {exc}"
            # What is kept would be in the way of the next run too.
            self.drop_prefetch(_PREFETCH_STOP_S)
            self._drop_kept_copies()
        except _ManifestTrouble as exc:
            outcome = self._put_off(work, str(exc))
            stop = str(exc)
        except ToolNotFound as exc:
            outcome = self._put_off(work, str(exc))
            stop = f"tool not found: {exc.name}"
        except ToolOutputError as exc:
            outcome = self._tool_failed(rec, work, f"tool output handling failed: {exc}")
        except ToolFailed as exc:
            kept = self._keep_tool_log(exc.log_path)
            where = f"; log {kept}" if kept is not None else ""
            why = f"tool failed with exit code {exc.returncode}{where}"
            outcome = self._tool_failed(rec, work, why)
        except (EncodeError, VmafError) as exc:
            outcome = _Outcome(Status.FLAGGED, str(exc))
        except ProbeError as exc:
            outcome = _Outcome(Status.FLAGGED, str(exc))
        except OSError as exc:
            if self._library_reachable():
                outcome = self._put_off(work, f"I/O error: {exc}", attempt=True)
            else:
                outcome = self._put_off(work, f"library unreachable: {exc}")
                stop = STOP_LIBRARY_UNREACHABLE
        except Exception as exc:
            _log.exception("%s: unexpected error", rec.path)
            outcome = _Outcome(Status.FLAGGED, f"{type(exc).__name__}: {exc}")
        finally:
            # Without an outcome (Ctrl+C in one of the handlers above) the record is as a crash
            # leaves it, and the next run finds out what the pieces are good for.
            final = None if outcome is None else self._final(rec, outcome)
            self._release(
                work,
                keep_pieces=final is None or final.keeps_pieces,
                keep_copies=final is None or final.keeps_copies,
            )
        self._finish(rec, outcome)
        return stop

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
            left_to_others=self._count_elsewhere(),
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
    another run or calibration holds the single-instance lock. How the run ended is recorded
    (`State.last_run`). *lock_held*: the caller holds the single-instance lock already.

    The deadline and Ctrl+C end the run within seconds, in the middle of a file: the file becomes
    PAUSED, what is encoded of it stays in scratch, and the next run carries on with it first.
    Only a delivery into the completed folder is finished before. At the deadline the summary is
    returned as usual; KeyboardInterrupt propagates.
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
    for rec in state.records(*IN_PROGRESS):  # left by a crash or a power cut
        share = pieces.saved_share(_work_folder(settings, rec) / PIECES_FOLDER)
        if share:
            so_far = _encoded_so_far(share)
            # Cut off at the same point as before, it could go on like that: the others first.
            again = _encoded_before(rec) == so_far
            status = Status.RETRY if again else Status.PAUSED
            note = f"{so_far}, interrupted{' again' if again else ''}"
            state.set_status(rec.path, status, note, size=rec.size, mtime=rec.mtime)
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
    problem = delivery_problem(settings) or runner.reconcile() or runner.join_others()
    if problem:
        _log.error("run stopped before any file: %s", problem)
        return runner.summary(False, problem)
    runner.claim_targets()

    stopped_by_deadline = False
    stop_reason = ""
    try:
        with stopping.stop_at(deadline, now):
            for rec in runner.records():
                stopping.check()
                stop_reason = runner.process(rec)
                if stop_reason:
                    _log.warning("run stopped: %s", stop_reason)
                    break
    except StopRequested:
        stopped_by_deadline = True
        _log.info("stop time reached (%s)", deadline)
    except SharedListError as exc:
        stop_reason = str(exc)
        _log.warning("run stopped: %s", stop_reason)
    finally:
        # A read that hangs on a dead library must not hold up the end; what it leaves in
        # scratch is swept by the next run, unless it is a whole copy.
        runner.drop_prefetch(_PREFETCH_STOP_S, keep=True)
    return runner.summary(stopped_by_deadline, stop_reason)
