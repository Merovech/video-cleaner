"""Encoding a film in pieces, so that an encode that was stopped is carried on, not repeated.

One ffmpeg process writes the encoded video as a row of files (pieces) of `PIECE_S` seconds, each
starting with a keyframe of its own. A stop, a crash or a power cut costs at most the piece being
written: `encode_pieces` checks the finished ones against the source, frame by frame, and starts
ffmpeg again at the first source frame that is missing. Each start is a run; its pieces are named
after its number, and a number is never used twice.

``checkpoint.json`` beside the pieces says what they were made from and with (`Key`), the CRF
that was chosen, and which run starts at which source frame. It is only ever replaced as a whole.
Pieces that do not fit the film any more are never used.

The mux joins the pieces and gives every frame the time it has in the source, so nothing depends
on how exactly the pieces start and end, and picture and sound stay together.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from video_cleaner.atomicio import write_text_atomic
from video_cleaner.cmdline import PROGRESS_OPTIONS, Option, flatten
from video_cleaner.config import Settings
from video_cleaner.encode import EncodeError, x265_options
from video_cleaner.frametimes import NoFrameTimes, read_all_frames, read_frame_times
from video_cleaner.mux import NewVideo
from video_cleaner.probe import MediaInfo
from video_cleaner.progress import Progress, Reporter, parse_ffmpeg_progress
from video_cleaner.tools import ToolFailed, Tools, run_tool
from video_cleaner.verify import decode_errors

_log = logging.getLogger(__name__)

PIECE_S = 120
CHECKPOINT = "checkpoint.json"
_VERSION = 1
_TIMES = "times.txt"
_PIECE_NAME = re.compile(r"r\d+-\d+\.mkv")
# A frame of a piece is the source's frame if their times are this close: Matroska rounds a time
# to the millisecond, twice here, and even at 120 frames per second two frames are 8 ms apart.
_SAME_TIME_S = 0.003
# How far apart times can seem to start that were rounded to milliseconds, and how much a frame
# rate worked out from them can differ from the real one (23.976 and 24 differ by 0.1%).
_ROUNDED_BY_MS = 1.001
_SAME_RATE = 4e-4


class NoMatch(Exception):
    """The encoded frames are not the source's, one for one: they cannot be carried on with."""


# --- the checkpoint ------------------------------------------------------------------------


@dataclass(frozen=True)
class Key:
    """What the pieces were made from and with. Any difference makes them useless."""

    sources: tuple[tuple[int, float], ...]  # (size, mtime) of each original
    preset: str
    vmaf_target: float
    crf_min: int
    crf_max: int
    ffmpeg: str


@dataclass(frozen=True)
class Run:
    """One start of the encoder."""

    number: int
    first: int  # the source frame it started with
    seek_s: float  # where ffmpeg was told to start; its times count from there
    pieces: int | None  # how many are good; None: not looked at since the run was started

    def piece(self, folder: Path, index: int) -> Path:
        return folder / f"r{self.number}-{index:05d}.mkv"


@dataclass(frozen=True)
class Checkpoint:
    key: Key
    crf: int
    projected_saving: float
    duration_s: float
    runs: tuple[Run, ...] = ()
    encoded: bool = False  # the last run reached the end of the film
    # The frames differ from what the source lists (a damaged source); nothing was carried on,
    # so the times the encoder gave them are right.
    own_times: bool = False
    no_resume: str = ""  # why this film has to be encoded in one pass
    given_up: str = ""  # why the encode is not worth keeping


def save(folder: Path, saved: Checkpoint) -> None:
    text = json.dumps({"version": _VERSION, **dataclasses.asdict(saved)}, indent=1)
    write_text_atomic(folder / CHECKPOINT, text, fsync=True)


def _count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"not a count: {value!r}")
    return value


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"not a number: {value!r}")
    return float(value)


def _parse(data: Any) -> Checkpoint:
    if data["version"] != _VERSION:
        raise ValueError(f"version {data['version']!r}")
    key = data["key"]
    return Checkpoint(
        key=Key(
            sources=tuple((_count(size), _number(mtime)) for size, mtime in key["sources"]),
            preset=str(key["preset"]),
            vmaf_target=_number(key["vmaf_target"]),
            crf_min=_count(key["crf_min"]),
            crf_max=_count(key["crf_max"]),
            ffmpeg=str(key["ffmpeg"]),
        ),
        crf=_count(data["crf"]),
        projected_saving=_number(data["projected_saving"]),
        duration_s=_number(data["duration_s"]),
        runs=tuple(
            Run(
                number=_count(run["number"]),
                first=_count(run["first"]),
                seek_s=_number(run["seek_s"]),
                pieces=None if run["pieces"] is None else _count(run["pieces"]),
            )
            for run in data["runs"]
        ),
        encoded=data["encoded"] is True,
        own_times=data["own_times"] is True,
        no_resume=str(data["no_resume"]),
        given_up=str(data["given_up"]),
    )


def _read(folder: Path) -> tuple[Checkpoint | None, str]:
    try:
        return _parse(json.loads((folder / CHECKPOINT).read_text(encoding="utf-8"))), ""
    except FileNotFoundError:
        return None, ""
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        return None, f"the checkpoint is not readable ({type(exc).__name__})"


def load(folder: Path, key: Key) -> tuple[Checkpoint | None, str]:
    """The checkpoint in *folder* if it was made from and with *key*, else None and why not
    ("" if there is none)."""
    saved, why = _read(folder)
    if saved is None or saved.key == key:
        return saved, why
    changed = [
        field.name
        for field in dataclasses.fields(Key)
        if getattr(saved.key, field.name) != getattr(key, field.name)
    ]
    return None, f"changed since it was stopped: {', '.join(changed)}"


def _finished(folder: Path, run: Run) -> list[Path]:
    """The finished pieces of *run*, in order. The last one of a run that has not been looked
    at since is the one that was being written."""
    if run.pieces is not None:
        return [run.piece(folder, i) for i in range(run.pieces)]
    return _written(folder, run)[:-1]


def _written(folder: Path, run: Run) -> list[Path]:
    paths = (run.piece(folder, i) for i in itertools.count())
    return list(itertools.takewhile(Path.is_file, paths))


def saved_share(folder: Path) -> float | None:
    """How much of the encode is done, 0 to 1; None without a usable checkpoint.

    Reads no piece, so it is quick, and an estimate."""
    saved, _ = _read(folder)
    if saved is None:
        return None
    if saved.encoded or saved.given_up:
        return 1.0
    if not saved.runs or saved.duration_s <= 0:
        return 0.0
    last = saved.runs[-1]
    done_s = last.seek_s + len(_finished(folder, last)) * PIECE_S
    return min(1.0, done_s / saved.duration_s)


# --- the frames of the source --------------------------------------------------------------


def _just_before(times: Sequence[float], index: int) -> float:
    """Halfway between that frame and the one before it, so that no rounding of either time can
    move a frame to the other side."""
    return (times[index - 1] + times[index]) / 2


@dataclass(frozen=True)
class Frames:
    """The time of every video frame of a file, in the order they are shown."""

    times: tuple[float, ...]
    start_s: float  # when the file starts; ffmpeg takes it off every time

    def seek_s(self, first: int) -> float:
        """Where ffmpeg has to start for *first* to be the first frame it gives out."""
        return _just_before(self.times, first) - self.start_s if first else 0.0


@dataclass(frozen=True)
class Timeline:
    """Where the frames of the encoded file belong in the output."""

    # What the mux takes everything but the video from. Its times are those of the output.
    source: MediaInfo
    frames: Frames | None  # None: the film has to be encoded in one pass, because of `reason`
    placed: tuple[float, ...] = ()  # the time in `source` of every one of `frames`
    reason: str = ""
    delay_s: float = 0.0  # what an encode in one pass has to be moved by


def is_matroska(info: MediaInfo) -> bool:
    return "matroska" in info.container.split(",")


def can_resume(info: MediaInfo) -> bool:
    """Whether the container gives every frame a time that can be relied on."""
    return is_matroska(info) or "mp4" in info.container.split(",")


def timeline(tools: Tools, info: MediaInfo, placed: MediaInfo, reporter: Reporter) -> Timeline:
    """Read where every frame of *info* belongs.

    *placed* is *info* itself for a Matroska file. mkvmerge moves the tracks of an MP4 file, and
    by how much depends on which of them it is given, so an MP4 is first remuxed as a whole and
    *placed* is the result. mkvmerge also keeps the frames that an MP4 says are not to be shown.
    The encoder never sees those, so they are left out here.
    """
    if not can_resume(info):
        return Timeline(placed, None, reason=f"it is not an MKV or MP4 file ({info.container})")
    reporter.stage(f"read the frame times: {info.path.name}")

    def read(file: MediaInfo) -> list[tuple[float, bool]]:
        return read_all_frames(
            tools, file.path, reporter, label="frame times", duration_s=file.duration_s
        )

    try:
        stored = read(info)
        moved = stored if placed is info else read(placed)
        shown = [index for index, (_, is_shown) in enumerate(stored) if is_shown]
        if not shown:
            raise NoFrameTimes("no video frames")
    except (NoFrameTimes, ToolFailed) as exc:
        delay_s = info.start_s if placed is info else 0.0
        return Timeline(placed, None, reason=str(exc), delay_s=delay_s)
    first = min(shown[0], len(moved) - 1)
    shift = moved[first][0] - stored[shown[0]][0]
    delay_s = info.start_s + shift
    if len(moved) != len(stored) or any(
        abs(new - old - shift) > _SAME_TIME_S
        for (old, _), (new, _) in zip(stored, moved, strict=True)
    ):
        reason = "mkvmerge does not keep its frames as they are"
        return Timeline(placed, None, reason=reason, delay_s=delay_s)
    times = tuple(stored[index][0] for index in shown)
    belongs = tuple(moved[index][0] for index in shown)
    return Timeline(placed, Frames(times, info.start_s), belongs, delay_s=delay_s)


# --- the frame rate ------------------------------------------------------------------------


def _frame_gap_ms(ms: Sequence[float]) -> float:
    """How far apart the frames of a film are, whose times *ms* were rounded to milliseconds.

    The mean of all gaps that are as long as most are; and if that is about what a usual frame
    rate (a whole number, or one times 1000/1001) gives, then exactly that.
    """
    gaps = [after - before for before, after in itertools.pairwise(ms)]
    usual = Counter(round(gap) for gap in gaps).most_common(1)[0][0]
    alike = [gap for gap in gaps if abs(round(gap) - usual) <= 1]
    mean = sum(alike) / len(alike)
    rate = 1000 / mean
    known = min((float(round(rate)), round(rate * 1.001) / 1.001), key=lambda one: abs(one - rate))
    return 1000 / known if abs(known - rate) < _SAME_RATE * rate else mean


def unrounded_ms(times: Sequence[float]) -> list[float]:
    """*times* in milliseconds, as they were before Matroska rounded each to a whole one.

    mkvmerge writes the most common gap between two frames into the file as their duration, and
    ffmpeg and players take the frame rate from that. Of rounded times that is 42 ms for a film
    with 23.976 frames a second, so 23.81. Every stretch of frames that are evenly apart but for
    the rounding is therefore given out exactly even; no frame moves by more than half a
    millisecond, and times that are really uneven stay as they are.
    """
    ms = [when * 1000 for when in times]
    if len(ms) < 2:
        return ms
    gap = _frame_gap_ms(ms)
    even: list[float] = []
    while len(even) < len(ms):
        begin = len(even)
        low = high = ms[begin]  # where a stretch that starts here can start at
        end = begin + 1
        while end < len(ms):
            start = ms[end] - (end - begin) * gap
            if max(high, start) - min(low, start) > _ROUNDED_BY_MS:
                break
            low, high = min(low, start), max(high, start)
            end += 1
        even.extend((low + high) / 2 + index * gap for index in range(end - begin))
    if any(round(after) <= round(before) for before, after in itertools.pairwise(even)):
        return ms  # frames only a millisecond apart
    return even


# --- encoding ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Encoded:
    video: NewVideo
    times: tuple[float, ...]  # the time of every frame in the output
    # Where every later run starts, counted from the start of the output's source.
    resumed_at_s: tuple[float, ...]


def ffmpeg_version(tools: Tools, reporter: Reporter) -> str:
    result = run_tool([str(tools.ffmpeg), "-version"], label="ffmpeg version", reporter=reporter)
    return result.stdout.partition("\n")[0].strip()


def build_pieces_cmd(
    tools: Tools, src: Path, folder: Path, run: Run, crf: int, settings: Settings
) -> list[str]:
    """ffmpeg argument list encoding *src* from ``run.seek_s`` to its end, in pieces."""
    seek: tuple[Option, ...] = (("-ss", f"{run.seek_s:.6f}"),) if run.first else ()
    return [
        str(tools.ffmpeg),
        *flatten(
            ("-nostdin",),  # never wait for keyboard input
            *seek,  # decodes from the keyframe before, gives out what comes after
            ("-i", str(src)),
            *x265_options(crf, settings),
            ("-fps_mode", "passthrough"),  # every frame once, as this muxer would not do it
            ("-enc_time_base", "demux"),  # with the source's times, not rounded to a frame rate
            ("-avoid_negative_ts", "disabled"),  # and not moved
            ("-forced-idr", "1"),  # the frames forced below start a new picture sequence
            ("-force_key_frames", f"expr:gte(t,n_forced*{PIECE_S})"),
            ("-f", "segment"),
            ("-segment_time", str(PIECE_S)),
            ("-segment_format", "matroska"),
            *PROGRESS_OPTIONS,
            ("-y",),
            (str(folder / f"r{run.number}-%05d.mkv"),),
        ),
    ]


def _frames_in(
    tools: Tools, path: Path, run: Run, frames: Frames, done: int, reporter: Reporter
) -> int:
    """How many frames *path* holds if they are the source's from *done* on; 0 if the file is
    damaged. Raises `NoMatch` if it is not, and holds other frames."""
    try:
        times = read_frame_times(tools, path, reporter, label="check piece", strict=True)
    except (NoFrameTimes, ToolFailed) as exc:
        _log.warning("%s is damaged: %s", path, exc)
        return 0
    want = frames.times[done : done + len(times)]
    offset = run.seek_s + frames.start_s
    if len(want) == len(times) and all(
        abs(got + offset - when) <= _SAME_TIME_S for got, when in zip(times, want, strict=True)
    ):
        return len(times)
    errors = decode_errors(tools, path, reporter)
    if errors:
        _log.warning("%s is damaged: %s", path, errors)
        return 0
    raise NoMatch(f"{path.name} does not hold the source's frames from number {done} on")


def _usable(
    tools: Tools, folder: Path, runs: Iterable[Run], frames: Frames, reporter: Reporter
) -> tuple[tuple[Run, ...], int]:
    """The *runs* with only the pieces that can be relied on, and the number of frames in them.

    Every piece must hold exactly the source's next frames, and the last one must decode. A
    damaged piece is left out, with all that come after it.
    """
    good: list[tuple[Run, Path, int]] = []
    done = 0
    for run in runs:
        found = _finished(folder, run)
        for path in found:
            count = _frames_in(tools, path, run, frames, done, reporter) if path.is_file() else 0
            if not count:
                break
            good.append((run, path, count))
            done += count
        else:
            continue
        break
    while good and (errors := decode_errors(tools, good[-1][1], reporter)):
        _log.warning("%s is damaged: %s", good[-1][1], errors)
        done -= good.pop()[2]
    kept = [
        dataclasses.replace(run, pieces=len(list(group)))
        for run, group in itertools.groupby(run for run, _, _ in good)
    ]
    return tuple(kept), done


def _pieces(folder: Path, saved: Checkpoint) -> list[tuple[Run, Path]]:
    return [(run, path) for run in saved.runs for path in _finished(folder, run)]


def forget(folder: Path) -> None:
    """Remove the checkpoint in *folder* and every piece."""
    (folder / CHECKPOINT).unlink(missing_ok=True)
    remove_pieces(folder)


def remove_pieces(folder: Path, keep: Iterable[Path] = ()) -> None:
    """Remove every piece in *folder* but those to *keep*."""
    kept = {path.name for path in keep}
    for path in folder.iterdir():
        if _PIECE_NAME.fullmatch(path.name) and path.name not in kept:
            path.unlink()


def _run_encoder(
    tools: Tools,
    info: MediaInfo,
    saved: Checkpoint,
    folder: Path,
    settings: Settings,
    reporter: Reporter,
) -> None:
    run = saved.runs[-1]

    def parser(lines: Iterable[str]) -> Iterator[Progress]:
        return parse_ffmpeg_progress(lines, info.duration_s, run.seek_s)

    where = f" from {int(run.seek_s / info.duration_s * 100)}%" if run.first else ""
    reporter.stage(f"encode CRF {saved.crf}{where}: {info.path.name}")
    run_tool(
        build_pieces_cmd(tools, info.path, folder, run, saved.crf, settings),
        label=f"encode {info.path.name}",
        reporter=reporter,
        parser=parser,
        stderr_log=folder / "encode.stderr.log",
    )
    if not _written(folder, run):
        raise EncodeError(f"{info.path.name}: the encode at CRF {saved.crf} is empty")


def encode_pieces(
    tools: Tools,
    info: MediaInfo,
    line: Timeline,
    saved: Checkpoint,
    folder: Path,
    settings: Settings,
    reporter: Reporter,
) -> Encoded:
    """Encode what *saved* and the pieces in *folder* do not cover yet, and say how to join them.

    Raises `NoMatch` if pieces of a stopped encode, or what was added to them, are not exactly
    the source's frames; the caller starts over in one pass. A film that was never stopped does
    not need to match: its frames keep the times the encoder gave them. Raises `EncodeError` for
    an empty encode and `ToolFailed` when ffmpeg fails.
    """
    frames = line.frames
    if frames is None:
        raise ValueError("this film has to be encoded in one pass")
    if not (saved.encoded and saved.own_times):
        saved = _complete(tools, info, frames, saved, folder, settings, reporter)
    files = [path for _, path in _pieces(folder, saved)]
    if saved.own_times:
        own: list[float] = []
        for path in files:
            try:
                own += read_frame_times(tools, path, reporter, label="read piece", strict=True)
            except (NoFrameTimes, ToolFailed) as exc:
                raise NoMatch(f"{path.name} is damaged: {exc}") from exc
        placed = tuple(when + line.delay_s for when in own)
    else:
        placed = line.placed
    times = folder / _TIMES
    listed = "".join(f"{when:.6f}\n" for when in unrounded_ms(placed))
    write_text_atomic(times, f"# timestamp format v2\n{listed}")
    return Encoded(
        video=NewVideo(tuple(files), times),
        times=placed,
        resumed_at_s=tuple(
            _just_before(line.placed, run.first) - line.source.start_s for run in saved.runs[1:]
        ),
    )


def _complete(
    tools: Tools,
    info: MediaInfo,
    frames: Frames,
    saved: Checkpoint,
    folder: Path,
    settings: Settings,
    reporter: Reporter,
) -> Checkpoint:
    """*saved* with all of the film's frames in its pieces."""
    if saved.runs:
        reporter.stage(f"check the finished pieces: {info.path.name}")
    runs, done = _usable(tools, folder, saved.runs, frames, reporter)
    total = len(frames.times)
    if done == total:
        return dataclasses.replace(saved, runs=runs)
    number = max((run.number for run in saved.runs), default=-1) + 1
    run = Run(number, done, frames.seek_s(done), None)
    saved = dataclasses.replace(saved, runs=(*runs, run), encoded=False, own_times=False)
    # In this order: a crash in between leaves pieces no run knows, never a run without them.
    save(folder, saved)
    remove_pieces(folder, keep=(path for _, path in _pieces(folder, saved)))
    _run_encoder(tools, info, saved, folder, settings, reporter)

    run = dataclasses.replace(run, pieces=len(_written(folder, run)))
    saved = dataclasses.replace(saved, runs=(*runs, run), encoded=True)
    reporter.stage(f"check the encoded frames: {info.path.name}")
    try:
        _, done = _usable(tools, folder, saved.runs, frames, reporter)
        why = "" if done == total else f"{done} of the source's {total} frames were encoded"
    except NoMatch as exc:
        why = str(exc)
    if why and runs:
        raise NoMatch(why)
    if why:
        _log.info("%s: %s; its frames keep the encoder's times", info.path.name, why)
        saved = dataclasses.replace(saved, own_times=True)
    save(folder, saved)
    return saved
