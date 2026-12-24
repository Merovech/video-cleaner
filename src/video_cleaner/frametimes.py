"""The time of every video frame of a file, and of the start of its sound, read with ffprobe."""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Iterable, Iterator
from pathlib import Path

from video_cleaner.cmdline import Option, flatten
from video_cleaner.progress import Progress, Reporter
from video_cleaner.tools import Tools, run_tool

_PROGRESS_EVERY = 5000
_FIRST_PACKETS = 3  # of an audio stream: the first can be without a time


class NoFrameTimes(Exception):
    """The file does not have a usable time for every video frame."""


def read_frame_times(
    tools: Tools,
    path: Path,
    reporter: Reporter,
    *,
    label: str,
    duration_s: float = 0.0,
    strict: bool = False,
) -> list[float]:
    """The time of every frame of the first video stream of *path*, in the order they are shown,
    without the frames that are marked as never shown. Raises `NoFrameTimes`, or `ToolFailed`.

    *strict* also takes any complaint of ffprobe for damage: it reads a file that was cut short
    up to the cut, and says so without failing. A source may have harmless ones.
    """
    frames = read_all_frames(
        tools, path, reporter, label=label, duration_s=duration_s, strict=strict
    )
    times = [when for when, shown in frames if shown]
    if not times:
        raise NoFrameTimes("no video frames")
    return times


def read_all_frames(
    tools: Tools,
    path: Path,
    reporter: Reporter,
    *,
    label: str,
    duration_s: float = 0.0,
    strict: bool = False,
) -> list[tuple[float, bool]]:
    """Like `read_frame_times`, with every frame that is in the file: its time and whether it is
    shown. (An MP4 that was cut without encoding it again begins with frames that are not.)"""
    frames: list[tuple[float, bool]] = []
    missing = 0

    def collect(lines: Iterable[str]) -> Iterator[Progress]:
        nonlocal missing
        for line in lines:
            when, _, flags = line.strip().partition(",")
            if not flags:
                continue
            shown = "D" not in flags
            try:
                frames.append((float(when), shown))
            except ValueError:
                missing += shown
                continue
            if duration_s > 0 and len(frames) % _PROGRESS_EVERY == 0:
                percent = min(100.0, max(0.0, frames[-1][0] / duration_s * 100.0))
                yield Progress(percent=percent, fps=None, speed=None, eta_s=None)

    cmd = _packets_cmd(tools, path, "V:0", "pts_time,flags")
    result = run_tool(cmd, label=f"{label} {path.name}", reporter=reporter, parser=collect)
    if strict and result.stderr_tail.strip():
        raise NoFrameTimes(result.stderr_tail.strip())
    if missing:
        raise NoFrameTimes(f"{missing} video frames without a time")
    frames.sort()
    if any(a[0] == b[0] for a, b in itertools.pairwise(frames)):
        raise NoFrameTimes("video frames with the same time")
    return frames


def read_audio_starts(
    tools: Tools, path: Path, count: int, reporter: Reporter
) -> list[float | None]:
    """When each of the *count* audio streams of *path* starts; None for one without a time.

    It is the time of the stream's first packet. What ffprobe reports as the start of a stream
    is that of the file for a stream it has not come across in the first few megabytes.
    """
    starts: list[float | None] = []
    for index in range(count):
        found: list[float] = []

        def collect(lines: Iterable[str], found: list[float] = found) -> Iterator[Progress]:
            for line in lines:
                with contextlib.suppress(ValueError):
                    found.append(float(line.strip().rstrip(",")))
            yield from ()

        first = ("-read_intervals", f"%+#{_FIRST_PACKETS}")  # and no further
        cmd = _packets_cmd(tools, path, f"a:{index}", "pts_time", first)
        run_tool(
            cmd, label=f"start of audio {index + 1} {path.name}", reporter=reporter, parser=collect
        )
        starts.append(found[0] if found else None)
    return starts


def _packets_cmd(
    tools: Tools, path: Path, stream: str, entries: str, *options: Option
) -> list[str]:
    """ffprobe argument list that prints *entries* of every packet of one *stream*."""
    return [
        str(tools.ffprobe),
        *flatten(
            ("-v", "error"),  # print nothing but errors
            ("-select_streams", stream),
            *options,
            ("-show_entries", f"packet={entries}"),
            ("-of", "csv=p=0"),  # plain comma-separated values
            (str(path),),
        ),
    ]
