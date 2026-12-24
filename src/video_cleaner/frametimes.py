"""The time of every video frame of a file, read with ffprobe."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator
from pathlib import Path

from video_cleaner.cmdline import flatten
from video_cleaner.progress import Progress, Reporter
from video_cleaner.tools import Tools, run_tool

_PROGRESS_EVERY = 5000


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
    times: list[float] = []
    missing = 0

    def collect(lines: Iterable[str]) -> Iterator[Progress]:
        nonlocal missing
        for line in lines:
            when, _, flags = line.strip().partition(",")
            if not flags or "D" in flags:
                continue
            try:
                times.append(float(when))
            except ValueError:
                missing += 1
                continue
            if duration_s > 0 and len(times) % _PROGRESS_EVERY == 0:
                percent = min(100.0, max(0.0, times[-1] / duration_s * 100.0))
                yield Progress(percent=percent, fps=None, speed=None, eta_s=None)

    cmd = [
        str(tools.ffprobe),
        *flatten(
            ("-v", "error"),  # print nothing but errors
            ("-select_streams", "V:0"),  # the first real video stream
            ("-show_entries", "packet=pts_time,flags"),  # per frame: its time and its marks
            ("-of", "csv=p=0"),  # plain comma-separated values
            (str(path),),
        ),
    ]
    result = run_tool(cmd, label=f"{label} {path.name}", reporter=reporter, parser=collect)
    if strict and result.stderr_tail.strip():
        raise NoFrameTimes(result.stderr_tail.strip())
    if missing:
        raise NoFrameTimes(f"{missing} video frames without a time")
    if not times:
        raise NoFrameTimes("no video frames")
    times.sort()
    if any(a == b for a, b in itertools.pairwise(times)):
        raise NoFrameTimes("video frames with the same time")
    return times
