"""Where a window has to start so that two files with the same frames begin with the same one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from media import RecordingReporter
from video_cleaner import frametimes
from video_cleaner.tools import ToolResult, Tools

TOOLS = Tools(
    ffmpeg=Path("C:/t/ffmpeg.exe"), ffprobe=Path("C:/t/ffprobe.exe"), mkvmerge=Path("C:/t/m.exe")
)
FILM = Path("D:/s/a film.avi")


def _start(monkeypatch: pytest.MonkeyPatch, at_s: float, *packets: str) -> tuple[float, list[str]]:
    """What `just_before_frame` makes of *at_s* when ffprobe prints *packets*, and its command."""
    commands: list[list[str]] = []

    def run_tool(cmd: list[str], **kw: Any) -> ToolResult:
        commands.append(cmd)
        for _ in kw["parser"](f"{packet}\n" for packet in packets):
            pass
        return ToolResult(0, "", "")

    monkeypatch.setattr(frametimes, "run_tool", run_tool)
    start = frametimes.just_before_frame(TOOLS, FILM, at_s, RecordingReporter())
    (cmd,) = commands
    return start, cmd


def test_the_start_is_a_quarter_of_a_frame_before_the_first_frame_to_show(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packets = ("10.000000,9.9,K__", "10.120000,10.0,___", "10.040000,10.1,___", "10.080000,,___")
    start, cmd = _start(monkeypatch, 10.05, *packets)
    assert start == pytest.approx(10.07)
    assert cmd[0] == str(TOOLS.ffprobe) and cmd[-1] == str(FILM)
    assert cmd[cmd.index("-select_streams") + 1] == "V:0"
    # only what is around the window is read
    assert cmd[cmd.index("-read_intervals") + 1] == "9.050%11.050"


def test_a_start_on_a_frame_is_moved_before_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other file can have that frame a millisecond earlier."""
    start, _ = _start(monkeypatch, 10.04, "10.000000,,K__", "10.040000,,___", "10.080000,,___")
    assert start == pytest.approx(10.03)


def test_a_frame_of_an_avi_without_a_display_time_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Else the frame before 214.9 would be taken for the one before 214.88."""
    packets = (
        "N/A,214.839453,___",
        "214.881162,214.881162,___",
        "N/A,214.922870,___",
        "N/A,214.964578,___",
    )
    start, _ = _start(monkeypatch, 214.9, *packets)
    assert start == pytest.approx(214.922870 - 0.041708 / 4)
    assert round(start / 0.0417083) == round(214.922870 / 0.0417083)  # as ffmpeg rounds it


def test_a_frame_that_is_never_shown_is_no_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    start, _ = _start(monkeypatch, 5.05, "5.0,,K__", "5.08,,_D_", "5.1,,___")
    assert start == pytest.approx(5.075)


@pytest.mark.parametrize(
    "packets",
    [
        (),
        ("7.0,,K__", "7.04,,___"),  # no frame before it
        ("4.0,,K__", "4.04,,___"),  # none after it
        ("N/A,N/A,K__", "garbage", ""),
    ],
)
def test_without_a_frame_on_both_sides_the_start_stays(
    monkeypatch: pytest.MonkeyPatch, packets: tuple[str, ...]
) -> None:
    assert _start(monkeypatch, 6.0, *packets)[0] == 6.0


def test_the_first_second_of_a_film_is_read_from_its_start(monkeypatch: pytest.MonkeyPatch) -> None:
    start, cmd = _start(monkeypatch, 0.05, "0.0,,K__", "0.04,,___", "0.08,,___")
    assert start == pytest.approx(0.07)
    assert cmd[cmd.index("-read_intervals") + 1] == "0.000%1.050"
