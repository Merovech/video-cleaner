"""The stop signal: whatever is going on ends within seconds of the stop time."""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from media import RecordingReporter
from video_cleaner import scratch, stopping
from video_cleaner.stopping import StopRequested
from video_cleaner.tools import run_tool

NOON = datetime(2026, 1, 1, 12, 0)
LATER = NOON + timedelta(hours=1)
SLEEPER = [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"]


class Clock:
    def __init__(self, t: datetime = NOON) -> None:
        self.t = t

    def __call__(self) -> datetime:
        return self.t


def test_nothing_stops_without_a_stop_time() -> None:
    stopping.check()
    with stopping.stop_at(None):
        stopping.check()


def test_the_stop_time_counts_inside_the_block_only() -> None:
    clock = Clock()
    with stopping.stop_at(LATER, clock):
        stopping.check()
        clock.t = LATER
        with pytest.raises(StopRequested):
            stopping.check()
    stopping.check()


def test_an_inner_block_gives_the_outer_stop_time_back() -> None:
    clock = Clock(LATER)
    with stopping.stop_at(LATER, clock):
        with stopping.stop_at(LATER + timedelta(hours=1), clock):
            stopping.check()
        with pytest.raises(StopRequested):
            stopping.check()


def test_the_signal_is_not_an_ordinary_error() -> None:
    """Handlers that survive any error of one file must not swallow it."""
    assert not issubclass(StopRequested, Exception)


def test_a_running_tool_is_stopped_at_the_stop_time() -> None:
    started = time.monotonic()
    with (
        stopping.stop_at(datetime.now() + timedelta(seconds=1)),
        pytest.raises(StopRequested),
    ):
        run_tool(SLEEPER, label="sleeper", reporter=RecordingReporter())
    assert time.monotonic() - started < 10
    assert not [t for t in threading.enumerate() if t.name.startswith("vc-std")]


def test_no_tool_starts_after_the_stop_time(tmp_path: Path) -> None:
    mark = tmp_path / "started"
    cmd = [sys.executable, "-c", f"open({str(mark)!r}, 'w')"]
    with stopping.stop_at(NOON, Clock(LATER)), pytest.raises(StopRequested):
        run_tool(cmd, label="late", reporter=RecordingReporter())
    assert not mark.exists()


def test_the_signal_reaches_a_tool_run_by_another_thread() -> None:
    seen: list[BaseException] = []

    def work() -> None:
        try:
            run_tool(SLEEPER, label="sleeper", reporter=RecordingReporter())
        except BaseException as exc:
            seen.append(exc)

    with stopping.stop_at(datetime.now() + timedelta(seconds=1)):
        thread = threading.Thread(target=work)
        thread.start()
        thread.join(timeout=10)
    assert [type(exc) for exc in seen] == [StopRequested]


def test_a_copy_stops_between_chunks_and_leaves_nothing(tmp_path: Path) -> None:
    clock = Clock()

    class Reporter(RecordingReporter):
        def update(self, p: object) -> None:
            clock.t = LATER

    src, dest = tmp_path / "film.mkv", tmp_path / "copy.mkv"
    src.write_bytes(b"x" * 1000)
    original = scratch._REPORT_INTERVAL_S
    scratch._REPORT_INTERVAL_S = -1.0  # report (and so advance the clock) after every chunk
    try:
        with stopping.stop_at(LATER, clock), pytest.raises(StopRequested):
            scratch.copy_with_progress(src, dest, Reporter(), chunk=100)
    finally:
        scratch._REPORT_INTERVAL_S = original
    assert [p.name for p in tmp_path.iterdir()] == ["film.mkv"]


def test_a_pause_ends_at_the_stop_time() -> None:
    started = time.monotonic()
    with (
        stopping.stop_at(datetime.now() + timedelta(seconds=0.5)),
        pytest.raises(StopRequested),
    ):
        stopping.sleep(60)
    assert time.monotonic() - started < 5


def test_a_pause_lasts_as_long_as_it_should() -> None:
    started = time.monotonic()
    stopping.sleep(0.3)
    assert 0.3 <= time.monotonic() - started < 5
