"""Is somebody at the terminal? (no real console: the key check is faked)"""

from __future__ import annotations

import io
import os
import sys
from collections.abc import Iterator

import pytest

from video_cleaner import attended, cli


class Time:
    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_enter_in_time_is_somebody() -> None:
    time = Time()
    answers: Iterator[bool] = iter([False, False, True])
    assert attended.wait_for_enter(
        60, pressed=lambda: next(answers), clock=time.clock, sleep=time.sleep
    )
    assert time.now < 60


def test_no_key_until_the_time_is_up_is_nobody() -> None:
    time = Time()
    assert not attended.wait_for_enter(
        60, pressed=lambda: False, clock=time.clock, sleep=time.sleep
    )
    assert 60 <= time.now < 62


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows console")
def test_only_enter_counts_on_a_windows_console(monkeypatch: pytest.MonkeyPatch) -> None:
    import msvcrt

    keys = list("ab")
    monkeypatch.setattr(msvcrt, "kbhit", lambda: bool(keys))
    monkeypatch.setattr(msvcrt, "getwch", lambda: keys.pop(0))
    assert not attended.enter_pressed()
    keys[:] = ["x", "\r", "y"]
    assert attended.enter_pressed()
    assert keys == []  # nothing is left over for the question that follows


@pytest.mark.skipif(sys.platform == "win32", reason="a console on Linux and macOS")
@pytest.mark.parametrize(("typed", "there"), [(b"\n", True), (b"", False)])
def test_a_line_on_a_posix_terminal_counts_and_its_end_does_not(
    monkeypatch: pytest.MonkeyPatch, typed: bytes, there: bool
) -> None:
    reader, writer = os.pipe()
    with os.fdopen(reader) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        try:
            assert not attended.enter_pressed()  # nothing typed yet
            os.write(writer, typed)
        finally:
            os.close(writer)
        assert attended.enter_pressed() is there


@pytest.mark.parametrize(
    ("stdin", "stdout", "expected"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_a_question_needs_a_terminal_both_ways(
    monkeypatch: pytest.MonkeyPatch, stdin: bool, stdout: bool, expected: bool
) -> None:
    class Stream(io.StringIO):
        def __init__(self, tty: bool) -> None:
            super().__init__()
            self._tty = tty

        def isatty(self) -> bool:
            return self._tty

    monkeypatch.setattr(sys, "stdin", Stream(stdin))
    monkeypatch.setattr(sys, "stdout", Stream(stdout))
    answer = cli._has_terminal()
    monkeypatch.undo()
    assert answer is expected
