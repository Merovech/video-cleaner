"""Stopping a run in the middle of a film, and carrying on with it, against a fake pipeline."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import threading
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from helpers import link_folder
from media import RecordingReporter
from test_runner import (
    START,
    Clock,
    Fakes,
    _besides_copies,
    _found_subtitle,
    _open_state,
    _plan,
    _run,
    _scratch_files,
    _settings,
    _source,
    _status,
    _tool_scratch,
)
from video_cleaner import pieces, scratch, stopping
from video_cleaner import runner as runner_module
from video_cleaner.config import Settings
from video_cleaner.manifest import read_manifest, write_manifest
from video_cleaner.mux import NewVideo
from video_cleaner.runner import RunSummary
from video_cleaner.scratch import Prefetcher, ScratchFull, ScratchManager
from video_cleaner.state import FileRecord, State, Status, SubtitleStatus
from video_cleaner.stopping import StopRequested
from video_cleaner.tools import ToolFailed, ToolNotFound
from video_cleaner.verify import VerifyResult

STAGES = [
    "copy",
    "probe",
    "search_crf",
    "timeline",
    "encode_pieces",
    "mux",
    "window_scores",
    "verify",
]
CHECKPOINT = str(Path("pieces") / pieces.CHECKPOINT)


@pytest.fixture(autouse=True)
def _short_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    """The films of the fake pipeline are 100 s long: two pieces are 40% of one."""
    monkeypatch.setattr(pieces, "PIECE_S", 20)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return _settings(tmp_path)


@pytest.fixture
def state(settings: Settings) -> Any:
    st = _open_state(settings)
    yield st
    st.close()


def _fakes(stop_in: str = "", stop: type[BaseException] = StopRequested) -> Fakes:
    fakes = Fakes()
    fakes.pieces = True
    if stop_in:
        fakes.fail[stop_in] = lambda _p: stop()
    return fakes


def _stop(settings: Settings, state: State, stage: str = "encode_pieces") -> Fakes:
    """A run that is stopped in *stage* of the first film."""
    fakes = _fakes(stage)
    assert _run(settings, state, fakes).stopped_by_deadline
    return fakes


def _kept(settings: Settings) -> list[str]:
    """What is in the work folders in scratch, without their names."""
    parts = [Path(name).parts[1:] for name in _scratch_files(settings)]
    return [str(Path(*names[1:])) for names in parts if len(names) > 1]


def _copies(settings: Settings) -> list[str]:
    """The names of the films that scratch holds a whole copy of, and of anything half done."""
    names = [
        Path(name).parts[-1] for name in _scratch_files(settings) if len(Path(name).parts) == 2
    ]
    return sorted(name.split("-", 1)[1] for name in names if not name.endswith(".json"))


@pytest.fixture
def read(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the originals that are read, in this order."""
    names: list[str] = []
    real = scratch._copy_verified

    def copy(src: Path, *args: Any) -> Any:
        names.append(src.name)
        return real(src, *args)

    monkeypatch.setattr(scratch, "_copy_verified", copy)
    return names


def _nothing(*_args: Any, **_kwargs: Any) -> None: ...


def _film(settings: Settings, state: State, name: str = "a.mkv", est: int = 500) -> Path:
    src = _source(settings, name)
    _plan(state, src, est=est)
    return src


# --- a stop, whenever it comes ---------------------------------------------------------------


@pytest.mark.parametrize("stage", STAGES)
def test_a_film_is_carried_on_with_after_a_stop_in_any_stage(
    settings: Settings, state: State, stage: str
) -> None:
    src = _film(settings, state)
    before = (src.read_bytes(), src.stat().st_mtime_ns)
    summary = _run(settings, state, _fakes(stage))
    assert summary == RunSummary(0, 0, 0, 0, 0, stopped_by_deadline=True)
    paused = _status(state, src)
    assert (paused.status, paused.attempts) == (Status.PAUSED, 0)
    assert all(name.startswith("pieces") for name in _kept(settings))
    assert not list(settings.completed_dir.rglob("*.mkv*"))

    again = _fakes()
    summary = _run(settings, state, again)
    assert (summary.completed, summary.stopped_by_deadline) == (1, False)
    assert _status(state, src).status is Status.COMPLETED
    assert (settings.completed_dir / "a.mkv").is_file()
    assert _scratch_files(settings) == []
    assert (src.read_bytes(), src.stat().st_mtime_ns) == before
    searched = STAGES.index(stage) > STAGES.index("search_crf")
    assert ("search_crf" in again.names()) is not searched


def test_a_stop_during_the_encode_keeps_the_finished_pieces(
    settings: Settings, state: State
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    assert _status(state, src).note == "40% encoded, stopped 2026-11-15 22:00"
    assert CHECKPOINT in _kept(settings)
    again = _fakes()
    _run(settings, state, again)
    (call,) = [c for c in again.calls if c[0] == "encode_pieces"]
    assert [run.number for run in call[2].runs] == [0]
    assert call[2].crf == 20


@pytest.mark.parametrize("stage", ["mux", "window_scores", "verify"])
def test_a_stop_after_the_encode_repeats_only_what_comes_after_it(
    settings: Settings, state: State, stage: str
) -> None:
    src = _film(settings, state)
    _stop(settings, state, stage)
    assert _status(state, src).note.startswith("100% encoded")
    again = _fakes()
    _run(settings, state, again)
    (call,) = [c for c in again.calls if c[0] == "encode_pieces"]
    assert call[2].encoded


def test_ctrl_c_pauses_the_film_and_ends_the_run(settings: Settings, state: State) -> None:
    src = _film(settings, state)
    with pytest.raises(KeyboardInterrupt):
        _run(settings, state, _fakes("encode_pieces", KeyboardInterrupt))
    assert _status(state, src).status is Status.PAUSED
    assert CHECKPOINT in _kept(settings)
    last = state.last_run()
    assert last is not None and "interrupted" in last
    assert _run(settings, state, _fakes()).completed == 1


@pytest.mark.parametrize("first", [KeyboardInterrupt(), OSError("the share is gone")])
def test_ctrl_c_while_a_problem_is_being_dealt_with_does_not_cost_the_pieces(
    settings: Settings, state: State, monkeypatch: pytest.MonkeyPatch, first: BaseException
) -> None:
    """The second Ctrl+C of an impatient person, or one while a dead share is being asked."""
    src = _film(settings, state)
    _stop(settings, state)
    fakes = _fakes()

    def interrupted(*_args: Any) -> None:
        raise KeyboardInterrupt

    def fail(_p: Path) -> BaseException:
        monkeypatch.setattr(pieces, "saved_share", interrupted)
        monkeypatch.setattr(runner_module._Runner, "_library_reachable", interrupted)
        return first

    fakes.fail["mux"] = fail
    with pytest.raises(KeyboardInterrupt):
        _run(settings, state, fakes)
    monkeypatch.undo()
    monkeypatch.setattr(pieces, "PIECE_S", 20)
    assert CHECKPOINT in _kept(settings)
    reporter = RecordingReporter()
    assert _run(settings, state, _fakes(), reporter=reporter).completed == 1
    assert reporter.done[0] == "Resuming: a.mkv (100% encoded, interrupted)"
    assert _status(state, src).status is Status.COMPLETED


def test_the_stop_time_reaches_the_tools(settings: Settings, state: State) -> None:
    """The run itself sets the stop signal that the tools and the copy look at."""
    src = _film(settings, state)
    clock = Clock()
    fakes = _fakes()

    def time_comes(_p: Path) -> None:
        clock.t += timedelta(hours=2)
        stopping.check()

    fakes.fail["mux"] = time_comes
    summary = _run(settings, state, fakes, deadline=START + timedelta(hours=1), clock=clock)
    assert summary.stopped_by_deadline
    assert _status(state, src).status is Status.PAUSED
    stopping.check()  # and takes it back


def test_a_stop_while_waiting_for_the_next_copy_leaves_nothing_of_it(
    settings: Settings, state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    _film(settings, state, "a.mkv", est=900)
    second = _film(settings, state, "b.mkv", est=100)

    def stopped(self: Prefetcher) -> Any:
        raise StopRequested

    cancelled: list[bool] = []
    limits: list[float | None] = []
    real_cancel = Prefetcher.cancel

    def cancel(self: Prefetcher, timeout: float | None = None, *, keep: bool = False) -> None:
        cancelled.append(True)
        limits.append(timeout)
        real_cancel(self, timeout)

    monkeypatch.setattr(Prefetcher, "result", stopped)
    monkeypatch.setattr(Prefetcher, "cancel", cancel)
    summary = _run(settings, state, _fakes())
    assert (summary.completed, summary.stopped_by_deadline) == (1, True)
    assert _status(state, second).status is Status.PAUSED
    assert cancelled == [True]
    assert limits == [runner_module._PREFETCH_STOP_S]  # a read that hangs is not waited for
    assert _scratch_files(settings) == []


# --- the copy of the original ------------------------------------------------------------------


@pytest.mark.parametrize("stop", [StopRequested, KeyboardInterrupt])
@pytest.mark.parametrize("stage", STAGES[1:])
def test_a_film_that_was_stopped_is_not_copied_again(
    settings: Settings, state: State, read: list[str], stage: str, stop: type[BaseException]
) -> None:
    src = _film(settings, state)
    with contextlib.suppress(KeyboardInterrupt):
        _run(settings, state, _fakes(stage, stop))
    assert _status(state, src).status is Status.PAUSED
    assert _copies(settings) == ["a.mkv"]
    assert _run(settings, state, _fakes()).completed == 1
    assert read == ["a.mkv"]
    assert _scratch_files(settings) == []


def test_a_film_that_a_crash_cut_off_is_not_copied_again(
    settings: Settings, state: State, read: list[str]
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    state.set_status(src, Status.ENCODING)
    assert _run(settings, state, _fakes()).completed == 1
    assert read == ["a.mkv"]


def test_a_film_that_a_tool_failed_on_is_not_copied_again(
    settings: Settings, state: State, read: list[str]
) -> None:
    src = _film(settings, state)
    fakes = Fakes()
    fakes.fail["encode_full"] = lambda _p: ToolFailed(1, "ffmpeg", None)
    for _ in range(2):
        _run(settings, state, fakes)
        assert _status(state, src).status is Status.RETRY
        assert _copies(settings) == ["a.mkv"]
    _run(settings, state, fakes)
    assert _status(state, src).status is Status.FLAGGED  # done with, for now
    assert read == ["a.mkv"]
    assert _scratch_files(settings) == []


def test_a_kept_copy_that_was_damaged_is_made_again(
    settings: Settings, state: State, read: list[str]
) -> None:
    """The quality is measured against the copy, so nothing later would notice."""
    src = _film(settings, state)
    _stop(settings, state)
    (copy,) = _tool_scratch(settings).glob("*-a.mkv")
    copy.write_bytes(bytes(copy.stat().st_size))
    fakes = _fakes()
    seen: list[bool] = []
    fakes.fail["probe"] = lambda p: (
        seen.append(p.read_bytes() == src.read_bytes()) if p == copy else None
    )
    assert _run(settings, state, fakes).completed == 1
    assert read == ["a.mkv", "a.mkv"]
    assert seen and all(seen)


def _prefetched() -> None:
    """Wait until the copy of the next film is there."""
    for thread in threading.enumerate():
        if thread.name.startswith("prefetch"):
            thread.join(10)


def _stop_with_two_copies(settings: Settings, state: State) -> Path:
    """A run that is stopped in a.mkv, with b.mkv copied already."""
    _film(settings, state, "a.mkv", est=900)
    second = _film(settings, state, "b.mkv", est=100)
    fakes = _fakes()

    def stop(_p: Path) -> BaseException:
        _prefetched()
        return StopRequested()

    fakes.fail["mux"] = stop
    _run(settings, state, fakes)
    assert _copies(settings) == ["a.mkv", "b.mkv"]
    return second


@pytest.mark.parametrize("copied", [True, False])
def test_the_copy_of_a_next_film_that_is_refused_does_not_stay(
    settings: Settings,
    state: State,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    copied: bool,
) -> None:
    """Its output appears in the completed folder after its copy was started."""
    _film(settings, state, "a.mkv", est=900)
    second = _film(settings, state, "b.mkv", est=100)
    refused = threading.Event()
    real = scratch._transfer

    def slow(fin: Any, *args: Any) -> Any:
        if not copied and fin.name.endswith("b.mkv"):
            refused.wait(10)  # it is still being copied when its turn comes
        return real(fin, *args)

    monkeypatch.setattr(scratch, "_transfer", slow)
    fakes = _fakes()

    def output_appears(_p: Path) -> None:
        if copied:
            _prefetched()
        settings.completed_dir.mkdir(parents=True, exist_ok=True)
        (settings.completed_dir / "b.mkv").write_bytes(b"somebody put this here")

    fakes.fail["mux"] = output_appears
    finish = runner_module._Runner._finish

    def finished(self: Any, rec: FileRecord, outcome: Any) -> None:
        finish(self, rec, outcome)
        if rec.path == second:
            refused.set()

    monkeypatch.setattr(runner_module._Runner, "_finish", finished)
    assert _run(settings, state, fakes).flagged == 1
    assert _scratch_files(settings) == []
    assert "could not" not in caplog.text


def test_a_copy_of_a_film_that_is_no_longer_planned_is_removed(
    settings: Settings, state: State
) -> None:
    _plan(state, _stop_with_two_copies(settings, state), decision="leave_alone", est=0)
    _run(settings, state, _fakes("copy"))
    assert _copies(settings) == ["a.mkv"]


def test_the_copy_of_a_film_that_is_not_next_after_all_is_kept(
    settings: Settings, state: State, read: list[str]
) -> None:
    _film(settings, state, "a.mkv", est=900)
    second = _film(settings, state, "b.mkv", est=200)
    _film(settings, state, "c.mkv", est=100)
    fakes = _fakes()

    def put_behind(path: Path) -> None:
        if path.name.endswith("-a.mkv"):
            _prefetched()
            _plan(state, second, est=1)

    fakes.fail["search_crf"] = put_behind
    assert _run(settings, state, fakes).completed == 3
    searched = [c[1].name.split("-", 1)[1] for c in fakes.calls if c[0] == "search_crf"]
    assert searched == ["a.mkv", "c.mkv", "b.mkv"]
    assert read == ["a.mkv", "b.mkv", "c.mkv"]


def test_the_copy_of_the_next_film_is_kept_too(
    settings: Settings, state: State, read: list[str]
) -> None:
    _stop_with_two_copies(settings, state)
    assert _run(settings, state, _fakes()).completed == 2
    assert read == ["a.mkv", "b.mkv"]
    assert _scratch_files(settings) == []


def test_every_part_of_a_film_is_kept(settings: Settings, state: State, read: list[str]) -> None:
    parts = [_source(settings, f"Epic/Epic pt{n}.avi") for n in (1, 2)]
    _plan(state, parts[0], parts=tuple(parts))
    _plan(state, parts[1], decision="leave_alone", est=0)
    _run(settings, state, _fakes("probe"))
    assert _copies(settings) == ["Epic pt1.avi", "Epic pt2.avi"]
    assert _run(settings, state, _fakes()).completed == 1
    assert read == ["Epic pt1.avi", "Epic pt2.avi"]
    assert _scratch_files(settings) == []


@pytest.mark.parametrize("why", ["changed", "left alone", "no record"])
def test_a_copy_that_is_of_no_more_use_is_removed(
    settings: Settings, state: State, why: str
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    assert _copies(settings) == ["a.mkv"]
    fakes = _fakes()
    if why == "changed":
        src.write_bytes(b"another film")
    elif why == "left alone":
        fakes.scores = [10.0, 10.0, 10.0]
    else:
        (copy,) = _tool_scratch(settings).glob("*-a.mkv")
        scratch.record_path(copy).unlink()
        fakes.fail["copy"] = lambda _p: StopRequested()
    _run(settings, state, fakes)
    assert _copies(settings) == []


def test_half_a_copy_is_removed(settings: Settings, state: State) -> None:
    _film(settings, state)
    _stop(settings, state)
    (copy,) = _tool_scratch(settings).glob("*-a.mkv")
    copy.with_name(copy.name + ".part").write_bytes(b"half")
    _run(settings, state, _fakes("copy"))
    assert _copies(settings) == ["a.mkv"]


def test_a_kept_copy_makes_room_for_the_film_that_is_next(tmp_path: Path) -> None:
    """With room for one film: a copy for later must not end the run, as no copy would."""
    settings = _settings(tmp_path, scratch_cap_bytes=3500)
    with _open_state(settings) as state:
        src = _film(settings, state, "a.mkv")
        _run(settings, state, _fakes("probe"))
        assert _copies(settings) == ["a.mkv"]
        other = _film(settings, state, "b.mkv")
        summary = _run(settings, state, _fakes(), only=other)
        assert (summary.completed, summary.stop_reason) == (1, "")
        assert _status(state, src).status is Status.PAUSED
        assert _copies(settings) == []


def test_a_prefetch_without_room_is_made_up_for_when_its_film_is_next(tmp_path: Path) -> None:
    settings = _settings(tmp_path, scratch_cap_bytes=3500)
    with _open_state(settings) as state:
        for name in ("y.mkv", "z.mkv"):  # two copies that stay for later
            later = _film(settings, state, name, est=1)
            _run(settings, state, _fakes("probe"), only=later)
            state.set_status(later, Status.RETRY)
        _film(settings, state, "a.mkv", est=900)
        _film(settings, state, "b.mkv", est=100)
        fakes = _fakes()
        room: list[list[str]] = []

        def look(path: Path) -> None:
            if path.name.endswith("-a.mkv") and not room:
                _prefetched()
                room.append(_copies(settings))

        fakes.fail["search_crf"] = look
        summary = _run(settings, state, fakes)
        assert room == [["a.mkv", "y.mkv", "z.mkv"]]  # none for b.mkv
        assert (summary.completed, summary.stop_reason) == (4, "")


def test_no_copy_stays_when_scratch_is_full(tmp_path: Path) -> None:
    """They would be in the way of every later run."""
    settings = _settings(tmp_path)
    with _open_state(settings) as state:
        _film(settings, state, "a.mkv", est=900)
        _run(settings, state, _fakes("probe"))
        state.set_status(settings.library_root / "a.mkv", Status.RETRY)
        _film(settings, state, "b.mkv", est=200)
        _film(settings, state, "c.mkv", est=100)
        fakes = _fakes()

        def full(_p: Path) -> BaseException:
            _prefetched()
            assert _copies(settings) == ["a.mkv", "b.mkv", "c.mkv"]
            return ScratchFull("the disk is full")

        fakes.fail["mux"] = full
        assert _run(settings, state, fakes).stop_reason == "scratch full"
        assert _copies(settings) == []


# --- in which order ----------------------------------------------------------------------------


def test_the_paused_film_is_the_first_of_the_next_run(settings: Settings, state: State) -> None:
    big = _film(settings, state, "big.mkv", est=100)
    _stop(settings, state)
    _film(settings, state, "bigger.mkv", est=9000)
    fakes = _fakes()
    reporter = RecordingReporter()
    _run(settings, state, fakes, reporter=reporter)
    copied = [c[1].name for c in fakes.calls if c[0] == "copy"]
    assert copied[0] == "big.mkv"
    assert reporter.done[0] == "Resuming: big.mkv (40% encoded, stopped 2026-11-15 22:00)"
    assert _status(state, big).status is Status.COMPLETED


def test_a_film_stopped_twice_with_nothing_to_show_goes_behind_the_others(
    settings: Settings, state: State
) -> None:
    """Otherwise a film whose encode cannot be carried on could keep all others waiting."""
    src = _film(settings, state, est=900)
    other = _film(settings, state, "b.mkv", est=100)
    fakes = Fakes()  # one pass
    fakes.fail["encode_full"] = lambda _p: StopRequested()
    _run(settings, state, fakes)
    assert _status(state, src).status is Status.PAUSED
    assert _status(state, src).note == "nothing encoded yet, stopped 2026-11-15 22:00"
    _run(settings, state, fakes)
    twice = _status(state, src)
    assert (twice.status, twice.attempts) == (Status.RETRY, 0)
    assert "stopped twice" in twice.note
    assert _kept(settings) == [CHECKPOINT]  # the CRF that was found, and nothing else
    last = _fakes()
    _run(settings, state, last)
    assert _status(state, other).status is Status.COMPLETED
    assert [c[1].name for c in last.calls if c[0] == "copy"][:1] == ["b.mkv"]
    searched = [c[1].name.split("-", 1)[1] for c in last.calls if c[0] == "search_crf"]
    assert searched == ["b.mkv"]


def test_a_film_that_gets_further_every_time_stays_first(settings: Settings, state: State) -> None:
    src = _film(settings, state)
    for _ in range(4):
        _stop(settings, state)
        assert _status(state, src).status is Status.PAUSED
    assert _run(settings, state, _fakes()).completed == 1


# --- pieces that cannot be used any more -------------------------------------------------------


def test_an_original_that_changed_while_paused_is_stale(settings: Settings, state: State) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    src.write_bytes(b"another film")
    again = _fakes()
    summary = _run(settings, state, again)
    assert summary.completed == 0
    assert _status(state, src).status is Status.STALE
    assert "encode_pieces" not in again.names()
    assert _scratch_files(settings) == []


@pytest.mark.parametrize("change", ["crf_max", "ffmpeg", "damaged", "gone"])
def test_an_encode_that_cannot_be_carried_on_starts_over(
    settings: Settings, state: State, caplog: pytest.LogCaptureFixture, change: str
) -> None:
    _film(settings, state)
    _stop(settings, state)
    (work,) = [p for p in _tool_scratch(settings).iterdir() if p.is_dir()]
    again = _fakes()
    if change == "crf_max":
        state.approve_calibration(94.0, 22)
    elif change == "ffmpeg":
        again.version = "ffmpeg version 2"
    elif change == "damaged":
        (work / CHECKPOINT).write_text("{")
    else:
        shutil.rmtree(work)
    with caplog.at_level("WARNING", logger="video_cleaner.runner"):
        assert _run(settings, state, again).completed == 1
    (call,) = [c for c in again.calls if c[0] == "encode_pieces"]
    assert call[2].runs == ()
    assert "search_crf" in again.names()
    assert "starts over" in caplog.text


def test_an_encode_that_has_to_start_over_is_not_taken_for_a_finished_one(
    settings: Settings, state: State
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    changed = _fakes("search_crf")
    changed.version = "ffmpeg version 2"
    _run(settings, state, changed)
    assert _status(state, src).note.startswith("nothing encoded yet")
    assert _besides_copies(settings) == []


def test_pieces_that_do_not_match_are_replaced_by_one_pass(
    settings: Settings, state: State
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    again = _fakes()
    again.no_match = True
    again.delay_s = 0.083
    again.fail["encode_full"] = lambda _p: StopRequested()
    reporter = RecordingReporter()
    _run(settings, state, again, reporter=reporter)
    assert any("a frame is missing" in line for line in reporter.done)
    assert _kept(settings) == [CHECKPOINT]
    assert _status(state, src).status is Status.PAUSED

    last = _fakes()
    last.delay_s = 0.083
    assert _run(settings, state, last).completed == 1
    assert "encode_pieces" not in last.names() and "search_crf" not in last.names()
    (mux,) = [c for c in last.calls if c[0] == "mux"]
    assert isinstance(mux[2], NewVideo)
    assert (len(mux[2].files), mux[2].delay_ms) == (1, 83)


def test_starting_a_film_over_on_request_forgets_its_pieces(
    settings: Settings, state: State
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    state.requeue(src)
    again = _fakes()
    assert _run(settings, state, again).completed == 1
    (call,) = [c for c in again.calls if c[0] == "encode_pieces"]
    assert call[2].runs == ()


# --- a resumed encode is looked at more closely ------------------------------------------------


def test_the_quality_is_measured_where_the_encode_was_carried_on(
    settings: Settings, state: State
) -> None:
    _film(settings, state)
    _stop(settings, state)
    _stop(settings, state)
    again = _fakes()
    _run(settings, state, again)
    (joints,) = [c for c in again.calls if c[0] == "joint_scores"]
    assert joints[3] == [(19.0, 20.0), (39.0, 20.0)]  # each from a second before it
    never_stopped = _fakes()
    _film(settings, state, "b.mkv")
    _run(settings, state, never_stopped)
    assert "joint_scores" not in never_stopped.names()


def test_a_hard_scene_where_the_encode_was_carried_on_is_no_reason_to_start_over(
    settings: Settings, state: State
) -> None:
    _film(settings, state)
    _stop(settings, state)
    _stop(settings, state)
    again = _fakes()
    again.joint_scores = [96.0, 80.0]  # the floor is 88
    again.straight = [80.9]  # without a stop it would be below the floor as well
    assert _run(settings, state, again).completed == 1
    (straight,) = [c for c in again.calls if c[0] == "straight_scores"]
    assert straight[2:] == (again.crf.crf, [(39.0, 20.0)])  # only the window in question


@pytest.mark.parametrize("problem", ["joint", "verify"])
def test_a_resumed_encode_that_turns_out_wrong_starts_over(
    settings: Settings, state: State, problem: str
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    again = _fakes()
    if problem == "joint":
        again.joint_scores = [87.0]
        again.straight = [88.1]
        again.scores = [10.0]  # everything after it is wrong too: not a matter of quality
    else:
        again.verify_result = VerifyResult(False, "frames are missing")
    summary = _run(settings, state, again)
    assert (summary.retry, summary.completed) == (1, 0)
    record = _status(state, src)
    assert (record.status, record.attempts) == (Status.RETRY, 1)
    assert "starts over" in record.note
    assert _besides_copies(settings) == []


def test_an_encode_in_one_go_that_fails_verification_is_flagged(
    settings: Settings, state: State
) -> None:
    src = _film(settings, state)
    fakes = _fakes()
    fakes.verify_result = VerifyResult(False, "frames are missing")
    _run(settings, state, fakes)
    assert _status(state, src).status is Status.FLAGGED


def test_every_frame_time_is_checked_for_a_film_encoded_in_pieces(
    settings: Settings, state: State
) -> None:
    _film(settings, state)
    fakes = _fakes()
    _run(settings, state, fakes)
    (verify,) = [c for c in fakes.calls if c[0] == "verify"]
    timing = verify[3]["timing"]
    assert timing.frame_times == (0.0, 0.5)
    assert timing.source.path == verify[1]


def test_an_mp4_is_remuxed_first_and_everything_is_measured_against_that(
    settings: Settings, state: State
) -> None:
    _film(settings, state, "a.mp4")
    fakes = _fakes()
    fakes.container = "mov,mp4,m4a,3gp,3g2,mj2"
    assert _run(settings, state, fakes).completed == 1
    remux, mux = [c for c in fakes.calls if c[0] == "mux"]
    whole = remux[3]
    assert remux[2] is None
    (line,) = [c for c in fakes.calls if c[0] == "timeline"]
    assert (line[1], line[2]) == (remux[1][0], whole)
    assert mux[1] == [whole]
    (scores,) = [c for c in fakes.calls if c[0] == "window_scores"]
    assert scores[1] == whole
    (verify,) = [c for c in fakes.calls if c[0] == "verify"]
    assert verify[1] == remux[1][0]  # tracks and size are those of the original
    assert verify[3]["timing"].source.path == whole


# --- an encode that is not kept ----------------------------------------------------------------


@pytest.mark.parametrize("why", ["guard", "saving"])
def test_an_encode_that_was_given_up_is_not_repeated(
    settings: Settings, state: State, why: str
) -> None:
    """The stop comes while the subtitle is added to the original instead."""
    src = _source(settings, "a.mkv")
    _found_subtitle(settings, state, _plan(state, src))
    fakes = _fakes()
    if why == "guard":
        fakes.scores = [10.0]
    else:
        fakes.crf = type(fakes.crf)(crf=20, projected_saving=0.01, points=())

    def in_the_remux(output: Path) -> BaseException | None:
        new_video = next(c for c in reversed(fakes.calls) if c[0] == "mux")[2]
        return StopRequested() if new_video is None else None

    fakes.fail["mux"] = in_the_remux
    assert _run(settings, state, fakes).stopped_by_deadline
    assert _status(state, src).status is Status.PAUSED
    assert _kept(settings) == [CHECKPOINT]
    again = _fakes()
    assert _run(settings, state, again).completed == 1
    assert not {"search_crf", "encode_pieces", "encode_full"} & set(again.names())
    (row,) = read_manifest(settings.completed_dir / "manifest.csv")
    assert row.action == "remux"


# --- a crash -----------------------------------------------------------------------------------


def _crash(settings: Settings, state: State, stage: str = "encode_pieces") -> FileRecord:
    """The state a killed run leaves: the film in progress and everything still in scratch."""
    src = _film(settings, state)
    _stop(settings, state, stage)
    (work,) = [p for p in _tool_scratch(settings).iterdir() if p.is_dir()]
    (work / "a.mkv").write_bytes(b"half an output")
    (_tool_scratch(settings) / "0123abcd-a.mkv").write_bytes(b"a copy")
    (_tool_scratch(settings) / "work-0123456789ab").mkdir()
    state.set_status(src, Status.ENCODING)
    return _status(state, src)


def test_a_film_that_was_being_encoded_in_a_crash_is_carried_on_with(
    settings: Settings, state: State
) -> None:
    rec = _crash(settings, state)
    _film(settings, state, "bigger.mkv", est=9000)
    seen: list[list[str]] = []
    fakes = _fakes()

    def look(_p: Path) -> None:
        seen.append(_kept(settings))

    fakes.fail["copy"] = look
    reporter = RecordingReporter()
    _run(settings, state, fakes, reporter=reporter)
    assert reporter.done[0] == "Resuming: a.mkv (40% encoded, interrupted)"
    assert all(name.startswith("pieces") for name in seen[0]) and CHECKPOINT in seen[0]
    call = next(c for c in fakes.calls if c[0] == "encode_pieces")
    assert [run.number for run in call[2].runs] == [0]
    assert _status(state, rec.path).status is Status.COMPLETED


def test_a_crash_with_nothing_saved_starts_over_after_the_others(
    settings: Settings, state: State
) -> None:
    rec = _crash(settings, state, "timeline")
    other = _film(settings, state, "b.mkv", est=1)
    fakes = _fakes()
    _run(settings, state, fakes)
    encoded = [c[1].name for c in fakes.calls if c[0] == "encode_pieces"]
    assert [name.split("-", 1)[1] for name in encoded] == ["b.mkv", "a.mkv"]
    assert _status(state, rec.path).status is Status.COMPLETED
    assert _status(state, other).status is Status.COMPLETED


def test_a_film_that_crashes_at_the_same_point_again_goes_behind_the_others(
    settings: Settings, state: State
) -> None:
    """Whatever makes the computer or the program end there must not keep the others waiting."""
    src = _crash(settings, state).path
    _film(settings, state, "b.mkv", est=1)
    fakes = _fakes()

    def crash_once_more(_p: Path) -> BaseException:
        fakes.fail.clear()
        return SystemError("the power is gone")

    # The record stays as a crash leaves it: nothing that follows is carried out.
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(runner_module._Runner, "_finish", _nothing)
        patched.setattr(runner_module._Runner, "_release", _nothing)
        fakes.fail["timeline"] = crash_once_more
        _run(settings, state, fakes, only=src)
    assert _status(state, src).status is Status.ENCODING
    last = _fakes()
    _run(settings, state, last)
    encoded = [c for c in last.calls if c[0] == "encode_pieces"]
    assert [c[1].name.split("-", 1)[1] for c in encoded] == ["b.mkv", "a.mkv"]
    assert [run.number for run in encoded[1][2].runs] == [0]  # its pieces are still there


def test_cleaning_up_never_touches_a_paused_film_out_of_scope(
    settings: Settings, state: State
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    before = _scratch_files(settings)
    other = _film(settings, state, "b.mkv")
    assert _run(settings, state, _fakes(), only=other).completed == 1
    assert _scratch_files(settings) == before
    assert _status(state, src).status is Status.PAUSED


def test_a_delivery_that_a_crash_cut_off_is_finished_for_a_paused_film_too(
    settings: Settings, state: State
) -> None:
    src = _film(settings, state)
    _run(settings, state, _fakes())
    state.set_status(src, Status.PAUSED, "100% encoded")
    rec = _status(state, src)
    folder = runner_module._work_folder(settings, rec) / "pieces"
    folder.mkdir(parents=True)
    (folder / "r0-00000.mkv").write_bytes(b"a piece")
    dest = Prefetcher(ScratchManager(_tool_scratch(settings), 1), RecordingReporter()).dest_for(src)
    scratch.copy_with_progress(src, dest, RecordingReporter())
    fakes = _fakes()
    _run(settings, state, fakes)
    assert _status(state, src).status is Status.COMPLETED
    assert "copy" not in fakes.names()
    assert _scratch_files(settings) == []


def test_a_row_without_its_file_does_not_keep_a_paused_film_from_being_delivered(
    settings: Settings, state: State
) -> None:
    """A crash right after the row was written: neither the file nor its .part is there."""
    src = _film(settings, state)
    _run(settings, state, _fakes())
    (settings.completed_dir / "a.mkv").unlink()
    state.set_status(src, Status.PAUSED, "100% encoded")
    assert _run(settings, state, _fakes()).completed == 1
    assert (settings.completed_dir / "a.mkv").is_file()
    assert len(read_manifest(settings.completed_dir / "manifest.csv")) == 1


def test_a_paused_film_keeps_its_place_in_the_completed_folder(
    settings: Settings, state: State
) -> None:
    """Two films that would become the same file: neither may be delivered over the other."""
    paused = _film(settings, state, "a.mkv", est=900)
    _stop(settings, state)
    other = _film(settings, state, "a.avi", est=1)
    assert _run(settings, state, _fakes(), only=other).completed == 0
    assert _status(state, other).status is Status.FLAGGED
    assert "collides" in _status(state, other).note
    assert _status(state, paused).status is Status.PAUSED


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows thing")
def test_cleaning_up_does_not_follow_a_junction(
    settings: Settings, state: State, tmp_path: Path
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    folder = runner_module._work_folder(settings, _status(state, src))
    shutil.rmtree(folder)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "precious.txt").write_bytes(b"not ours")
    link_folder(folder, elsewhere)
    _run(settings, state, _fakes(), only=_film(settings, state, "b.mkv"))
    assert (elsewhere / "precious.txt").is_file()


# --- a problem that is not the film's ----------------------------------------------------------


def test_a_full_scratch_does_not_cost_the_finished_pieces(tmp_path: Path) -> None:
    settings = _settings(tmp_path, scratch_cap_bytes=2900)  # no room for the output
    with _open_state(settings) as state:
        src = _film(settings, state)
        summary = _run(settings, state, _fakes())
        assert summary.stop_reason == "scratch full"
        paused = _status(state, src)
        assert paused.status is Status.PAUSED
        assert paused.note.startswith("100% encoded, scratch full")
        assert CHECKPOINT in _kept(settings)


def test_a_film_that_never_fits_into_scratch_does_not_keep_the_others_waiting(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, scratch_cap_bytes=2900)
    with _open_state(settings) as state:
        src = _film(settings, state, est=900)
        _run(settings, state, _fakes())
        small = _source(settings, "b.mkv", size=300)
        _plan(state, small, est=1)
        _run(settings, state, _fakes())  # no further than before
        assert _status(state, src).note.startswith("100% encoded, scratch full")
        assert (_status(state, src).status, _status(state, src).attempts) == (Status.RETRY, 0)
        last = _fakes()
        _run(settings, state, last)
        assert _status(state, small).status is Status.COMPLETED
        assert [c[1].name for c in last.calls if c[0] == "copy"][:1] == ["b.mkv"]
        assert CHECKPOINT in _kept(settings)  # nothing of the encode is lost


def test_the_copy_of_the_next_film_makes_room_for_the_current_one(tmp_path: Path) -> None:
    settings = _settings(tmp_path, scratch_cap_bytes=3999)  # one film needs 3000
    with _open_state(settings) as state:
        _film(settings, state, "a.mkv", est=900)
        _film(settings, state, "b.mkv", est=100)
        summary = _run(settings, state, _fakes())
        assert (summary.completed, summary.stop_reason) == (2, "")


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (OSError("the network path was not found"), "library unreachable"),
        (ToolNotFound("mkvmerge"), "tool not found: mkvmerge"),
    ],
)
def test_a_problem_that_ends_the_run_does_not_cost_the_pieces(
    settings: Settings,
    state: State,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    reason: str,
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    fakes = _fakes()

    def fail(_p: Path) -> BaseException:
        monkeypatch.setattr(runner_module._Runner, "_library_reachable", lambda _self: False)
        return error

    fakes.fail["copy"] = fail
    assert reason in _run(settings, state, fakes).stop_reason
    monkeypatch.undo()
    monkeypatch.setattr(pieces, "PIECE_S", 20)
    paused = _status(state, src)
    assert (paused.status, paused.attempts) == (Status.PAUSED, 0)
    assert CHECKPOINT in _kept(settings)


@pytest.mark.parametrize("stage", ["copy", "mux"])
def test_a_passing_read_error_costs_an_attempt_but_not_the_pieces(
    settings: Settings, state: State, stage: str
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    fakes = _fakes()
    fakes.fail[stage] = lambda _p: OSError("the network name is no longer available")
    for attempt in (1, 2):
        assert _run(settings, state, fakes).retry == 0
        paused = _status(state, src)
        assert (paused.status, paused.attempts) == (Status.PAUSED, attempt)
        assert "I/O error" in paused.note
        assert CHECKPOINT in _kept(settings)
    _run(settings, state, fakes)
    assert _status(state, src).status is Status.FLAGGED  # it cannot go on for ever
    assert _scratch_files(settings) == []


def test_a_paused_film_that_cannot_be_delivered_any_more_leaves_nothing(
    settings: Settings, state: State
) -> None:
    src = _film(settings, state)
    _stop(settings, state)
    settings.completed_dir.mkdir(parents=True, exist_ok=True)
    (settings.completed_dir / "a.mkv").write_bytes(b"somebody put this here")
    _run(settings, state, _fakes())
    assert _status(state, src).status is Status.FLAGGED
    assert _scratch_files(settings) == []


def test_a_manifest_that_cannot_be_written_does_not_cost_the_encode(
    settings: Settings, state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _film(settings, state)

    def locked(*_args: Any) -> None:
        raise PermissionError("open in a spreadsheet")

    with monkeypatch.context() as patched:
        patched.setattr(runner_module, "write_manifest", locked)
        assert "manifest not writable" in _run(settings, state, _fakes()).stop_reason
    assert _status(state, src).status is Status.PAUSED
    again = _fakes()
    assert _run(settings, state, again).completed == 1
    assert next(c for c in again.calls if c[0] == "encode_pieces")[2].encoded


def test_a_tool_that_fails_costs_the_pieces_only_when_it_fails_again(
    settings: Settings, state: State
) -> None:
    """It may have been the disk or the memory; or it is the pieces that it cannot cope with."""
    src = _film(settings, state)
    fakes = _fakes()
    fakes.fail["encode_pieces"] = lambda _p: ToolFailed(3, "ffmpeg", None)
    _run(settings, state, fakes)
    once = _status(state, src)
    assert (once.status, once.attempts) == (Status.PAUSED, 1)
    assert once.note.startswith("40% encoded, tool failed with exit code 3")
    assert CHECKPOINT in _kept(settings)
    _run(settings, state, fakes)
    twice = _status(state, src)
    assert (twice.status, twice.attempts) == (Status.RETRY, 2)
    assert _besides_copies(settings) == []
    _run(settings, state, fakes)
    assert _status(state, src).status is Status.FLAGGED


def test_a_subtitle_that_got_lost_does_not_cost_the_pieces(
    settings: Settings, state: State
) -> None:
    src = _source(settings, "a.mkv")
    rec = _plan(state, src)
    cache = _found_subtitle(settings, state, rec)
    _stop(settings, state)
    cache.unlink()
    assert _run(settings, state, _fakes()).completed == 0
    assert _status(state, src).status is Status.PAUSED
    assert CHECKPOINT in _kept(settings)
    sub = state.subtitle(rec.path, rec.size, rec.mtime)
    assert sub is not None and sub.status is SubtitleStatus.WANTED


# --- the delivery is never cut -----------------------------------------------------------------


def _during_the_delivery(monkeypatch: pytest.MonkeyPatch, act: Callable[[], None]) -> None:
    def write(path: Path, entries: Any) -> None:
        act()
        write_manifest(path, entries)

    monkeypatch.setattr(runner_module, "write_manifest", write)


def test_ctrl_c_during_the_delivery_waits_until_it_is_done(
    settings: Settings, state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _film(settings, state)
    other = _film(settings, state, "b.mkv", est=1)
    before = signal.getsignal(signal.SIGINT)
    _during_the_delivery(monkeypatch, lambda: signal.raise_signal(signal.SIGINT))
    with pytest.raises(KeyboardInterrupt):
        _run(settings, state, _fakes())
    assert _status(state, src).status is Status.COMPLETED
    assert (settings.completed_dir / "a.mkv").is_file()
    assert len(read_manifest(settings.completed_dir / "manifest.csv")) == 1
    assert _status(state, other).status is Status.PENDING
    assert signal.getsignal(signal.SIGINT) is before


def test_the_stop_time_during_the_delivery_ends_the_run_after_it(
    settings: Settings, state: State, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _film(settings, state)
    other = _film(settings, state, "b.mkv", est=1)
    clock = Clock()

    def time_comes() -> None:
        clock.t += timedelta(hours=2)

    _during_the_delivery(monkeypatch, time_comes)
    summary = _run(settings, state, _fakes(), deadline=START + timedelta(hours=1), clock=clock)
    assert (summary.completed, summary.stopped_by_deadline) == (1, True)
    assert _status(state, src).status is Status.COMPLETED
    assert _status(state, other).status is Status.PENDING


# --- what is stored is only ever used as numbers -----------------------------------------------


def test_a_checkpoint_cannot_name_files_elsewhere(settings: Settings, state: State) -> None:
    _film(settings, state)
    _stop(settings, state)
    (work,) = [p for p in _tool_scratch(settings).iterdir() if p.is_dir()]
    data = json.loads((work / CHECKPOINT).read_text(encoding="utf-8"))
    data["runs"][0]["number"] = f"..{os.sep}..{os.sep}x"
    (work / CHECKPOINT).write_text(json.dumps(data), encoding="utf-8")
    again = _fakes()
    assert _run(settings, state, again).completed == 1
    assert next(c for c in again.calls if c[0] == "encode_pieces")[2].runs == ()
