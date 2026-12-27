"""Two machines that work on one library: a film belongs to the one that took it first, for good."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from test_runner import Fakes, _ack, _Kill, _open_state, _plan, _run, _settings, _source, _status
from video_cleaner import pieces, planning, scratch, shared
from video_cleaner import runner as runner_module
from video_cleaner.config import Settings
from video_cleaner.encode import EncodeError
from video_cleaner.shared import SharedList
from video_cleaner.state import State, Status
from video_cleaner.stopping import StopRequested
from video_cleaner.tools import ToolFailed

FILMS = ("a.mkv", "b.mkv", "c.mkv")  # in the order of the queue


class Machine:
    """A machine with a disk and a database of its own, and the library and the list of all."""

    def __init__(self, tmp_path: Path, name: str) -> None:
        self.name = name
        own = tmp_path / name
        self.settings: Settings = _settings(
            own, library_root=tmp_path / "library", shared_list_dir=tmp_path / "list"
        )
        own.mkdir()
        self.state: State = _open_state(self.settings)
        self.fakes = Fakes()

    def surveys(self) -> None:
        for number, name in enumerate(FILMS):
            _plan(self.state, self.film(name), est=900 - number)
        _ack(self.state)

    def film(self, name: str) -> Path:
        return self.settings.library_root / name

    def runs(self, only: str | None = None) -> runner_module.RunSummary:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(shared, "machine_name", lambda: self.name)
            path = None if only is None else self.film(only)
            return _run(self.settings, self.state, self.fakes, only=path)

    def status(self, name: str) -> Status:
        return _status(self.state, self.film(name)).status

    def copied(self) -> set[str]:
        """The films of which a copy was ever made on this disk (or is there)."""
        there = scratch.tool_scratch(self.settings.scratch_dir)
        kept = {p.name[9:] for p in there.iterdir() if p.suffix == ".mkv"}
        seen = {c[1].name[9:] for c in self.fakes.calls if c[0] == "probe" and c[1].parent == there}
        return kept | seen | {c[1].name for c in self.fakes.calls if c[0] == "copy"}

    def entries(self) -> dict[str, tuple[str, bool]]:
        folder = self.settings.shared_list_dir
        assert folder is not None
        found = SharedList(folder, "0" * 32, "nobody").entries().values()
        return {entry.film: (entry.machine, entry.finished) for entry in found}


@pytest.fixture(autouse=True)
def _short_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pieces, "PIECE_S", 20)


@pytest.fixture
def machines(tmp_path: Path) -> Iterator[tuple[Machine, Machine]]:
    (tmp_path / "list").mkdir()
    shared.mark(tmp_path / "list")
    desktop, laptop = Machine(tmp_path, "DESKTOP"), Machine(tmp_path, "LAPTOP")
    for name in FILMS:
        _source(desktop.settings, name)
    for machine in (desktop, laptop):
        machine.surveys()
    yield desktop, laptop
    for machine in (desktop, laptop):
        machine.state.close()


def _stop(path: Path) -> BaseException:
    return StopRequested()


def test_a_film_is_only_done_once(machines: tuple[Machine, Machine]) -> None:
    desktop, laptop = machines
    assert desktop.runs(only="a.mkv").completed == 1
    summary = laptop.runs()
    assert (summary.completed, summary.left_to_others) == (2, 1)
    assert laptop.copied() == {"b.mkv", "c.mkv"}
    assert laptop.status("a.mkv") is Status.PENDING
    summary = desktop.runs()
    assert (summary.completed, summary.left_to_others) == (0, 2)
    assert desktop.copied() == {"a.mkv"}
    assert desktop.entries() == {
        "a.mkv": ("DESKTOP", True),
        "b.mkv": ("LAPTOP", True),
        "c.mkv": ("LAPTOP", True),
    }


def test_a_stopped_film_stays_with_its_machine(machines: tuple[Machine, Machine]) -> None:
    desktop, laptop = machines
    desktop.fakes.pieces = True
    desktop.fakes.fail["encode_pieces"] = _stop
    assert desktop.runs(only="a.mkv").stopped_by_deadline
    assert desktop.status("a.mkv") is Status.PAUSED

    laptop.runs()
    assert "a.mkv" not in laptop.copied()
    assert [laptop.status(name) for name in FILMS] == [
        Status.PENDING,
        Status.COMPLETED,
        Status.COMPLETED,
    ]

    del desktop.fakes.fail["encode_pieces"]
    assert desktop.runs().completed == 1
    assert desktop.status("a.mkv") is Status.COMPLETED


def test_a_film_that_was_copied_ahead_stays_too(machines: tuple[Machine, Machine]) -> None:
    desktop, laptop = machines
    held: list[dict[str, tuple[str, bool]]] = []

    def stop(path: Path) -> BaseException:
        held.append(desktop.entries())
        return StopRequested()

    desktop.fakes.fail["search_crf"] = stop
    desktop.runs()
    assert held == [{"a.mkv": ("DESKTOP", False), "b.mkv": ("DESKTOP", False)}]
    laptop.runs()
    assert laptop.copied() == {"c.mkv"}


def test_a_film_is_taken_before_it_is_copied(machines: tuple[Machine, Machine]) -> None:
    desktop, _ = machines
    held: list[set[str]] = []

    def look(path: Path) -> None:
        held.append(set(desktop.entries()))

    desktop.fakes.fail["copy"] = look
    desktop.runs(only="a.mkv")
    assert held == [{"a.mkv"}]


def test_a_crash_does_not_free_a_film(machines: tuple[Machine, Machine]) -> None:
    desktop, laptop = machines
    desktop.fakes.fail["search_crf"] = lambda path: _Kill()
    with pytest.raises(_Kill):
        desktop.runs(only="a.mkv")
    laptop.runs()
    assert "a.mkv" not in laptop.copied()
    del desktop.fakes.fail["search_crf"]
    assert desktop.runs().completed == 1


@pytest.mark.parametrize(
    ("failure", "status", "finished"),
    [
        (ToolFailed(1, "ffmpeg", None), Status.RETRY, False),
        (EncodeError("bad"), Status.FLAGGED, True),
    ],
)
def test_a_film_that_failed_stays_with_its_machine(
    machines: tuple[Machine, Machine], failure: Exception, status: Status, finished: bool
) -> None:
    desktop, laptop = machines
    desktop.fakes.fail["search_crf"] = lambda path: failure
    desktop.runs(only="a.mkv")
    assert desktop.status("a.mkv") is status
    assert desktop.entries() == {"a.mkv": ("DESKTOP", finished)}
    laptop.runs()
    assert "a.mkv" not in laptop.copied()


def test_a_film_that_changed_is_free_as_another_version(
    machines: tuple[Machine, Machine],
) -> None:
    desktop, laptop = machines

    def change(src: Path) -> None:
        src.write_bytes(b"y" * 1234)

    desktop.fakes.after_copy = change
    desktop.runs(only="a.mkv")
    assert desktop.entries() == {"a.mkv": ("DESKTOP", True)}  # nothing is left of that version
    laptop.surveys()
    assert laptop.runs(only="a.mkv").completed == 1


# --- the list cannot be reached ------------------------------------------------------------


def _gone(machine: Machine) -> Path:
    folder = machine.settings.shared_list_dir
    assert folder is not None
    return folder.rename(folder.with_name("gone"))


def test_nothing_starts_without_the_list(machines: tuple[Machine, Machine]) -> None:
    desktop, _ = machines
    _gone(desktop)
    summary = desktop.runs()
    assert "shared list" in summary.stop_reason
    assert desktop.copied() == set()


def test_the_film_in_progress_is_finished_without_the_list(
    machines: tuple[Machine, Machine],
) -> None:
    desktop, _ = machines
    away: list[Path] = []

    def lose(src: Path) -> None:  # between the copy and the prefetch of the next film
        away.append(_gone(desktop))

    desktop.fakes.after_copy = lose
    summary = desktop.runs()
    assert summary.completed == 1 and "shared list" in summary.stop_reason
    assert [desktop.status(name) for name in FILMS] == [
        Status.COMPLETED,
        Status.PENDING,
        Status.PENDING,
    ]
    assert desktop.copied() == {"a.mkv"}

    away[0].rename(away[0].with_name("list"))
    desktop.fakes.after_copy = None
    assert desktop.entries() == {"a.mkv": ("DESKTOP", False)}
    desktop.runs(only="b.mkv")
    assert desktop.entries()["a.mkv"] == ("DESKTOP", True)


# --- both had begun it before they shared --------------------------------------------------


def test_a_copy_of_a_film_that_is_not_ours_is_removed(
    machines: tuple[Machine, Machine], caplog: pytest.LogCaptureFixture
) -> None:
    desktop, laptop = machines
    alone = dataclasses.replace(desktop.settings, shared_list_dir=None)
    desktop.fakes.fail["search_crf"] = _stop
    _run(alone, desktop.state, desktop.fakes, only=desktop.film("a.mkv"))
    assert desktop.status("a.mkv") is Status.PAUSED
    assert "a.mkv" in desktop.copied()
    laptop.runs(only="a.mkv")

    del desktop.fakes.fail["search_crf"]
    desktop.fakes.calls.clear()
    with caplog.at_level(logging.WARNING):
        desktop.runs(only="b.mkv")
    assert desktop.copied() == {"b.mkv"}
    assert "a.mkv" in caplog.text and "LAPTOP" in caplog.text


def test_a_machine_alone_needs_no_list(machines: tuple[Machine, Machine]) -> None:
    desktop, _ = machines
    alone = dataclasses.replace(desktop.settings, shared_list_dir=None)
    summary = _run(alone, desktop.state, desktop.fakes)
    assert (summary.completed, summary.left_to_others) == (3, 0)
    assert desktop.entries() == {}


# --- what is said --------------------------------------------------------------------------


def test_the_queue_line_leaves_out_what_others_have(machines: tuple[Machine, Machine]) -> None:
    desktop, laptop = machines
    desktop.runs(only="a.mkv")
    keys = shared.taken_elsewhere(laptop.settings, laptop.state)
    line = planning.queue_line(laptop.state, keys)
    assert line == "Queue: 2 files left; next: b.mkv; 1 file left to other machines"
    laptop.runs()
    keys = shared.taken_elsewhere(desktop.settings, desktop.state)
    line = planning.queue_line(desktop.state, keys)
    assert line == "Queue: empty; 2 files left to other machines"


def test_a_film_with_another_machine_is_not_waiting_here(
    machines: tuple[Machine, Machine],
) -> None:
    desktop, laptop = machines
    desktop.runs(only="a.mkv")
    rec = _status(laptop.state, laptop.film("a.mkv"))
    laptop.state.ensure_wanted(rec.path, rec.size, rec.mtime, english_audio=True)
    summary = laptop.runs()
    assert (summary.waiting_on_subtitles, summary.left_to_others) == (0, 1)


def test_run_says_how_many_are_left_to_others(capsys: pytest.CaptureFixture[str]) -> None:
    from video_cleaner.cli import _print_run_summary

    show: Callable[[runner_module.RunSummary], None] = _print_run_summary
    base = runner_module.RunSummary(1, 0, 0, 0, 0, stopped_by_deadline=False)
    show(base)
    assert "other machines" not in capsys.readouterr().out
    show(dataclasses.replace(base, left_to_others=2))
    assert "2 files are left to other machines" in capsys.readouterr().out
