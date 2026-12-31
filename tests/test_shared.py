"""The shared list: which machine has taken which film. Machines are state databases here, and the
folder on the network is one below ``tmp_path``."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from helpers import make_info
from video_cleaner import moving, pieces, planning, scratch, shared
from video_cleaner.cli import app
from video_cleaner.config import ConfigError, Settings, add_setting, load_settings
from video_cleaner.doctor import run_doctor
from video_cleaner.instancelock import instance_lock, lock_path_for
from video_cleaner.runner import RunRefused, refuse_outputs_in_library
from video_cleaner.shared import SharedList, SharedListError
from video_cleaner.start import StartFailed, _check_folders
from video_cleaner.state import FileRecord, State, Status

FILMS = ("Big.mkv", "Half.mkv", "Again.mkv", "Done.mkv", "Copied.mkv", "Fine.mkv")


def _film(name: str, size: int = 100, folder: str = "/library") -> FileRecord:
    return FileRecord(Path(folder, name), size, 1.0, Status.PENDING, "encode", ("why",), 5, (), "")


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    path = tmp_path / "nas" / "list"
    path.mkdir(parents=True)
    shared.mark(path)
    return path


@pytest.fixture
def desktop(folder: Path) -> SharedList:
    return SharedList(folder, "d" * 32, "DESKTOP")


@pytest.fixture
def laptop(folder: Path) -> SharedList:
    return SharedList(folder, "1" * 32, "LAPTOP")


# --- one film, one machine -----------------------------------------------------------------


def test_the_first_machine_keeps_the_film(desktop: SharedList, laptop: SharedList) -> None:
    assert desktop.take(_film("A.mkv")).mine
    lost = laptop.take(_film("A.mkv"))
    assert not lost.mine and lost.machine == "DESKTOP"
    assert desktop.take(_film("A.mkv")).mine  # as after a stop, a crash or a restart
    assert laptop.take(_film("B.mkv")).mine


def test_the_library_may_have_another_path_on_each_machine(
    desktop: SharedList, laptop: SharedList
) -> None:
    assert desktop.take(_film("Film (2001).mkv", folder="W:/movies/More")).mine
    assert not laptop.take(_film("film (2001).MKV", folder="//nas/media/movies/More")).mine


def test_another_version_of_a_film_is_another_film(desktop: SharedList, laptop: SharedList) -> None:
    assert desktop.take(_film("A.mkv", 100)).mine
    assert laptop.take(_film("A.mkv", 101)).mine


def test_only_one_of_many_gets_a_film(folder: Path) -> None:
    lists = [SharedList(folder, f"{n:032x}", f"PC{n}") for n in range(8)]
    films = [_film(f"{n}.mkv") for n in range(25)]
    got: list[tuple[str, int]] = []
    together = threading.Barrier(len(lists))

    def work(number: int) -> None:
        together.wait()
        for film in films:
            if lists[number].take(film).mine:
                got.append((film.path.name, number))

    threads = [threading.Thread(target=work, args=(n,)) for n in range(len(lists))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(name for name, _ in got) == sorted(film.path.name for film in films)


def test_a_finished_film_stays_taken(desktop: SharedList, laptop: SharedList) -> None:
    desktop.take(_film("A.mkv"))
    desktop.finish(_film("A.mkv"))
    assert not laptop.take(_film("A.mkv")).mine
    assert [entry.finished for entry in laptop.entries().values()] == [True]
    assert not desktop.take(_film("A.mkv")).finished  # queued again: it is being worked on


def test_finishing_does_not_need_the_entry(desktop: SharedList, laptop: SharedList) -> None:
    desktop.finish(_film("A.mkv"))
    assert not laptop.take(_film("A.mkv")).mine


def test_finishing_leaves_the_entry_of_another_machine(
    desktop: SharedList, laptop: SharedList
) -> None:
    laptop.take(_film("A.mkv"))
    desktop.finish(_film("A.mkv"))
    (entry,) = desktop.entries().values()
    assert (entry.machine, entry.finished) == ("LAPTOP", False)


@pytest.mark.parametrize(
    "data",
    [b"", b"{", b"[]", b'{"machine": 1}', b"\xff\xfe", b"x" * 100_000],
    ids=lambda data: f"{len(data)} bytes",
)
def test_an_entry_that_cannot_be_read_belongs_to_somebody(
    desktop: SharedList, laptop: SharedList, data: bytes
) -> None:
    path = desktop.take(_film("A.mkv")).path
    path.write_bytes(data)
    for machine in (desktop, laptop):
        entry = machine.take(_film("A.mkv"))
        assert (entry.mine, entry.machine) == (False, "")
    assert path.read_bytes() == data


def test_an_entry_that_could_not_be_written_is_taken_back(
    desktop: SharedList, laptop: SharedList, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(fd: int) -> None:
        raise OSError("the network is gone")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fails)
        with pytest.raises(SharedListError, match="the network is gone"):
            desktop.take(_film("A.mkv"))
    assert laptop.take(_film("A.mkv")).mine


def test_a_folder_that_went_away_is_an_error(desktop: SharedList, folder: Path) -> None:
    folder.rename(folder.with_name("gone"))
    for action in (desktop.take, desktop.finish):
        with pytest.raises(SharedListError):
            action(_film("A.mkv"))
    with pytest.raises(SharedListError):
        desktop.entries()


def test_other_files_in_the_folder_are_not_entries(desktop: SharedList, folder: Path) -> None:
    (folder / "notes.json").write_text("{}", encoding="utf-8")
    (folder / ("a" * 32 + ".json.tmp")).write_text("{}", encoding="utf-8")
    assert desktop.entries() == {}


# --- giving films back ---------------------------------------------------------------------


def test_a_release_frees_what_is_not_finished(desktop: SharedList, laptop: SharedList) -> None:
    for name in ("A.mkv", "B.mkv"):
        laptop.take(_film(name))
    laptop.finish(_film("B.mkv"))
    desktop.take(_film("C.mkv"))
    assert [entry.film for entry in desktop.release("laptop")] == ["A.mkv"]
    assert desktop.take(_film("A.mkv")).mine
    assert not desktop.take(_film("B.mkv")).mine
    assert not laptop.take(_film("C.mkv")).mine


def test_a_machine_cannot_release_its_own_films(desktop: SharedList, laptop: SharedList) -> None:
    desktop.take(_film("A.mkv"))
    with pytest.raises(SharedListError, match="no other machine named DESKTOP"):
        desktop.release("DESKTOP")
    assert not laptop.take(_film("A.mkv")).mine


def test_a_release_of_an_unknown_machine_names_the_known_ones(
    desktop: SharedList, laptop: SharedList
) -> None:
    laptop.take(_film("A.mkv"))
    with pytest.raises(SharedListError, match=r"LAPTOPP.*LAPTOP"):
        desktop.release("LAPTOPP")
    assert not desktop.take(_film("A.mkv")).mine


# --- a machine with work of its own --------------------------------------------------------


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """A machine that has worked alone so far."""
    home = tmp_path / "home" / "video-cleaner"
    home.mkdir(parents=True)
    (home / "config.toml").write_text(
        f"# my settings\nlibrary_root = '{tmp_path / 'library'}'\n"
        f"scratch_dir = '{tmp_path / 'scratch'}'\ncompleted_dir = '{tmp_path / 'completed'}'",
        encoding="utf-8",
    )
    (tmp_path / "nas").mkdir(exist_ok=True)
    result = _load(tmp_path)
    with State.open(result.state_db) as state:
        for number, name in enumerate(FILMS, start=1):
            path = result.library_root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"x" * number)
            info = make_info(path, number, path.stat().st_mtime)
            decision = "leave_alone" if name == "Fine.mkv" else "encode"
            state.upsert_file(info, decision=decision, reasons=["why"], est_saving_bytes=number)
        library = result.library_root
        state.set_status(library / "Half.mkv", Status.PAUSED, "49% encoded")
        state.set_status(library / "Again.mkv", Status.RETRY, "tool failed")
        state.set_status(library / "Done.mkv", Status.COMPLETED)
        planning.accept_plan(state, planning.build_plan(state))
    _keep_copy(result, "Copied.mkv")
    return result


def _load(tmp_path: Path) -> Settings:
    return load_settings(None, {"LOCALAPPDATA": str(tmp_path / "home")})


def _keep_copy(settings: Settings, name: str) -> Path:
    root = scratch.prepare_tool_scratch(settings.scratch_dir)
    source = settings.library_root / name
    dest = scratch.copy_path(root, source)

    class Quiet:
        def __getattr__(self, name: str) -> Callable[..., None]:
            return lambda *args, **kw: None

    scratch.copy_with_progress(source, dest, Quiet())
    assert scratch.is_kept_copy(dest)
    return dest


def _config_file(tmp_path: Path) -> Path:
    return tmp_path / "home" / "video-cleaner" / "config.toml"


def _share(tmp_path: Path, settings: Settings, folder: Path) -> shared.Sharing:
    return shared.set_up(settings, folder, _config_file(tmp_path))


def test_sharing_takes_what_was_begun_here(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shared, "machine_name", lambda: "DESKTOP")
    folder = tmp_path / "nas" / "list"
    done = _share(tmp_path, settings, folder)
    assert (done.name, done.taken, done.finished, done.lost) == ("DESKTOP", 3, 1, ())
    entries = SharedList(folder, "1" * 32, "LAPTOP").entries().values()
    assert {entry.film: entry.finished for entry in entries} == {
        "Half.mkv": False,
        "Copied.mkv": False,  # its copy is on this disk already
        "Done.mkv": True,
    }
    assert {entry.machine for entry in entries} == {"DESKTOP"}


def test_sharing_only_adds_its_line_to_the_config(tmp_path: Path, settings: Settings) -> None:
    before = _config_file(tmp_path).read_text(encoding="utf-8")
    folder = tmp_path / "nas" / "list"
    _share(tmp_path, settings, folder)
    after = _config_file(tmp_path).read_text(encoding="utf-8")
    assert after == f"{before}\nshared_list_dir = '{folder}'\n"
    now = _load(tmp_path)
    assert now == replace(settings, shared_list_dir=folder)
    assert _share(tmp_path, now, folder).taken == 3  # again: nothing changes
    assert _config_file(tmp_path).read_text(encoding="utf-8") == after


def test_sharing_says_what_another_machine_took_before(tmp_path: Path, settings: Settings) -> None:
    folder = tmp_path / "nas" / "list"
    folder.mkdir()
    shared.mark(folder)
    SharedList(folder, "1" * 32, "LAPTOP").take(_film("Half.mkv", 2))
    done = _share(tmp_path, settings, folder)
    assert [(rec.path.name, entry.machine) for rec, entry in done.lost] == [("Half.mkv", "LAPTOP")]
    assert done.taken == 2


def test_a_machine_without_work_can_share(tmp_path: Path, settings: Settings) -> None:
    settings.state_db.unlink()
    assert _share(tmp_path, settings, tmp_path / "nas" / "list").taken == 0
    assert not settings.state_db.exists()  # `import` would refuse to replace it


def _not_shared(tmp_path: Path, settings: Settings, folder: Path, match: str) -> None:
    before = _config_file(tmp_path).read_bytes()
    with pytest.raises(SharedListError, match=match):
        _share(tmp_path, settings, folder)
    assert _config_file(tmp_path).read_bytes() == before


def test_the_shared_list_stays_out_of_the_library(tmp_path: Path, settings: Settings) -> None:
    _not_shared(tmp_path, settings, settings.library_root / "list", "under the library")
    _not_shared(tmp_path, settings, tmp_path, "library root .* is inside")
    assert not (settings.library_root / "list").exists()


def test_a_folder_with_other_things_is_not_used(tmp_path: Path, settings: Settings) -> None:
    folder = tmp_path / "nas" / "photos"
    folder.mkdir()
    (folder / "me.jpg").write_bytes(b"x")
    _not_shared(tmp_path, settings, folder, "other things")
    assert [p.name for p in folder.iterdir()] == ["me.jpg"]


def test_a_folder_that_cannot_be_made(tmp_path: Path, settings: Settings) -> None:
    _not_shared(tmp_path, settings, tmp_path / "typo" / "list", "typo")


def test_no_sharing_during_a_run(tmp_path: Path, settings: Settings) -> None:
    with instance_lock(lock_path_for(settings.state_db)):
        _not_shared(tmp_path, settings, tmp_path / "nas" / "list", "is active")


def test_a_second_list_is_refused(tmp_path: Path, settings: Settings) -> None:
    _share(tmp_path, settings, tmp_path / "nas" / "list")
    _not_shared(tmp_path, _load(tmp_path), tmp_path / "nas" / "other", "shares its list already")


# --- the setting ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("a = 1\n", "a = 1\nb = 'x'\n"),
        ("a = 1", "a = 1\nb = 'x'\n"),
        ("a = 1\r\n", "a = 1\r\nb = 'x'\r\n"),
        ("", "b = 'x'\n"),
        (None, "b = 'x'\n"),
    ],
)
def test_a_setting_is_added_at_the_end(tmp_path: Path, before: str | None, after: str) -> None:
    path = tmp_path / "config.toml"
    if before is not None:
        path.write_bytes(before.encode())
    add_setting(path, "b", "x")
    assert path.read_bytes().decode() == after


@pytest.mark.parametrize("text", ["b = 1\n", "a = [\n", "[table]\nx = 1\n"])
def test_a_setting_that_cannot_be_added(tmp_path: Path, text: str) -> None:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError):
        add_setting(path, "b", "x")
    assert path.read_text(encoding="utf-8") == text


# --- the identity of a machine -------------------------------------------------------------


def test_a_machine_keeps_its_identity(tmp_path: Path) -> None:
    with State.open(tmp_path / "a.db") as state:
        first = state.machine_id()
        assert state.machine_id() == first
    with State.open(tmp_path / "a.db") as state:
        assert state.machine_id() == first
    with State.open(tmp_path / "b.db") as state:
        assert state.machine_id() != first


# --- moving to another machine -------------------------------------------------------------


def _moved(tmp_path: Path, settings: Settings) -> tuple[Settings, moving.Exported]:
    bundle = tmp_path / "nas" / "move.zip"
    exported = moving.export_state(settings, bundle)
    env = {"LOCALAPPDATA": str(tmp_path / "laptop")}
    moving.import_state(bundle, tmp_path / "laptop-films", env=env)
    return load_settings(None, env), exported


def _taken_by_sharing(tmp_path: Path, settings: Settings) -> set[str]:
    folder = tmp_path / "nas" / "list"
    _share(tmp_path, settings, folder)
    return {entry.film for entry in SharedList(folder, "1" * 32, "LAPTOP").entries().values()}


def _save_pieces(settings: Settings, name: str) -> None:
    """A checkpoint of encoded pieces for the film *name*, as a stopped run leaves it."""
    with State.open(settings.state_db) as state:
        (rec,) = [rec for rec in state.records() if rec.path.name == name]
    root = scratch.prepare_tool_scratch(settings.scratch_dir)
    folder = scratch.work_folder(root, rec.path, rec.size, rec.mtime) / scratch.PIECES_FOLDER
    folder.mkdir(parents=True)
    key = pieces.Key(((rec.size, rec.mtime),), "slow", 95.0, 16, 24, "ffmpeg")
    pieces.save(folder, pieces.Checkpoint(key, 20, 0.5, 100.0, encoded=True))


def test_a_film_to_be_tried_again_is_taken_if_its_copy_is_here(
    tmp_path: Path, settings: Settings
) -> None:
    _keep_copy(settings, "Again.mkv")
    assert "Again.mkv" in _taken_by_sharing(tmp_path, settings)


def test_a_film_to_be_tried_again_is_taken_if_encoded_pieces_are_here(
    tmp_path: Path, settings: Settings
) -> None:
    _save_pieces(settings, "Again.mkv")
    assert "Again.mkv" in _taken_by_sharing(tmp_path, settings)


@pytest.mark.parametrize("status", [Status.COPYING, Status.ENCODING, Status.VERIFYING])
def test_what_a_killed_run_left_with_nothing_kept_is_not_taken(
    tmp_path: Path, settings: Settings, status: Status
) -> None:
    with State.open(settings.state_db) as state:
        state.set_status(settings.library_root / "Again.mkv", status)
    assert "Again.mkv" not in _taken_by_sharing(tmp_path, settings)


def test_a_claim_already_held_stays_when_nothing_is_kept(
    tmp_path: Path, settings: Settings
) -> None:
    folder = tmp_path / "nas" / "list"
    _keep_copy(settings, "Again.mkv")
    _share(tmp_path, settings, folder)
    with State.open(settings.state_db) as state:
        desktop = shared.open_list(_load(tmp_path), state)
        assert desktop is not None
        adopted = desktop.adopt(state, lambda rec: False)
    assert adopted.taken == 3  # Half, Again and Done: held before, so still this machine's
    assert "Again.mkv" in {entry.film for entry in desktop.entries().values()}


def test_the_other_machine_shares_the_list_after_an_import(
    tmp_path: Path, settings: Settings
) -> None:
    folder = tmp_path / "nas" / "list"
    _share(tmp_path, settings, folder)
    there, exported = _moved(tmp_path, _load(tmp_path))
    assert exported.shared
    assert there.shared_list_dir == folder
    with State.open(settings.state_db) as state, State.open(there.state_db) as new_state:
        assert new_state.machine_id() != state.machine_id()
        laptop = shared.open_list(there, new_state)
        assert laptop is not None
        taken = {rec.path.name for rec in new_state.records() if not laptop.take(rec).mine}
    assert taken == {"Half.mkv", "Copied.mkv", "Done.mkv"}


def test_an_export_without_a_shared_list_says_so(tmp_path: Path, settings: Settings) -> None:
    there, exported = _moved(tmp_path, settings)
    assert not exported.shared
    assert there.shared_list_dir is None


def test_an_import_needs_the_shared_list(tmp_path: Path, settings: Settings) -> None:
    folder = tmp_path / "nas" / "list"
    _share(tmp_path, settings, folder)
    moving.export_state(_load(tmp_path), tmp_path / "nas" / "move.zip")
    folder.rename(folder.with_name("gone"))
    env = {"LOCALAPPDATA": str(tmp_path / "laptop")}
    with pytest.raises(moving.MoveError, match="shared list"):
        moving.import_state(tmp_path / "nas" / "move.zip", tmp_path / "films", env=env)
    assert not (tmp_path / "laptop").exists()


# --- checks before a run -------------------------------------------------------------------


def test_a_folder_that_is_not_the_list_stops_everything_early(
    tmp_path: Path, settings: Settings
) -> None:
    empty = tmp_path / "nas" / "empty"  # as when another share is mounted there
    empty.mkdir()
    wrong = replace(settings, shared_list_dir=empty)
    with pytest.raises(StartFailed, match="shared list"):
        _check_folders(wrong)
    with State.open(settings.state_db) as state, pytest.raises(SharedListError):
        shared.open_list(wrong, state)
    assert list(empty.iterdir()) == []


def test_doctor_looks_at_the_shared_list(tmp_path: Path, settings: Settings, folder: Path) -> None:
    def check(place: Path | None) -> list[bool]:
        checks = run_doctor(replace(settings, shared_list_dir=place), env={})
        return [c.ok for c in checks if c.name == "shared list"]

    assert check(None) == []
    assert check(folder) == [True]
    assert check(tmp_path / "nas") == [False]


def test_the_list_in_the_library_is_refused(settings: Settings) -> None:
    inside = replace(settings, shared_list_dir=settings.library_root / "list")
    with pytest.raises(RunRefused, match=r"shared list .* under the library"):
        refuse_outputs_in_library(inside)


# --- the commands --------------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    monkeypatch.delenv("VC_SUBTITLE_CACHE_DIR")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "home"))
    monkeypatch.setattr(shared, "machine_name", lambda: "DESKTOP")

    def call(*args: str, code: int = 0) -> str:
        result = CliRunner().invoke(app, list(args))
        text = " ".join(result.output.split())
        assert result.exit_code == code, text
        return text

    return call


def test_share_and_status(cli: Callable[..., str], tmp_path: Path) -> None:
    folder = tmp_path / "nas" / "list"
    text = cli("share", str(folder))
    assert "DESKTOP" in text and "3 films" in text and "1 finished" in text
    laptop = SharedList(folder, "1" * 32, "LAPTOP")
    laptop.take(_film("Big.mkv", 1))
    laptop.take(_film("Other.mkv")).path.write_bytes(b"")
    text = cli("status")
    assert "DESKTOP (this machine): 3 films, 1 finished" in text
    assert "LAPTOP: 1 film, 0 finished" in text
    assert "1 entry cannot be read" in text
    # Half and Copied are this machine's, Again is anybody's; Big is the laptop's.
    assert "Queue: 3 files left; 1 file left to other machines" in text.replace(
        "Paused: Half.mkv (49% encoded); it is carried on with first. ", ""
    )


def test_status_without_the_folder_still_answers(cli: Callable[..., str], tmp_path: Path) -> None:
    cli("share", str(tmp_path / "nas" / "list"))
    (tmp_path / "nas" / "list").rename(tmp_path / "nas" / "gone")
    text = cli("status")
    assert "shared list" in text and "Queue: 4 files left" in text


def test_release_names_the_films(cli: Callable[..., str], tmp_path: Path) -> None:
    folder = tmp_path / "nas" / "list"
    cli("share", str(folder))
    SharedList(folder, "1" * 32, "LAPTOP").take(_film("Big.mkv", 1))
    assert "LAPTOP" in cli("release", "nobody", code=2)
    text = cli("release", "LAPTOP")
    assert "1 film" in text and "Big.mkv" in text
    assert "LAPTOP" not in cli("status")


def test_release_without_a_shared_list(cli: Callable[..., str]) -> None:
    assert "shared list" in cli("release", "LAPTOP", code=2)


def test_a_refused_share_is_exit_code_2(cli: Callable[..., str], tmp_path: Path) -> None:
    assert "library" in cli("share", str(tmp_path / "library"), code=2)


def test_export_warns_without_a_shared_list(cli: Callable[..., str], tmp_path: Path) -> None:
    assert "`share`" in cli("export", str(tmp_path / "nas" / "one.zip"))
    cli("share", str(tmp_path / "nas" / "list"))
    assert "`share`" not in cli("export", str(tmp_path / "nas" / "two.zip"))


def test_nothing_strange_from_the_list_reaches_the_terminal(
    cli: Callable[..., str], tmp_path: Path
) -> None:
    folder = tmp_path / "nas" / "list"
    cli("share", str(folder))
    laptop = SharedList(folder, "1" * 32, "EVIL\u202e")
    path = laptop.take(_film("Big.mkv", 1)).path
    data = json.loads(path.read_bytes())
    path.write_text(json.dumps({**data, "film": "x\u202e"}), encoding="utf-8")
    assert "\u202e" not in cli("status")  # (click takes escape codes out by itself)
    assert "\u202e" not in cli("release", "EVIL\u202e")
