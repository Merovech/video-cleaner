"""Moving the work to another machine: `export` on the old one, `import` on the new one.

Both machines are folders below ``tmp_path``. The library is a third folder, as on a NAS.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

from helpers import make_info
from video_cleaner import moving, planning, survey
from video_cleaner.cli import app
from video_cleaner.config import Settings, load_settings
from video_cleaner.instancelock import instance_lock, lock_path_for, subs_lock_path_for
from video_cleaner.moving import MoveError
from video_cleaner.probe import MediaInfo
from video_cleaner.state import State, Status, SubtitleRecord, SubtitleStatus
from video_cleaner.subtitles.cache import (
    cache_key,
    cache_names,
    cached_result_is_valid,
    reusable_ids,
)
from video_cleaner.tools import Tools

SRT = b"1\n00:00:01,000 --> 00:00:02,000\nHello\n"
FILMS = ("Big.mkv", "Done.mkv", "Half.mkv", "Again.mkv", "Small.mkv", "More/Subbed.mkv")


@dataclass
class Machine:
    """A machine's private folder (LOCALAPPDATA) and its folder for films."""

    home: Path
    data: Path

    @property
    def env(self) -> dict[str, str]:
        return {"LOCALAPPDATA": str(self.home)}

    @property
    def app(self) -> Path:
        return self.home / "video-cleaner"

    def settings(self) -> Settings:
        return load_settings(None, self.env)

    def files(self) -> dict[str, bytes]:
        found = (p for p in self.home.rglob("*") if p.is_file())
        return {p.relative_to(self.home).as_posix(): p.read_bytes() for p in found}


def _probe(path: Path, _tools: Tools | None = None, _reporter: object = None) -> MediaInfo:
    st = path.stat()
    return make_info(path, st.st_size, st.st_mtime)


def _record(
    state: State, path: Path, decision: str, est: int, parts: tuple[Path, ...] = ()
) -> None:
    state.upsert_file(
        _probe(path), decision=decision, reasons=["why"], est_saving_bytes=est, parts=parts
    )


def _config(machine: Machine, library: Path, extra: str = "") -> None:
    machine.app.mkdir(parents=True)
    (machine.app / "config.toml").write_text(
        f"library_root = '{library}'\nscratch_dir = '{machine.data / 'scratch'}'\n"
        f"completed_dir = '{machine.data / 'completed'}'\n{extra}",
        encoding="utf-8",
    )


@pytest.fixture
def library(tmp_path: Path) -> Path:
    root = tmp_path / "nas" / "movies"
    for number, name in enumerate((*FILMS, "Epic pt1.avi", "Epic pt2.avi"), start=1):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * (100 * number))
        os.utime(path, (1_700_000_000 + number, 1_700_000_000 + number))
    return root


@pytest.fixture
def old(tmp_path: Path, library: Path) -> Machine:
    """The machine that did the work so far."""
    machine = Machine(tmp_path / "old" / "home", tmp_path / "old" / "data")
    _config(machine, library, "guard_worst_floor = 85.5\npreset = 'medium'\n")
    settings = machine.settings()
    with State.open(settings.state_db) as state:
        for est, name in enumerate(FILMS):
            _record(state, library / name, "remux" if "Subbed" in name else "encode", 10 - est)
        first, second = library / "Epic pt1.avi", library / "Epic pt2.avi"
        _record(state, first, "encode", 1, (first, second))
        _record(state, second, "leave_alone", 0)
        state.set_status(library / "Done.mkv", Status.COMPLETED, "encode: saved 5 bytes")
        state.set_status(library / "Half.mkv", Status.PAUSED, "49% encoded, stopped")
        state.set_status(library / "Again.mkv", Status.RETRY, "tool failed", count_attempt=True)
        state.set_status(library / "Small.mkv", Status.LEFT_ALONE, "not smaller")
        big = _probe(library / "Big.mkv")
        state.set_cue_density(big.path, big.size, big.mtime, 3, 42.0)
        _found(state, settings, library / "More/Subbed.mkv")
        state.record_calibration_sweep()
        state.approve_calibration(94.0, 23)
        planning.accept_plan(state, planning.build_plan(state))
    return machine


def _found(state: State, settings: Settings, film: Path) -> None:
    """A subtitle that was found for *film*, and a rejected download that is kept."""
    info = _probe(film)
    sub = SubtitleRecord(film, info.size, info.mtime, SubtitleStatus.FOUND, "opensubtitles")
    names = cache_names(settings.subtitle_cache_dir, cache_key(sub), "opensubtitles", "7")
    names.final.parent.mkdir(parents=True, exist_ok=True)
    names.final.write_bytes(SRT)
    cache_names(names.final.parent, cache_key(sub), "opensubtitles", "8").staged.write_bytes(b"no")
    (names.final.parent / f"{cache_key(sub)}-speech.npz").write_bytes(b"big")
    digest = hashlib.sha256(SRT).hexdigest()
    state.set_subtitle(
        replace(sub, cache_path=names.final, sha256=digest, tried_ids=(8,), attempts=2)
    )


@pytest.fixture
def new(tmp_path: Path) -> Machine:
    return Machine(tmp_path / "new" / "home", tmp_path / "new" / "data")


@pytest.fixture
def bundle(old: Machine, tmp_path: Path) -> Path:
    target = tmp_path / "nas" / "move.zip"
    moving.export_state(old.settings(), target)
    return target


def _import(source: Path, machine: Machine, library: Path | None = None) -> moving.Imported:
    return moving.import_state(source, machine.data, library=library, env=machine.env)


def _statuses(machine: Machine) -> dict[str, Status]:
    with State.open(machine.settings().state_db) as state:
        return {rec.path.name: rec.status for rec in state.records()}


def _plan_is_accepted(machine: Machine) -> bool:
    with State.open(machine.settings().state_db) as state:
        return planning.plan_hash(planning.build_plan(state)) == state.plan_acknowledged()


# --- what arrives --------------------------------------------------------------------------


def test_the_plan_and_the_calibration_arrive_accepted(bundle: Path, new: Machine) -> None:
    done = _import(bundle, new)

    assert _plan_is_accepted(new)
    with State.open(new.settings().state_db) as state:
        assert state.calibration() == (94.0, 23)
        assert state.calibration_swept() is not None
    assert (done.films, done.not_there, done.already_here) == (8, (), False)


def test_a_new_survey_changes_nothing_in_the_plan(
    old: Machine, new: Machine, library: Path, tmp_path: Path
) -> None:
    class Silent:
        def __getattr__(self, _name: str) -> Callable[..., None]:
            return lambda *_args, **_kwargs: None

    def accept(machine: Machine) -> str:
        settings = machine.settings()
        with State.open(settings.state_db) as state:
            survey.run_survey(settings, None, state, Silent(), probe_fn=_probe)  # type: ignore[arg-type]
            return planning.accept_plan(state, planning.build_plan(state)).describe()

    with State.open(old.settings().state_db) as state:
        state.requeue(library / "Half.mkv")  # (its decision here is not one the survey makes)
    accept(old)
    moving.export_state(old.settings(), tmp_path / "move.zip")
    _import(tmp_path / "move.zip", new)

    assert accept(new) == "unchanged since it was last accepted"


def test_finished_work_stays_finished_and_the_rest_starts_afresh(
    bundle: Path, new: Machine
) -> None:
    _import(bundle, new)

    assert _statuses(new) == {
        "Big.mkv": Status.PENDING,
        "Done.mkv": Status.COMPLETED,
        "Half.mkv": Status.PENDING,  # what was encoded of it stays on the old machine
        "Again.mkv": Status.RETRY,
        "Small.mkv": Status.LEFT_ALONE,
        "Subbed.mkv": Status.PENDING,
        "Epic pt1.avi": Status.PENDING,
        "Epic pt2.avi": Status.LEFT_ALONE,
    }
    with State.open(new.settings().state_db) as state:
        notes = {rec.path.name: rec.note for rec in state.records()}
    assert notes["Half.mkv"] == ""
    assert notes["Small.mkv"] == "not smaller"


def test_a_film_that_a_crash_left_in_progress_starts_afresh(
    old: Machine, new: Machine, library: Path, tmp_path: Path
) -> None:
    with State.open(old.settings().state_db) as state:
        state.set_status(library / "Big.mkv", Status.ENCODING)
    moving.export_state(old.settings(), tmp_path / "move.zip")

    _import(tmp_path / "move.zip", new)

    assert _statuses(new)["Big.mkv"] is Status.PENDING


def test_the_old_machine_keeps_everything(old: Machine, tmp_path: Path) -> None:
    before = _statuses(old)
    moving.export_state(old.settings(), tmp_path / "move.zip")
    assert _statuses(old) == before
    assert _plan_is_accepted(old)


def test_found_subtitles_can_be_used(bundle: Path, new: Machine, library: Path) -> None:
    done = _import(bundle, new)

    settings = new.settings()
    with State.open(settings.state_db) as state:
        [sub] = state.subtitles_with_status(SubtitleStatus.FOUND)
    assert cached_result_is_valid(sub, settings.subtitle_cache_dir, 1000)
    assert sub.cache_path is not None and sub.cache_path.is_relative_to(new.home)
    assert done.subtitles == 1


def test_settings_arrive_but_not_the_places_of_the_old_machine(
    bundle: Path, new: Machine, library: Path
) -> None:
    _import(bundle, new)

    settings = new.settings()
    assert (settings.guard_worst_floor, settings.preset) == (85.5, "medium")
    assert settings.library_root == library
    assert settings.scratch_dir == new.data / "scratch"
    assert settings.completed_dir == new.data / "completed"
    assert settings.state_db == new.app / "state.db"


def test_a_setting_from_the_environment_arrives_too(
    old: Machine, new: Machine, tmp_path: Path
) -> None:
    settings = load_settings(None, {**old.env, "VC_CRF_MIN": "18"})
    moving.export_state(settings, tmp_path / "move.zip")
    _import(tmp_path / "move.zip", new)
    assert new.settings().crf_min == 18


def test_subtitle_folders_in_the_library_arrive_and_others_are_named(
    old: Machine, new: Machine, library: Path, tmp_path: Path
) -> None:
    (library / "Subtitles").mkdir()
    own = tmp_path / "old" / "subs"
    settings = replace(old.settings(), local_subtitle_dirs=(library / "Subtitles", own))
    exported = moving.export_state(settings, tmp_path / "move.zip")
    _import(tmp_path / "move.zip", new)
    assert new.settings().local_subtitle_dirs == (library / "Subtitles",)
    assert exported.left_out == (own,)


def test_nothing_private_but_the_work_is_in_the_file(old: Machine, tmp_path: Path) -> None:
    (old.app / "credentials.json").write_text('{"password": "hunter2"}', encoding="utf-8")
    (old.app / "logs").mkdir()
    (old.app / "logs" / "run-1.log").write_text("log", encoding="utf-8")
    moving.export_state(old.settings(), tmp_path / "move.zip")

    with zipfile.ZipFile(tmp_path / "move.zip") as archive:
        names = archive.namelist()
        content = b"".join(archive.read(name) for name in names)
    assert {n.split("/")[0] for n in names} == {"move.json", "state.db", "subtitles"}
    assert sum(n.startswith("subtitles/") for n in names) == 2  # no speech data
    assert b"hunter2" not in content


def test_the_calibration_table_arrives(old: Machine, new: Machine, tmp_path: Path) -> None:
    (old.app / "calibration.txt").write_text("CRF 20 ...", encoding="utf-8")
    moving.export_state(old.settings(), tmp_path / "move.zip")
    _import(tmp_path / "move.zip", new)
    assert (new.app / "calibration.txt").read_text(encoding="utf-8") == "CRF 20 ..."


# --- the library under another path --------------------------------------------------------


@pytest.fixture
def elsewhere(bundle: Path, library: Path, tmp_path: Path) -> Path:
    """The library as the new machine sees it; the old path does not exist there."""
    other = tmp_path / "share" / "films"
    other.parent.mkdir()
    shutil.move(library, other)
    return other


def test_every_path_follows_the_library(bundle: Path, new: Machine, elsewhere: Path) -> None:
    _import(bundle, new, elsewhere)

    settings = new.settings()
    assert settings.library_root == elsewhere
    assert _plan_is_accepted(new)
    with State.open(settings.state_db) as state:
        records = state.records()
        assert all(rec.path.is_relative_to(elsewhere) and rec.path.is_file() for rec in records)
        [epic] = [rec for rec in records if rec.parts]
        assert epic.parts == (elsewhere / "Epic pt1.avi", elsewhere / "Epic pt2.avi")
        big = _probe(elsewhere / "Big.mkv")
        assert state.cue_density(big.path, big.size, big.mtime, 3) == 42.0


def test_subtitles_follow_the_library(bundle: Path, new: Machine, elsewhere: Path) -> None:
    """The names in the cache are made from the path of the film."""
    _import(bundle, new, elsewhere)

    settings = new.settings()
    with State.open(settings.state_db) as state:
        [sub] = state.subtitles_with_status(SubtitleStatus.FOUND)
    assert sub.path == elsewhere / "More/Subbed.mkv"
    assert cached_result_is_valid(sub, settings.subtitle_cache_dir, 1000)
    assert sub.cache_path is not None and sub.cache_path.name.startswith(cache_key(sub))
    assert reusable_ids(settings.subtitle_cache_dir, cache_key(sub), "opensubtitles") == {7, 8}


def test_the_share_behind_a_mapped_drive_is_found(
    old: Machine, new: Machine, library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    share = tmp_path / "share"
    monkeypatch.setattr(moving, "_real_path", lambda _path: share)
    moving.export_state(old.settings(), tmp_path / "move.zip")
    shutil.move(library, share)

    _import(tmp_path / "move.zip", new)

    assert new.settings().library_root == share
    assert _plan_is_accepted(new)


def test_changed_and_missing_films_are_reported(bundle: Path, new: Machine, library: Path) -> None:
    (library / "Big.mkv").write_bytes(b"another film")
    (library / "Small.mkv").unlink()
    done = _import(bundle, new)
    assert done.films == 8
    assert done.not_there == (library / "Big.mkv", library / "Small.mkv")


# --- refusals of `export` ------------------------------------------------------------------


def _refused_export(old: Machine, target: Path, match: str) -> None:
    before = sorted(target.parent.iterdir()) if target.parent.is_dir() else None
    with pytest.raises(MoveError, match=match):
        moving.export_state(old.settings(), target)
    assert (sorted(target.parent.iterdir()) if target.parent.is_dir() else None) == before


@pytest.mark.parametrize("lock", [lock_path_for, subs_lock_path_for])
def test_no_export_while_something_runs(
    old: Machine, tmp_path: Path, lock: Callable[[Path], Path]
) -> None:
    with instance_lock(lock(old.settings().state_db)):
        _refused_export(old, tmp_path / "move.zip", "only one may run")


def test_no_export_into_the_library(old: Machine, library: Path) -> None:
    _refused_export(old, library / "move.zip", "library")


def test_an_export_never_overwrites(old: Machine, tmp_path: Path) -> None:
    (tmp_path / "move.zip").write_bytes(b"something else")
    _refused_export(old, tmp_path / "move.zip", "exists")
    assert (tmp_path / "move.zip").read_bytes() == b"something else"


def test_no_export_without_work(old: Machine, tmp_path: Path) -> None:
    old.settings().state_db.unlink()
    _refused_export(old, tmp_path / "move.zip", "no state database")
    assert not old.settings().state_db.exists()


def test_an_export_to_a_missing_folder_says_so(old: Machine, tmp_path: Path) -> None:
    _refused_export(old, tmp_path / "gone" / "move.zip", "gone")


# --- refusals of `import`: nothing is changed ----------------------------------------------


def _refused_import(
    source: Path, machine: Machine, match: str, library: Path | None = None
) -> None:
    before = machine.files()
    with pytest.raises(MoveError, match=match):
        _import(source, machine, library)
    assert machine.files() == before


def test_work_that_is_there_is_never_replaced(bundle: Path, old: Machine) -> None:
    _refused_import(bundle, old, "already has")


def test_the_same_import_again_changes_nothing(bundle: Path, new: Machine, library: Path) -> None:
    _import(bundle, new)
    with State.open(new.settings().state_db) as state:
        state.set_status(library / "Big.mkv", Status.COMPLETED, "done here")
    before = {name: data for name, data in new.files().items() if name.endswith(".toml")}

    again = _import(bundle, new)

    assert again.already_here
    assert _statuses(new)["Big.mkv"] is Status.COMPLETED
    after = {name: data for name, data in new.files().items() if name.endswith(".toml")}
    assert after == before


def test_an_unreachable_library(bundle: Path, new: Machine, elsewhere: Path) -> None:
    _refused_import(bundle, new, "cannot be reached")


def test_an_unreachable_library_that_was_named(bundle: Path, new: Machine, tmp_path: Path) -> None:
    _refused_import(bundle, new, "cannot be reached", tmp_path / "typo")


def test_another_library(bundle: Path, new: Machine, tmp_path: Path) -> None:
    other = tmp_path / "photos"
    other.mkdir()
    _refused_import(bundle, new, "none of the 8 films", other)


def test_a_data_folder_in_the_library(bundle: Path, library: Path, new: Machine) -> None:
    _refused_import(bundle, replace(new, data=library / "work"), "library")


def test_a_missing_file(new: Machine, tmp_path: Path) -> None:
    _refused_import(tmp_path / "typo.zip", new, "typo.zip")


def test_a_file_that_is_no_export(new: Machine, tmp_path: Path) -> None:
    (tmp_path / "x.zip").write_bytes(b"not a zip file")
    _refused_import(tmp_path / "x.zip", new, "not a file made by")
    with zipfile.ZipFile(tmp_path / "y.zip", "w") as archive:
        archive.writestr("holiday.jpg", b"x")
    _refused_import(tmp_path / "y.zip", new, "not a file made by")


def _rewritten(bundle: Path, change: Callable[[dict[str, bytes]], None], rehash: bool) -> Path:
    """*bundle* with its members changed; *rehash*: and the list of checksums made to fit."""
    with zipfile.ZipFile(bundle) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    change(members)
    if rehash:
        info = json.loads(members["move.json"])
        info["sha256"] = {
            n: hashlib.sha256(data).hexdigest() for n, data in members.items() if n != "move.json"
        }
        members["move.json"] = json.dumps(info).encode()
    out = bundle.with_name("changed.zip")
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return out


def test_a_damaged_file(bundle: Path, new: Machine) -> None:
    def damage(members: dict[str, bytes]) -> None:
        members["state.db"] = members["state.db"][:-1] + b"?"

    _refused_import(_rewritten(bundle, damage, rehash=False), new, "damaged")


def test_a_file_with_a_missing_part(bundle: Path, new: Machine) -> None:
    def cut(members: dict[str, bytes]) -> None:
        members.pop(next(n for n in members if n.startswith("subtitles/")))

    _refused_import(_rewritten(bundle, cut, rehash=False), new, "damaged")


@pytest.mark.parametrize(
    "name",
    [
        "subtitles/../../../evil.srt",
        "subtitles/..\\evil.srt",
        "subtitles/C:evil.srt",
        "subtitles/deeper/x.srt",
        "/evil.srt",
        "config.toml",
    ],
)
def test_a_name_that_leads_elsewhere(bundle: Path, new: Machine, name: str) -> None:
    def plant(members: dict[str, bytes]) -> None:
        members[name] = b"x"

    _refused_import(_rewritten(bundle, plant, rehash=True), new, "unexpected")


def test_a_file_that_unpacks_to_far_too_much(
    bundle: Path, new: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(moving, "MAX_UNPACKED_BYTES", 1000)
    _refused_import(bundle, new, "too large")


def test_a_file_of_a_newer_version(bundle: Path, new: Machine) -> None:
    def newer(members: dict[str, bytes]) -> None:
        info = json.loads(members["move.json"])
        members["move.json"] = json.dumps({**info, "format": 99}).encode()

    _refused_import(_rewritten(bundle, newer, rehash=False), new, "newer version")


def test_a_setting_nobody_knows(bundle: Path, new: Machine) -> None:
    def odd(members: dict[str, bytes]) -> None:
        info = json.loads(members["move.json"])
        info["settings"]["state_db"] = "C:/elsewhere/state.db"
        members["move.json"] = json.dumps(info).encode()

    _refused_import(_rewritten(bundle, odd, rehash=False), new, "state_db")


# --- half-done imports and existing files --------------------------------------------------


def test_an_import_that_broke_off_can_be_repeated(
    bundle: Path, new: Machine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(*_args: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(moving, "_put_in_place", fails)
        with pytest.raises(MoveError, match="disk full"):
            _import(bundle, new)
    assert not (new.app / "state.db").exists()

    assert not _import(bundle, new).already_here
    assert _plan_is_accepted(new)
    assert not [n for n in new.files() if ".importing" in n or n.endswith(".tmp")]


def test_an_existing_config_is_kept_under_another_name(bundle: Path, new: Machine) -> None:
    new.app.mkdir(parents=True)
    (new.app / "config.toml").write_text("# my own\n", encoding="utf-8")
    done = _import(bundle, new)
    assert done.old_config is not None
    assert done.old_config.read_text(encoding="utf-8") == "# my own\n"
    assert new.settings().preset == "medium"


@pytest.mark.parametrize("folder", ["it's here", "Füme #1 [neu]", "a = b"])
def test_any_folder_name_survives_the_config(bundle: Path, new: Machine, folder: str) -> None:
    machine = replace(new, data=new.data / folder)
    _import(bundle, machine)
    assert machine.settings().completed_dir == machine.data / "completed"


# --- the commands --------------------------------------------------------------------------


@pytest.fixture
def cli(monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[int, str]]:
    monkeypatch.delenv("VC_SUBTITLE_CACHE_DIR")

    def call(machine: Machine, *args: str) -> tuple[int, str]:
        monkeypatch.setenv("LOCALAPPDATA", str(machine.home))
        result = CliRunner().invoke(app, list(args))
        return result.exit_code, " ".join(result.output.split())

    return call


def test_both_commands(
    cli: Callable[..., tuple[int, str]], old: Machine, new: Machine, tmp_path: Path
) -> None:
    target = tmp_path / "move.zip"
    code, text = cli(old, "export", str(target))
    assert code == 0, text
    assert "8 films" in text and "1 subtitle" in text and str(target) in text

    code, text = cli(new, "import", str(target), "--data-dir", str(new.data))
    assert code == 0, text
    assert "4 films to encode" in text and "1 to remux" in text
    assert "accepted" in text and "video-cleaner start" in text
    assert _plan_is_accepted(new)

    code, text = cli(new, "import", str(target), "--data-dir", str(new.data))
    assert code == 0 and "already" in text


def test_a_refusal_is_exit_code_2(
    cli: Callable[..., tuple[int, str]], old: Machine, new: Machine, tmp_path: Path
) -> None:
    (tmp_path / "move.zip").write_bytes(b"x")
    code, text = cli(old, "export", str(tmp_path / "move.zip"))
    assert code == 2 and "exists" in text
    code, text = cli(new, "import", str(tmp_path / "move.zip"), "--data-dir", str(new.data))
    assert code == 2 and "not a file made by" in text


def test_import_names_the_films_that_are_not_there(
    cli: Callable[..., tuple[int, str]], bundle: Path, new: Machine, library: Path
) -> None:
    (library / "Small.mkv").unlink()
    code, text = cli(new, "import", str(bundle), "--data-dir", str(new.data))
    assert code == 0, text
    assert "[WARN] 1 film is not in the library as it was surveyed" in text
    assert "Small.mkv" in text and "Big.mkv" not in text


def test_import_says_when_the_largest_film_does_not_fit(
    cli: Callable[..., tuple[int, str]],
    bundle: Path,
    new: Machine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(moving, "free_bytes", lambda _folder: 10**9)
    code, text = cli(new, "import", str(bundle), "--data-dir", str(new.data))
    assert code == 0, text
    assert "[WARN]" in text and "free" in text
