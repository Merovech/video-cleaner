"""Moving the work to another machine: `export` writes it to one file, `import` reads it there.

The file is a zip with

- ``state.db``: what the survey found, the accepted plan, the approved calibration, what is
  finished,
- ``subtitles/``: the subtitles that were found, and the downloads kept beside them,
- ``calibration.txt``, when there is one,
- ``move.json``: the settings that differ from the defaults, the paths the library is known by, and
  the checksum of every other member.

It holds the names of the films, but no credentials and no logs. Films do not travel: the library is
on the network, finished films stay where they are, and what is encoded of a paused film stays in
the scratch folder of the old machine (the film starts over on the new one).

The database names files by their full path, so an import rewrites the paths: those of the library
when it has another name there (`W:\\movies`, ``\\\\nas\\media\\movies``), and those of the subtitle
cache always. The plan stays accepted: only paths changed.

If the old machine shares its list (`shared`), so does the new one, as a machine of its own.

An import checks everything first and never replaces work that is there. The database comes last, so
an import that broke off left no database and can simply be repeated.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import os
import re
import sqlite3
import tempfile
import uuid
import zipfile
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from video_cleaner import planning, shared
from video_cleaner.atomicio import read_bytes_capped, write_bytes_atomic
from video_cleaner.calibrate import CALIBRATION_TXT
from video_cleaner.config import (
    ConfigError,
    Settings,
    config_text,
    default_config_path,
    load_settings,
)
from video_cleaner.instancelock import (
    AlreadyRunning,
    instance_lock,
    lock_path_for,
    subs_lock_path_for,
)
from video_cleaner.paths import OutputInLibrary, name_under, outputs_outside_library
from video_cleaner.scratch import LEFT_FREE_BYTES, free_bytes
from video_cleaner.state import (
    IN_PROGRESS,
    WAITING,
    FileRecord,
    State,
    StateError,
    Status,
    SubtitleRecord,
    SubtitleStatus,
)
from video_cleaner.subtitles.cache import cache_key

_FORMAT = 2  # 2: with the shared list, which an older version would not know to use
_INFO = "move.json"
_STATE = "state.db"
_SUBTITLES = "subtitles/"
#: Far more than any real export (a library of 400 films: 10 MB), far less than what hurts.
MAX_UNPACKED_BYTES = 2**30
# `<key>-<provider>-<number>.srt`, and `.dl.srt` for a download that was kept.
_SUBTITLE_NAME = re.compile(r"(?P<key>[0-9a-f]{16})(?P<rest>-[A-Za-z0-9-]{1,100}(?:\.dl)?\.srt)")
# What belongs to one machine; every other setting travels.
_OWN_SETTINGS = frozenset(
    {
        "library_root",
        "scratch_dir",
        "completed_dir",
        "state_db",
        "log_dir",
        "subtitle_cache_dir",
        "scratch_cap_bytes",
        "local_subtitle_dirs",
        "shared_list_dir",
    }
)
#: A film needs room for its copy, its encode and the output: at most three times its size.
ROOM_PER_FILM = 3


class MoveError(Exception):
    """The work cannot be exported or imported; the text says why. Nothing was changed."""


@dataclass(frozen=True)
class Exported:
    path: Path
    films: int
    subtitles: int  # found ones
    size: int
    left_out: tuple[Path, ...]  # folders with own subtitles that are not in the library
    shared: bool  # whether the other machine will know which films this one has


@dataclass(frozen=True)
class Imported:
    config: Path
    library: Path
    films: int
    not_there: tuple[Path, ...]  # films the library does not have as they were surveyed
    subtitles: int
    to_encode: int
    to_remux: int
    plan_accepted: bool
    old_config: Path | None = None  # where the config that was there is now
    already_here: bool = False  # this very export was imported before: nothing was done
    short_of: int = 0  # how much more disk space the largest film needs


def _real_path(path: Path) -> Path:
    """*path* without a mapped drive in it: the share itself."""
    return Path(os.path.realpath(path))


def _rebased(path: Path, old: Path, new: Path) -> Path:
    """*path* with *old*, a folder it is in, replaced by *new*; any other path as it is."""
    return new / os.path.relpath(path, old) if name_under(path, old) else path


def _names(folder: Path) -> list[str]:
    """What another machine may reach *folder* by, the best name first."""
    return [str(name) for name in dict.fromkeys((folder, _real_path(folder)))]


# --- export --------------------------------------------------------------------------------


def _traveling_settings(settings: Settings) -> dict[str, object]:
    defaults = {f.name: f.default for f in dataclasses.fields(Settings)}
    values = {name: getattr(settings, name) for name in defaults if name not in _OWN_SETTINGS}
    return {name: value for name, value in values.items() if value != defaults[name]}


def _cached_subtitles(settings: Settings) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    if not settings.subtitle_cache_dir.is_dir():
        return found
    for path in sorted(settings.subtitle_cache_dir.iterdir()):
        if _SUBTITLE_NAME.fullmatch(path.name):
            data = read_bytes_capped(path, settings.subtitle_max_bytes, regular_only=True)
            if data is not None:
                found[_SUBTITLES + path.name] = data
    return found


def _packed(members: Mapping[str, bytes], info: dict[str, object]) -> bytes:
    info["sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in members.items()}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(_INFO, json.dumps(info, indent=1))
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def export_state(settings: Settings, target: Path) -> Exported:
    """Write the work of this machine to *target*, a new file. This machine keeps everything."""
    target = target.absolute()
    try:
        outputs_outside_library(settings, extra=(("export", target),))
    except OutputInLibrary as exc:
        raise MoveError(str(exc)) from None
    if not settings.state_db.is_file():
        raise MoveError(f"there is nothing to export: no state database at {settings.state_db}")
    if target.exists():
        raise MoveError(f"{target} exists already; an export never overwrites a file")
    if not target.parent.is_dir():
        raise MoveError(f"the folder {target.parent} does not exist or cannot be reached")
    try:
        with (
            instance_lock(lock_path_for(settings.state_db)),
            instance_lock(subs_lock_path_for(settings.state_db)),
            State.open(settings.state_db) as state,
        ):
            films = len(state.records())
            found = len(state.subtitles_with_status(SubtitleStatus.FOUND))
            members = {_STATE: state.snapshot(), **_cached_subtitles(settings)}
            table = settings.state_db.parent / CALIBRATION_TXT
            if table.is_file():
                members[CALIBRATION_TXT] = table.read_bytes()
        in_library: list[Path] = []
        left_out: list[Path] = []
        for folder in settings.local_subtitle_dirs:
            inside = name_under(folder, settings.library_root)
            (in_library if inside else left_out).append(folder)
        shared_list = settings.shared_list_dir
        info: dict[str, object] = {
            "format": _FORMAT,
            "id": uuid.uuid4().hex,
            "library": _names(settings.library_root),
            "shared_list": [] if shared_list is None else _names(shared_list),
            "subtitle_dirs": [str(folder) for folder in in_library],
            "settings": _traveling_settings(settings),
        }
        data = _packed(members, info)
        write_bytes_atomic(target, data, fsync=True)
        _read(target)  # what was written can be read again, and is whole
    except (AlreadyRunning, StateError) as exc:
        raise MoveError(str(exc)) from exc
    except (OSError, sqlite3.Error) as exc:
        raise MoveError(f"the export failed: {exc}") from exc
    return Exported(target, films, found, len(data), tuple(left_out), shared_list is not None)


# --- the file ------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Move:
    ident: str
    library: tuple[Path, ...]  # what the old machine knows it by, the best name first
    shared_list: tuple[Path, ...]  # likewise; empty: the old machine works alone
    subtitle_dirs: tuple[Path, ...]
    settings: dict[str, object]
    members: dict[str, bytes]


def _is_expected(name: str) -> bool:
    if name.startswith(_SUBTITLES):
        return _SUBTITLE_NAME.fullmatch(name[len(_SUBTITLES) :]) is not None
    return name in (_INFO, _STATE, CALIBRATION_TXT)


def _unpacked(source: Path) -> dict[str, bytes]:
    """Every member of *source*. Its names are checked before anything is unpacked, and nothing
    is ever written under a name from the file that `_is_expected` does not know."""
    foreign = MoveError(f"{source} is not a file made by `video-cleaner export`")
    try:
        with zipfile.ZipFile(source) as archive:
            infos = archive.infolist()
            if _INFO not in archive.namelist():
                raise foreign
            for info in infos:
                if not _is_expected(info.filename):
                    raise MoveError(f"{source} has an unexpected part: {info.filename!r}")
            if sum(info.file_size for info in infos) > MAX_UNPACKED_BYTES:
                raise MoveError(f"{source} is too large to be an export")
            return {info.filename: archive.read(info) for info in infos}
    except (zipfile.BadZipFile, zlib.error, RuntimeError) as exc:
        # Also a member whose checksum does not fit, or that is encrypted.
        raise (foreign if not zipfile.is_zipfile(source) else MoveError(_damaged(source))) from exc
    except OSError as exc:
        raise MoveError(f"cannot read {source}: {exc}") from exc


def _damaged(source: Path) -> str:
    return f"{source} is damaged; copy it again, or export again"


def _read(source: Path) -> _Move:
    members = _unpacked(source)
    try:
        info: dict[str, Any] = json.loads(members.pop(_INFO))
        if info["format"] > _FORMAT:
            raise MoveError(f"{source} was made by a newer version of video-cleaner; update first")
        checksums = {name: hashlib.sha256(data).hexdigest() for name, data in members.items()}
        if checksums != info["sha256"] or _STATE not in members:
            raise MoveError(_damaged(source))
        known = {field.name for field in dataclasses.fields(Settings)} - _OWN_SETTINGS
        foreign = sorted(set(info["settings"]) - known)
        if foreign:
            raise MoveError(f"{source} has settings that cannot be taken: {', '.join(foreign)}")
        return _Move(
            ident=str(info["id"]),
            library=tuple(Path(name) for name in info["library"]),
            shared_list=tuple(Path(name) for name in info.get("shared_list", ())),
            subtitle_dirs=tuple(Path(name) for name in info["subtitle_dirs"]),
            settings=dict(info["settings"]),
            members=members,
        )
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise MoveError(_damaged(source)) from exc


# --- import --------------------------------------------------------------------------------


def _reachable_library(move: _Move, library: Path | None) -> Path:
    names = move.library if library is None else (library.absolute(),)
    for name in names:
        if name.is_dir():
            return name
    tried = " and ".join(str(name) for name in names)
    raise MoveError(
        f"the library cannot be reached from here (tried {tried}); open it once in Explorer and "
        "save the login, or give the path it has here with --library"
    )


def _reachable_list(move: _Move) -> Path | None:
    if not move.shared_list:
        return None
    for name in move.shared_list:
        if not shared.problem(name):
            return name
    tried = " and ".join(str(name) for name in move.shared_list)
    raise MoveError(
        f"the shared list cannot be reached from here (tried {tried}), so this machine would not "
        "know which films the other one has; open the folder once in Explorer and save the login"
    )


def _is_there(rec: FileRecord) -> bool:
    """Whether the file of *rec* is in the library as it was surveyed."""
    try:
        st = os.stat(rec.path)
    except OSError:
        return False
    return (st.st_size, st.st_mtime) == (rec.size, rec.mtime)


def _new_config(move: _Move, library: Path, data_dir: Path) -> str:
    values: dict[str, object] = {
        "library_root": library,
        "scratch_dir": data_dir / "scratch",
        "completed_dir": data_dir / "completed",
        **move.settings,
    }
    if move.subtitle_dirs:
        old = move.library[0]
        values["local_subtitle_dirs"] = [_rebased(d, old, library) for d in move.subtitle_dirs]
    shared_list = _reachable_list(move)
    if shared_list is not None:
        values[shared.SETTING] = shared_list
    return "# Written by `video-cleaner import`.\n" + config_text(values)


@contextmanager
def _workspace(folder: Path) -> Iterator[Path]:
    """A temporary folder in *folder*, which is gone afterwards if it was not there before."""
    made = [p for p in (folder, *folder.parents) if not p.exists()]
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=".importing-", dir=folder) as work:
            yield Path(work)
    finally:
        with contextlib.suppress(OSError):  # not empty: it is in use now
            for path in made:
                path.rmdir()


def _checked_settings(text: str, work: Path, env: Mapping[str, str]) -> Settings:
    """The settings this machine will have with the config *text*."""
    path = work / "config.toml"
    path.write_text(text, encoding="utf-8")
    try:
        settings = load_settings(path, env)
        outputs_outside_library(settings)
    except (ConfigError, OutputInLibrary) as exc:
        raise MoveError(str(exc)) from exc
    return settings


def _rename_subtitles(
    state: State, move: _Move, library: Path, cache: Path
) -> tuple[dict[str, bytes], dict[str, Path]]:
    """The cache files of *move* under the names they have here, and what became of the paths in
    the database. A name starts with a key made from the path of the film."""
    keys: dict[str, str] = {}
    stored: list[SubtitleRecord] = []
    for status in SubtitleStatus:
        stored += state.subtitles_with_status(status)
    for sub in stored:
        here = dataclasses.replace(sub, path=_rebased(sub.path, move.library[0], library))
        keys[cache_key(sub)] = cache_key(here)

    def renamed(name: str) -> str:
        match = _SUBTITLE_NAME.fullmatch(name)
        return keys.get(match["key"], match["key"]) + match["rest"] if match else name

    files = {
        renamed(name[len(_SUBTITLES) :]): data
        for name, data in move.members.items()
        if name.startswith(_SUBTITLES)
    }
    places = {
        sub.cache_path.as_posix(): cache / renamed(sub.cache_path.name)
        for sub in stored
        if sub.cache_path is not None
    }
    return files, places


def _start_over(state: State) -> None:
    """What was encoded of an unfinished film is not here: it is as if it had not been started."""
    for rec in state.records(Status.PAUSED, *IN_PROGRESS):
        state.set_status(rec.path, Status.PENDING, size=rec.size, mtime=rec.mtime)


def _put_in_place(database: Path, target: Path) -> None:
    os.rename(database, target)  # refuses to replace one on Windows


def _room_missing(data_dir: Path, records: Sequence[FileRecord]) -> int:
    largest = max((rec.size for rec in records), default=0)
    return max(0, ROOM_PER_FILM * largest + LEFT_FREE_BYTES - free_bytes(data_dir))


def import_state(
    source: Path,
    data_dir: Path,
    *,
    library: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Imported:
    """Set this machine up with the work in *source*, a file `export_state` made.

    Films in progress and finished ones go below *data_dir*. *library*: the path of the library
    here; without it, those the old machine knew are tried. Raises `MoveError`, with nothing
    changed, unless the library can be reached and has at least one of the films.
    """
    environ: Mapping[str, str] = os.environ if env is None else env
    config = default_config_path(environ)
    if config is None:
        raise MoveError("LOCALAPPDATA is not set, so there is no place for the config file")
    move = _read(source)
    try:
        with _workspace(config.parent) as work:
            here = _reachable_library(move, library)
            text = _new_config(move, here, data_dir.absolute())
            settings = _checked_settings(text, work, environ)
            database = work / _STATE
            database.write_bytes(move.members[_STATE])
            if settings.state_db.exists():
                return _here_already(settings, move, config, source)
            with State.open(database) as state:
                accepted = state.plan_acknowledged() == planning.plan_hash(
                    planning.build_plan(state)
                )
                files, places = _rename_subtitles(state, move, here, settings.subtitle_cache_dir)
                state.relocate(move.library[0], here, places)
                records = state.records()
                not_there = tuple(rec.path for rec in records if not _is_there(rec))
                if records and len(not_there) == len(records):
                    raise MoveError(
                        f"{here} is not the library of this export: none of the {len(records)} "
                        "films is there as it was"
                    )
                _start_over(state)
                if accepted:
                    planning.accept_plan(state, planning.build_plan(state))
                state.record_import(move.ident)
                result = _summary(state, settings, config, not_there, data_dir)
                final = state.snapshot()
            database.write_bytes(final)
            for name, data in files.items():
                write_bytes_atomic(settings.subtitle_cache_dir / name, data)
            if CALIBRATION_TXT in move.members:
                table = settings.state_db.parent / CALIBRATION_TXT
                write_bytes_atomic(table, move.members[CALIBRATION_TXT])
            old_config = _write_config(config, text)
            settings.state_db.parent.mkdir(parents=True, exist_ok=True)
            _put_in_place(database, settings.state_db)
            return dataclasses.replace(result, old_config=old_config)
    except StateError as exc:
        raise MoveError(str(exc)) from exc
    except (OSError, sqlite3.Error) as exc:
        raise MoveError(f"the import failed, and can be repeated: {exc}") from exc


def _write_config(config: Path, text: str) -> Path | None:
    """Write *text* to *config*; one that is there and says something else gets another name."""
    kept = None
    if config.exists() and config.read_bytes() != text.encode("utf-8"):
        kept = config.with_name(f"config-before-import-{datetime.now():%Y%m%d-%H%M%S-%f}.toml")
        os.rename(config, kept)
    write_bytes_atomic(config, text.encode("utf-8"), fsync=True)
    return kept


def _summary(
    state: State,
    settings: Settings,
    config: Path,
    not_there: tuple[Path, ...],
    data_dir: Path,
) -> Imported:
    records = state.records()
    waiting = [rec for rec in records if rec.status in WAITING]
    return Imported(
        config=config,
        library=settings.library_root,
        films=len(records),
        not_there=not_there,
        subtitles=len(state.subtitles_with_status(SubtitleStatus.FOUND)),
        to_encode=sum(rec.decision == "encode" for rec in waiting),
        to_remux=sum(rec.decision == "remux" for rec in waiting),
        plan_accepted=state.plan_acknowledged() == planning.plan_hash(planning.build_plan(state)),
        short_of=_room_missing(data_dir, waiting),
    )


def _here_already(settings: Settings, move: _Move, config: Path, source: Path) -> Imported:
    with State.open(settings.state_db) as state:
        if state.imported_from() != move.ident:
            raise MoveError(
                f"this machine already has work of its own ({settings.state_db}), which an import "
                f"never replaces; to use {source} instead, move the folder "
                f"{settings.state_db.parent} away first"
            )
        result = _summary(state, settings, config, (), settings.scratch_dir.parent)
    return dataclasses.replace(result, already_here=True)
