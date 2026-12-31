"""The shared list: which machine has taken which film, when several work on one library.

A folder on the network holds one small file per film that a machine has taken. A film belongs to
the machine that took it first, for good: stopped, failed or finished, no other machine works on it,
or copies it, unless somebody gives it back with `release`. There is no clock, no sign of life and
no handover, so nothing a machine does or fails to do makes two of them work on one film.

Taking a film is creating its file, which the file server allows once. An entry says who took the
film and whether it is finished; only its owner changes it. One that cannot be read (a machine died
while it wrote it) belongs to somebody unknown.

A film is known by its file name and its size, not by its path: the library may have another path on
each machine, and another version of a film is another film.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import platform
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from video_cleaner import pieces, planning
from video_cleaner.atomicio import read_bytes_capped, write_bytes_atomic
from video_cleaner.config import ConfigError, Settings, add_setting
from video_cleaner.instancelock import AlreadyRunning, instance_lock, lock_path_for
from video_cleaner.logging_setup import printable
from video_cleaner.paths import OutputInLibrary, name_key, outputs_outside_library, record_key
from video_cleaner.scratch import (
    PIECES_FOLDER,
    copy_path,
    is_kept_copy,
    tool_scratch,
    work_folder,
)
from video_cleaner.state import IN_PROGRESS, WAITING, FileRecord, State, StateError, Status

_log = logging.getLogger(__name__)

SETTING = "shared_list_dir"
MARKER_NAME = "video-cleaner-shared-list.marker"
_MARKER_TEXT = (
    "Machines that run video-cleaner on the same library note here which films they have taken. "
    "Without these files two machines would work on the same film.\n"
)
_ENTRY_NAME = re.compile(r"[0-9a-f]{32}\.json")
_MAX_ENTRY_BYTES = 64 * 1024

_Key = tuple[str, int, float]


class SharedListError(Exception):
    """The shared list cannot be used as asked; the text says why."""


@dataclass(frozen=True)
class Entry:
    path: Path
    mine: bool = False
    machine: str = ""  # "": it cannot be read
    film: str = ""
    finished: bool = False

    @property
    def owner(self) -> str:
        return printable(self.machine, 100) or "an unknown machine"


@dataclass(frozen=True)
class Adopted:
    """What a machine had begun or finished, compared with the shared list."""

    taken: int  # films that are this machine's now, or were before
    finished: int  # of those
    lost: tuple[tuple[FileRecord, Entry], ...]  # begun here, but another machine has them


@dataclass(frozen=True)
class Sharing(Adopted):
    name: str  # what the others know this machine by


def machine_name() -> str:
    return platform.node() or "unnamed"


def mark(folder: Path) -> None:
    """Make *folder*, which exists, a shared list."""
    (folder / MARKER_NAME).write_text(_MARKER_TEXT, encoding="utf-8")


def problem(folder: Path) -> str:
    """Why *folder* cannot be used as the shared list, "" if it can. An empty folder in its place
    (another share, a drive that is not connected) must not pass for a list without entries."""
    if (folder / MARKER_NAME).is_file():
        return ""
    return f"the shared list {folder} cannot be reached, or is not one made by `share`"


def _entry_name(rec: FileRecord) -> str:
    name = unicodedata.normalize("NFC", rec.path.name).lower()
    digest = hashlib.sha256(f"{name}|{rec.size}".encode("utf-8", "surrogatepass"))
    return f"{digest.hexdigest()[:32]}.json"


class SharedList:
    """The list in *folder*, as the machine *ident* sees it, which others know by *name*.

    Every method raises `SharedListError` when the folder cannot be reached."""

    def __init__(self, folder: Path, ident: str, name: str) -> None:
        self._folder = folder
        self._ident = ident
        self._name = name

    def take(self, rec: FileRecord) -> Entry:
        """Take the film of *rec* unless another machine has; the entry says whose it is."""
        path = self._folder / _entry_name(rec)
        try:
            with open(path, "xb") as fh:  # created by one machine only, whatever the timing
                try:
                    fh.write(self._content(rec, finished=False))
                    fh.flush()
                    os.fsync(fh.fileno())
                except OSError:
                    fh.close()
                    with contextlib.suppress(OSError):
                        path.unlink()
                    raise
        except FileExistsError:
            entry = self._read(path) or Entry(path)  # gone meanwhile: the next run looks again
            if entry.mine and entry.finished:
                self._write(path, rec, finished=False)
                entry = dataclasses.replace(entry, finished=False)
            return entry
        except OSError as exc:
            raise self._unreachable(exc) from exc
        return Entry(path, True, self._name, rec.path.name)

    def finish(self, rec: FileRecord) -> None:
        """Note that nothing is left to do for the film of *rec*, so that no `release` frees it."""
        path = self._folder / _entry_name(rec)
        entry = self._read(path)
        if entry is not None and not entry.mine:
            _log.warning("%s was finished here, but %s has it", rec.path, entry.owner)
        elif entry is None or not entry.finished:
            self._write(path, rec, finished=True)

    def entries(self) -> dict[str, Entry]:
        """Every entry, by the name of its file."""
        try:
            names = sorted(name for name in os.listdir(self._folder) if _ENTRY_NAME.fullmatch(name))
        except OSError as exc:
            raise self._unreachable(exc) from exc
        found = ((name, self._read(self._folder / name)) for name in names)
        return {name: entry for name, entry in found if entry is not None}

    def adopt(self, state: State, has_work: Callable[[FileRecord], bool]) -> Adopted:
        """Take the films this machine has begun or finished, as far as it does not have them:
        those from before it shared the list, and those it could not note at the time.

        A film that waits to be tried again, or was left by a killed run, counts as begun only if
        something of it is kept here (*has_work*): without, another machine can do it as well,
        and this one would get to it after everything else."""
        known = self.entries()
        taken = finished = 0
        lost: list[tuple[FileRecord, Entry]] = []
        for rec in state.records():
            if rec.decision not in planning.WORK_DECISIONS:
                continue
            if rec.status is Status.PENDING and not has_work(rec):
                continue
            done = rec.status in _DONE
            entry = known.get(_entry_name(rec))
            if entry is None:
                if rec.status in _OPEN_TO_ALL and not has_work(rec):
                    continue
                entry = self.take(rec)
            if not entry.mine:
                if not done:
                    lost.append((rec, entry))
                continue
            taken += 1
            finished += done
            if done and not entry.finished:
                self.finish(rec)
        return Adopted(taken, finished, tuple(lost))

    def elsewhere(self, state: State) -> frozenset[_Key]:
        """The keys (`record_key`) of the films waiting here that another machine has."""
        known = self.entries()
        return frozenset(
            record_key(rec)
            for rec in state.records(*WAITING)
            if rec.decision in planning.WORK_DECISIONS
            and (entry := known.get(_entry_name(rec))) is not None
            and not entry.mine
        )

    def release(self, machine: str) -> list[Entry]:
        """Give back every film that *machine*, another one, has not finished; anybody can take
        them then. What this machine has stays: a run may be working on it."""
        known = [entry for entry in self.entries().values() if entry.machine and not entry.mine]
        theirs = [entry for entry in known if entry.machine.casefold() == machine.casefold()]
        if not theirs:
            names = ", ".join(sorted({entry.owner for entry in known})) or "none"
            raise SharedListError(
                f"no other machine named {printable(machine)} has a film; other machines: {names}"
            )
        freed = [entry for entry in theirs if not entry.finished]
        for entry in freed:
            try:
                entry.path.unlink(missing_ok=True)
            except OSError as exc:
                raise self._unreachable(exc) from exc
        return freed

    def _content(self, rec: FileRecord, *, finished: bool) -> bytes:
        info = {
            "machine": self._name,
            "id": self._ident,
            "film": rec.path.name,
            "finished": finished,
            "since": f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}",
        }
        return json.dumps(info, indent=1).encode("ascii")

    def _write(self, path: Path, rec: FileRecord, *, finished: bool) -> None:
        if not self._folder.is_dir():  # (`write_bytes_atomic` would make it)
            raise self._unreachable(FileNotFoundError("the folder is not there"))
        try:
            write_bytes_atomic(path, self._content(rec, finished=finished), fsync=True)
        except OSError as exc:
            raise self._unreachable(exc) from exc

    def _read(self, path: Path) -> Entry | None:
        """The entry at *path*, None if there is none."""
        try:
            data = read_bytes_capped(path, _MAX_ENTRY_BYTES)
        except FileNotFoundError:
            if self._folder.is_dir():
                return None
            raise self._unreachable(FileNotFoundError("the folder is not there")) from None
        except OSError as exc:
            raise self._unreachable(exc) from exc
        try:
            info: Mapping[str, object] = json.loads(data or b"")
            ident, machine, film = info["id"], info["machine"], info["film"]
            finished = info["finished"] is True
        except (ValueError, KeyError, TypeError):
            return Entry(path)
        return Entry(path, ident == self._ident, str(machine), str(film), finished)

    def _unreachable(self, exc: OSError) -> SharedListError:
        return SharedListError(f"the shared list {self._folder} cannot be reached: {exc}")


_DONE = (Status.COMPLETED, Status.LEFT_ALONE, Status.FLAGGED)
_OPEN_TO_ALL = (Status.RETRY, *IN_PROGRESS)  # taken only if something of it is kept here


def open_list(settings: Settings, state: State) -> SharedList | None:
    """The shared list of this machine, None if it works alone."""
    folder = settings.shared_list_dir
    if folder is None:
        return None
    why = problem(folder)
    if why:
        raise SharedListError(why)
    return SharedList(folder, state.machine_id(), machine_name())


def taken_elsewhere(settings: Settings, state: State) -> frozenset[_Key]:
    """`SharedList.elsewhere`, nothing for a machine that works alone."""
    shared = open_list(settings, state)
    return frozenset() if shared is None else shared.elsewhere(state)


def _prepared(folder: Path) -> None:
    """Make *folder* a shared list, unless it is one."""
    try:
        folder.mkdir(exist_ok=True)
        if problem(folder):
            if any(folder.iterdir()):
                raise SharedListError(f"{folder} has other things in it; name a new folder")
            mark(folder)
    except OSError as exc:
        raise SharedListError(f"cannot use {folder}: {exc}") from exc


def set_up(settings: Settings, folder: Path, config_path: Path) -> Sharing:
    """Share the list of this machine through *folder*, which is made if needed: take the films
    that were begun or finished here, then add the setting to the config file."""
    folder = folder.absolute()
    current = settings.shared_list_dir
    if current is not None and name_key(current) != name_key(folder):
        raise SharedListError(
            f"this machine shares its list already, through {current}; to change that, remove "
            f"{SETTING} from {config_path} first"
        )
    try:
        outputs_outside_library(dataclasses.replace(settings, shared_list_dir=folder))
        with instance_lock(lock_path_for(settings.state_db)):
            _prepared(folder)
            adopted = Adopted(0, 0, ())
            if settings.state_db.is_file():
                with State.open(settings.state_db) as state:
                    shared = SharedList(folder, state.machine_id(), machine_name())
                    root = tool_scratch(settings.scratch_dir)
                    adopted = shared.adopt(state, lambda rec: has_work(root, rec))
            if current is None:
                add_setting(config_path, SETTING, folder)
    except (OutputInLibrary, AlreadyRunning, StateError, ConfigError, OSError) as exc:
        raise SharedListError(str(exc)) from exc
    return Sharing(adopted.taken, adopted.finished, adopted.lost, machine_name())


def has_work(scratch_root: Path, rec: FileRecord) -> bool:
    """Whether this machine has something of *rec* to carry on from: a copy of an original, or
    encoded pieces."""
    folder = work_folder(scratch_root, rec.path, rec.size, rec.mtime) / PIECES_FOLDER
    return has_copy(scratch_root, rec) or bool(pieces.saved_share(folder))


def has_copy(scratch_root: Path, rec: FileRecord) -> bool:
    """Whether a copy of the original of *rec*, or of a part of it, is kept in scratch."""
    return any(is_kept_copy(copy_path(scratch_root, src)) for src in rec.parts or (rec.path,))
