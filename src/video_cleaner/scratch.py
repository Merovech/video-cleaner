r"""Scratch space: verified copy from the library, a size cap, and background prefetch.

The library is read-only: this module only ever reads the source and writes under the
scratch root. A copy is streamed to ``<dest>.part`` and renamed into place only once it is
complete and the source is seen unchanged, so a file at its final name is always a whole,
verified copy. Any failure (NAS drop, disk full, source changed, Ctrl+C) removes the partial
file and is re-raised for the caller to record.

A copy can stay for a later run. A small file beside it (`record_path`) says what it is a copy
of, with its SHA-256. The next time it is asked for, it is read in full and compared with that,
which is much faster than the library. It has to be: the quality of an encode is measured against
the copy, so nothing later would notice a damaged one (after a power cut, say).

Everything the tool puts in scratch lives in a dedicated subfolder,
``<scratch_dir>/.video-cleaner``, created by the tool with a marker file (`prepare_tool_scratch`).
Sweeps, the size cap and all work folders are confined to it, so a ``scratch_dir`` that is a
shared folder (``D:\``, say) never has a foreign file counted or deleted.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from video_cleaner import stopping
from video_cleaner.atomicio import read_bytes_capped
from video_cleaner.paths import is_under
from video_cleaner.paths import name_key as _key
from video_cleaner.progress import Progress, Reporter

# In a file's work folder: the encoded pieces and their checkpoint, all that a paused file keeps.
PIECES_FOLDER = "pieces"

_log = logging.getLogger(__name__)

_MIB = 2**20
_PART_SUFFIX = ".part"
_RECORD_SUFFIX = ".json"
_COMPANIONS = (_PART_SUFFIX, _RECORD_SUFFIX)  # what there can be beside a copy
_RECORD_MAX_BYTES = 4096
_REPORT_INTERVAL_S = 0.1  # at most ~10 progress updates per second
_PREFETCH_CHUNK = 8 * _MIB
_JOIN_POLL_S = 0.2
# ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL: belt and braces, Python maps these to ENOSPC.
_WIN_DISK_FULL = frozenset({39, 112})

_monotonic = time.monotonic


class SourceChanged(Exception):
    """The source's size or mtime differed after the copy: the copy is stale and discarded."""


class ScratchFull(Exception):
    """The scratch volume ran out of space, or the scratch cap would be exceeded."""


class DiskFull(ScratchFull):
    """It is the disk that ran out of space, whatever the scratch cap allows."""


class ScratchNotOurs(Exception):
    """The tool folder exists, is not empty and lacks the marker: it is not ours to use."""


#: What a run leaves free on the disk that scratch is on, for the system and other programs.
LEFT_FREE_BYTES = 10 * 10**9

TOOL_FOLDER = ".video-cleaner"
MARKER_NAME = "video-cleaner-scratch.marker"
_MARKER_TEXT = (
    "This folder is video-cleaner's scratch area. Everything in it may be deleted by "
    "video-cleaner at any time.\n"
)


def free_bytes(folder: Path) -> int:
    """The free space on the disk of *folder*, which need not exist yet."""
    folder = folder.absolute()
    while not folder.exists() and folder.parent != folder:
        folder = folder.parent
    return shutil.disk_usage(folder).free


def tool_scratch(scratch_dir: Path) -> Path:
    """The tool-owned subfolder of *scratch_dir* (not created)."""
    return scratch_dir / TOOL_FOLDER


def is_tool_scratch(folder: Path) -> bool:
    """True if *folder* carries the marker `prepare_tool_scratch` writes."""
    return (folder / MARKER_NAME).is_file()


def prepare_tool_scratch(scratch_dir: Path) -> Path:
    """Create (if needed) and return the marked tool folder under *scratch_dir*.

    A missing or empty folder is created and marked. An existing, non-empty folder without the
    marker was not made by the tool: `ScratchNotOurs` is raised and nothing in it is touched.
    """
    root = tool_scratch(scratch_dir)
    root.mkdir(parents=True, exist_ok=True)
    if is_tool_scratch(root):
        return root
    if any(root.iterdir()):
        raise ScratchNotOurs(
            f"{root} exists but was not created by video-cleaner (no {MARKER_NAME}); "
            "move it away or choose another scratch_dir"
        )
    (root / MARKER_NAME).write_text(_MARKER_TEXT, encoding="utf-8")
    return root


class _Cancelled(Exception):
    """Internal: a prefetch was cancelled mid-copy."""


@dataclass(frozen=True)
class CopyResult:
    dest: Path
    size: int
    sha256: str


def _beside(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def record_path(dest: Path) -> Path:
    """The file that says what the copy at *dest* is a copy of."""
    return _beside(dest, _RECORD_SUFFIX)


def _write_record(dest: Path, source: os.stat_result, sha256: str) -> None:
    """Best effort: a copy without a (whole) record is a copy that is made again."""
    record = {"size": source.st_size, "mtime_ns": source.st_mtime_ns, "sha256": sha256}
    try:
        record_path(dest).write_text(json.dumps(record), encoding="utf-8")
    except OSError as exc:
        _log.warning("%s cannot be kept for a later run: %s", dest, exc)


def _read_record(dest: Path) -> dict[str, object] | None:
    """The record of the copy at *dest*, or None if there is no whole one of that size."""
    try:
        data = read_bytes_capped(record_path(dest), _RECORD_MAX_BYTES, regular_only=True)
        record = json.loads(data or b"")
        size = os.stat(dest).st_size
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("size") == size else None


def work_folder(scratch_root: Path, path: Path, size: int, mtime: float) -> Path:
    """The scratch folder of exactly this original: another size or mtime gives another one."""
    digest = hashlib.sha1(
        f"{path}|{size}|{mtime}".encode("utf-8", "surrogatepass"), usedforsecurity=False
    )
    return scratch_root / f"work-{digest.hexdigest()[:12]}"


def copy_path(root: Path, src: Path) -> Path:
    """Where the copy of the original *src* goes in the tool scratch folder *root*."""
    digest = hashlib.sha1(
        str(src).encode("utf-8", errors="surrogatepass"), usedforsecurity=False
    ).hexdigest()[:8]
    return root / f"{digest}-{src.name}"


def is_kept_copy(dest: Path) -> bool:
    """Whether a copy is at *dest* that can be used again, once its content has been checked."""
    return _read_record(dest) is not None


def _is_disk_full(exc: OSError) -> bool:
    return exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) in _WIN_DISK_FULL


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        _log.warning("could not remove %s: %s", path, exc)


def _report(reporter: Reporter, copied: int, total: int, elapsed_s: float) -> None:
    percent = 100.0 if total <= 0 else min(100.0, copied / total * 100.0)
    rate = copied / elapsed_s if elapsed_s > 0 and copied > 0 else None
    eta = max(0, total - copied) / rate if rate else None
    note = f"{rate / _MIB:.0f} MB/s" if rate else ""
    reporter.update(Progress(percent=percent, fps=None, speed=None, eta_s=eta, note=note))


def _transfer(
    fin: IO[bytes],
    fout: IO[bytes] | None,
    total: int,
    reporter: Reporter,
    chunk: int,
    cancelled: Callable[[], bool] | None,
) -> tuple[int, str]:
    """Read *fin* to its end, into *fout* if there is one: the bytes read and their SHA-256."""
    digest = hashlib.sha256()
    copied = 0
    reported = -1
    started = last_report = _monotonic()
    while True:
        if cancelled is not None and cancelled():
            raise _Cancelled
        data = fin.read(chunk)
        if not data:
            break
        digest.update(data)
        if fout is not None:
            fout.write(data)
        copied += len(data)
        now = _monotonic()
        if now - last_report >= _REPORT_INTERVAL_S:
            last_report = now
            reported = copied
            _report(reporter, copied, total, now - started)
    if reported != copied:
        _report(reporter, copied, total, _monotonic() - started)
    return copied, digest.hexdigest()


def _reused(
    src: Path,
    dest: Path,
    reporter: Reporter,
    chunk: int,
    cancelled: Callable[[], bool] | None,
) -> CopyResult | None:
    """The copy of *src* that is at *dest* already, or None if there is none that is right."""
    record = _read_record(dest)
    if record is None:
        return None
    source = src.stat()
    if (source.st_size, source.st_mtime_ns) != (record.get("size"), record.get("mtime_ns")):
        _log.info("the copy of %s in scratch is of another version of it", src)
        return None
    reporter.stage(f"check the copy in scratch: {src.name}")
    try:
        with open(dest, "rb") as fin:
            size, sha256 = _transfer(fin, None, source.st_size, reporter, chunk, cancelled)
    except OSError as exc:  # (the local disk's fault, not the library's)
        _log.warning("the copy of %s in scratch cannot be read, it is copied again: %s", src, exc)
        return None
    if (size, sha256) != (source.st_size, record.get("sha256")):
        _log.warning("the copy of %s in scratch is damaged; it is copied again", src)
        return None
    _log.info("%s is not copied again: the copy in scratch is whole", src)
    return CopyResult(dest=dest, size=size, sha256=sha256)


def _copy_verified(
    src: Path,
    dest: Path,
    part: Path,
    reporter: Reporter,
    chunk: int,
    cancelled: Callable[[], bool] | None,
) -> CopyResult:
    before = src.stat()
    total = before.st_size
    with open(src, "rb") as fin, open(part, "wb") as fout:
        copied, sha256 = _transfer(fin, fout, total, reporter, chunk, cancelled)

    after = src.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise SourceChanged(
            f"{src} changed during the copy "
            f"(size {before.st_size} -> {after.st_size}, "
            f"mtime_ns {before.st_mtime_ns} -> {after.st_mtime_ns})"
        )
    written = part.stat().st_size
    if copied != total or written != total:
        raise OSError(
            errno.EIO,
            f"copy size mismatch for {src}: source {total}, read {copied}, written {written}",
        )
    os.replace(part, dest)
    _write_record(dest, before, sha256)
    return CopyResult(dest=dest, size=total, sha256=sha256)


def _copy(
    src: Path,
    dest: Path,
    reporter: Reporter,
    chunk: int,
    cancelled: Callable[[], bool] | None,
) -> CopyResult:
    kept = _reused(src, dest, reporter, chunk, cancelled)
    if kept is not None:
        return kept
    reporter.stage(f"copy: {src.name}")
    part = _beside(dest, _PART_SUFFIX)
    for old in (record_path(dest), dest):  # the new copy takes its room
        _remove_quietly(old)
    try:
        try:
            return _copy_verified(src, dest, part, reporter, chunk, cancelled)
        except OSError as exc:
            if _is_disk_full(exc):
                raise DiskFull(f"scratch is full while copying {src}: {exc}") from exc
            raise
    except BaseException:
        # Both file handles are closed by now, so the partial can be removed on Windows too.
        _remove_quietly(part)
        raise


def copy_with_progress(
    src: Path, dest: Path, reporter: Reporter, *, chunk: int = 8 * _MIB
) -> CopyResult:
    """Copy *src* to *dest* with progress, a SHA-256 of the bytes read and a size check. A copy
    that is there already, of *src* as it is now, is checked instead and stays.

    Raises `SourceChanged` if the source's size or mtime differs after the copy, `ScratchFull`
    if the destination volume is full, and re-raises anything else. On any error (including
    KeyboardInterrupt and `StopRequested`, which is checked between chunks) the partial file is
    removed and *dest* is not created; a copy that was being checked stays.
    """

    def stop_time_has_come() -> bool:
        stopping.check()  # raises; a foreground copy has no other reason to be cancelled
        return False

    return _copy(src, dest, reporter, chunk, stop_time_has_come)


def _written(keys: Sequence[str], files: Iterable[tuple[str, int]]) -> dict[str | None, int]:
    """The bytes of *files* that belong to each of *keys* (the file, what is beside it, or all in
    a folder of that name); under None those that belong to none."""
    owner = {key + suffix: key for key in keys for suffix in ("", *_COMPANIONS)}
    found: dict[str | None, int] = dict.fromkeys((*keys, None), 0)
    for name, size in files:
        inside = (key for key in keys if name.startswith(key + os.sep))
        found[owner.get(name) or next(inside, None)] += size
    return found


class ScratchManager:
    """Keeps the scratch folder under a byte cap, and the disk from filling up. Thread-safe.

    ``reserve`` counts what is already promised (reservations, in memory) plus what is on disk
    under *root* (so leftovers from an earlier process count). Pass the file's final *path* to
    ``reserve`` so that the file and what belongs to it (its ``.part``, its record) are not
    counted a second time once they are written (the path of a folder covers everything in it); a
    reservation without a path is counted on top of whatever is on disk.

    The disk must also have room for all that is promised and not written yet, with
    `LEFT_FREE_BYTES` to spare: finished films or other programs may need more of it than the cap
    knows of.
    """

    def __init__(self, root: Path, cap_bytes: int) -> None:
        self.root = root
        self.cap_bytes = cap_bytes
        root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._bound: dict[str, int] = {}
        self._unbound = 0

    def _files(self) -> Iterator[tuple[str, int]]:
        for folder, _dirs, names in os.walk(self.root):
            for name in names:
                full = os.path.join(folder, name)
                try:
                    yield _key(full), os.stat(full).st_size
                except OSError:  # removed while scanning
                    continue

    def used_bytes(self) -> int:
        """Bytes of all files currently under the scratch root."""
        return sum(size for _, size in self._files())

    def _committed(self, new: str | None) -> int:
        """What is promised or on disk, without what is at *new* (about to be reserved)."""
        keys = [*self._bound, *([] if new is None else [new])]
        written = _written(keys, self._files())
        return sum(self._bound.values()) + self._unbound + written[None]

    def _still_to_write(self, size: int, new: str | None) -> int:
        """What the disk has yet to take: all that is promised, and *size* bytes at *new*."""
        wanted = {**self._bound, **({} if new is None else {new: size})}
        written = _written(list(wanted), self._files())
        to_come = sum(max(0, promised - written[key]) for key, promised in wanted.items())
        return to_come + self._unbound + (size if new is None else 0)

    def disk_free(self) -> int:
        """The free space on the disk that scratch is on."""
        return free_bytes(self.root)

    def _disk_has_room(self, size: int, key: str | None) -> bool:
        return self._still_to_write(size, key) + LEFT_FREE_BYTES <= self.disk_free()

    def disk_has_room(self, size: int, path: Path | None = None) -> bool:
        """Whether the disk could take *size* more bytes (at *path*), whatever the cap says."""
        with self._lock:
            return self._disk_has_room(size, None if path is None else _key(path))

    def reserve(self, size: int, path: Path | None = None) -> bool:
        """Atomically claim *size* bytes; False if that would exceed the cap or the disk."""
        if size < 0:
            raise ValueError(f"cannot reserve a negative size: {size}")
        with self._lock:
            key = _key(path) if path is not None else None
            if key is not None and key in self._bound:
                raise ValueError(f"{path} is already reserved")
            if self._committed(key) + size > self.cap_bytes or not self._disk_has_room(size, key):
                return False
            if key is None:
                self._unbound += size
            else:
                self._bound[key] = size
            return True

    def keep(self, path: Path) -> None:
        """Free the reservation of *path* and leave it where it is, for a later run. From now
        on it counts with its size on disk."""
        with self._lock:
            self._bound.pop(_key(path), None)

    def release(self, path: Path) -> None:
        """Delete *path*, a file (with its ``.part`` and its record) or a folder, and free its
        reservation. Missing is fine.

        Refuses anything outside the scratch root: this is the only place that deletes a
        caller-supplied path, and it must never reach the library.
        """
        if not is_under(path, self.root) or _key(path) == _key(self.root):
            raise ValueError(f"refusing to delete {path}: outside the scratch root {self.root}")
        key = _key(path)
        with self._lock:
            try:
                size = os.stat(path).st_size
            except OSError:
                size = 0
            # A failed delete propagates and keeps the reservation: the bytes are still there.
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            path.unlink(missing_ok=True)
            for suffix in _COMPANIONS:
                _beside(path, suffix).unlink(missing_ok=True)
            if key in self._bound:
                del self._bound[key]
            else:
                self._unbound -= min(self._unbound, size)


class _Job:
    def __init__(self) -> None:
        self.cancel = threading.Event()
        self.keep = True  # what is whole in scratch, when it ends without a result
        self.thread: threading.Thread | None = None
        self.dest: Path | None = None
        self.result: CopyResult | None = None
        self.error: BaseException | None = None


def _never() -> None:
    """A check that never ends the wait."""


def _join(
    thread: threading.Thread,
    timeout: float | None = None,
    check: Callable[[], None] = _never,
) -> None:
    """Join in short slices so Ctrl+C is still delivered on Windows. *check* is called between
    them and ends the wait by raising."""
    deadline = None if timeout is None else _monotonic() + timeout
    while thread.is_alive():
        check()
        if deadline is None:
            thread.join(_JOIN_POLL_S)
            continue
        remaining = deadline - _monotonic()
        if remaining <= 0:
            return
        thread.join(min(_JOIN_POLL_S, remaining))


class Prefetcher:
    """Copies the next file into scratch in a background thread while the current one encodes.

    One prefetch at a time: after ``start`` the outcome must be collected with ``result`` (which
    re-raises whatever went wrong in the thread) or dropped with ``cancel`` before the next
    ``start``. A failed or cancelled prefetch holds no reservation and leaves nothing half done in
    scratch; a copy that was whole before it stays, unless ``cancel`` is to remove it. A successful
    one keeps its reservation until ``scratch.release(result.dest)`` (or ``keep``).
    """

    def __init__(self, scratch: ScratchManager, reporter: Reporter) -> None:
        self._scratch = scratch
        self._reporter = reporter
        self._lock = threading.Lock()
        self._job: _Job | None = None

    def dest_for(self, src: Path) -> Path:
        return copy_path(self._scratch.root, src)

    def start(self, src: Path) -> None:
        with self._lock:
            if self._job is not None:
                raise RuntimeError("a prefetch is already in flight: call result() or cancel()")
            job = _Job()
            job.thread = threading.Thread(
                target=self._run, args=(job, src), name=f"prefetch-{src.name}", daemon=True
            )
            self._job = job
            job.thread.start()

    def _run(self, job: _Job, src: Path) -> None:
        try:
            size = src.stat().st_size
            dest = self.dest_for(src)
            if not self._scratch.reserve(size, dest):
                raise ScratchFull(f"no room in scratch for {src} ({size} bytes)")
            job.dest = dest
            result = _copy(src, dest, self._reporter, _PREFETCH_CHUNK, job.cancel.is_set)
            if job.cancel.is_set():
                raise _Cancelled
            job.result = result
        except BaseException as exc:
            job.error = exc  # handed to result(); never swallowed
            if job.dest is not None:
                self._give_back(job.dest, job.keep)

    def _give_back(self, dest: Path, keep: bool) -> None:
        if keep:
            self._scratch.keep(dest)
            return
        try:
            self._scratch.release(dest)
        except OSError as exc:
            _log.warning("could not clean up %s: %s", dest, exc)

    def result(self) -> CopyResult:
        """Wait for the prefetch and return its result, re-raising any error from the thread.

        Raises `StopRequested` when the stop time comes first; the prefetch is then still in
        flight, and `cancel` ends it.
        """
        with self._lock:
            job = self._job
        if job is None or job.thread is None:
            raise RuntimeError("no prefetch has been started")
        _join(job.thread, check=stopping.check)
        with self._lock:
            if self._job is job:
                self._job = None
        if isinstance(job.error, _Cancelled):
            raise RuntimeError("the prefetch was cancelled") from job.error
        if job.error is not None:
            raise job.error
        if job.result is None:  # pragma: no cover - the thread always sets one of the two
            raise RuntimeError("the prefetch finished without a result")
        return job.result

    def cancel(self, timeout: float | None = None, *, keep: bool = False) -> None:
        """Best effort: stop the copy, remove it and free its reservation. With *keep*, a copy
        that is whole stays for a later run.

        The copy notices between chunks, so a read stalled on a dead NAS only stops when the
        read returns. With a *timeout* that expires first, the thread cleans up after itself
        when it does stop and the prefetch stays "in flight" until ``cancel`` is called again.
        Without one the stop time ends the wait, with the same effect.
        """
        with self._lock:
            job = self._job
        if job is None or job.thread is None:
            return
        job.keep = keep
        job.cancel.set()
        _join(job.thread, timeout, _never if timeout is not None else stopping.check)
        if job.thread.is_alive():
            return
        with self._lock:
            if self._job is job:
                self._job = None
        if job.result is not None:
            self._give_back(job.result.dest, keep)
