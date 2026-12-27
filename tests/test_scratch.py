"""Scratch space, verified copy and background prefetch."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import IO, Any

import pytest

from helpers import link_folder
from video_cleaner import scratch, stopping
from video_cleaner.consolefmt import Level
from video_cleaner.progress import Progress
from video_cleaner.scratch import (
    CopyResult,
    Prefetcher,
    ScratchFull,
    ScratchManager,
    SourceChanged,
    copy_with_progress,
)

CHUNK = 64 * 1024
REAL_FREE_BYTES = scratch.free_bytes  # (every test runs with a fake one)


class FakeReporter:
    def __init__(self) -> None:
        self.updates: list[Progress] = []
        self.stages: list[str] = []
        self._lock = threading.Lock()

    def stage(self, label: str) -> None:
        with self._lock:
            self.stages.append(label)

    def update(self, p: Progress) -> None:
        with self._lock:
            self.updates.append(p)

    def heartbeat(self, label: str, elapsed_s: float) -> None:
        pass

    def file_done(self, summary: str, level: Level = Level.INFO) -> None:
        pass


class FileProxy:
    """Wraps a real binary file; hooks run before each read / write."""

    def __init__(
        self,
        inner: IO[bytes],
        *,
        on_read: Callable[[int], None] | None = None,
        on_write: Callable[[int], None] | None = None,
        drop_writes: bool = False,
    ) -> None:
        self._inner = inner
        self._on_read = on_read
        self._on_write = on_write
        self._drop_writes = drop_writes
        self._reads = 0
        self._writes = 0

    def read(self, n: int = -1) -> bytes:
        if self._on_read is not None:
            self._on_read(self._reads)
        self._reads += 1
        return self._inner.read(n)

    def write(self, data: bytes) -> int:
        if self._on_write is not None:
            self._on_write(self._writes)
        self._writes += 1
        if self._drop_writes:
            return len(data)
        return self._inner.write(data)

    def __enter__(self) -> FileProxy:
        return self

    def __exit__(self, *exc: object) -> None:
        self._inner.close()


def patch_open(monkeypatch: pytest.MonkeyPatch, target: Path, **proxy_kwargs: Any) -> None:
    """Make `scratch` open *target* through a `FileProxy`; other files open normally."""

    def fake_open(path: Path, mode: str, *args: Any, **kwargs: Any) -> Any:
        real = open(path, mode, *args, **kwargs)  # noqa: SIM115
        if Path(path) == target:
            return FileProxy(real, **proxy_kwargs)
        return real

    monkeypatch.setattr(scratch, "open", fake_open, raising=False)


def make_src(tmp_path: Path, size: int = 5 * CHUNK + 123, name: str = "movie.mkv") -> Path:
    folder = tmp_path / "nas"
    folder.mkdir(exist_ok=True)
    src = folder / name
    src.write_bytes(os.urandom(size))
    return src


def raise_after(n: int, exc: BaseException) -> Callable[[int], None]:
    def hook(count: int) -> None:
        if count >= n:
            raise exc

    return hook


def assert_nothing_left(dest: Path) -> None:
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []


# --- copy_with_progress -------------------------------------------------------------------


def test_copy_verifies_size_and_hash(tmp_path: Path) -> None:
    src = make_src(tmp_path)
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"

    result = copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    data = src.read_bytes()
    assert result == CopyResult(dest=dest, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    assert dest.read_bytes() == data
    assert sorted(p.name for p in out.iterdir()) == ["copy.mkv", "copy.mkv.json"]


def test_copy_of_empty_file(tmp_path: Path) -> None:
    src = make_src(tmp_path, size=0)
    dest = tmp_path / "copy.mkv"
    reporter = FakeReporter()

    result = copy_with_progress(src, dest, reporter)

    assert result.size == 0
    assert result.sha256 == hashlib.sha256(b"").hexdigest()
    assert dest.read_bytes() == b""
    assert reporter.updates[-1].percent == 100.0


def test_copy_handles_odd_file_names(tmp_path: Path) -> None:
    src = make_src(tmp_path, size=1000, name="The First Omen (2024).en.MX] é中.mkv")
    dest = tmp_path / ("abcd1234-" + src.name)

    result = copy_with_progress(src, dest, FakeReporter())

    assert result.dest == dest
    assert dest.read_bytes() == src.read_bytes()


def test_copy_raises_when_dest_size_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"
    patch_open(monkeypatch, out / "copy.mkv.part", drop_writes=True)

    with pytest.raises(OSError, match="size"):
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    assert_nothing_left(dest)


def test_copy_removes_partial_file_on_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"
    seen_partial: list[bool] = []

    def hook(count: int) -> None:
        if count >= 2:
            seen_partial.append((out / "copy.mkv.part").exists())
            raise OSError(errno.EIO, "the NAS went away")

    patch_open(monkeypatch, src, on_read=hook)

    with pytest.raises(OSError, match="NAS went away") as info:
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    assert not isinstance(info.value, ScratchFull)
    assert seen_partial == [True]
    assert_nothing_left(dest)


def test_copy_removes_partial_file_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"
    patch_open(monkeypatch, src, on_read=raise_after(2, KeyboardInterrupt()))

    with pytest.raises(KeyboardInterrupt):
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    assert_nothing_left(dest)


def test_copy_raises_when_source_is_missing(tmp_path: Path) -> None:
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"

    with pytest.raises(FileNotFoundError):
        copy_with_progress(tmp_path / "gone.mkv", dest, FakeReporter())

    assert_nothing_left(dest)


def test_copy_raises_source_changed_when_mtime_changes_during_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"
    before = src.stat()

    def touch(count: int) -> None:
        if count == 1:
            os.utime(src, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))

    patch_open(monkeypatch, src, on_read=touch)

    with pytest.raises(SourceChanged):
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    assert src.stat().st_size == before.st_size
    assert_nothing_left(dest)


def test_copy_raises_source_changed_when_size_changes_during_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"
    before = src.stat()

    def grow(count: int) -> None:
        if count == 1:
            with open(src, "ab") as fh:
                fh.write(b"more")
            # Same mtime as before: only the size gives the change away.
            os.utime(src, ns=(before.st_atime_ns, before.st_mtime_ns))

    patch_open(monkeypatch, src, on_read=grow)

    with pytest.raises(SourceChanged):
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    assert_nothing_left(dest)


def test_failed_copy_keeps_the_source_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    data = src.read_bytes()
    before = src.stat()
    dest = tmp_path / "copy.mkv"
    patch_open(monkeypatch, src, on_read=raise_after(1, OSError(errno.EIO, "boom")))

    with pytest.raises(OSError, match="boom"):
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    assert src.read_bytes() == data
    assert src.stat().st_mtime_ns == before.st_mtime_ns


def test_disk_full_raises_scratch_full_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"
    patch_open(
        monkeypatch,
        out / "copy.mkv.part",
        on_write=raise_after(2, OSError(errno.ENOSPC, "No space left on device")),
    )

    with pytest.raises(ScratchFull) as info:
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    assert isinstance(info.value.__cause__, OSError)
    assert_nothing_left(dest)


def test_disk_full_when_creating_the_file_raises_scratch_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    out = tmp_path / "scratch"
    out.mkdir()
    dest = out / "copy.mkv"

    def fake_open(path: Path, mode: str, *args: Any, **kwargs: Any) -> Any:
        if "w" in mode:
            raise OSError(errno.ENOSPC, "No space left on device")
        return open(path, mode, *args, **kwargs)

    monkeypatch.setattr(scratch, "open", fake_open, raising=False)

    with pytest.raises(ScratchFull):
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)

    assert_nothing_left(dest)


def test_copy_progress_reports_percent_and_throughput(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mib = 2**20
    src = make_src(tmp_path, size=4 * mib)
    reporter = FakeReporter()
    ticks = iter(range(1000))
    monkeypatch.setattr(scratch, "_monotonic", lambda: float(next(ticks)))  # 1 s per call

    copy_with_progress(src, tmp_path / "copy.mkv", reporter, chunk=mib)

    percents = [p.percent for p in reporter.updates]
    assert percents[:4] == [25.0, 50.0, 75.0, 100.0]
    assert percents[-1] == 100.0
    assert all(p.fps is None and p.speed is None for p in reporter.updates)
    assert all(re.fullmatch(r"\d+ MB/s", p.note) for p in reporter.updates)
    first = reporter.updates[0]  # 1 MiB after 1 s, 3 MiB to go
    assert first.note == "1 MB/s"
    assert first.eta_s == pytest.approx(3.0)
    assert reporter.updates[-1].eta_s == pytest.approx(0.0)


def test_copy_progress_is_rate_limited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = make_src(tmp_path, size=200 * 1024)
    reporter = FakeReporter()
    monkeypatch.setattr(scratch, "_monotonic", lambda: 50.0)  # time stands still

    copy_with_progress(src, tmp_path / "copy.mkv", reporter, chunk=1024)

    # 200 chunks within the same instant: only the final 100% gets through.
    assert [p.percent for p in reporter.updates] == [100.0]
    assert reporter.updates[0].eta_s is None
    assert reporter.updates[0].note == ""


# --- ScratchManager -----------------------------------------------------------------------


def test_scratch_manager_creates_root(tmp_path: Path) -> None:
    root = tmp_path / "a" / "b" / "scratch"

    manager = ScratchManager(root, 100)

    assert root.is_dir()
    assert manager.root == root
    assert manager.used_bytes() == 0


def test_reserve_refuses_over_cap(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)

    assert manager.reserve(60) is True
    assert manager.reserve(41) is False
    assert manager.reserve(40) is True
    assert manager.reserve(1) is False


def test_reserve_rejects_negative_size(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)

    with pytest.raises(ValueError, match="negative"):
        manager.reserve(-1)


def test_reserve_counts_leftovers_from_an_earlier_process(tmp_path: Path) -> None:
    root = tmp_path / "scratch"
    (root / "sub").mkdir(parents=True)
    (root / "left.mkv").write_bytes(b"x" * 30)
    (root / "sub" / "left.part").write_bytes(b"x" * 20)

    manager = ScratchManager(root, 100)

    assert manager.used_bytes() == 50
    assert manager.reserve(51) is False
    assert manager.reserve(50) is True


def test_reserved_file_is_not_counted_twice_once_written(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)
    path = manager.root / "a.mkv"

    assert manager.reserve(60, path) is True
    (manager.root / "a.mkv.part").write_bytes(b"x" * 30)  # copy in flight
    assert manager.reserve(40) is True
    manager.release(manager.root / "other")  # frees nothing that exists
    path.write_bytes(b"x" * 60)
    assert manager.used_bytes() == 90
    assert manager.reserve(1) is False


def test_reserving_the_same_path_twice_is_an_error(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)
    path = manager.root / "a.mkv"
    assert manager.reserve(10, path) is True

    with pytest.raises(ValueError, match="already reserved"):
        manager.reserve(10, path)


def test_release_deletes_file_and_frees_cap(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)
    path = manager.root / "a.mkv"
    assert manager.reserve(100, path) is True
    path.write_bytes(b"x" * 100)
    (manager.root / "a.mkv.part").write_bytes(b"x" * 5)
    assert manager.reserve(1) is False

    manager.release(path)

    assert list(manager.root.iterdir()) == []
    assert manager.used_bytes() == 0
    assert manager.reserve(100) is True


def test_release_of_missing_file_is_fine_and_frees_reservation(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)
    path = manager.root / "never-written.mkv"
    assert manager.reserve(100, path) is True

    manager.release(path)
    manager.release(path)

    assert manager.reserve(100) is True


def test_release_frees_an_unbound_reservation_by_file_size(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)
    assert manager.reserve(50) is True
    path = manager.root / "a.mkv"
    path.write_bytes(b"x" * 50)
    assert manager.reserve(1) is False  # conservative: reservation and file both count

    manager.release(path)

    assert manager.reserve(100) is True


def test_release_refuses_paths_outside_the_scratch_root(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)
    outside = tmp_path / "library" / "movie.mkv"
    outside.parent.mkdir()
    outside.write_bytes(b"precious")

    with pytest.raises(ValueError, match="outside"):
        manager.release(outside)
    with pytest.raises(ValueError, match="outside"):
        manager.release(manager.root / ".." / "library" / "movie.mkv")

    assert outside.read_bytes() == b"precious"


def test_reserve_is_atomic_across_threads(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)
    barrier = threading.Barrier(32)
    granted: list[bool] = []

    def worker() -> None:
        barrier.wait()
        granted.append(manager.reserve(10))

    threads = [threading.Thread(target=worker) for _ in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert granted.count(True) == 10
    assert granted.count(False) == 22


def _disk(monkeypatch: pytest.MonkeyPatch, manager: ScratchManager, room: int) -> None:
    """A disk that has *room* bytes for scratch; what is written to scratch comes off them."""
    total = room + scratch.LEFT_FREE_BYTES + manager.used_bytes()
    monkeypatch.setattr(scratch, "free_bytes", lambda _folder: total - manager.used_bytes())


def test_reserve_refuses_more_than_the_disk_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = ScratchManager(tmp_path / "scratch", 10**12)
    _disk(monkeypatch, manager, 100)

    assert manager.reserve(101) is False
    assert manager.reserve(60, manager.root / "a.mkv") is True
    assert manager.reserve(41) is False  # nothing is written yet, but it is promised
    assert manager.reserve(40) is True


def test_what_is_written_already_is_not_asked_of_the_disk_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = ScratchManager(tmp_path / "scratch", 10**12)
    _disk(monkeypatch, manager, 100)
    copy, pieces = manager.root / "a.mkv", manager.root / "work" / "pieces"
    assert manager.reserve(60, copy) is True

    copy.write_bytes(b"x" * 60)
    assert manager.reserve(41) is False
    pieces.mkdir(parents=True)
    (pieces / "r1.mkv").write_bytes(b"x" * 30)  # a paused encode is carried on with
    assert manager.reserve(41, pieces) is False
    assert manager.reserve(40, pieces) is True


def test_the_disk_is_what_ran_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager = ScratchManager(tmp_path / "scratch", 1000)
    _disk(monkeypatch, manager, 100)
    assert manager.disk_has_room(100) is True
    assert manager.disk_has_room(101) is False


def test_the_free_space_is_that_of_the_folders_disk(tmp_path: Path) -> None:
    free = REAL_FREE_BYTES(tmp_path / "not" / "there" / "yet")
    assert abs(free - shutil.disk_usage(tmp_path).free) < 10**9


def test_a_full_disk_while_copying_is_a_full_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "a.mkv"
    src.write_bytes(b"x" * CHUNK)
    dest = tmp_path / "scratch" / "a.mkv"
    dest.parent.mkdir()

    def full(_count: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    patch_open(monkeypatch, dest.with_name("a.mkv.part"), on_write=full)
    with pytest.raises(scratch.DiskFull):
        copy_with_progress(src, dest, FakeReporter())


# --- Prefetcher ---------------------------------------------------------------------------


def expected_dest(manager: ScratchManager, src: Path) -> Path:
    digest = hashlib.sha1(str(src).encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    return manager.root / f"{digest}-{src.name}"


def gate_reads(
    monkeypatch: pytest.MonkeyPatch, src: Path
) -> tuple[threading.Event, threading.Event]:
    """Block the copy inside its second read until the returned `go` event is set."""
    reading = threading.Event()
    go = threading.Event()

    def hook(count: int) -> None:
        if count == 1:
            reading.set()
            assert go.wait(10)

    patch_open(monkeypatch, src, on_read=hook)
    return reading, go


def test_prefetch_runs_in_background_and_returns_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    manager = ScratchManager(tmp_path / "scratch", 10 * 2**20)
    reporter = FakeReporter()
    reading, go = gate_reads(monkeypatch, src)
    monkeypatch.setattr(scratch, "_PREFETCH_CHUNK", CHUNK)
    prefetcher = Prefetcher(manager, reporter)

    prefetcher.start(src)  # returns while the copy is still blocked mid-file

    assert reading.wait(10)
    dest = expected_dest(manager, src)
    assert not dest.exists()
    assert dest.with_name(dest.name + ".part").exists()
    with pytest.raises(RuntimeError, match="in flight"):
        prefetcher.start(src)
    go.set()
    result = prefetcher.result()

    data = src.read_bytes()
    assert result == CopyResult(dest=dest, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    assert dest.read_bytes() == data
    assert reporter.updates[-1].percent == 100.0
    # The finished copy still holds its reservation until released.
    assert manager.reserve(10 * 2**20 - len(data) + 1) is False
    manager.release(result.dest)
    assert manager.reserve(10 * 2**20) is True


def test_prefetch_thread_is_a_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = make_src(tmp_path)
    manager = ScratchManager(tmp_path / "scratch", 10 * 2**20)
    reading, go = gate_reads(monkeypatch, src)
    monkeypatch.setattr(scratch, "_PREFETCH_CHUNK", CHUNK)
    prefetcher = Prefetcher(manager, FakeReporter())

    prefetcher.start(src)
    assert reading.wait(10)
    workers = [t for t in threading.enumerate() if t.name.startswith("prefetch")]
    go.set()
    prefetcher.result()

    assert len(workers) == 1
    assert workers[0].daemon is True


def test_prefetch_result_reraises_copy_errors_and_frees_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    manager = ScratchManager(tmp_path / "scratch", 10 * 2**20)
    patch_open(monkeypatch, src, on_read=raise_after(2, OSError(errno.EIO, "the NAS went away")))
    monkeypatch.setattr(scratch, "_PREFETCH_CHUNK", CHUNK)
    prefetcher = Prefetcher(manager, FakeReporter())

    prefetcher.start(src)
    with pytest.raises(OSError, match="NAS went away"):
        prefetcher.result()

    assert list(manager.root.iterdir()) == []
    assert manager.reserve(10 * 2**20) is True


def test_prefetch_result_raises_for_a_missing_source(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 100)
    prefetcher = Prefetcher(manager, FakeReporter())

    prefetcher.start(tmp_path / "gone.mkv")
    with pytest.raises(FileNotFoundError):
        prefetcher.result()

    assert manager.reserve(100) is True


def test_prefetch_result_raises_scratch_full_when_reserve_fails(tmp_path: Path) -> None:
    src = make_src(tmp_path, size=1000)
    manager = ScratchManager(tmp_path / "scratch", 999)
    prefetcher = Prefetcher(manager, FakeReporter())

    prefetcher.start(src)
    with pytest.raises(ScratchFull):
        prefetcher.result()

    assert list(manager.root.iterdir()) == []
    assert manager.reserve(999) is True


def test_prefetch_result_without_start_is_an_error(tmp_path: Path) -> None:
    prefetcher = Prefetcher(ScratchManager(tmp_path / "scratch", 100), FakeReporter())

    with pytest.raises(RuntimeError, match="no prefetch"):
        prefetcher.result()


def test_prefetch_start_refuses_to_drop_an_uncollected_result(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path / "scratch", 10_000)
    first = make_src(tmp_path, size=1000, name="one.mkv")
    second = make_src(tmp_path, size=1000, name="two.mkv")
    prefetcher = Prefetcher(manager, FakeReporter())
    prefetcher.start(first)
    for t in threading.enumerate():
        if t.name.startswith("prefetch"):
            t.join(10)

    with pytest.raises(RuntimeError, match="in flight"):
        prefetcher.start(second)

    assert prefetcher.result().dest == expected_dest(manager, first)
    prefetcher.start(second)
    assert prefetcher.result().dest == expected_dest(manager, second)


def test_prefetch_cancel_removes_partial_and_frees_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    manager = ScratchManager(tmp_path / "scratch", 10 * 2**20)
    reading, go = gate_reads(monkeypatch, src)
    monkeypatch.setattr(scratch, "_PREFETCH_CHUNK", CHUNK)
    prefetcher = Prefetcher(manager, FakeReporter())
    prefetcher.start(src)
    assert reading.wait(10)

    canceller = threading.Thread(target=prefetcher.cancel)
    canceller.start()
    go.set()
    canceller.join(10)

    assert not canceller.is_alive()
    assert list(manager.root.iterdir()) == []
    assert manager.reserve(10 * 2**20) is True
    with pytest.raises(RuntimeError, match="no prefetch"):
        prefetcher.result()


def test_prefetch_cancel_after_completion_removes_the_copy(tmp_path: Path) -> None:
    src = make_src(tmp_path, size=1000)
    manager = ScratchManager(tmp_path / "scratch", 1000)
    prefetcher = Prefetcher(manager, FakeReporter())
    prefetcher.start(src)
    for t in threading.enumerate():
        if t.name.startswith("prefetch"):
            t.join(10)
    assert expected_dest(manager, src).exists()

    prefetcher.cancel()
    prefetcher.cancel()  # nothing in flight: a no-op

    assert list(manager.root.iterdir()) == []
    assert manager.reserve(1000) is True
    assert src.exists()


# --- the tool-owned scratch folder ---------------------------------------------------------


def test_prepare_tool_scratch_creates_marked_subfolder(tmp_path: Path) -> None:
    root = scratch.prepare_tool_scratch(tmp_path / "s")
    assert root == tmp_path / "s" / scratch.TOOL_FOLDER
    assert (root / scratch.MARKER_NAME).is_file()
    assert scratch.is_tool_scratch(root)
    assert scratch.prepare_tool_scratch(tmp_path / "s") == root  # idempotent


def test_prepare_tool_scratch_marks_an_empty_existing_folder(tmp_path: Path) -> None:
    (tmp_path / scratch.TOOL_FOLDER).mkdir()
    root = scratch.prepare_tool_scratch(tmp_path)
    assert scratch.is_tool_scratch(root)


def test_prepare_tool_scratch_refuses_a_foreign_non_empty_folder(tmp_path: Path) -> None:
    folder = tmp_path / scratch.TOOL_FOLDER
    folder.mkdir()
    (folder / "x.txt").write_bytes(b"x")
    with pytest.raises(scratch.ScratchNotOurs):
        scratch.prepare_tool_scratch(tmp_path)
    assert not scratch.is_tool_scratch(folder)
    assert (folder / "x.txt").exists()


# --- folders, and waiting while the stop time comes -------------------------------------------


def test_what_is_in_a_reserved_folder_is_not_counted_twice(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path, 1000)
    folder = tmp_path / "work" / "pieces"
    assert manager.reserve(600, folder)
    folder.mkdir(parents=True)
    (folder / "a.mkv").write_bytes(b"x" * 300)
    (folder / "b.mkv").write_bytes(b"x" * 200)
    assert manager.reserve(400, tmp_path / "out.mkv")
    assert not manager.reserve(1, tmp_path / "more.mkv")


def test_releasing_a_folder_removes_it_with_what_is_in_it(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path, 1000)
    folder = tmp_path / "pieces"
    assert manager.reserve(1000, folder)
    folder.mkdir()
    (folder / "a.mkv").write_bytes(b"x" * 300)
    manager.release(folder)
    assert not folder.exists()
    assert manager.reserve(1000, folder)


def test_waiting_for_a_prefetch_ends_at_the_stop_time(tmp_path: Path) -> None:
    """The copy itself hangs, as on a dead network share."""
    src = tmp_path / "film.mkv"
    src.write_bytes(b"x" * 100)
    go_on = threading.Event()

    class Stuck(FakeReporter):
        def update(self, p: Progress) -> None:
            go_on.wait(30)

    prefetcher = Prefetcher(ScratchManager(tmp_path / "scratch", 1000), Stuck())
    prefetcher.start(src)
    try:
        with (
            stopping.stop_at(datetime.now() + timedelta(seconds=0.5)),
            pytest.raises(stopping.StopRequested),
        ):
            prefetcher.result()
    finally:
        go_on.set()
        prefetcher.cancel()
    assert list((tmp_path / "scratch").iterdir()) == []


def test_giving_up_a_prefetch_ends_at_the_stop_time_and_can_be_done_again(tmp_path: Path) -> None:
    src = tmp_path / "film.mkv"
    src.write_bytes(b"x" * 100)
    hangs, go_on = threading.Event(), threading.Event()

    class Stuck(FakeReporter):
        def update(self, p: Progress) -> None:
            hangs.set()
            go_on.wait(30)

    prefetcher = Prefetcher(ScratchManager(tmp_path / "scratch", 1000), Stuck())
    prefetcher.start(src)
    assert hangs.wait(10)
    try:
        with stopping.stop_at(datetime.now() + timedelta(seconds=0.5)):
            with pytest.raises(stopping.StopRequested):
                prefetcher.cancel()
            prefetcher.cancel(0.01)  # the end of the run waits, but only this long
    finally:
        go_on.set()
        prefetcher.cancel()
    assert list((tmp_path / "scratch").iterdir()) == []


def test_releasing_a_link_leaves_what_it_points_to(tmp_path: Path) -> None:
    elsewhere = tmp_path / "library"
    elsewhere.mkdir()
    (elsewhere / "film.mkv").write_bytes(b"x")
    manager = ScratchManager(tmp_path / "scratch", 1000)
    link = manager.root / "pieces"
    link_folder(link, elsewhere)
    with pytest.raises(ValueError, match="outside the scratch root"):
        manager.release(link)
    assert (elsewhere / "film.mkv").exists()


def test_a_reservation_covers_what_is_there_already(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path, 1000)
    folder = tmp_path / "pieces"
    folder.mkdir()
    (folder / "a.mkv").write_bytes(b"x" * 300)
    assert manager.reserve(1000, folder)


def test_a_kept_folder_counts_with_what_is_in_it(tmp_path: Path) -> None:
    manager = ScratchManager(tmp_path, 1000)
    folder = tmp_path / "pieces"
    assert manager.reserve(1000, folder)
    folder.mkdir()
    (folder / "a.mkv").write_bytes(b"x" * 300)
    manager.keep(folder)
    assert (folder / "a.mkv").is_file()
    assert not manager.reserve(701, tmp_path / "out.mkv")
    assert manager.reserve(700, tmp_path / "out.mkv")


# --- a copy that is still there ------------------------------------------------------------


def _copied(tmp_path: Path) -> tuple[Path, Path, CopyResult]:
    src = make_src(tmp_path)
    dest = tmp_path / "scratch" / "0123abcd-movie.mkv"
    dest.parent.mkdir()
    return src, dest, copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)


def test_a_copy_that_is_still_there_is_checked_and_used_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dest, first = _copied(tmp_path)
    written = dest.stat().st_mtime_ns
    patch_open(monkeypatch, src, on_read=raise_after(0, AssertionError("the original is read")))
    reporter = FakeReporter()
    assert copy_with_progress(src, dest, reporter, chunk=CHUNK) == first
    assert dest.stat().st_mtime_ns == written
    assert reporter.stages == ["check the copy in scratch: movie.mkv"]
    assert reporter.updates[-1].percent == 100.0


def _damage(src: Path, dest: Path) -> None:
    """One byte, as after a power cut: the size and all else are right."""
    data = bytearray(dest.read_bytes())
    data[len(data) // 2] ^= 1
    dest.write_bytes(data)


def _shorten(src: Path, dest: Path) -> None:
    dest.write_bytes(dest.read_bytes()[:-1])


def _new_original(src: Path, dest: Path) -> None:
    src.write_bytes(os.urandom(src.stat().st_size))
    os.utime(src, ns=(1, 1))


def _longer_original(src: Path, dest: Path) -> None:
    st = src.stat()
    src.write_bytes(src.read_bytes() + b"more")
    os.utime(src, ns=(st.st_atime_ns, st.st_mtime_ns))


def _no_record(src: Path, dest: Path) -> None:
    scratch.record_path(dest).unlink()


def _bad_record(src: Path, dest: Path) -> None:
    scratch.record_path(dest).write_bytes(b'{"size": 1')


def _odd_record(src: Path, dest: Path) -> None:
    scratch.record_path(dest).write_bytes(b"[]")


@pytest.mark.parametrize(
    "change",
    [
        _damage,
        _shorten,
        _new_original,
        _longer_original,
        _no_record,
        _bad_record,
        _odd_record,
    ],
)
def test_a_copy_that_is_not_the_original_is_made_again(
    tmp_path: Path, change: Callable[[Path, Path], None]
) -> None:
    src, dest, _ = _copied(tmp_path)
    change(src, dest)
    reporter = FakeReporter()
    result = copy_with_progress(src, dest, reporter, chunk=CHUNK)
    assert dest.read_bytes() == src.read_bytes()
    assert result.sha256 == hashlib.sha256(src.read_bytes()).hexdigest()
    assert reporter.stages[-1] == "copy: movie.mkv"
    again = FakeReporter()
    copy_with_progress(src, dest, again, chunk=CHUNK)
    assert again.stages == ["check the copy in scratch: movie.mkv"]


@pytest.mark.parametrize("change", [_new_original, _longer_original])
def test_a_copy_of_another_version_is_not_even_read(
    tmp_path: Path, change: Callable[[Path, Path], None]
) -> None:
    src, dest, _ = _copied(tmp_path)
    change(src, dest)
    reporter = FakeReporter()
    copy_with_progress(src, dest, reporter, chunk=CHUNK)
    assert reporter.stages == ["copy: movie.mkv"]


def test_a_copy_that_cannot_be_read_is_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad spot on the local disk is not a problem of the film."""
    src, dest, first = _copied(tmp_path)
    patch_open(monkeypatch, dest, on_read=raise_after(1, OSError(errno.EIO, "a bad sector")))
    reporter = FakeReporter()
    assert copy_with_progress(src, dest, reporter, chunk=CHUNK) == first
    assert reporter.stages[-1] == "copy: movie.mkv"


def test_a_copy_that_is_no_good_is_gone_before_the_new_one_takes_its_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dest, _ = _copied(tmp_path)
    _damage(src, dest)
    there: list[bool] = []
    patch_open(
        monkeypatch,
        src,
        on_read=lambda _n: there.append(dest.exists() or scratch.record_path(dest).exists()),
    )
    copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)
    assert there and not any(there)


def test_a_stop_during_the_check_does_not_cost_the_copy(tmp_path: Path) -> None:
    src, dest, first = _copied(tmp_path)
    with (
        stopping.stop_at(datetime.now() - timedelta(seconds=1)),
        pytest.raises(stopping.StopRequested),
    ):
        copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)
    assert scratch.is_kept_copy(dest)
    assert copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK) == first


def test_a_copy_without_room_for_its_record_is_still_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    dest = tmp_path / "movie.mkv"
    scratch.record_path(dest).mkdir()  # it cannot be written
    copy_with_progress(src, dest, FakeReporter(), chunk=CHUNK)
    assert dest.read_bytes() == src.read_bytes()
    assert not scratch.is_kept_copy(dest)


def test_the_record_of_a_copy_goes_with_it_and_takes_no_room(tmp_path: Path) -> None:
    src = make_src(tmp_path, size=1000)
    manager = ScratchManager(tmp_path / "scratch", 1500)
    dest = expected_dest(manager, src)
    assert manager.reserve(1000, dest)
    copy_with_progress(src, dest, FakeReporter())
    assert scratch.record_path(dest).is_file()
    assert manager.reserve(500)  # to the byte
    manager.release(dest)
    assert list(manager.root.iterdir()) == []


def _finished_prefetch(manager: ScratchManager, src: Path) -> Prefetcher:
    prefetcher = Prefetcher(manager, FakeReporter())
    prefetcher.start(src)
    for t in threading.enumerate():
        if t.name.startswith("prefetch"):
            t.join(10)
    return prefetcher


def test_a_finished_prefetch_can_be_kept_for_a_later_run(tmp_path: Path) -> None:
    src = make_src(tmp_path, size=1000)
    manager = ScratchManager(tmp_path / "scratch", 1500)
    _finished_prefetch(manager, src).cancel(keep=True)
    dest = expected_dest(manager, src)
    assert scratch.is_kept_copy(dest)
    assert manager.reserve(1000, dest)  # its reservation is free again


def test_a_prefetch_that_is_kept_before_it_is_whole_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    manager = ScratchManager(tmp_path / "scratch", 10 * 2**20)
    reading, go = gate_reads(monkeypatch, src)
    monkeypatch.setattr(scratch, "_PREFETCH_CHUNK", CHUNK)
    prefetcher = Prefetcher(manager, FakeReporter())
    prefetcher.start(src)
    assert reading.wait(10)
    canceller = threading.Thread(target=lambda: prefetcher.cancel(keep=True))
    canceller.start()
    go.set()
    canceller.join(10)
    assert list(manager.root.iterdir()) == []
    assert manager.reserve(10 * 2**20) is True


def test_a_prefetch_that_ends_while_it_checks_an_old_copy_does_not_cost_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path)
    manager = ScratchManager(tmp_path / "scratch", 10 * 2**20)
    dest = expected_dest(manager, src)
    _finished_prefetch(manager, src).cancel(keep=True)
    reading, go = gate_reads(monkeypatch, dest)
    monkeypatch.setattr(scratch, "_PREFETCH_CHUNK", CHUNK)
    prefetcher = Prefetcher(manager, FakeReporter())
    prefetcher.start(src)
    assert reading.wait(10)
    canceller = threading.Thread(target=lambda: prefetcher.cancel(keep=True))
    canceller.start()
    go.set()
    canceller.join(10)
    assert scratch.is_kept_copy(dest)
    assert manager.reserve(10 * 2**20, dest)


def test_a_library_that_goes_away_does_not_cost_the_copy_that_a_prefetch_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_src(tmp_path, size=1000)
    manager = ScratchManager(tmp_path / "scratch", 1500)
    _finished_prefetch(manager, src).cancel(keep=True)

    def gone(*_args: Any) -> None:
        raise OSError(errno.EIO, "the NAS went away")

    monkeypatch.setattr(scratch, "_reused", gone)
    with pytest.raises(OSError, match="NAS went away"):
        _finished_prefetch(manager, src).result()
    assert scratch.is_kept_copy(expected_dest(manager, src))
    assert manager.reserve(1000, expected_dest(manager, src))


def test_a_dead_library_does_not_cost_the_copy_that_a_prefetch_finds(tmp_path: Path) -> None:
    src = make_src(tmp_path, size=1000)
    manager = ScratchManager(tmp_path / "scratch", 1500)
    dest = expected_dest(manager, src)
    _finished_prefetch(manager, src).cancel(keep=True)
    src.unlink()
    with pytest.raises(FileNotFoundError):
        _finished_prefetch(manager, src).result()
    assert scratch.is_kept_copy(dest)
