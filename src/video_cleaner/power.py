"""Low system impact while the tool works: below-normal priority, keep-awake, nothing left behind.

Tool processes (ffmpeg, ffprobe, mkvmerge) start at below-normal priority so the PC stays usable
during a night of encoding: ``BELOW_NORMAL_PRIORITY_CLASS`` on Windows, ``nice`` +10 elsewhere
(applied right after the spawn: ``preexec_fn`` is unsafe with the survey's worker threads).
During `run` the machine is kept from sleeping (``SetThreadExecutionState`` on Windows, a no-op
elsewhere); the state is restored when the run ends, however it ends.

When this process is killed (Task Manager, a crash) it cannot stop the tools it started, and an
ffmpeg would encode on for hours. On Windows they are therefore put into a job object, which the
system ends together with them as soon as this process is gone.
"""

from __future__ import annotations

import functools
import logging
import os
import subprocess  # nosec B404 - for its type only
import sys
from collections.abc import Iterator
from contextlib import contextmanager

_log = logging.getLogger(__name__)

_WINDOWS = sys.platform == "win32"
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
# Unix "niceness": a process's scheduling priority, from -20 (most favoured) to 19 (least).
# The name is because a higher value makes the process "nicer" to the others, which then get
# the CPU first. Raising it by 10 is the Unix counterpart of Windows' below-normal priority.
NICE_INCREMENT = 10
_KILL_ON_JOB_CLOSE = 0x2000
_EXTENDED_LIMITS = 9
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def creation_flags() -> int:
    """`subprocess.Popen` ``creationflags`` that start the child at below-normal priority."""
    return BELOW_NORMAL_PRIORITY_CLASS if _WINDOWS else 0


def _renice(pid: int, increment: int) -> None:  # pragma: no cover - POSIX only
    current = os.getpriority(os.PRIO_PROCESS, pid)  # type: ignore[attr-defined,unused-ignore]
    os.setpriority(os.PRIO_PROCESS, pid, current + increment)  # type: ignore[attr-defined,unused-ignore]


def lower_priority(pid: int) -> None:
    """Off Windows: nice the freshly started *pid*. Best effort: a failure is only logged."""
    if _WINDOWS:
        return
    try:
        _renice(pid, NICE_INCREMENT)
    except OSError as exc:
        _log.debug("could not lower the priority of process %d: %s", pid, exc)


@functools.cache
def _job_object() -> int | None:  # pragma: no cover - seen only from outside, by killing it
    """A job object whose processes end when its only handle is closed: when this one ends."""
    import ctypes

    class Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        _fields_ = (
            ("times", ctypes.c_int64 * 2),
            ("flags", ctypes.c_uint32),
            ("working_set", ctypes.c_size_t * 2),
            ("active_processes", ctypes.c_uint32),
            ("affinity", ctypes.c_size_t),
            ("classes", ctypes.c_uint32 * 2),
            ("io_counters", ctypes.c_uint64 * 6),
            ("memory", ctypes.c_size_t * 4),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    job = kernel32.CreateJobObjectW(None, None)  # no security attributes: never inherited
    limits = Limits(flags=_KILL_ON_JOB_CLOSE)
    if not job or not kernel32.SetInformationJobObject(
        ctypes.c_void_p(job), _EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)
    ):
        error = ctypes.get_last_error()  # type: ignore[attr-defined,unused-ignore]
        _log.debug("no job object for the tools: error %d", error)
        return None
    return int(job)


def _assign_to_job(handle: int) -> None:  # pragma: no cover - seen only from outside
    import ctypes

    job = _job_object()
    if job is None:
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined,unused-ignore]
    if not kernel32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(handle)):
        error = ctypes.get_last_error()  # type: ignore[attr-defined,unused-ignore]
        _log.debug("a tool was not put into the job object: error %d", error)


def end_with_this_process(proc: subprocess.Popen[str]) -> None:
    """On Windows: have *proc*, and what it starts, end when this process does. Best effort."""
    handle = getattr(proc, "_handle", None)
    if _WINDOWS and handle is not None:
        _assign_to_job(int(handle))


def _set_execution_state(flags: int) -> None:  # pragma: no cover - replaced in every test
    import ctypes

    ctypes.windll.kernel32.SetThreadExecutionState(flags)  # type: ignore[attr-defined,unused-ignore]


@contextmanager
def keep_awake() -> Iterator[None]:
    """Keep the system from sleeping for the duration of the block (Windows; no-op elsewhere)."""
    if not _WINDOWS:
        yield
        return
    _set_execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        _set_execution_state(ES_CONTINUOUS)
