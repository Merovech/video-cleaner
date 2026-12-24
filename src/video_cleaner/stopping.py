"""The stop signal: ends whatever is going on when the stop time comes.

`stop_at` sets the time for the block it encloses. `check` is called by everything that can take
long (`tools.run_tool` before and while a tool runs, the copy loop between chunks, the subtitle
client before a request) and raises `StopRequested` once the time has come. That travels the
same way as Ctrl+C: the tool is stopped, partial files are removed on the way out, and whoever
started the work records where it was.
Delivery into the completed folder has no check in it, so it is never cut short.

There is one signal for the whole process, not a parameter of every stage: a run holds the
single-instance lock, and its worker threads have to see the signal too.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime

_SLICE_S = 0.5


class StopRequested(BaseException):
    """The stop time has come.

    Like KeyboardInterrupt this is not an `Exception`: the handlers that carry on after any
    error of a single file must not carry on after this.
    """


_stop_due: Callable[[], bool] | None = None


@contextmanager
def stop_at(
    deadline: datetime | None, now: Callable[[], datetime] = datetime.now
) -> Iterator[None]:
    """Inside the block `check` raises once *now* has reached *deadline* (never, for None)."""
    global _stop_due
    before = _stop_due
    _stop_due = None if deadline is None else lambda: now() >= deadline
    try:
        yield
    finally:
        _stop_due = before


def check() -> None:
    """Raise `StopRequested` if the stop time has come."""
    due = _stop_due
    if due is not None and due():
        raise StopRequested


def sleep(seconds: float) -> None:
    """`time.sleep` that raises `StopRequested` as soon as the stop time comes."""
    until = time.monotonic() + seconds
    while (left := until - time.monotonic()) > 0:
        check()
        time.sleep(min(left, _SLICE_S))
