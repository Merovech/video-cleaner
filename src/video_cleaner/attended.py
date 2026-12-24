"""Is somebody at the terminal?

A program started by a scheduler can have a console of its own that nobody sees, and it looks
like a terminal in every other way. The one reliable sign of a person is a key press, so a
question that would hold up an unattended night is only asked after one.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

_POLL_S = 0.2


def enter_pressed() -> bool:
    """Whether Enter was pressed since the last call; what was typed is thrown away."""
    if sys.platform == "win32":
        import msvcrt

        found = False
        while msvcrt.kbhit():
            found = msvcrt.getwch() in "\r\n" or found
        return found
    import select

    if not select.select([sys.stdin], [], [], 0)[0]:
        return False
    return sys.stdin.readline() != ""  # "" is the end of the input: nobody


def wait_for_enter(
    seconds: float,
    *,
    pressed: Callable[[], bool] = enter_pressed,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """True as soon as somebody presses Enter, False when nobody has within *seconds*."""
    end = clock() + seconds
    while not pressed():
        if clock() >= end:
            return False
        sleep(_POLL_S)
    return True
