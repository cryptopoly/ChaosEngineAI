"""How long a model download goes on trying while the connection is lost (chat, pictures, clips, music and voices)."""

from __future__ import annotations

import time
from typing import Callable

# About eight minutes with nothing new; the tries themselves come on top.
PAUSES_S = (5.0, 10.0, 20.0, 40.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0)
_CHECK_EVERY_S = 0.25

LOST = (
    "The connection to Hugging Face was lost and did not come back. What is already here is kept: check the connection "
    "and start the download again."
)


class Tries:
    """The pauses of one download. A try that got further than every one before it starts the pauses over."""

    def __init__(self) -> None:
        self._next = 0
        self._most = 0

    def wait(self, downloaded_bytes: int, stopped: Callable[[], bool]) -> bool:
        """Wait before the next try. False when there is none left, or as soon as the download was stopped."""
        if downloaded_bytes > self._most:
            self._next, self._most = 0, downloaded_bytes
        if self._next >= len(PAUSES_S):
            return False
        until = time.monotonic() + PAUSES_S[self._next]
        self._next += 1
        while time.monotonic() < until:
            if stopped():
                return False
            time.sleep(_CHECK_EVERY_S)
        return not stopped()
