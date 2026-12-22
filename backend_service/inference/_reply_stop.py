"""Lets a reply that waits for its engine see that nobody wants it any more.

The thread that makes the reply says how to ask (``stoppable``); an engine that makes requests wait their turn, or that
says nothing for a long time, asks (``stop_asked``) and gives up with ``ReplyStopped``. On any other thread nothing is
ever stopped. The other way round, an engine that is still busy with a stopped reply says so (``behind_stopped_reply``).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

_reply = threading.local()


class ReplyStopped(RuntimeError):
    """The reply was stopped before the engine had anything of it."""


@contextmanager
def stoppable(asked: Callable[[], bool], behind: Callable[[bool], None] | None = None) -> Iterator[None]:
    """``behind`` is told True when the reply has to wait for a stopped one, and False when that one is out of the way."""
    _reply.stop_asked, _reply.behind = asked, behind
    try:
        yield
    finally:
        _reply.stop_asked = _reply.behind = None


def can_be_stopped() -> bool:
    return getattr(_reply, "stop_asked", None) is not None


def stop_asked() -> bool:
    asked = getattr(_reply, "stop_asked", None)
    return bool(asked is not None and asked())


def behind_stopped_reply(waits: bool) -> None:
    behind = getattr(_reply, "behind", None)
    if behind is not None:
        behind(waits)
