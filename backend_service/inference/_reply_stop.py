"""Lets a reply that waits for its engine see that nobody wants it any more.

The thread that makes the reply says how to ask (``stoppable``); an engine that makes requests wait their turn asks
(``stop_asked``) and gives up with ``ReplyStopped``. On any other thread nothing is ever stopped.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager

_reply = threading.local()


class ReplyStopped(RuntimeError):
    """The reply was stopped before the engine started on it."""


@contextmanager
def stoppable(asked: Callable[[], bool]) -> Iterator[None]:
    _reply.stop_asked = asked
    try:
        yield
    finally:
        _reply.stop_asked = None


def stop_asked() -> bool:
    asked = getattr(_reply, "stop_asked", None)
    return bool(asked is not None and asked())
