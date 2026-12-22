"""Stop for the request the MLX worker is busy with.

``serve`` reads stdin on a thread of its own, so a cancel for the running request arrives while it runs. The work looks
for it (``asked``) after every token, and the prompt reading at every step it reports (``check``). A cancelled request
ends with a normal last line, so the next one can start.
"""

from __future__ import annotations

_running: int | None = None
_asked: set[int] = set()


class RequestCancelled(BaseException):
    """Not an ``Exception``: whatever fails here falls back to another way to write the reply, and this must not."""


def started(request_id: int | None) -> None:
    global _running
    _running = request_id


def ended() -> None:
    _asked.discard(_running)
    started(None)


def ask(request_id: int) -> None:
    """Kept until the request ends: it may be read before the request has started."""
    _asked.add(request_id)


def asked() -> bool:
    return _running in _asked


def check(*_progress: int) -> None:
    """As a progress callback, or between two steps of work that has nothing to keep."""
    if asked():
        raise RequestCancelled
