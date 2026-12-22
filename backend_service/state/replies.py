"""What every reply of the chat model shares, whoever asked for it: the count of replies being written
(``active_requests``), the thread a streamed reply is made on, the response that sends it, and the words for an error."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterator
from typing import Any

from starlette.responses import StreamingResponse

from backend_service.inference._reply_stop import stoppable


class ReplyCount:
    """One reply being written. ``begin`` raises ``active_requests``; leaving the block or ``end`` lowers it, once.

    A render waits for this count before it unloads the chat model, so one reply that forgets to lower it makes every
    later render wait for half an hour (BC-01).
    """

    def __init__(self, state: Any) -> None:
        self._state = state
        self._counted = False

    def begin(self) -> None:
        with self._state._lock:  # noqa: SLF001
            if not self._counted:
                self._counted = True
                self._state.active_requests += 1

    def end(self) -> None:
        with self._state._lock:  # noqa: SLF001
            if self._counted:
                self._counted = False
                self._state.active_requests = max(0, self._state.active_requests - 1)

    def __enter__(self) -> "ReplyCount":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.end()


def on_own_thread(frames: Iterator[str], *, name: str, gone: threading.Event, stopped: Callable[[], bool],
                  finished: Callable[[], None] | None = None) -> Iterator[str]:
    """Make ``frames`` on a thread of their own, starting now, and return the frames for the response to send.

    The reader can go away at any moment (Stop, a closed window, a lost connection). That sets ``gone`` and nothing
    else: ``frames`` always runs to its end here, so its saving and its clean-up happen once, and never in the server's
    event loop, which is where a dropped response would otherwise close it. ``stopped`` says whether the reply is still
    wanted, for an engine that lets it wait behind another one. ``finished`` runs after the last frame.
    """
    ready: queue.Queue[str | None] = queue.Queue()

    def make() -> None:
        try:
            with stoppable(stopped):
                for frame in frames:
                    if not gone.is_set():
                        ready.put(frame)
        finally:
            ready.put(None)
            if finished is not None:
                finished()

    threading.Thread(target=make, name=name, daemon=True).start()

    def relay() -> Iterator[str]:
        try:
            while (frame := ready.get()) is not None:
                yield frame
        finally:
            gone.set()

    return relay()


class StreamingReply(StreamingResponse):
    """A streamed reply that sets ``gone`` when the response is over, whichever way: read to the end, or dropped by the
    client. Nothing else says so in time: a dropped response is only forgotten, and its frames are closed whenever
    Python next collects garbage."""

    def __init__(self, content: Any, *, gone: threading.Event, **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self.gone = gone

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.gone.set()


def error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__
