"""An answer that is made only while its client waits for it (AA-11)."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from fastapi import HTTPException, Request

from backend_service.inference._reply_stop import stoppable
from backend_service.state.replies import StreamingReply


async def _client_leaves(request: Request) -> None:
    """Returns when the connection has closed, or when the server stops: it says the same for both."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


def _nobody_reads(answered: Future) -> None:
    if answered.exception() is None and isinstance(answered.result(), StreamingReply):
        answered.result().gone.set()


async def while_wanted(request: Request, answer: Callable[[], Any]) -> Any:
    """What ``answer`` returns or raises, made on a thread of its own. Once the client has gone or the server stops,
    the work on that thread is told so (``stop_asked``) and nothing waits for it: a route's usual thread would keep the
    server from stopping until the answer is finished."""
    gone, answered = threading.Event(), Future()
    answered.set_running_or_notify_cancel()

    def make() -> None:
        try:
            with stoppable(gone.is_set):
                result = answer()
        except BaseException as exc:  # it belongs to whoever waits
            answered.set_exception(exc)
        else:
            answered.set_result(result)

    threading.Thread(target=contextvars.copy_context().run, args=(make,), name="api-answer", daemon=True).start()
    waiting, leaving = asyncio.wrap_future(answered), asyncio.ensure_future(_client_leaves(request))
    try:
        await asyncio.wait({waiting, leaving}, return_when=asyncio.FIRST_COMPLETED)
        if waiting.done():
            return waiting.result()
        raise HTTPException(status_code=503, detail="The server stopped before the answer was finished.")
    finally:
        leaving.cancel()
        if not waiting.done():
            gone.set()
            waiting.cancel()
            answered.add_done_callback(_nobody_reads)
