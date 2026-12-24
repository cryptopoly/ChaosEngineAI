"""An error that no route expected is answered with a sentence, inside the CORS layer (MS-11).

Outside it the answer has no CORS headers, so the app's window (another origin) read every such error as a lost
connection: "Failed to fetch". The sentence names a full disk and nothing else: no path, no exception text and no
stack, because programs on other computers can get the same answer. Those are in the backend's log.
"""
from __future__ import annotations

import errno
import logging

from starlette.responses import JSONResponse

_log = logging.getLogger("uvicorn.error")

_FULL = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_FULL_ON_WINDOWS = {39, 112}  # ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL

DISK_FULL = ("diskFull", "The disk is full, so this could not be saved. Free some space on it, then try again.")
UNEXPECTED = ("unexpected", "Something went wrong in the app. Try again. If it happens again, Settings > Diagnostics has the "
                            "log with the reason.")


def disk_is_full(error: BaseException | None) -> bool:
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, OSError) and (error.errno in _FULL or getattr(error, "winerror", None) in _FULL_ON_WINDOWS):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


class AnswerUnexpectedErrors:
    """ASGI middleware. Has to be added before ``CORSMiddleware``, which then wraps it."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def watched(message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, watched)
        except Exception as error:
            if started:  # a stream that broke off: too late for another answer
                raise
            _log.exception("Unexpected error in %s %s", scope["method"], scope["path"])
            key, message = DISK_FULL if disk_is_full(error) else UNEXPECTED
            # ``say``: the page has the sentence in all its languages (``backendErrorText``).
            answer = JSONResponse({"detail": {"message": message, "localized": message, "say": {"key": key}}}, 500)
            await answer(scope, receive, send)
