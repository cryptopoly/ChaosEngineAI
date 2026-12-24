"""The app's own HTTP server."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from typing import Any

import uvicorn


class Server(uvicorn.Server):
    """uvicorn, which tells every open request when it stops: to the app it is as if the client had left, so an answer
    or a stream that is still being made ends, and the stop does not wait for it (AA-11). uvicorn 0.44, which the app
    ships, says so itself; 0.58 waits until every request has ended, and an event stream never does."""

    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self._stops, app = asyncio.Event(), config.app

        async def told(scope: Any, receive: Any, send: Any) -> None:
            await app(scope, self._or_the_stop(receive) if scope["type"] == "http" else receive, send)

        config.app = told

    def _or_the_stop(self, receive: Any) -> Any:
        async def heard() -> Any:
            message, stops = asyncio.ensure_future(receive()), asyncio.ensure_future(self._stops.wait())
            try:
                await asyncio.wait({message, stops}, return_when=asyncio.FIRST_COMPLETED)
                return message.result() if message.done() else {"type": "http.disconnect"}
            finally:
                message.cancel()
                stops.cancel()

        return heard

    async def shutdown(self, *args: Any, **kwargs: Any) -> None:
        self._stops.set()
        await super().shutdown(*args, **kwargs)


def serve(app: Any, host: str, port: int) -> None:
    """Until the server is told to stop. Ends the program with uvicorn's own code when it could not start."""
    server = Server(uvicorn.Config(app, host=host, port=port))
    with contextlib.suppress(KeyboardInterrupt):
        server.run()
    if not server.started:
        sys.exit(3)
