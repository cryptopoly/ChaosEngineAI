"""An HTTP request for a reply in one piece that ends when nobody wants the reply any more (AA-11).

An engine's own server stops writing once the connection is closed. A streamed reply is closed between two words; one
that comes in one piece says nothing until it is finished, so the wait for it looks now and then whether it was stopped.
"""

from __future__ import annotations

import http.client
import selectors
import time
import urllib.request
from typing import Any

from backend_service.inference._reply_stop import ReplyStopped, can_be_stopped, stop_asked

_STOP_CHECK_SECONDS = 0.25


class _Connection(http.client.HTTPConnection):
    def getresponse(self) -> http.client.HTTPResponse:
        give_up = time.monotonic() + self.timeout
        with selectors.DefaultSelector() as answered:
            answered.register(self.sock, selectors.EVENT_READ)
            while not answered.select(min(_STOP_CHECK_SECONDS, max(0.0, give_up - time.monotonic()))):
                if stop_asked():
                    raise ReplyStopped("Stopped before the model had finished its reply.")  # and urllib closes it
                if time.monotonic() >= give_up:
                    raise TimeoutError("timed out")
        return super().getresponse()


class _Handler(urllib.request.HTTPHandler):
    def http_open(self, request: urllib.request.Request) -> Any:
        return self.do_open(_Connection, request)


def open_stoppable(request: urllib.request.Request, *, timeout: float) -> Any:
    """``urlopen``, which raises ``ReplyStopped`` once the reply made on this thread is no longer wanted."""
    if not can_be_stopped():
        return urllib.request.urlopen(request, timeout=timeout)
    return urllib.request.build_opener(_Handler).open(request, timeout=timeout)
