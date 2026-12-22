"""Reading a chat reply from a local model server (llama.cpp, vLLM, MTPLX).

``ReplyStream`` tells a finished reply from one cut short: an ``error`` event, a dropped connection, or a stream that
ends with neither a finish reason nor ``[DONE]``. ``connection_failure`` words a connection that fails or breaks.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
from collections.abc import Iterator
from typing import Any

from backend_service.helpers.request_guards import llama_error
from backend_service.inference._constants import MID_REPLY_SILENCE_SECONDS
from backend_service.inference._ended_engine import EngineLost

# What a request to a local server can raise besides HTTPError: URLError, a refused or reset connection and a timeout
# are OSErrors; a server that closes before or inside its answer raises an HTTPException.
CONNECTION_ERRORS = (OSError, http.client.HTTPException)


def connection_failure(exc: Exception, server: str, *, streaming: bool) -> RuntimeError:
    """The message for a connection to ``server`` that failed before the reply was whole."""
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, TimeoutError):
        if not streaming:
            return RuntimeError(f"{server} gave no reply in time. Try a shorter prompt or a lower token limit.")
        return RuntimeError(
            f"{server} sent nothing for 30 minutes, so the reply was stopped. A very long prompt on a slow GPU or "
            "the CPU can take that long to read; try a shorter prompt or a smaller context."
        )
    if isinstance(exc, urllib.error.URLError) and not isinstance(reason, ConnectionError):
        return RuntimeError(str(reason))
    return _cut(server)


def _cut(server: str) -> EngineLost:
    return EngineLost(f"{server} stopped before the reply was finished. If it does not answer, load the model again.")


class ReplyStream:
    """The JSON chunks of a streamed reply.

    Iteration ends at the end of the reply or where it broke off; ``check`` then raises what went wrong. Two steps, so
    the engine can first pass on text it still holds back (a possible ``<think>`` tag).
    """

    def __init__(self, response: Any, server: str) -> None:
        self._response = response
        self._server = server
        self._failure: RuntimeError | None = None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        finished = begun = False
        try:
            for raw_line in self._response:
                field, _, data = raw_line.decode("utf-8", errors="ignore").strip().partition(":")
                data = data.strip()
                if field == "error":  # how older llama.cpp builds send an error
                    self._failure = llama_error(json.dumps({"error": _json(data) or data}), data)
                    return
                if field != "data":
                    continue
                if data == "[DONE]":
                    return
                chunk = _json(data)
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error"):
                    self._failure = llama_error(data, data)
                    return
                if any(choice.get("finish_reason") for choice in chunk.get("choices") or []):
                    finished = True
                if not begun and _has_output(chunk):
                    begun = True
                    self._wait_at_most(MID_REPLY_SILENCE_SECONDS)
                yield chunk
        except CONNECTION_ERRORS as exc:
            if begun and not finished and isinstance(exc, TimeoutError):
                self._failure = RuntimeError(
                    f"{self._server} stopped in the middle of the reply: nothing came for "
                    f"{MID_REPLY_SILENCE_SECONDS / 60:.0f} minutes."
                )
            elif not finished:
                self._failure = connection_failure(exc, self._server, streaming=True)
            return
        if not finished:
            self._failure = _cut(self._server)

    def _wait_at_most(self, seconds: float) -> None:
        """urllib keeps one time limit for the whole stream and offers no way to change it, so this goes to its socket.
        Where that is not found, the longer limit stays."""
        connection = getattr(getattr(getattr(self._response, "fp", None), "raw", None), "_sock", None)
        if hasattr(connection, "settimeout"):
            connection.settimeout(seconds)

    def check(self) -> None:
        """Raise the failure that ended the stream, if one did."""
        if self._failure is not None:
            raise self._failure


def _has_output(chunk: dict[str, Any]) -> bool:
    deltas = [choice.get("delta") or {} for choice in chunk.get("choices") or []]
    return any(delta.get(key) for delta in deltas for key in ("content", "reasoning_content", "reasoning", "tool_calls"))


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None
