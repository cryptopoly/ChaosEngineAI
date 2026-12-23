"""What one poll of the app's window carries (PF-5).

``GET /api/workspace`` holds every chat with every message and the whole model list. A window asks for it every five
seconds, so it says what it has already and gets the rest: 200 chats were 5.8 MB each time, and are nothing now while
they stay the same. A chat comes without its messages. The window asks for those when the chat opens, and again when
its ``rev`` moves.

All that a window has is one number, ``<run>-<n>``: each part keeps the number of its last change, and an answer holds
the parts with a higher one. Nothing is remembered about a window, so an answer that is lost or comes late does no harm.
"""

from __future__ import annotations

import copy
import re
import uuid
from threading import Lock
from typing import Any

from backend_service.helpers import persistence

_PAGE = re.compile(r"\bpage=([0-9a-z-]{1,40})")
_PARTS = ("featuredModels", "library", "benchmarks")


def known_to_page(accept: str | None) -> str | None:
    """What the asking window has, from ``Accept: application/json;page=<known>``; ``None`` for any other client, which
    gets everything. In this header since a page may send no other one of its own to the backend (CORS, ``app.py``)."""
    found = _PAGE.search(accept or "")
    return found[1] if found else None


class PageAnswers:
    def __init__(self) -> None:
        self._run = uuid.uuid4().hex[:8]  # a backend that starts again counts anew
        self._count = 0
        self._parts: dict[str, tuple[Any, int]] = {}
        self._chats: dict[str, tuple[Any, dict[str, Any], int]] = {}
        self._lock = Lock()

    def trim(self, payload: dict[str, Any], known: str) -> dict[str, Any]:
        """``payload`` without what the window has. ``chatRows`` are the chats that changed, ``chatIds`` all of them in
        their order when that changed."""
        run, _, number = known.partition("-")
        since = int(number) if run == self._run and number.isdecimal() else 0
        chats = payload.pop("chatSessions")
        ids = [chat["id"] for chat in chats]
        with self._lock:
            for part in _PARTS:
                if self._changed_at(part, payload[part]) <= since:
                    del payload[part]
            if self._changed_at("chatIds", ids) > since:
                payload["chatIds"] = ids
                self._chats = {id_: self._chats[id_] for id_ in ids if id_ in self._chats}
            payload["chatRows"] = [row for chat in chats for row, at in [self._row(chat)] if at > since]
            payload["known"] = f"{self._run}-{self._count}"
        return payload

    def chat(self, session: dict[str, Any]) -> dict[str, Any]:
        """A copy of the whole chat (state lock held), with the ``rev`` that its row has."""
        with self._lock:
            row, _ = self._row(session)
        return {**copy.deepcopy(session), "messageCount": row["messageCount"], "rev": row["rev"]}

    def _changed_at(self, part: str, value: Any) -> int:
        kept = self._parts.get(part)
        if kept is None or kept[0] != value:
            self._count += 1
            kept = self._parts[part] = (copy.deepcopy(value), self._count)  # it may be changed in place later
        return kept[1]

    def _row(self, session: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """The chat without its messages, and when it last changed."""
        fields = dict(session)  # in one step: a reply may add a key meanwhile
        fields["messageCount"] = len(fields.pop("messages", None) or [])
        # Another object after each save that found this chat changed, its messages included. Reading them all here, to
        # compare, would take longer than the rest of the answer.
        saved = persistence._SAVED_CHATS.get(session["id"])  # noqa: SLF001
        kept = self._chats.get(session["id"])
        if kept is None or kept[0] is not saved or kept[1] != fields:
            self._count += 1
            kept = self._chats[session["id"]] = (saved, copy.deepcopy(fields), self._count)
        return {**kept[1], "rev": f"{self._run}-{kept[2]}"}, kept[2]
