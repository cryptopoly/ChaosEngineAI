"""Where a chat turn's message and reply go in the chat's thread.

Every message has an ``id``, unique in its thread, and a turn finds its place by that, never by the words: two messages
can say the same, and the app may have sent the thread back meanwhile, so the objects are not the same either. A reply's
id is its message's with ``-reply`` after it, so the app knows it before the reply is there.

A turn that sends a message again (Retry, ``replaceFrom``) leaves the thread as it is until its reply is there to take
the place of the old ones (chat-end QA 1). ``Turn`` is used with the state lock held.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import HTTPException

from backend_service.state.replies import reply_running

_REPLY = "-reply"
_GONE = "That message is no longer in this chat, so it cannot be sent again."
NO_WORDS = "The model wrote no answer, so the chat is as it was."


def give_message_ids(sessions: list[dict[str, Any]]) -> None:
    """An id for every message without one: those of an earlier version, and those a client or the app itself added.
    The same thread gets the same ids each time, so an open window still knows them after a restart."""
    for session in sessions:
        messages = [m for m in session.get("messages") or [] if isinstance(m, dict)]
        taken = {m.get("id") for m in messages}
        for n, message in enumerate(messages):
            if not message.get("id"):
                message["id"] = f"m{n}"
                while message["id"] in taken:
                    message["id"] += "a"
                taken.add(message["id"])


def _place(messages: list[dict[str, Any]], message_id: str) -> int | None:
    return next((n for n, m in enumerate(messages) if m.get("id") == message_id), None)


def refuse_impossible_retry(state: Any, session_id: str | None, replace_from: str | None) -> None:
    """A message is sent again only in a chat that has it and in which no other reply is being written (QA 2)."""
    if replace_from is None:
        return
    with state._lock:  # noqa: SLF001
        session = next((s for s in state.chat_sessions if s.get("id") == session_id), None)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        if reply_running(state, session["id"]):
            raise HTTPException(status_code=409, detail="A reply is still being written in this chat. Wait for it or "
                                                        "stop it, then try again.")
        if _place(session["messages"], replace_from) is None:
            raise HTTPException(status_code=409, detail=_GONE)


class Turn:
    """One message and its reply. ``earlier``: the messages before it, as the model reads them."""

    def __init__(self, session: dict[str, Any], prompt: str, *, message_id: str | None, replace_from: str | None) -> None:
        messages = session["messages"]
        self._session = session
        self.replaces: set[Any] | None = None
        self.earlier: list[dict[str, Any]] = messages
        if replace_from is not None:
            at = _place(messages, replace_from)
            if at is None:
                raise HTTPException(status_code=409, detail=_GONE)
            self.earlier = messages[:at]
            self.replaces = {m.get("id") for m in messages[at:]}
        taken = message_id is None or _place(messages, message_id) is not None
        self.message: dict[str, Any] = {
            "id": uuid.uuid4().hex if taken else message_id, "role": "user", "text": prompt, "metrics": None,
            "createdAt": int(time.time() * 1000)}
        self._reply_id = f"{self.message['id']}{_REPLY}"

    def begin(self) -> None:
        if self.replaces is None:
            self._session["messages"].append(self.message)

    def answer(self, reply: dict[str, Any]) -> None:
        """Put the reply in its place. It is dropped when its message is gone: deleted, or sent again meanwhile."""
        reply["id"] = self._reply_id
        messages = self._session["messages"]
        if self.replaces is not None:
            at = next((n for n, m in enumerate(messages) if self._replaced(m)), None)
            if at is not None:
                kept = [m for m in messages[at:] if not self._replaced(m)]
                messages[at:] = [self.message, reply, *kept]
            return
        own = _place(messages, self.message["id"])
        if own is not None:
            there = _place(messages, self._reply_id)  # what there was of it, when the app sent the thread back
            if there is not None:
                messages[there] = reply
            else:
                messages.insert(own + 1, reply)

    def _replaced(self, message: dict[str, Any]) -> bool:
        assert self.replaces is not None
        # A reply that was stopped for this one may have been saved after this one began.
        return str(message.get("id")).removesuffix(_REPLY) in self.replaces or message.get("id") in self.replaces

    def take_back(self) -> bool:
        """Remove the message again (a call that failed); True when that changed the thread."""
        own = _place(self._session["messages"], self.message["id"]) if self.replaces is None else None
        if own is not None:
            del self._session["messages"][own]
        return own is not None
