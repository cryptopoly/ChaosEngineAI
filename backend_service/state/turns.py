"""Where a chat turn's message and reply go in the chat's thread.

Every message has an ``id``, unique in its thread, and a turn finds its place by that, never by the words: two messages
can say the same, and the app may have sent the thread back meanwhile, so the objects are not the same either. A reply's
id is its message's with ``-reply`` after it, so the app knows it before the reply is there.

A turn that sends a message again (Retry, ``replaces``) leaves the thread as it is until its reply is there to take
the place of the old ones (chat-end QA 1). ``Turn`` is used with the state lock held.

A window may show fewer messages than are saved, so it names by id the one it means, and those it removes or replaces;
all else stays.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import HTTPException

from backend_service.state.replies import reply_running

_REPLY = "-reply"
_GONE = "That message is no longer in this chat."
NO_WORDS = "The model wrote no answer, so the chat is as it was."


def give_message_ids(sessions: list[dict[str, Any]], *, just_read: bool = False) -> bool:
    """An id for every message without one of its own: those of an earlier version, and those a client or the app itself
    added. True when one was given. ``just_read``, for the chats file at the start: the same thread gets the same ids
    each time, so an open window still knows them after a restart. Any other time no two messages get the same one,
    since a chat may be joined with a saved one."""
    given = False
    for session in sessions:
        messages = [m for m in session.get("messages") or [] if isinstance(m, dict)]
        seen: set[str] = set()
        without = []
        for n, message in enumerate(messages):
            own = message.get("id")
            if isinstance(own, str) and own and own not in seen:
                seen.add(own)
            else:
                without.append((n, message))
        for n, message in without:
            message["id"] = f"m{n}" if just_read else uuid.uuid4().hex
            while message["id"] in seen:
                message["id"] += "a"
            seen.add(message["id"])
            given = True
    return given


def delete_message(session: dict[str, Any], message_id: str) -> None:
    """Remove this one message; nothing when it is gone already."""
    at = _place(session["messages"], message_id)
    if at is not None:
        del session["messages"][at]


def _place(messages: list[dict[str, Any]], message_id: str) -> int | None:
    return next((n for n, m in enumerate(messages) if m.get("id") == message_id), None)


def named_place(messages: list[dict[str, Any]], message_id: str | None, position: int) -> int:
    """Where the message is that a request is for: by its id, or at ``position`` for a client that sends no id."""
    if message_id is None:
        return position
    at = _place(messages, message_id)
    if at is None:
        raise HTTPException(status_code=409, detail=_GONE)
    return at


def refuse_impossible_retry(state: Any, session_id: str | None, replaces: list[str] | None) -> None:
    """A message is sent again only in a chat that has it and in which no other reply is being written (QA 2)."""
    if not replaces:
        return
    with state._lock:  # noqa: SLF001
        session = next((s for s in state.chat_sessions if s.get("id") == session_id), None)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        if reply_running(state, session["id"]):
            raise HTTPException(status_code=409, detail="A reply is still being written in this chat. Wait for it or "
                                                        "stop it, then try again.")
        if _place(session["messages"], replaces[0]) is None:
            raise HTTPException(status_code=409, detail=_GONE)


class Turn:
    """One message and its reply. ``earlier``: the messages before it, as the model reads them."""

    def __init__(self, session: dict[str, Any], prompt: str, *, message_id: str | None, replaces: list[str] | None) -> None:
        messages = session["messages"]
        self._session = session
        self.replaces: set[str] | None = None
        self.earlier: list[dict[str, Any]] = messages
        if replaces:
            at = _place(messages, replaces[0])
            if at is None:
                raise HTTPException(status_code=409, detail=_GONE)
            self.earlier = messages[:at]
            # Its reply too, listed or not: one that was stopped for this turn may be saved after this one began.
            self.replaces = {*replaces, f"{replaces[0]}{_REPLY}"}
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
            at = next((n for n, m in enumerate(messages) if m.get("id") in self.replaces), None)
            if at is not None:
                kept = [m for m in messages[at:] if m.get("id") not in self.replaces]
                messages[at:] = [self.message, reply, *kept]
            return
        own = _place(messages, self.message["id"])
        if own is not None:
            there = _place(messages, self._reply_id)  # what there was of it, when the app sent the thread back
            if there is not None:
                messages[there] = reply
            else:
                messages.insert(own + 1, reply)

    def take_back(self) -> bool:
        """Remove the message again (a call that failed); True when that changed the thread."""
        own = _place(self._session["messages"], self.message["id"]) if self.replaces is None else None
        if own is not None:
            del self._session["messages"][own]
        return own is not None
