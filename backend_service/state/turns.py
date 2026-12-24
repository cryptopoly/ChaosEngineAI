"""Where a chat turn's message and reply go in the chat's thread.

Every message has an ``id``, unique in its thread, and a turn finds its place by that, never by the words: two messages
can say the same, and the app may have sent the thread back meanwhile, so the objects are not the same either. A reply's
id is its message's with ``-reply`` after it, so the app knows it before the reply is there.

A turn that sends a message again (Retry, ``replaces``) leaves the thread as it is until its reply is there to take
the place of the old ones (chat-end QA 1). ``Turn`` is used with the state lock held.

A stopped turn may still wait for its engine when the next one starts, and end before or after it. The newest reply to
a question takes the place of the others, whichever ends first, and of the replies to later messages that go with it; no
other reply is dropped (chat-end QA2 2).

A window may show fewer messages than are saved, so it names by id the one it means, and those it removes or replaces;
all else stays.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import HTTPException

from backend_service.state.chat_pictures import picture_file
from backend_service.state.replies import ReplyCount, reply_running, turns_running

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


def delete_message(state: Any, session: dict[str, Any], message_id: str) -> None:
    """Remove this one message; nothing when it is gone already. One that a turn has not saved yet is not saved."""
    for turn in turns_running(state, session["id"]):
        turn.deleted.add(message_id)
    at = _place(session["messages"], message_id)
    if at is not None:
        del session["messages"][at]


def restore_message(state: Any, session: dict[str, Any], message: dict[str, Any], before: list[str]) -> None:
    """Undo of ``delete_message``: put the message back after the nearest of those ``before`` it (their ids, in order)
    that is still there. Nothing when it is there already. Of its pictures it keeps the names: a window can hold one it
    has just sent as a ``data:`` address, which would go into the chats file whole."""
    for turn in turns_running(state, session["id"]):
        turn.deleted.discard(message["id"])
    messages = session["messages"]
    if _place(messages, message["id"]) is None:
        if images := message.pop("images", None):
            names = [name for name in images if picture_file(state, session["id"], name)]
            message.update({"images": names} if names else {})
        places = (_place(messages, own) for own in reversed(before))
        messages.insert(next((at + 1 for at in places if at is not None), 0), message)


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
        if _place(session["messages"], replaces[0]) is None and not any(
                turn.message["id"] == replaces[0] for turn in turns_running(state, session["id"])):
            raise HTTPException(status_code=409, detail=_GONE)


def message_to_send_again(state: Any, session_id: str | None, replaces: list[str] | None) -> dict[str, Any] | None:
    """The message a Retry is for, in the chat or in a turn that has not saved it yet."""
    if not replaces or session_id is None:
        return None
    with state._lock:  # noqa: SLF001
        session = next((s for s in state.chat_sessions if s.get("id") == session_id), None) or {}
        known = [*session.get("messages", ()), *(turn.message for turn in turns_running(state, session_id))]
        return next((message for message in known if message.get("id") == replaces[0]), None)


class Turn:
    """One message and its reply, which ``counted`` counts. ``earlier``: the messages before it, as the model reads them.
    ``deleted``: what the user deleted while the turn runs."""

    def __init__(self, state: Any, counted: ReplyCount, session: dict[str, Any], prompt: str, *,
                 message_id: str | None, replaces: list[str] | None, pictures: list[str] | None = None) -> None:
        messages = session["messages"]
        self._session = session
        taken = message_id is None or _place(messages, message_id) is not None
        self.message: dict[str, Any] = {
            "id": uuid.uuid4().hex if taken else message_id, "role": "user", "text": prompt, "metrics": None,
            "createdAt": int(time.time() * 1000), **({"images": pictures} if pictures else {})}
        self._reply_id = f"{self.message['id']}{_REPLY}"
        self.deleted: set[str] = set()
        self.replaces: set[str] | None = None
        self.earlier: list[dict[str, Any]] = messages
        self._question = {self.message["id"]}  # the ids its question has or had: a new one each time it is sent
        self._older: list[Turn] = []  # stopped turns with the same question, or with a later one that goes too
        self._outdated = False
        if replaces:
            self.replaces = set(replaces)
            self._question.add(replaces[0])
            questions = set(self._question)  # with those of later messages that go too
            for turn in reversed(turns_running(state, session["id"])):  # a newer one knows more of the ids
                if turn._question & (questions | self.replaces):
                    self._older.append(turn)
                    questions |= turn._question
                    if turn._question & self._question:
                        self._question |= turn._question
                    if turn.message["id"] in replaces:  # shown in the window, and not in the place of these yet
                        self.replaces |= turn.replaces or set()
            # Each with its reply, listed or not: a stopped one may be saved after this turn began.
            self.replaces |= {f"{question}{reply}" for question in questions for reply in ("", _REPLY)}
            at = self._first_replaced()
            if at is None:
                raise HTTPException(status_code=409, detail=_GONE)
            self.earlier = messages[:at]
        counted.turn = self

    def _first_replaced(self) -> int | None:
        return next((n for n, m in enumerate(self._session["messages"]) if m.get("id") in self.replaces), None)

    def begin(self) -> None:
        if self.replaces is None:
            self._session["messages"].append(self.message)

    def answer(self, reply: dict[str, Any]) -> None:
        """Put the reply in its place, or at the end when that is gone. It is left out only when the user deleted it, or
        asked again meanwhile and has the newer reply."""
        reply["id"] = self._reply_id
        if self._outdated:
            return
        for turn in self._older:
            turn._outdated = True
        messages = self._session["messages"]
        if self.replaces is not None:
            at = self._first_replaced()
            at = len(messages) if at is None else at
            kept = [m for m in messages[at:] if m.get("id") not in self.replaces]
            messages[at:] = [*(m for m in (self.message, reply) if m["id"] not in self.deleted), *kept]
        elif self._reply_id not in self.deleted:
            own, there = _place(messages, self.message["id"]), _place(messages, self._reply_id)
            if there is not None:  # what there was of it, when the app sent the thread back
                messages[there] = reply
            else:
                messages.insert(len(messages) if own is None else own + 1, reply)

    def take_back(self) -> bool:
        """Remove the message again (a call that failed); True when that changed the thread."""
        own = _place(self._session["messages"], self.message["id"]) if self.replaces is None else None
        if own is not None:
            del self._session["messages"][own]
        return own is not None
