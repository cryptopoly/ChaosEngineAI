"""What every reply of the chat model shares, whoever asked for it: the count of replies being written
(``active_requests``), the thread a streamed reply is made on, the response that sends it, what to say when it fails,
and the thread's messages as the model gets them."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from starlette.responses import StreamingResponse

from backend_service.helpers.request_guards import ContextFull
from backend_service.inference._ended_engine import EngineLost, forget_ended_engine
from backend_service.inference._reply_stop import stoppable
from backend_service.inference._server_reply import CONNECTION_ERRORS
from backend_service.state._helpers import _build_history_with_reasoning, _estimate_tokens, _history_token_budget
from backend_service.state.chat_documents import document_tokens, documents_cut, with_less_of_the_documents


class ReplyCount:
    """One reply being written. ``begin`` raises ``active_requests``; leaving the block or ``end`` lowers it, once.

    A render waits for this count before it unloads the chat model, so one reply that forgets to lower it makes every
    later render wait for half an hour (BC-01). ``begin`` names the chat the reply is for, when it is for one;
    ``stopped`` says whether the user has stopped it (see ``reply_running``), ``turn`` where it goes in the chat.
    """

    def __init__(self, state: Any, stopped: Callable[[], bool] = lambda: False) -> None:
        self._state = state
        self._counted = False
        self.session_id: str | None = None
        self.stopped = stopped
        self.turn: Any = None

    def begin(self, session_id: str | None = None) -> None:
        with self._state._lock:  # noqa: SLF001
            if not self._counted:
                self._counted, self.session_id = True, session_id
                self._state.active_requests += 1
                self._state.__dict__.setdefault("_replies_running", []).append(self)

    def end(self) -> None:
        with self._state._lock:  # noqa: SLF001
            if self._counted:
                self._counted = False
                self._state.active_requests = max(0, self._state.active_requests - 1)
                self._state._replies_running.remove(self)  # noqa: SLF001

    def __enter__(self) -> "ReplyCount":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.end()


def reply_running(state: Any, session_id: str) -> bool:
    """A reply is being written in this chat, and nobody has stopped it (state lock held)."""
    return any(reply.session_id == session_id and not reply.stopped()
               for reply in state.__dict__.get("_replies_running", ()))


def turns_running(state: Any, session_id: str) -> list[Any]:
    """The turns of this chat that have not saved their reply yet, stopped ones too (state lock held)."""
    return [reply.turn for reply in state.__dict__.get("_replies_running", ())
            if reply.session_id == session_id and reply.turn is not None]


class TurnStop:
    """One chat turn's own stop. ``event`` is set when its window is gone, or when Stop was asked and a newer turn of
    the chat takes over the chat's cancel flag before this one has seen it. In force from ``begin``, which comes before
    the turn loads its model, to ``end``."""

    def __init__(self, state: Any) -> None:
        self.event = threading.Event()
        self._state = state
        self._session_id: str | None = None
        self._was_asked = False

    def begin(self, session_id: str) -> None:
        with self._state._lock:  # noqa: SLF001
            self._session_id = session_id
            turns = self._state.__dict__.setdefault("_chat_turn_stops", {})
            previous = turns.get(session_id)
            if previous is not None and self._state.is_chat_cancel_requested(session_id):
                previous.event.set()
            turns[session_id] = self
            self._state.clear_chat_cancel(session_id)  # a Stop meant for an earlier turn does not end this one

    def _in_force(self) -> bool:
        return self._session_id is not None and self._state._chat_turn_stops.get(self._session_id) is self  # noqa: SLF001

    def asked(self) -> bool:
        return self.event.is_set() or self._was_asked or (
            self._in_force() and self._state.is_chat_cancel_requested(self._session_id))

    def end(self) -> None:
        with self._state._lock:  # noqa: SLF001
            if self._in_force():  # else the flag is a newer turn's
                self._was_asked = self._state.is_chat_cancel_requested(self._session_id)
                del self._state._chat_turn_stops[self._session_id]  # noqa: SLF001
                self._state.clear_chat_cancel(self._session_id)


# A chat reply sends this while it has nothing else to say, so the page can tell a model that still reads the prompt
# (or loads, or waits for a tool) from a backend that is gone. A comment line, which every reader of events skips.
STILL_WORKING_FRAME = ": still working\n\n"
STILL_WORKING_SECONDS = 10.0


def on_own_thread(frames: Iterator[str], *, name: str, gone: threading.Event, stopped: Callable[[], bool],
                  behind_frame: Callable[[bool], str] | None = None, finished: Callable[[], None] | None = None,
                  given: Callable[[str], None] | None = None, still_working: float | None = None) -> Iterator[str]:
    """Make ``frames`` on a thread of their own, starting now, and return the frames for the response to send.

    The reader can go away at any moment (Stop, a closed window, a lost connection). That sets ``gone`` and nothing
    else: ``frames`` always runs to its end here, so its saving and its clean-up happen once, and never in the server's
    event loop, which is where a dropped response would otherwise close it. ``stopped`` says whether the reply is still
    wanted, for an engine that lets it wait behind another one. ``behind_frame`` makes the frame that says it waits for
    a stopped reply, and the one that says it no longer does. ``finished`` runs after the last frame. ``given`` gets
    each frame once it was given to a reader who is still there.
    ``still_working``: send ``STILL_WORKING_FRAME`` after this many seconds without a frame.
    """
    ready: queue.Queue[str | None] = queue.Queue()

    def send(frame: str) -> None:
        if not gone.is_set():
            ready.put(frame)

    def make() -> None:
        try:
            with stoppable(stopped, behind_frame and (lambda waits: send(behind_frame(waits)))):
                for frame in frames:
                    send(frame)
        finally:
            ready.put(None)
            if finished is not None:
                finished()

    threading.Thread(target=make, name=name, daemon=True).start()

    def relay() -> Iterator[str]:
        try:
            while True:
                try:
                    frame = ready.get(timeout=still_working)
                except queue.Empty:
                    yield STILL_WORKING_FRAME
                    continue
                if frame is None:
                    return
                yield frame
                if given is not None and not gone.is_set():
                    given(frame)
        finally:
            gone.set()

    return relay()


class StreamingReply(StreamingResponse):
    """A streamed reply that sets ``gone`` as soon as the client leaves, and when it was read to the end. Nothing else
    says so in time: the response waits for its next frame before it ends, up to ``STILL_WORKING_SECONDS``, and then it
    is only forgotten, so its frames are closed whenever Python next collects garbage."""

    def __init__(self, content: Any, *, gone: threading.Event, **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self.gone = gone

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        async def receive_and_tell() -> Any:
            message = await receive()
            if message["type"] == "http.disconnect":
                self.gone.set()
            return message

        try:
            await super().__call__(scope, receive_and_tell, send)
        finally:
            self.gone.set()


def error_text(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


@dataclass
class Failure:
    text: str
    stopped_model: str | None = None  # its engine ended, so it is no longer loaded

    def frame(self) -> dict[str, Any]:
        return {"error": self.text, **({"modelStopped": self.stopped_model} if self.stopped_model else {})}


def reply_failure(state: Any, exc: Exception) -> Failure:
    """What the user is told about a reply that failed with ``exc``. A model whose engine ended by itself is marked as
    not loaded, and what the engine printed goes to the log only (SC-5)."""
    lost = isinstance(exc, (EngineLost, *CONNECTION_ERRORS))
    ended = forget_ended_engine(state.runtime, wait=1.0 if lost else 0.0)
    printed = getattr(exc, "log", "")
    if ended is None:
        failure = Failure(error_text(exc))
    else:
        name, log = ended
        printed = printed or log or error_text(exc)
        failure = Failure(f"{name} stopped working and is no longer loaded. Load it again to continue.", name)
    if printed:
        state.add_log("runtime", "error", f"The engine ended by itself. The last it printed:\n{printed}")
    return failure


def with_unanswered_joined(messages: list[dict[str, Any]], prompt: str) -> tuple[list[dict[str, Any]], str]:
    """``messages`` and the new ``prompt`` with the user's turns that got no answer (stopped or failed) joined to the
    next one: many chat templates refuse two user turns in a row. The same words sent again count once."""
    joined: list[dict[str, Any]] = []
    for message in [*messages, {"role": "user", "text": prompt}]:
        before = joined[-1] if joined else None
        if before is None or before.get("role") != "user" or message.get("role") != "user":
            joined.append(message)
        elif before.get("text") != message.get("text"):
            pictures = [*(before.get("images") or ()), *(message.get("images") or ())]
            joined[-1] = {**message, "text": f"{before.get('text') or ''}\n\n{message.get('text') or ''}",
                          **({"images": pictures} if pictures else {})}
    return joined[:-1], str(joined[-1]["text"])


class SentThread:
    """What the model gets of a thread with a new message: as many of the newest ``messages`` as fit the context beside
    the prompts, the tools and the reply (``history``), and the message, with those before it that got no answer and fit
    (``prompt``). The new message is never cut, and what is left out stays in the thread on screen; the reply's metrics
    say how much that is (``note_in``)."""

    def __init__(self, messages: list[dict[str, Any]], prompt: str, *, context_tokens: int, max_tokens: int,
                 system_prompt: str | None, tool_tokens: int = 0) -> None:
        self._messages, self._new = messages, prompt
        self._max_tokens, self._system_prompt, self._tool_tokens = max_tokens, system_prompt, tool_tokens
        self._context_tokens = context_tokens
        self._with_pictures = True
        self._document_tokens: int | None = None  # the most of the documents to send, once the engine refused more
        self._fit(context_tokens)

    def _fit(self, context_tokens: int, added: int = 0) -> None:
        def room(prompt: str, reply_tokens: int) -> int:
            return _history_token_budget(
                context_tokens=context_tokens, max_tokens=reply_tokens, system_prompt=self._system_prompt,
                prompt=prompt, tool_tokens=self._tool_tokens + added)

        # The user sees the messages just before this one as sent: they go with it when they fit, whatever that leaves
        # for the reply.
        earlier, waiting, prompt = list(self._messages), [], self._new
        while earlier and earlier[-1].get("role") == "user":
            more = [earlier.pop(), *waiting]
            joined = with_unanswered_joined(more, self._new)[1]
            if room(joined, 0) > 1:
                waiting, prompt = more, joined
        left = room(prompt, self._max_tokens)
        window = _build_history_with_reasoning(
            earlier if self._with_pictures else [{**m, "pictures": None} for m in earlier],
            token_budget=left, reply_tokens=room(prompt, 0) - left,
            # Don't replay prior <think> reasoning: upstream chat templates (Qwen3 / DeepSeek-R1) strip it, and
            # re-feeding it bloats the prompt every turn.
            preserve_reasoning=False)
        self.unanswered = waiting  # the messages before the new one that are in ``prompt`` with it
        # The same words sent again count once, and once is what the model gets.
        again = sum(a.get("role") == b.get("role") == "user" and a.get("text") == b.get("text")
                    for a, b in zip(earlier, earlier[1:]))
        # Messages of the thread that the model does not get, with one before the new one that does not fit beside it.
        self.left_out = max(0, len(self._messages) - len(waiting) - again - len(window))
        # And the pictures of ``with_last_pictures`` that it does not get.
        self.left_out_pictures = sum(len(m["images"]) for m in self._messages if "pictures" in m) - sum(
            len(m.get("images") or ()) for m in window) - sum(len(m.get("pictures") or ()) for m in waiting)
        self.history, self.prompt = with_unanswered_joined(window, prompt)

    def note_in(self, metrics: dict[str, Any]) -> None:
        if self.left_out:
            metrics["leftOutMessages"] = self.left_out
        if self.left_out_pictures > 0:
            metrics["leftOutPictures"] = self.left_out_pictures
        if cut := documents_cut(self._system_prompt):
            metrics["documentsCut"] = cut

    def cited(self, citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """``citations``, unless the model got nothing of the documents in the end."""
        return [] if documents_cut(self._system_prompt) == "all" else citations

    def cut(self, excess: int | None, since: list[dict[str, Any]] | None = None, again: int = 0) -> bool:
        """Leave out more, for an engine that counted ``excess`` tokens more than its context holds: the estimate was
        too low for this text. ``since``: what a reply with tools has added to the thread. False when nothing is left
        to leave out. ``again``: how often it was cut for this request before.

        What stays may be just the part that holds more than estimated (the newest messages are in another script), and
        what goes the part that holds less (tables padded with spaces). So three times the excess goes, but never more
        than leaves a third of the context, which fits whatever the text is: a token is at least one byte, and an
        estimated token at most three (nearly four in Syriac, Thaana and N'Ko, which the room kept for the reply makes
        up for). The documents get at most two thirds of what is left, as in the first request. Pictures of earlier
        messages go: no estimate knows what a model makes of one.

        When that was not enough, or changes nothing, what must stay (the message, the prompts, what the tools added)
        takes more than its share. Then the documents alone make room: three times what the engine counted too much
        and a little for the reply, but first no more than half of them, which may be enough where they hold more than
        estimated; at last all of their text. They never keep a message from being answered."""
        added = sum(_estimate_tokens(f"{m.get('text')}{m.get('tool_calls') or ''}") for m in since or ())
        texts = [self._system_prompt or "", self.prompt, *(m["text"] for m in self.history)]
        third = self._context_tokens // 3
        sent = sum(map(_estimate_tokens, texts)) + self._tool_tokens + added
        fits = third if excess is None else max(third, sent - 3 * excess)
        self._with_pictures = False
        documents, given = fits * 2 // 3, document_tokens(self._system_prompt)
        only_documents = not self.history and self.prompt == self._new
        if again or only_documents and given <= documents:
            enough = 0 if excess is None or again > 2 else given - 3 * (excess + self._context_tokens // 16)
            documents = max(0, min(documents, enough if again > 1 else max(enough, given // 2)))
        less = with_less_of_the_documents(self._system_prompt, documents)
        if less is not None:
            self._system_prompt, self._document_tokens = less, documents
        elif again or only_documents:
            return False
        self._fit(fits, added)
        return True

    def _rest(self, rest: dict[str, Any]) -> dict[str, Any]:
        """What else a request takes, with less of the documents in its system prompt when the engine refused more."""
        if self._document_tokens is None:
            return rest
        less = with_less_of_the_documents(rest.get("system_prompt"), self._document_tokens)
        return rest if less is None else {**rest, "system_prompt": less}

    def asking(self, generate: Callable[..., Any]) -> Callable[..., Any]:
        """``generate``, asked again with less of the thread when the engine refuses a request as longer than its
        context. Also for the agent loop, which goes on from ``history`` and ``prompt`` as they were."""
        had = len(self.history) + 1

        def ask(*, prompt: str, history: list[dict[str, Any]], **rest: Any) -> Any:
            since = history[had:] if len(history) >= had else None

            def send() -> Any:
                if since is None:
                    return generate(prompt=self.prompt, history=self.history, **self._rest(rest))
                asked = {"role": "user", "text": self.prompt}
                return generate(prompt=prompt, history=[*self.history, asked, *since], **self._rest(rest))

            for again in range(4):
                try:
                    return send()
                except ContextFull as exc:
                    if not self.cut(exc.excess, since, again):
                        raise
            return send()

        return ask

    def asking_streamed(self, generate: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
        """The same for a streamed reply without tools."""
        def ask(*, prompt: str, history: list[dict[str, Any]], **rest: Any) -> Iterator[Any]:
            for again in range(5):
                first, chunks = [], generate(prompt=self.prompt, history=self.history, **self._rest(rest))
                try:
                    for chunk in chunks:
                        first.append(chunk)
                        if chunk.text or chunk.reasoning:  # a refusal comes before the first word
                            break
                    break
                except ContextFull as exc:
                    if again > 3 or not self.cut(exc.excess, again=again):
                        raise
            yield from first
            yield from chunks

        return ask
