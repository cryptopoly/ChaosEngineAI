"""What a Keep going run counts as progress, what its nudge says and when its goal is done (FU-191).

Everything else a run does (the nudge cap, the no-progress guard, the same-error stop, the grant, Stop,
cancel on a user message, persistence and Resume) lives in the controller and does not depend on the kind of
work. The work-specific part sits behind this small interface so another kind of long tool-using chat can get
its own adapter later. Two ship: ``StoryboardAdapter`` (Studio chats, the one the app uses today) and
``GenericAdapter`` (any tool chat: tool results and output files as progress, the model's own next step as
the hint). Only the Storyboard one is reachable from the app for now.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from backend_service.keep_going import assets as kg_assets
from backend_service.keep_going.nudge import TurnOutcome, claims_done
from backend_service.keep_going.project_state import FilmState, read_film_state


@dataclass
class View:
    """What an adapter read about the work after a turn (or before a nudge)."""

    signature: Any = None  # compared between turns: equal means no progress
    summary: str = ""  # one or two lines for the nudge
    next_step: str = ""  # one concrete step for the nudge
    complete: str | None = None  # a stop code when the goal looks done ("complete", "complete_no_project")
    project_id: str | None = None
    assets: str = ""  # files the chat already made that the work lacks, as a line for the nudge
    extra: dict[str, Any] = field(default_factory=dict)
    # Work the app does itself before the next turn (``act(app_request)``, "Do the rest for me": pick a candidate,
    # start candidate pictures), a stop decided before any nudge (``before_nudge``: code, detail), and ``wait``: the
    # app's own work is in progress, so no nudge now. The Storyboard adapter uses none of them.
    act: Callable[[Any], Any] | None = None
    before_nudge: tuple[str, str | None] | None = None
    wait: bool = False
    # ``act`` starts a render: asked for only while the run's auto grant is live (``read(renders_ok=True)``), and it
    # counts as a nudge against the run's cap (D0281 default).
    renders: bool = False


def step_of(view: View) -> str | None:
    """The step of "Do the rest for me" the work is on; None for the other adapters, and when all is done."""
    return (view.extra.get("rest") or {}).get("current")


class Adapter(Protocol):
    name: str

    def read(self, *, goal: str, project_id: str | None, outcome: TurnOutcome | None,
             last_reply: str, jobs: list[Any] | None = None, since: float = 0.0, renders_ok: bool = False,
             pauses: list[list[float]] | None = None) -> View: ...


class StoryboardAdapter:
    """Studio chats: progress, the missing pieces and "done" come from the saved Storyboard project."""

    name = "storyboard"

    def __init__(self, reader: Callable[[str | None], FilmState | None] | None = None,
                 can_write: Callable[[], bool] | None = None, store: Any = None, shot_list: bool = False,
                 look_remake: bool = False) -> None:
        self.reader = reader
        # The shot list step (B1492, D0247): the template's shots for a film with none, then the checks once before
        # any picture, as "Do the rest for me" does. On for the app's own runs (``adapter_for`` with the app state).
        self.shot_list = shot_list
        # D0234: a clip the picture check found wrong is remade once by the app (``look_remake``). Same runs.
        self.look_remake = look_remake
        self.can_write = can_write
        self._store = store

    def store(self) -> Any:
        if self._store is None:
            from backend_service.storyboard.store import default_store

            self._store = default_store()
        return self._store

    def _shot_list_step(self, project_id: str | None) -> Callable[[Any], Any] | None:
        if not self.shot_list or not project_id:
            return None
        from backend_service.keep_going.shot_list import before_pictures

        try:
            project = self.store().load(project_id)
        except Exception:  # noqa: BLE001 - an unreadable project has no shot list step; the read below says why
            return None
        return before_pictures(self.store, project, self.can_write)

    def _look_step(self, project_id: str | None) -> Callable[[Any], Any] | None:
        if not self.look_remake or not project_id:
            return None
        from backend_service.keep_going import look_remake

        try:
            return look_remake.step(self.store, self.store().load(project_id))
        except Exception:  # noqa: BLE001 - no remake step: the run goes on as before
            return None

    def busy(self, project_id: str | None) -> bool:
        """A clip remake the app started for the picture check is still running (D0234): the next nudge waits."""
        if not self.look_remake or not project_id:
            return False
        from backend_service.keep_going import look_remake

        try:
            return look_remake.busy(self.store().load(project_id))
        except Exception:  # noqa: BLE001 - an unreadable project is not busy; the read says what is wrong
            return False

    def read(self, *, goal: str, project_id: str | None, outcome: TurnOutcome | None, last_reply: str,
             jobs: list[Any] | None = None, since: float = 0.0, renders_ok: bool = False,
             pauses: list[list[float]] | None = None) -> View:
        film = (self.reader or read_film_state)(project_id)
        if film is None:
            done = None
            if outcome is not None and claims_done(outcome.text) and not outcome.max_iterations:
                done = "complete_no_project"
            return View(signature=None, summary="No storyboard project yet for this brief.",
                        next_step="Create the storyboard project with storyboard_project create, then add the "
                                  "shots from the brief.",
                        complete=done, project_id=project_id)
        gone = None if film.batch_running or film.batch_paused else film.files_gone()
        if gone:  # as "Do the rest" does: the run stops and says which files (ST-7)
            return View(signature=film.snapshot(), project_id=film.project_id, before_nudge=("step_failed", gone),
                        extra={"film": film})
        step = self._shot_list_step(film.project_id)
        if step is not None:
            return View(signature=film.snapshot(), project_id=film.project_id, act=step, extra={"film": film})
        # D0281 default: the remake is a render, so only while the run's auto grant is live; otherwise the clip keeps
        # its label and its Remake clip button for the owner.
        remake = self._look_step(film.project_id) if renders_ok else None
        if remake is not None:
            return View(signature=film.snapshot(), project_id=film.project_id, act=remake, renders=True,
                        extra={"film": film})
        # What the chat made since the run started: audio it made must be in the film, and a file the project
        # lacks is named so the model attaches it instead of making it again.
        made = kg_assets.made_files(jobs or [], since)
        film.made = {a.kind for a in made if a.kind in ("music", "voice")}
        wanted = set()
        if film.wants_music(goal) and not film.music:
            wanted.add("music")
        if film.wants_voice(goal) and not film.voice:
            wanted.add("voice")
        if film.needs_still or film.needs_redo:
            wanted.add("image")
        if film.needs_clip or film.needs_redo:
            wanted.add("video")
        loose = kg_assets.loose(made, film.hashes, wanted) if wanted else []
        first = {}
        for asset in loose:
            first.setdefault(asset.kind, asset.path)
        return View(signature=film.snapshot(), summary=film.summary(goal), next_step=film.next_step(goal, first),
                    complete="complete" if film.complete(goal) else None, project_id=film.project_id,
                    assets=kg_assets.asset_line(loose), extra={"film": film})


_NEXT = re.compile(r"[^.!?\n]*\b(next|then I will|I will now|I'll now|remaining|still to do|to do)\b[^.!?\n]*[.!?]?", re.I)


def stated_next_step(text: str) -> str | None:
    """The model's own last sentence about what comes next, if it wrote one."""
    found = [m.group(0).strip() for m in _NEXT.finditer(text or "")]
    return found[-1][:300] if found else None


class GenericAdapter:
    """Any tool chat (not offered in the app yet): progress is a tool call with a new result or a new output
    file since the last turn; the nudge restates the goal plus the model's own next step; the goal is done
    when the model says so and made no tool call in that turn."""

    name = "generic"

    def read(self, *, goal: str, project_id: str | None, outcome: TurnOutcome | None, last_reply: str,
             jobs: list[Any] | None = None, since: float = 0.0, renders_ok: bool = False,
             pauses: list[list[float]] | None = None) -> View:
        calls = outcome.tool_calls if outcome is not None else []
        results = sorted(
            f"{c.get('name')}:{hashlib.sha256(str(c.get('result') or '').encode('utf-8')).hexdigest()[:16]}"
            for c in calls)
        files = sorted({str((c.get("data") or {}).get("path")) for c in calls
                        if isinstance(c.get("data"), dict) and (c.get("data") or {}).get("path")})
        text = outcome.text if outcome is not None else last_reply
        done = None
        if outcome is not None and not calls and claims_done(outcome.text) and not outcome.max_iterations:
            done = "complete_no_project"
        step = stated_next_step(text) or "Do the next step of the goal with the tools."
        return View(signature={"results": results, "files": files} if outcome is not None else None,
                    summary="", next_step=step, complete=done, project_id=project_id)


def _rest(state: Any = None) -> Any:
    from backend_service.keep_going.rest import RestAdapter, chat_loaded

    return RestAdapter(can_write=chat_loaded(state))


ADAPTERS: dict[str, Callable[[], Any]] = {"storyboard": StoryboardAdapter, "generic": GenericAdapter, "rest": _rest}


def adapter_for(name: str | None, state: Any = None) -> Any:
    """The adapter for a run; the app's state lets "Do the rest" see whether a chat model can write a cast, and the
    lead's own run take the shot list step (B1492) and the one remake after the picture check (D0234)."""
    if name == "rest":
        return _rest(state)
    if name in (None, "storyboard") and state is not None:
        from backend_service.keep_going.rest import chat_loaded

        return StoryboardAdapter(can_write=chat_loaded(state), shot_list=True, look_remake=True)
    return ADAPTERS.get(name or "storyboard", StoryboardAdapter)()
