"""What the lead's screens do, for ``routes/storyboard_lead.py`` (D0230): open the lead thread, start the lead,
send it a message, stop it, start a fresh thread, forget it with its project, and read it all back.

The lead never streams to the window: every turn runs on its own thread in the backend (the same detached turn a
Keep going step uses), and the screen reads the thread, the turn in progress and the run with one poll. So a turn
goes on when the project is closed, when Chat is opened or when the window reloads, and Chat's own stream is
never involved.

What the owner writes while the chat model is out for a render is kept on the thread (``kept``, saved with it) and
sent as their message when the model is back. One lead works at a time: ``_ONE_LEAD`` is held from looking for
another one until this one has started.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from backend_service import lead
from backend_service.helpers.chat_room import uses_chat_model
from backend_service.helpers.persistence import is_busy
from backend_service.keep_going.run import TurnStartError

_ONE_LEAD = threading.Lock()
_WATCHED: set[tuple[int, str]] = set()  # (app state, thread) with a thread waiting to send what was kept
KEPT_POLL_SECONDS = 0.5
NO_MODEL = "No chat model is loaded. Load one first: it is the writer."
NOT_STARTED = "Press Do the rest for me in this project first."


class LeadError(Exception):
    """A refusal with a sentence for the person (status 409)."""


FALLBACK_GOAL = ("Finish the film \"{name}\" from the saved project: write prompts for shots that have none, make "
                 "the pictures and clips that are missing or failed, add the sound, then render the film.")


def _controller(state: Any) -> Any:
    from backend_service import keep_going

    return keep_going.for_state(state)


def find(state: Any, session_id: str) -> dict[str, Any] | None:
    return next((s for s in state.chat_sessions if s.get("id") == session_id), None)


def ensure(state: Any, project: Any) -> dict[str, Any]:
    """The project's lead thread, made empty when it is not there yet. It goes at the end of the saved threads and
    is never listed in Chat."""
    sid = lead.session_id_for(project.id)
    with state._lock:  # noqa: SLF001 - the chat state's own lock, as the chat routes take it
        session = find(state, sid)
        if session is None:
            session = {"id": sid, "title": project.name, "updatedAt": state._time_label(), "pinned": False,  # noqa: SLF001
                       "thinkingMode": "off", "messages": []}
            state.chat_sessions.append(session)
            state._persist_sessions()  # noqa: SLF001
        return session


def goal_for(project: Any) -> str:
    brief = str(project.plan.brief or "").strip()
    return brief or FALLBACK_GOAL.format(name=project.name)


def _running_job() -> dict[str, Any] | None:
    from backend_service.mcp_bridge.jobs import MAX_KEPT, STORE
    from backend_service.tools.studio import CHAT_OWNER, trim_result

    for job in STORE.list(None, MAX_KEPT):
        if job.owner == CHAT_OWNER and job.state in ("queued", "running"):
            return trim_result(job.describe())
    return None


def snapshot(state: Any, project: Any, have: int | None = None) -> dict[str, Any]:
    """The lead as the screen draws it. ``messages`` is left out (None) when the screen already has ``have`` of
    them, so a poll every two seconds does not carry the whole thread."""
    from backend_service.helpers import chat_room
    from backend_service.lead.ready import notes
    from backend_service.tools.studio_gate import pending_for_session, turn_running
    from backend_service.tools.studio_live import partial

    sid = lead.session_id_for(project.id)
    with state._lock:  # noqa: SLF001
        session = find(state, sid)
        messages = list(session["messages"]) if session else []
        kept = list(session.get("kept") or []) if session else []
    running = turn_running(sid)
    run = _controller(state).status(sid)
    return {
        "projectId": project.id,
        "sessionId": sid,
        "messageCount": len(messages),
        "messages": None if have is not None and have == len(messages) else messages,
        "kept": kept,  # the owner's messages the lead has not read yet: the chat model is out for a render
        "run": run,
        "turn": {"running": running, "plans": pending_for_session(sid), "partial": partial(sid) if running else None},
        "resting": chat_room.away(state),
        "job": _running_job(),
        "notes": notes(project) if str((run or {}).get("stopCode") or "").startswith("complete") else [],
        "rest": _rest_plan(project, state),  # "Do the rest for me": the steps left, for the header
        "finishing": _finishing(state, sid, project.id),
    }


def _finishing(state: Any, sid: str, project_id: str) -> bool:
    """The owner stopped the run and what it was making is not ready yet (ST-4)."""
    from backend_service.keep_going.rest_stop import ending

    run = _controller(state).get(sid)
    return bool(run is not None and run.state == "stopped" and run.stop_code == "user_stopped"
                and (run.dispatching or ending(project_id)))


def _rest_plan(project: Any, state: Any = None) -> dict[str, Any] | None:
    from backend_service.keep_going.rest import plan_for
    from backend_service.storyboard.store import default_store

    try:
        return plan_for(project, default_store().folder(project.id), state)
    except Exception:  # noqa: BLE001 - the header then shows the button without the step
        return None


def _refuse_second_lead(controller: Any, sid: str) -> None:
    """Called with ``_ONE_LEAD`` held. A turn of the owner's own message counts too: it has no run behind it."""
    from backend_service.tools.studio_gate import running_turns

    for other in (controller.working_lead(), *filter(lead.is_lead, running_turns())):
        if other is not None and other != sid:
            raise LeadError("Do the rest is working on another project. Stop it there first: it works on one film at a time.")


def start(app_request: Any, project: Any, *, grant: str, hours: float, job: str = "lead") -> None:
    """Start the lead, or carry on a run that stopped. The run is bound to the project and its brief at once.
    ``job`` "rest" is "Do the rest for me" (``keep_going/rest.py``): the steps not done, then a stop before Export."""
    with _ONE_LEAD:
        _start(app_request, project, grant, hours, job)


NOTHING_LEFT = "Every step before Export is done. Check the film and export it."
FINISHED = ("complete", "complete_no_project", "complete_rest")


def _start(app_request: Any, project: Any, grant: str, hours: float, job: str = "lead") -> None:
    from backend_service.helpers import chat_room

    state = app_request.app.state.chaosengine
    sid = lead.session_id_for(project.id)
    controller = _controller(state)
    _refuse_second_lead(controller, sid)
    adapter = "rest" if job == "rest" else "storyboard"
    rest = _rest_plan(project, state) if adapter == "rest" else None
    if rest is not None and rest["current"] is None:
        raise LeadError(NOTHING_LEFT)
    # The app makes the rest's pictures, clips, lines, ambience and music itself; only a step with words to write
    # (``writes``) needs the chat model. A run that will need the writer later is refused now, before it picks anything
    # (design review B1). B1572: Carry on with only the sound step left ran nothing and said nothing for want of a writer.
    own_steps = rest is not None and not any(s["state"] == "todo" and s.get("writes") for s in rest["steps"])
    was_out = (controller.saved_aside or {}).get("session") == sid  # the app was closed meanwhile: the run loads it again
    if state.runtime.loaded_model is None and not chat_room.away(state) and not own_steps and not was_out:
        raise LeadError(NO_MODEL)
    run = controller.get(sid)
    if run is not None and run.state == "stopped" and run.stop_code == "context_full":
        fresh(state, project)  # the thread is full: Carry on starts a new one, the film is kept (no lead panel offers it now)
        run = None
    ensure(state, project)
    if run is not None and run.state in ("running", "waiting", "armed") and run.adapter != adapter:
        raise LeadError("A run is already at work on this film. Stop it first.")
    if run is not None and run.state == "stopped" and run.adapter != adapter:
        controller.forget(sid)  # the other job's run: this one starts afresh on the same thread
        run = None
    if run is not None and run.state == "stopped" and run.stop_code not in FINISHED:
        try:
            run.goal, run.project_id = goal_for(project), project.id
            controller.resume(sid, grant_mode=grant, hours=hours, app_request=app_request)
            return
        except ValueError:
            pass  # a stop that cannot be carried on (the thread is full): a new run below
    controller.forget(sid) if run is not None and run.state == "stopped" else None
    controller.start(sid, grant_mode=grant, hours=hours, app_request=app_request, project_id=project.id,
                     goal=goal_for(project), template={}, adapter=adapter)


def stop(state: Any, project_id: str) -> None:
    """Stop: the run ends and the turn in progress is cancelled. The picture, clip or sound being made is finished;
    nothing after it starts (``keep_going/rest_stop.py``)."""
    sid = lead.session_id_for(project_id)
    controller = _controller(state)
    controller.stop(sid, "user_stopped")
    from backend_service.tools.studio_gate import turn_running

    if turn_running(sid):  # a turn of the owner's own message has no run behind it
        state.request_cancel_chat(sid)


def message(app_request: Any, project: Any, text: str) -> None:
    """The owner's message to the lead, as a turn on its own thread. It stops a run that is going on (Carry on
    hands the film back) and answers a run that stopped with a question. While the chat model is out for a render
    the message is kept, and sent when it is back."""
    state = app_request.app.state.chaosengine
    sid = lead.session_id_for(project.id)
    controller = _controller(state)
    with _ONE_LEAD:
        with state._lock:  # noqa: SLF001
            if is_busy(state._chat_sessions_path):  # noqa: SLF001 - locked at start: this thread may be in it
                state._persist_sessions()  # noqa: SLF001 - joins what it holds, once it opens
        session = find(state, sid)
        if controller.get(sid) is None and not (session and (session["messages"] or session.get("kept"))):
            raise LeadError(NOT_STARTED)
        _refuse_second_lead(controller, sid)
        session = ensure(state, project)
        if _send(app_request, sid, session, text):
            return
        with state._lock:  # noqa: SLF001
            session.setdefault("kept", []).append({"role": "user", "text": text, "createdAt": int(time.time() * 1000)})
            state._persist_sessions()  # noqa: SLF001
    watch_kept(app_request, project.id)


@uses_chat_model  # from its first line no render unloads the model, so what it finds stays true until the turn runs
def _send(app_request: Any, sid: str, session: dict[str, Any], text: str = "") -> bool:
    """Start the turn for ``text``, after what was kept before it. False when the chat model is out for a render:
    nothing was sent, and the run and its grant are as they were."""
    from fastapi import HTTPException

    from backend_service.helpers import chat_room
    from backend_service.models import GenerateRequest

    state = app_request.app.state.chaosengine
    run = _controller(state).get(sid)
    with state._lock:  # noqa: SLF001 - a render that is unloading the model now holds this lock
        if chat_room.away(state) or (run is not None and run.swap_phase):
            return False
        if state.runtime.loaded_model is None and not session.get("modelRef"):
            raise LeadError(NO_MODEL)
        kept = list(session.get("kept") or [])
    prompt = "\n\n".join([*(str(m["text"]) for m in kept), *([text] if text else [])])
    try:
        state.generate_stream(GenerateRequest(prompt=prompt, sessionId=sid), app_request=app_request, background=True)
    except HTTPException as exc:
        detail = exc.detail.get("message") if isinstance(exc.detail, dict) else str(exc.detail)
        raise LeadError(str(detail)) from exc
    except (RuntimeError, TurnStartError) as exc:
        raise LeadError(str(exc)) from exc
    if kept:
        with state._lock:  # noqa: SLF001
            session["kept"] = [m for m in session.get("kept") or [] if m not in kept]  # one may have come meanwhile
            state._persist_sessions()  # noqa: SLF001
    return True


def watch_kept(app_request: Any, project_id: str) -> None:
    """Wait in the background for the chat model, then send what was kept. The screen's read calls this too, so a
    message kept before the app restarted is sent as well."""
    state = app_request.app.state.chaosengine
    sid = lead.session_id_for(project_id)
    key = (id(state), sid)
    with state._lock:  # noqa: SLF001
        session = find(state, sid)
        if session is None or not session.get("kept") or key in _WATCHED:
            return
        _WATCHED.add(key)

    def wait() -> None:
        try:
            while not _send_kept(app_request, sid):
                time.sleep(KEPT_POLL_SECONDS)
        except LeadError as exc:  # the words stay on the thread and go with the owner's next message
            state.add_log("chat", "warning", f"A message kept for the lead could not be sent: {exc}")
        finally:
            _WATCHED.discard(key)

    threading.Thread(target=wait, name=f"lead-kept-{sid}", daemon=True).start()


def _send_kept(app_request: Any, sid: str) -> bool:
    """True when nothing is left to send. With no model back yet, or another lead at work, the next pass asks again."""
    state = app_request.app.state.chaosengine
    with _ONE_LEAD:
        session = find(state, sid)
        if session is None or not session.get("kept"):
            return True
        try:
            _refuse_second_lead(_controller(state), sid)
        except LeadError:
            return False
        return state.runtime.loaded_model is not None and _send(app_request, sid, session)


def fresh(state: Any, project: Any) -> None:
    """Start a fresh lead thread: the full one is kept under an archive id (never listed), its run is dropped.
    The project is untouched, so the new thread picks up from the film as it is."""
    sid = lead.session_id_for(project.id)
    _controller(state).forget(sid)
    with state._lock:  # noqa: SLF001
        session = find(state, sid)
        kept = None
        if session is not None and session.get("messages"):
            session["id"] = f"{lead.ARCHIVE_PREFIX}{project.id}-{int(time.time())}"
            kept = session.pop("kept", None)  # not read yet: it goes to the new thread
        elif session is not None:
            return
        state._persist_sessions()  # noqa: SLF001
        new = ensure(state, project)
        if kept:
            new["kept"] = kept
            state._persist_sessions()  # noqa: SLF001


def forget(state: Any, project_id: str) -> None:
    """The project was deleted: its lead thread, the archived ones and the run go with it."""
    sid = lead.session_id_for(project_id)
    stop(state, project_id)  # a turn in progress too: it would hold up the next project's lead
    _controller(state).forget(sid)
    archive = f"{lead.ARCHIVE_PREFIX}{project_id}-"
    with state._lock:  # noqa: SLF001
        kept = [s for s in state.chat_sessions if s.get("id") != sid and not str(s.get("id") or "").startswith(archive)]
        if len(kept) != len(state.chat_sessions):
            state.chat_sessions = kept
            state._persist_sessions()  # noqa: SLF001


NEEDS_YOU = frozenset({"asked_owner", "needs_owner", "plan_unanswered", "approval_expired", "model_unavailable",
                       "job_stalled", "context_full", "gpu_reload_failed"})


def card_word(status: dict[str, Any] | None) -> str | None:
    """The word on a project's card: ``working``, ``needsYou`` or ``paused``; None when the lead never ran or the
    film is finished."""
    if status is None:
        return None
    if status["state"] in ("running", "waiting"):
        return "needsYou" if status.get("pendingPlans") else "working"
    if status["stopCode"] in FINISHED:
        return None
    return "needsYou" if status["stopCode"] in NEEDS_YOU else "paused"


def statuses(state: Any) -> dict[str, str]:
    """Project id to card word, for every project whose lead has a run."""
    from backend_service.helpers import chat_room

    controller = _controller(state)
    out: dict[str, str] = {}
    with controller._lock:  # noqa: SLF001
        sids = [sid for sid in controller._runs if lead.is_lead(sid)]  # noqa: SLF001
    for sid in sids:
        word = card_word(controller.status(sid))
        if word == "needsYou" and chat_room.away(state) and (find(state, sid) or {}).get("kept"):
            word = "working"  # answered: the lead reads it when the chat model is back
        if word:
            out[str(lead.project_id_of(sid))] = word
    return out
