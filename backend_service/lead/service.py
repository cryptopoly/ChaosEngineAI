"""What the lead's screens do, for ``routes/storyboard_lead.py`` (D0230): open the lead thread, start the lead,
send it a message, stop it, start a fresh thread, forget it with its project, and read it all back.

The lead never streams to the window: every turn runs on its own thread in the backend (the same detached turn a
Keep going step uses), and the screen reads the thread, the turn in progress and the run with one poll. So a turn
goes on when the project is closed, when Chat is opened or when the window reloads, and Chat's own stream is
never involved.
"""

from __future__ import annotations

import time
from typing import Any

from backend_service import lead
from backend_service.keep_going.run import TurnStartError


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
    running = turn_running(sid)
    return {
        "projectId": project.id,
        "sessionId": sid,
        "messageCount": len(messages),
        "messages": None if have is not None and have == len(messages) else messages,
        "run": _controller(state).status(sid),
        "turn": {"running": running, "plans": pending_for_session(sid), "partial": partial(sid) if running else None},
        "resting": chat_room.away(state),
        "job": _running_job(),
        "notes": notes(project),
    }


def start(app_request: Any, project: Any, *, grant: str, hours: float) -> None:
    """Start the lead, or carry on a run that stopped. The run is bound to the project and its brief at once."""
    from backend_service.helpers import chat_room

    state = app_request.app.state.chaosengine
    sid = lead.session_id_for(project.id)
    controller = _controller(state)
    other = controller.working_lead()
    if other is not None and other != sid:
        raise LeadError("The lead of another project is working. Stop it there first: one lead works at a time.")
    if state.runtime.loaded_model is None and not chat_room.away(state):
        raise LeadError("No chat model is loaded. Load one first: it is the project lead.")
    ensure(state, project)
    run = controller.get(sid)
    if run is not None and run.state == "stopped" and run.stop_code not in ("complete", "complete_no_project"):
        try:
            run.goal, run.project_id = goal_for(project), project.id
            controller.resume(sid, grant_mode=grant, hours=hours, app_request=app_request)
            return
        except ValueError:
            pass  # a stop that cannot be carried on (the thread is full): a new run below
    controller.forget(sid) if run is not None and run.state == "stopped" else None
    controller.start(sid, grant_mode=grant, hours=hours, app_request=app_request, project_id=project.id,
                     goal=goal_for(project), template={})


def stop(state: Any, project_id: str) -> None:
    """Stop: the run ends and the turn in progress is cancelled. A render that is running finishes."""
    sid = lead.session_id_for(project_id)
    controller = _controller(state)
    controller.stop(sid, "user_stopped")
    from backend_service.tools.studio_gate import turn_running

    if turn_running(sid):  # a turn of the owner's own message has no run behind it
        state.request_cancel_chat(sid)


def message(app_request: Any, project: Any, text: str) -> None:
    """The owner's message to the lead, as a turn on its own thread. It stops a run that is going on (Carry on
    hands the film back) and answers a run that stopped with a question."""
    from fastapi import HTTPException

    from backend_service.models import GenerateRequest

    state = app_request.app.state.chaosengine
    ensure(state, project)
    request = GenerateRequest(prompt=text, sessionId=lead.session_id_for(project.id))
    try:
        state.generate_stream(request, app_request=app_request, background=True)
    except HTTPException as exc:
        detail = exc.detail.get("message") if isinstance(exc.detail, dict) else str(exc.detail)
        raise LeadError(str(detail)) from exc
    except (RuntimeError, TurnStartError) as exc:
        raise LeadError(str(exc)) from exc


def fresh(state: Any, project: Any) -> None:
    """Start a fresh lead thread: the full one is kept under an archive id (never listed), its run is dropped.
    The project is untouched, so the new thread picks up from the film as it is."""
    sid = lead.session_id_for(project.id)
    _controller(state).forget(sid)
    with state._lock:  # noqa: SLF001
        session = find(state, sid)
        if session is not None and session.get("messages"):
            session["id"] = f"{lead.ARCHIVE_PREFIX}{project.id}-{int(time.time())}"
        elif session is not None:
            return
        state._persist_sessions()  # noqa: SLF001
    ensure(state, project)


def forget(state: Any, project_id: str) -> None:
    """The project was deleted: its lead thread, the archived ones and the run go with it."""
    sid = lead.session_id_for(project_id)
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
    if status["stopCode"] in ("complete", "complete_no_project"):
        return None
    return "needsYou" if status["stopCode"] in NEEDS_YOU else "paused"


def statuses(state: Any) -> dict[str, str]:
    """Project id to card word, for every project whose lead has a run."""
    controller = _controller(state)
    out: dict[str, str] = {}
    with controller._lock:  # noqa: SLF001
        sids = [sid for sid in controller._runs if lead.is_lead(sid)]  # noqa: SLF001
    for sid in sids:
        word = card_word(controller.status(sid))
        if word:
            out[str(lead.project_id_of(sid))] = word
    return out
