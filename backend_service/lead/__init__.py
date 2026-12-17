"""The project lead (D0230): the local chat model working as lead inside one Studio project.

A project's lead thread is the chat session ``lead-{projectId}``. Nothing else marks it: the id is the binding.
A turn of that session gets the Studio tools held to its own project (``guard.LeadGuard``), the lead's system
text, and always runs under the Keep going controller, so a turn that ends is followed by the app's next step.
Chat threads never get the Studio tools, whatever a request asks for, and lead threads are never listed in Chat
(``visible``). An archived lead thread (``archive-lead-...``, made by "Start a fresh lead thread") is hidden too.
"""

from __future__ import annotations

import re
from typing import Any

LEAD_PREFIX = "lead-"
ARCHIVE_PREFIX = "archive-lead-"
_PROJECT_ID = re.compile(r"^[A-Za-z0-9_-]{1,70}$")

# What the lead is told on every turn. English only; never shown.
LEAD_TEXT = (
    "You are the project lead for one film in this app. The project exists: id {id}, {width} x {height}, {fps} fps. "
    "Its brief and shots are saved. Do not create another project and do not touch another project. You may not "
    "change the film's size, shape, frame rate or models: if something does not fit, say what in one sentence and "
    "stop. If you need a decision from the owner, ask one short question and stop. Say in one or two sentences "
    "what you are about to do before you call tools.\n"
    "How to work: read the film with storyboard_project get (project_id {id}) before you change it. Make pictures "
    "and clips for the shots with storyboard_generate, never with generate_image or generate_video one shot at a "
    "time. Put every render call of a step in one reply: the owner approves the step in the app before anything "
    "renders. Call wait_for_job once for each job id; jobs run one at a time and a film can take 30 minutes. If a "
    "call comes back declined, do not call it again: ask what to change. Never say a file exists before "
    "wait_for_job says done. In a shot's motionPrompt write what moves, how the camera moves and the sounds heard "
    "there; never write about music in a shot: the film gets one music track under all its shots. Words said aloud go in "
    "the shot's lines [{{speaker, text}}] (speaker: a cast name, empty for the narrator), not the motionPrompt: a "
    "line whose speaker is in the shot's characters is said by the clip itself, in that character's voice; the "
    "narrator's lines and lines of someone off screen are spoken by a voice. Music plays only once made (make_music) and added with "
    "storyboard_audio add. When every shot has its clip and the sound is in, render with storyboard_render, then say "
    "in one line that it is finished."
)


def session_id_for(project_id: str) -> str:
    return f"{LEAD_PREFIX}{project_id}"


def project_id_of(session_id: Any) -> str | None:
    """The project a lead thread belongs to, or None for any other chat."""
    text = str(session_id or "")
    if not text.startswith(LEAD_PREFIX):
        return None
    pid = text[len(LEAD_PREFIX):]
    return pid if _PROJECT_ID.match(pid) else None


def is_lead(session_id: Any) -> bool:
    return project_id_of(session_id) is not None


def hidden(session_id: Any) -> bool:
    """A thread Chat never lists: a lead thread, or one archived when a fresh lead thread was started."""
    text = str(session_id or "")
    return text.startswith(LEAD_PREFIX) or text.startswith(ARCHIVE_PREFIX)


def visible(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The chat threads without the lead's: what Chat, its search and every other list of chats get."""
    return [s for s in sessions if not hidden(s.get("id"))]


# Added to the lead's text while "Do the rest for me" drives the thread (``keep_going/rest.py``).
REST_TEXT = ("This run is \"Do the rest for me\": the app sends you the steps that are not done, one at a time. Do "
             "only the step you are sent: the style and cast pictures come before the shots, and the shots before "
             "their pictures, so each shot's picture can use the cast. The owner checks the film and exports it, so "
             "never call storyboard_render in this run.")


def lead_text(project: Any, rest: bool = False) -> str:
    d = project.defaults
    text = LEAD_TEXT.format(id=project.id, width=d.width, height=d.height, fps=d.fps)
    return f"{text}\n{REST_TEXT}" if rest else text


def rest_run(state: Any, session_id: str) -> bool:
    """"Do the rest for me" drives this lead thread now (its run is going on with the rest's job)."""
    from backend_service import keep_going
    from backend_service.keep_going.rest import is_rest

    run = keep_going.for_state(state).get(session_id)
    return run is not None and run.state in ("running", "waiting") and is_rest(run)


def rest_step(state: Any, session_id: str, project_id: str) -> str | None:
    """The step "Do the rest for me" is on while it drives this lead thread (``rest.plan``'s current), else None."""
    if not rest_run(state, session_id):
        return None
    from backend_service.keep_going.rest import plan_for
    from backend_service.routes.storyboard import get_store

    store = get_store()
    try:
        project = store.load(project_id)
    except Exception:  # noqa: BLE001 - a project that cannot be read holds nothing back; the tool reports it
        return None
    return plan_for(project, store.folder(project.id), state)["current"]
