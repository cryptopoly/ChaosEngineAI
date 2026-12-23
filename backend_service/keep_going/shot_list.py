"""The shot list in a run (B1492, D0247): written from its template, then checked once, before any picture.

Both runs use it, "Do the rest for me" (``rest.RestAdapter``) and the lead's own Start (``adapters.StoryboardAdapter``):

- A film with no shots whose template is in force (``shot_templates.chosen``) gets its shots from the template in
  app code (``planner_template.propose``, one ``apply_plan``), with the writer filling each slot, instead of the lead
  adding shots one by one. Tried once per project: a writer that cannot answer leaves the shots to the lead's nudge.
- Once the shots are written and before any shot has a picture, the shot list checks are fixed once
  (``rest.fix_checks``: lengths varied, a repeated size changed, the risky shots rewritten by the writer).
"""

from __future__ import annotations

import threading
from typing import Any, Callable

_TEMPLATE_TRIED: set[str] = set()
_LOCK = threading.Lock()


def template_due(project: Any, can_write: Callable[[], bool] | None) -> str | None:
    """The template to write the shots from now, or None: the film has no shots, a brief, a template in force and a
    writer loaded, and no template was tried for it yet."""
    from backend_service.storyboard.shot_templates import TEMPLATES, chosen

    if project.shots or not project.plan.brief.strip() or can_write is None or not can_write():
        return None
    template = chosen(project)
    with _LOCK:
        tried = project.id in _TEMPLATE_TRIED
    return template if template in TEMPLATES and not tried else None


def write_template(app_request: Any, store: Any, project_id: str, template: str,
                   writer: Callable[..., dict[str, Any]] | None = None) -> None:
    """Write the film's shots from ``template`` and add them in one op (one Undo). A writer that cannot answer is
    logged and left: the run's next nudge asks the lead for the shots instead."""
    from backend_service.lead.ready import longest_clip
    from backend_service.storyboard import planner_template
    from backend_service.storyboard.ops import run_op
    from backend_service.storyboard.planner import PlanError

    with _LOCK:
        _TEMPLATE_TRIED.add(project_id)
    state = app_request.app.state.chaosengine
    project = store.load(project_id)
    seconds = project.plan.filmSeconds  # with a song: the asked length ended on the song; automatic: the whole song
    write = writer or planner_template.propose
    try:
        out = write(state, project, store.folder(project_id), project.plan.brief, seconds, template,
                    longest_clip(app_request, project))
    except PlanError as exc:
        state.add_log("storyboard", "warning", f"The {template} template was not written for {project.name}: {exc}")
        return
    if out["shots"] and not store.load(project_id).shots:
        run_op(store, project_id, store.load(project_id).revision, "apply_plan", {"mode": "append", "shots": out["shots"]})


def checks_due(project: Any, can_write: Callable[[], bool] | None) -> bool:
    """The shot list checks have something to fix now: the shots are written, no shot has a picture yet, nothing is
    being made, and they were not fixed for this project yet (``rest.checks_to_fix``). A film whose files are gone was
    made: its shots are not written again (ST-7)."""
    from backend_service.keep_going.rest import checks_to_fix
    from backend_service.storyboard.stages import _shots, has_picture

    if not project.shots or _shots(project)["status"] != "done":
        return False
    if any(has_picture(s) or s.status == "missing" for s in project.shots):
        return False
    if any(b.state in ("queued", "running") for b in project.batches):
        return False
    return bool(checks_to_fix(project, can_write))


def before_pictures(app_request_store: Callable[[], Any], project: Any, can_write: Callable[[], bool] | None,
                    rewrite: Callable[..., dict[str, Any]] | None = None,
                    writer: Callable[..., dict[str, Any]] | None = None) -> Callable[[Any], None] | None:
    """The app's own shot list step for the lead's run, or None: the template's shots for a film with none, else the
    checks once before any picture. ``app_request_store`` gives the project store when the step runs."""
    from backend_service.keep_going.rest import fix_checks

    template = template_due(project, can_write)
    if template is not None:
        return lambda req: write_template(req, app_request_store(), project.id, template, writer)
    if checks_due(project, can_write):
        return lambda req: fix_checks(req, app_request_store(), project.id, can_write, rewrite)
    return None
