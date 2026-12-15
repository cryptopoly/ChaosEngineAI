"""The project lead's routes (D0230): one lead thread per project, read and driven from the project's screens.

Under /api/, so only the app's own token reaches them. The thread is the chat session ``lead-{projectId}``; the
run is the Keep going controller's. Nothing here takes a session id from the caller: the project id is the key,
so one project's screen can never drive another project's lead.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend_service.i18n import localized_detail
from backend_service.routes.storyboard import _guard, get_store

router = APIRouter()


class LeadStart(BaseModel):
    grant: Literal["auto", "manual"] = "manual"
    hours: float = Field(6, ge=0.25, le=12)
    # "rest": "Do the rest for me" in the project header (the steps not done, first picks, a stop before Export).
    job: Literal["lead", "rest"] = "lead"


class LeadMessage(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


def _project(project_id: str) -> Any:
    return _guard(get_store().load, project_id)


def _state(request: Request) -> Any:
    return request.app.state.chaosengine


def _refused(request: Request, exc: Exception) -> HTTPException:
    return HTTPException(status_code=409, detail=localized_detail(request, str(exc)))


@router.get("/api/storyboard/lead-status")
def lead_statuses(request: Request) -> dict[str, Any]:
    """The word for each project's card: working, needsYou or paused."""
    from backend_service.lead import service

    return {"projects": service.statuses(_state(request))}


@router.get("/api/storyboard/projects/{project_id}/lead")
def lead_read(request: Request, project_id: str, have: int | None = None) -> dict[str, Any]:
    from backend_service.lead import service

    project = _project(project_id)
    service.watch_kept(request, project_id)
    return service.snapshot(_state(request), project, have)


@router.post("/api/storyboard/projects/{project_id}/lead")
def lead_open(request: Request, project_id: str) -> dict[str, Any]:
    """Make the project's lead thread if it is missing, and return it with the run."""
    from backend_service.lead import service

    project = _project(project_id)
    service.ensure(_state(request), project)
    return service.snapshot(_state(request), project)


@router.get("/api/storyboard/projects/{project_id}/lead/ready")
def lead_ready(request: Request, project_id: str) -> dict[str, Any]:
    """The ready check before Start: models present, the clips fit with the chat model unloaded, the look kept."""
    from backend_service.lead.ready import check

    return check(request, _project(project_id))


@router.post("/api/storyboard/projects/{project_id}/lead/start")
def lead_start(request: Request, project_id: str, body: LeadStart) -> dict[str, Any]:
    """Start the lead or carry it on. The film's models are named in the project first (never "Automatic"), then
    the run starts bound to the project and its brief: its first step is sent at once."""
    from backend_service.lead import service
    from backend_service.lead.ready import pin_models
    from backend_service.storyboard import store as store_module
    from backend_service.storyboard.ops import run_op

    store = get_store()
    project = _project(project_id)
    named = pin_models(request, project)
    if named:
        try:
            project = run_op(store, project_id, project.revision, "edit_project", {"defaults": named})
        except store_module.RevisionConflict as exc:
            project = exc.current
    try:
        service.start(request, project, grant=body.grant, hours=body.hours, job=body.job)
    except service.LeadError as exc:
        raise _refused(request, exc) from exc
    return service.snapshot(_state(request), project)


@router.post("/api/storyboard/projects/{project_id}/lead/grant")
def lead_grant(request: Request, project_id: str, body: LeadStart) -> dict[str, Any]:
    """Choose again how renders are approved while the lead works ("Approve and carry on" on a plan card)."""
    from backend_service import keep_going, lead
    from backend_service.lead import service

    project = _project(project_id)
    keep_going.for_state(_state(request)).regrant(lead.session_id_for(project_id), grant_mode=body.grant, hours=body.hours)
    return service.snapshot(_state(request), project)


@router.post("/api/storyboard/projects/{project_id}/lead/stop")
def lead_stop(request: Request, project_id: str) -> dict[str, Any]:
    from backend_service.lead import service

    project = _project(project_id)
    service.stop(_state(request), project_id)
    return service.snapshot(_state(request), project)


@router.post("/api/storyboard/projects/{project_id}/lead/message")
def lead_message(request: Request, project_id: str, body: LeadMessage) -> dict[str, Any]:
    from backend_service.lead import service

    project = _project(project_id)
    try:
        service.message(request, project, body.text.strip())
    except service.LeadError as exc:
        raise _refused(request, exc) from exc
    return service.snapshot(_state(request), project)


@router.post("/api/storyboard/projects/{project_id}/lead/fresh")
def lead_fresh(request: Request, project_id: str) -> dict[str, Any]:
    """Start a fresh lead thread when the old one is full. The film is kept."""
    from backend_service.lead import service

    project = _project(project_id)
    service.fresh(_state(request), project)
    return service.snapshot(_state(request), project)
