"""The project lead's routes (D0230): one lead thread per project, read and driven from the project's screens.

Under /api/, so only the app's own token reaches them. The thread is the chat session ``lead-{projectId}``; the
run is the Keep going controller's. Nothing here takes a session id from the caller: the project id is the key,
so one project's screen can never drive another project's lead.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from backend_service.i18n import localized_detail
from backend_service.routes.storyboard import _guard, get_store

router = APIRouter()


class LeadStart(BaseModel):
    grant: Literal["auto", "manual"] = "manual"
    hours: float = Field(6, ge=0.25, le=12)
    # "rest": "Do the rest for me" in the project header (the steps not done, first picks, a stop before Export).
    job: Literal["lead", "rest"] = "lead"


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


@router.get("/api/storyboard/lead/sizes")
def lead_sizes(request: Request, aspect: Literal["16:9", "9:16", "1:1", "4:5", "3:4"] = "16:9",
               fps: int = Query(24, ge=1, le=60), videoModel: str | None = Query(None, max_length=200)) -> dict[str, Any]:
    """What New project says about each size: the answer Overview gives for the film once it is made."""
    from backend_service.lead.ready import new_film_sizes

    return _guard(new_film_sizes, request, aspect, fps, videoModel or None)


@router.get("/api/storyboard/projects/{project_id}/lead")
def lead_read(request: Request, project_id: str, have: int | None = None) -> dict[str, Any]:
    from backend_service.lead import service

    return service.snapshot(_state(request), _project(project_id), have)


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
    from backend_service.keep_going.rest import check_caller, check_lip_sync
    from backend_service.lead import service
    from backend_service.lead.ready import pin_models
    from backend_service.storyboard.deps import name_models

    project = _project(project_id)
    if body.job == "rest":
        _guard(check_caller, request, project)
        _guard(check_lip_sync, request, project, get_store().folder(project_id))
    named = pin_models(request, project)
    if named:
        # The app's own step, not an Undo: only a name is written, and what is made stays fresh (ST-1).
        project = _guard(get_store().mutate, project_id, None, lambda p, folder: name_models(p, named), "name_models",
                         reversible=False)
    try:
        service.start(request, project, grant=body.grant, hours=body.hours, job=body.job)
    except service.LeadError as exc:
        raise _refused(request, exc) from exc
    return service.snapshot(_state(request), project)


@router.post("/api/storyboard/projects/{project_id}/lead/stop")
def lead_stop(request: Request, project_id: str) -> dict[str, Any]:
    from backend_service.lead import service

    project = _project(project_id)
    service.stop(_state(request), project_id)
    return service.snapshot(_state(request), project)
