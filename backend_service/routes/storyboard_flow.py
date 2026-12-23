"""The step flow's routes (schema 4): candidate pictures of a style, character or place (make, price, watch,
cancel), the writer's help on the Style and Cast steps (style words, suggested characters, one character's look), and
the Shots step's shot list checks (``storyboard/shot_checks.py``).

Kept apart from ``routes/storyboard.py`` (over its size cap); the store and error mapping are shared with it. The
flow's edits (pick a candidate, clear the others, the flow itself, clip sizes, Extend, a shot's cast, lengths, add
suggested characters, add a picture of your own) are ordinary ops through ``POST .../ops`` (``storyboard/flow_ops.py``,
``storyboard/cast_ops.py``). The writer's routes write nothing: the step applies what it keeps as an op.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from backend_service.storyboard import candidates
from backend_service.storyboard.models import FlowStep

router = APIRouter()


def _shared() -> Any:
    from backend_service.routes import storyboard

    return storyboard


def _stop_image(kind: str) -> bool:
    from backend_service.progress import IMAGE_PROGRESS

    return kind == "image" and bool(IMAGE_PROGRESS.request_cancel())


@router.post("/api/storyboard/projects/{project_id}/candidates")
def make_candidates(request: Request, project_id: str, body: candidates.CandidateRequest) -> dict[str, Any]:
    """Queue ``count`` candidate pictures of one reference; answers ``{"job": CandidateJob}``. 400 for a request that
    cannot run (unknown reference, no words, no room, no picture model), 409 for a stale revision."""
    from backend_service.storyboard import store as store_module

    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    if body.revision is not None and body.revision != project.revision:
        raise shared._http(store_module.RevisionConflict(project))
    job = shared._guard(candidates.check, project, body)
    job = shared._guard(candidates.start, request, job)
    return {"job": job.model_dump(mode="json")}


@router.get("/api/storyboard/projects/{project_id}/candidates")
def list_candidate_jobs(project_id: str) -> dict[str, Any]:
    """This project's candidate jobs since the app started, oldest first (a step finds its running job again)."""
    return {"jobs": [job.model_dump(mode="json") for job in candidates.of_project(project_id)]}


@router.get("/api/storyboard/projects/{project_id}/candidates/estimate")
def price_candidates(request: Request, project_id: str, refId: str = Query(..., max_length=64),
                     count: int = Query(candidates.DEFAULT_COUNT, ge=1, le=candidates.MAX_A_GO),
                     model: str | None = Query(None, max_length=200)) -> dict[str, Any]:
    """The model, size, reference pictures and time a job would use, without starting it; ``tooLarge`` (``{needGb,
    usableGb}``) when that model is probably too large for this computer."""
    from backend_service.mcp_bridge.models import too_large_model

    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    answer = shared._guard(candidates.price, request, project, refId, count, model)
    return {**answer, "tooLarge": too_large_model(request.app.state.chaosengine, "image", answer["model"])}


@router.get("/api/storyboard/projects/{project_id}/candidates/{job_id}")
def candidate_job(project_id: str, job_id: str) -> dict[str, Any]:
    job = candidates.get(job_id, project_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown candidate job '{job_id}'.")
    return {"job": job.model_dump(mode="json")}


@router.post("/api/storyboard/projects/{project_id}/candidates/{job_id}/cancel")
def cancel_candidate_job(project_id: str, job_id: str) -> dict[str, Any]:
    """Stop the job; the pictures it made stay. Answers the job (its state turns ``cancelled`` once it stops)."""
    if candidates.get(job_id, project_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown candidate job '{job_id}'.")
    job = candidates.cancel(job_id, _stop_image)
    return {"job": job.model_dump(mode="json") if job is not None else None}


# ---- the writer on the Style and Cast steps (planner_cast.py) ----
class StyleWordsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brief: str | None = Field(None, max_length=8000)


class DescribeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refId: str = Field(..., max_length=64)
    name: str | None = Field(None, max_length=200)


class StepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step: FlowStep


@router.post("/api/storyboard/projects/{project_id}/flow/step")
def remember_step(project_id: str, body: StepRequest) -> dict[str, Any]:
    """The step or view the owner has open, kept so the project reopens on it (``Flow.step``). Not an edit: no new
    revision, no Undo, never a conflict."""
    shared = _shared()
    shared._guard(shared.get_store().remember_step, project_id, body.step)
    return {"projectId": project_id, "step": body.step}


def _writer(request: Request, project_id: str, fn: Any, *args: Any) -> dict[str, Any]:
    shared = _shared()
    store = shared.get_store()
    project = shared._guard(store.load, project_id)
    return shared._plan_guard(fn, request.app.state.chaosengine, project, store.folder(project_id), *args)


@router.post("/api/storyboard/projects/{project_id}/flow/style-words")
def write_style_words(request: Request, project_id: str, body: StyleWordsRequest) -> dict[str, Any]:
    """The film's look in words, from the brief: ``{text, model, seconds}``. Nothing is written."""
    from backend_service.storyboard import planner_cast

    return _writer(request, project_id, planner_cast.style_words, body.brief)


@router.post("/api/storyboard/projects/{project_id}/flow/suggest-cast")
def suggest_cast(request: Request, project_id: str, body: StyleWordsRequest) -> dict[str, Any]:
    """Characters from the brief: ``{characters: [{name, description, inEveryShot}], model, seconds}``, leaving out
    names the cast has. Nothing is written: the step adds them with one op (``add_characters``)."""
    from backend_service.storyboard import planner_cast

    return _writer(request, project_id, planner_cast.suggest_cast, body.brief)


@router.post("/api/storyboard/projects/{project_id}/flow/describe")
def describe_character(request: Request, project_id: str, body: DescribeRequest) -> dict[str, Any]:
    """One character's (or place's) look in words: ``{text, model, seconds}``. Nothing is written."""
    from backend_service.storyboard import planner_cast

    return _writer(request, project_id, planner_cast.describe, body.refId, body.name)


@router.get("/api/storyboard/projects/{project_id}/shot-checks")
def shot_checks(project_id: str, kept: bool = Query(False)) -> dict[str, Any]:
    """The shot list checks (B1488): ``{revision, notes}``, each note a warning with its fix where one is obvious.
    ``kept``: also the notes the owner kept as they are. Nothing is written."""
    from backend_service.storyboard import shot_checks as checks

    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    return {"revision": project.revision, "notes": checks.check_project(project, include_kept=kept),
            "limits": {"seconds": checks.MAX_SHOT_SECONDS, "speechSeconds": checks.MAX_SPEECH_SHOT_SECONDS}}
