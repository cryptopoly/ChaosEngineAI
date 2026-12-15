"""The step flow's routes (schema 4): the request for candidate pictures of a style, character or place.

Kept apart from ``routes/storyboard.py`` (over its size cap); the store and error mapping are shared with it. The
flow's edits (pick a candidate, clear the others, the flow itself, clip sizes, Extend, a shot's cast, lengths) are
ordinary ops through ``POST .../ops`` (``storyboard/flow_ops.py``).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend_service.storyboard import candidates

router = APIRouter()


def _shared() -> Any:
    from backend_service.routes import storyboard

    return storyboard


@router.post("/api/storyboard/projects/{project_id}/candidates")
def make_candidates(request: Request, project_id: str, body: candidates.CandidateRequest) -> dict[str, Any]:
    """Queue ``count`` candidate pictures of one reference; answers ``{"job": CandidateJob}``. 400 for a request that
    cannot run (unknown reference, no words, no room), 409 for a stale revision, 501 until the generator is built."""
    from backend_service.storyboard import store as store_module

    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    if body.revision is not None and body.revision != project.revision:
        raise shared._http(store_module.RevisionConflict(project))
    job = shared._guard(candidates.check, project, body)
    try:
        job = candidates.start(request, job)
    except candidates.NotBuilt as exc:
        raise HTTPException(status_code=501, detail={"code": "not-built", "message": str(exc),
                                                     "job": job.model_dump(mode="json")}) from exc
    return {"job": job.model_dump(mode="json")}
