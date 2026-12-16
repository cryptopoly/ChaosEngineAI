"""Film sound layers (B1491): the routes behind the Timeline step's sound card.

``GET .../ambience`` says the film's scenes and their ambience beds, how beds would be made here (the sound model,
or cut from the clips' own sound), the clips whose music is muted and an estimate; ``POST .../ambience/make``
starts the job (``storyboard/ambience.py``) that measures the clips' own sound and makes the beds left, and ``GET`` /
``cancel`` follow it. The layer volumes, the levelling and the ducking are the ``edit_project`` op's
``export.sound``; keeping a clip's music is the ``edit_shot`` op's ``keepClipMusic``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend_service.storyboard import ambience

router = APIRouter()


def _shared() -> Any:
    from backend_service.routes import storyboard

    return storyboard


@router.get("/api/storyboard/projects/{project_id}/ambience")
def ambience_state(project_id: str) -> dict[str, Any]:
    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    return ambience.status(project)


@router.post("/api/storyboard/projects/{project_id}/ambience/make")
def make_ambience(request: Request, project_id: str) -> dict[str, Any]:
    """Measure the clips' own sound and make the beds left; answers ``{"job": AmbienceJob}``. 400 when nothing is
    left or the beds cannot be made here."""
    shared = _shared()
    store = shared.get_store()
    project = shared._guard(store.load, project_id)
    way, why = ambience.how(project)
    if way is None and ambience.left(project):
        raise HTTPException(status_code=400, detail=why)
    job = shared._guard(ambience.start, store, project_id, request)
    return {"job": job.model_dump(mode="json")}


@router.get("/api/storyboard/projects/{project_id}/ambience/{job_id}")
def ambience_job(project_id: str, job_id: str) -> dict[str, Any]:
    job = ambience.get(job_id, project_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown ambience job '{job_id}'.")
    return {"job": job.model_dump(mode="json")}


@router.post("/api/storyboard/projects/{project_id}/ambience/{job_id}/cancel")
def cancel_ambience_job(project_id: str, job_id: str) -> dict[str, Any]:
    if ambience.get(job_id, project_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown ambience job '{job_id}'.")
    job = ambience.cancel(job_id)
    return {"job": job.model_dump(mode="json") if job is not None else None}
