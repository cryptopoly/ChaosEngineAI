"""One voice per character (B1489): the routes that speak a film's lines and suggest the cast's voices.

``GET .../lines`` says how many lines there are, how many are left to speak and why none can be spoken here (no voice
ready); ``POST .../lines/speak`` starts the job (``storyboard/spoken.py``) that speaks them, each with its speaker's
voice, and ``GET`` / ``cancel`` follow it. ``POST .../voices/suggest`` answers a voice for every character with none
(``cast_voices.pick``) and writes nothing: the Cast step applies it with the ``set_voices`` op. A line's words and
speaker, and a character's voice, are ordinary ops (``storyboard/voice_ops.py``).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from backend_service.storyboard import cast_voices, spoken

router = APIRouter()


def _shared() -> Any:
    from backend_service.routes import storyboard

    return storyboard


class SpeakRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shotIds: list[str] | None = Field(None, max_length=500)
    permissionConfirmed: bool = False  # as for cloned speech elsewhere: from agents and other computers


@router.get("/api/storyboard/projects/{project_id}/lines")
def lines_state(project_id: str) -> dict[str, Any]:
    """``{total, left, speech, inClip, noFit, jobs}``: ``speech`` is why no line can be spoken here, None when one
    can; ``inClip`` how many lines the clips say themselves (D0260); ``noFit`` the characters with a line a voice
    speaks for whom no voice here fits (``[{refId, gender, age}]``, bug N): the Cast card says so."""
    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    voices: list[dict[str, Any]] = []
    try:
        voices = spoken.list_voices()
        why = spoken.can_speak(lambda: voices)
    except Exception as exc:  # noqa: BLE001 - the same plain answer can_speak gives
        why = f"The voices could not be read: {str(exc)[:200]}"
    return {"total": spoken.line_count(project), "left": len(spoken.left(project)), "speech": why,
            "inClip": spoken.in_clip_count(project), "noFit": [] if why else spoken.no_fit(project, voices),
            "jobs": [job.model_dump(mode="json") for job in spoken.of_project(project_id)]}


@router.post("/api/storyboard/projects/{project_id}/lines/speak")
def speak_lines(request: Request, project_id: str, body: SpeakRequest) -> dict[str, Any]:
    """Speak the lines left (of ``shotIds`` when given); answers ``{"job": SpeakJob}``. 400 when none is left or no
    voice can speak here, 403 when one of them has a cloned voice the caller may not use (B1649)."""
    shared = _shared()
    store = shared.get_store()
    shared._guard(store.load, project_id)
    why = spoken.can_speak()
    if why:
        raise HTTPException(status_code=400, detail=why)
    job = shared._guard(spoken.start, store, project_id, body.shotIds, request=request,
                        permission_confirmed=body.permissionConfirmed)
    return {"job": job.model_dump(mode="json")}


@router.get("/api/storyboard/projects/{project_id}/lines/{job_id}")
def speak_job(project_id: str, job_id: str) -> dict[str, Any]:
    job = spoken.get(job_id, project_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown speech job '{job_id}'.")
    return {"job": job.model_dump(mode="json")}


@router.post("/api/storyboard/projects/{project_id}/lines/{job_id}/cancel")
def cancel_speak_job(project_id: str, job_id: str) -> dict[str, Any]:
    if spoken.get(job_id, project_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown speech job '{job_id}'.")
    job = spoken.cancel(job_id)
    return {"job": job.model_dump(mode="json") if job is not None else None}


@router.post("/api/storyboard/projects/{project_id}/voices/suggest")
def suggest_voices(project_id: str) -> dict[str, Any]:
    """``{voices: {characterId: voiceId}}`` for the characters with no voice; empty with ``speech`` set when no voice
    is ready here. Writes nothing."""
    shared = _shared()
    project = shared._guard(shared.get_store().load, project_id)
    why = spoken.can_speak()
    voices = {} if why else cast_voices.pick(project, spoken.list_voices())
    return {"voices": voices, "speech": why}
