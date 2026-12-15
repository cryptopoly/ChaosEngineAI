"""The film's score on the Plan path: whether the brief wants one, how long, in what words, and making it.

A film made from the Plan tab was told it "gets one score under all its shots", but nothing made one (2026-12-15).
The stage rail now counts the score as part of a finished film (``stages.py``) whenever the brief does not say the
film has no music (``keep_going.project_state.says_no_music``, the lead's own rule), and its button runs ``make``:
one instrumental as long as the film plus ``FILM_SPARE_SECONDS`` (generated music stops a little early; the spare
fades out where the film ends), from the music sentences of the brief, with the best music model that can run here,
put on the music lane with the ordinary ``add_audio`` op (Undo takes it off). The redesign's music step replaces this.
"""

from __future__ import annotations

import re
from typing import Any

from backend_service.keep_going.project_state import FILM_SPARE_SECONDS, _MUSIC_WORDS, _NO_MUSIC_WORDS, _SENTENCES, says_no_music
from backend_service.storyboard.models import Project

CAPTION_LIMIT = 512  # what a music request takes


def has_score(project: Project) -> bool:
    return project.song is not None or any(a.kind == "music" and a.status == "ok" for a in project.audio)


def wants_score(project: Project) -> bool:
    """A film planned from a brief gets a score unless the brief says it has no music."""
    brief = project.plan.brief
    return bool(brief.strip()) and not says_no_music(brief)


def score_seconds(project: Project) -> int:
    film = sum(float(s.seconds) for s in project.shots) or float(project.plan.filmSeconds or 0)
    return int(max(10, min(600, round(film) + FILM_SPARE_SECONDS)))


def score_caption(brief: str) -> str:
    """The brief's sentences about music (not the ones that say "no music"), else the brief itself as the mood."""
    asks = [s.strip() for s in _SENTENCES.findall(brief or "") if _MUSIC_WORDS.search(s) and not _NO_MUSIC_WORDS.search(s)]
    text = " ".join(asks) if asks else f"Instrumental film score for: {' '.join((brief or '').split())}"
    text = re.sub(r"\s+", " ", text).strip()
    return text[:CAPTION_LIMIT].rstrip()


def status(state: Any, project: Project) -> dict[str, Any]:
    """What the score button would make: ``model`` (id and name of the music model that can run now, or None),
    ``seconds``, ``caption``, and when no model can run, ``needed`` (the recommended one, installed or not) and
    ``reason``."""
    from backend_service.keep_going.project_state import no_music_model
    from backend_service.mcp_bridge import models as bridge_models

    try:
        model = bridge_models.music_model(state, instrumental=True)
    except Exception:  # noqa: BLE001 - unknown: the button says no model
        model = None
    out: dict[str, Any] = {"wanted": wants_score(project), "made": has_score(project), "seconds": score_seconds(project),
                           "caption": score_caption(project.plan.brief),
                           "model": {"id": str(model["id"]), "name": model.get("name")} if model else None,
                           "needed": None, "reason": None}
    if model is None:
        try:
            pick = bridge_models.score_advice(state)
        except Exception:  # noqa: BLE001
            pick = None
        out["needed"] = {"id": str(pick["id"]), "name": pick.get("name"), "installed": bool(pick.get("installed"))} if pick else None
        out["reason"] = no_music_model() or "No music model is installed."
    return out


def make(request: Any, project_id: str) -> dict[str, Any]:
    """Make the score and put it on the music lane; returns the ``add_audio`` result (the saved project)."""
    from fastapi import HTTPException

    from backend_service import music_library
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.routes import storyboard as routes
    from backend_service.routes.music import GenerationCancelled, MusicGenerateRequest, generate_music_locked
    from backend_service.storyboard import store as store_module
    from backend_service.storyboard.ops import run_op

    store = routes.get_store()
    project = store.load(project_id)
    state = request.app.state.chaosengine
    info = status(state, project)
    if info["model"] is None:
        needed = (info["needed"] or {}).get("name")
        raise HTTPException(status_code=409, detail={"code": "no-music-model", "message": (
            f"No music model can run here ({info['reason']}). Get {needed} under Music > Models." if needed
            else f"No music model can run here ({info['reason']})."), "needed": info["needed"]})
    body = MusicGenerateRequest(modelId=info["model"]["id"], caption=info["caption"], instrumental=True,
                                seconds=info["seconds"], title=f"{project.name} score"[:200])
    try:
        with HEAVY_JOBS.slot("music", "ui", f"Score for {project.name}"[:60]):
            result = generate_music_locked(request, body, source="storyboard")
    except GenerationCancelled:
        raise HTTPException(status_code=409, detail="cancelled") from None
    item = (result.get("items") or [None])[0]
    path = music_library.audio_path(item["id"]) if item else None
    if not path:
        raise HTTPException(status_code=502, detail="The music model made no track.")
    state.add_log("storyboard", "info", f"Score for {project.name}: {info['seconds']} s with {info['model']['name']}")
    for _ in range(3):  # an edit landing meanwhile moves the revision; the score still goes on
        try:
            return run_op(store, project_id, store.load(project_id).revision, "add_audio", {"kind": "music", "path": str(path)})
        except store_module.RevisionConflict:
            continue
    raise store_module.StoreError("The project kept changing; the score was made but not added. It is in the Music Library.")
