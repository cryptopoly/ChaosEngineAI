"""Sound effects made inside the project (the Timeline step): a described sound, made with the project's effects
model (``Defaults.soundModel``; None is Automatic, the first sound model that can run here, Stable Audio 3 first;
``"none"`` is a film with no effects) through the Music Studio's sounds code, saved in the Music Library as the
project's, and put on the effects lane at the playhead with the ordinary ``add_audio`` op (Undo takes it off).
"""

from __future__ import annotations

from typing import Any

from backend_service.storyboard.models import Project

DEFAULT_SECONDS = 4.0


def _preference(row: dict[str, Any]) -> tuple[int, int]:
    rid = row["id"].lower()
    return (0 if "stable-audio-3" in rid else 1, 0 if "sfx" in rid else 1)


def chosen_model(project: Project, rows: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """(the sound model effects are made with now, or None; the chosen row when it cannot run, else None)."""
    pick = project.defaults.soundModel
    if pick == "none":
        return None, None
    if pick:
        row = next((r for r in rows if r["id"] == pick), None)
        if row is not None and row["ready"]:
            return row, None
        if row is not None:
            return None, row
    ready = sorted((r for r in rows if r["ready"]), key=_preference)
    return (ready[0] if ready else None), None


def status(state: Any, project: Project, seconds: float = DEFAULT_SECONDS) -> dict[str, Any]:
    """``model`` (the sound model that can run now, or None), ``choice``, ``models``, ``needed`` and ``reason`` when
    none can run, and ``estimate`` for one effect of ``seconds``."""
    from backend_service.storyboard import score

    rows = score.model_rows(True)
    model, blocked = chosen_model(project, rows)
    out: dict[str, Any] = {"choice": project.defaults.soundModel, "models": rows, "seconds": seconds,
                           "model": {"id": model["id"], "name": model["name"], "minSeconds": model["minSeconds"],
                                     "maxSeconds": model["maxSeconds"]} if model else None,
                           "needed": None, "reason": None,
                           "estimate": score.estimate(model["id"], seconds, 1, sound=True) if model else None}
    if model is None and project.defaults.soundModel != "none":
        wanted = blocked or (sorted(rows, key=_preference)[0] if rows else None)
        out["needed"] = {"id": wanted["id"], "name": wanted["name"], "installed": False} if wanted else None
        out["reason"] = (blocked or {}).get("reason") or (wanted or {}).get("reason") or "No sound model is installed."
    return out


def make(request: Any, project_id: str, caption: str, seconds: float, at: float, model_id: str | None = None) -> Project:
    """Make one effect and put it on the effects lane at ``at`` seconds; returns the saved project."""
    from fastapi import HTTPException

    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service import music_library
    from backend_service.routes import storyboard as routes
    from backend_service.routes.music import GenerationCancelled, SoundGenerateRequest, check_sound_seconds, generate_sound_locked
    from backend_service.helpers.music import find_music_variant
    from backend_service.storyboard import score
    from backend_service.storyboard import store as store_module
    from backend_service.storyboard.ops import run_op

    store = routes.get_store()
    project = store.load(project_id)
    state = request.app.state.chaosengine
    rows = score.model_rows(True)
    if model_id:
        model = next((r for r in rows if r["id"] == model_id), None)
        if model is None:
            raise HTTPException(status_code=400, detail=f"Unknown sound model '{model_id}'.")
        if not model["ready"]:
            raise HTTPException(status_code=409, detail={"code": "no-sound-model", "message": model["reason"]})
    else:
        model, blocked = chosen_model(project, rows)
        if model is None:
            message = ("This film is set to have no effects." if project.defaults.soundModel == "none"
                       else (blocked or {}).get("reason") or "No sound model can run here. Get one under Music and Audio > Models.")
            raise HTTPException(status_code=409, detail={"code": "no-sound-model", "message": message})
    variant = find_music_variant(model["id"])
    if variant is not None:
        check_sound_seconds(variant, seconds)
    body = SoundGenerateRequest(modelId=model["id"], caption=caption, seconds=seconds, title=caption[:60])
    try:
        with HEAVY_JOBS.slot("music", "ui", f"Effect for {project.name}"[:60]):
            result = generate_sound_locked(request, body, source="storyboard")
    except GenerationCancelled:
        raise HTTPException(status_code=409, detail="cancelled") from None
    item = next((i for i in result.get("items") or [] if i), None)
    path = music_library.audio_path(item["id"]) if item else None
    if not path:
        raise HTTPException(status_code=502, detail="The sound model made no sound.")
    music_library.set_origin(item["id"], project_id=project.id, project_name=project.name)
    state.add_log("storyboard", "info", f"Effect for {project.name}: {seconds:g} s with {model['name']}")
    for _ in range(3):  # an edit landing meanwhile moves the revision; the effect still goes on
        try:
            return run_op(store, project_id, store.load(project_id).revision, "add_audio",
                          {"kind": "sfx", "path": str(path), "start": max(0.0, float(at)), "label": caption[:120]})
        except store_module.RevisionConflict:
            continue
    raise store_module.StoreError("The project kept changing; the effect was made but not added. It is in the Music and Audio Library.")
