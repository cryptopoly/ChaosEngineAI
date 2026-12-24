"""Which model a film uses when its setting is Automatic.

A film's own choice always wins. Without one, the pick follows the catalogue's advice (``bridge_models.film_model``):
stills go to an installed model that keeps a character's look from pictures, since a film's shots share people and
places and the cast is often added after the models are fixed, and clips to an installed model that starts from a
picture. A film with no cast yet takes the look model only when it is also ranked for pictures from words; without
one it keeps the quick default. Only installed models are picked, so nothing is ever downloaded here.

A film with a vocal to lip-sync takes a clips model that can follow one, for all its clips: a film has one clips model
(its draft size, its times and what a start names all go by it). When the film's model cannot, ``lip_sync_gap`` says so
with the model to use or to get, before anything is made.
"""

from __future__ import annotations

from typing import Any


def has_cast(project: Any) -> bool:
    """A film has a cast once a character has a name, a few words or a picture; an empty card does not count."""
    return any(not r.is_empty() for r in project.references.characters)


def has_look_pictures(project: Any) -> bool:
    """A cast, or a style with a picture: either is carried into every still by reference pictures, so Automatic
    takes a model that keeps a look from pictures (the Style step's picked picture, WP3)."""
    return has_cast(project) or any(r.images for r in getattr(project.references, "styles", ()))


def lip_syncs(shot: Any) -> bool:
    """The shot's clip has to follow a vocal; one of the person's own footage has no clip made for it."""
    return bool(getattr(shot, "vocalClip", None)) and shot.startFrom != "upload"


def has_vocal(project: Any) -> bool:
    """A clip the film makes has to follow a vocal."""
    return any(map(lip_syncs, getattr(project, "shots", ())))


def can_lip_sync(variant: dict[str, Any] | None) -> bool:
    """The model can follow a vocal on this computer: its own run for that asks for more than an ordinary clip."""
    from backend_service import lipsync_runtime
    from backend_service.helpers.hardware_class import host_hardware_class
    from backend_service.helpers.memory_gate import total_memory_gb

    engine = lipsync_runtime.engine_for(variant)
    if engine != "cuda":
        return engine is not None
    hardware, need = host_hardware_class(), lipsync_runtime.needs(variant)
    card_gb = hardware.total_gb if hardware.unified else hardware.usable_gb  # a card of its own: ``total_gb`` is the RAM
    return (hardware.kind == "cuda" and card_gb >= need["cardGb"] * 0.95
            and total_memory_gb() >= need["hostRamGb"])


def lip_sync_model(state: Any, installed_only: bool = False) -> dict[str, Any] | None:
    """The advice's pick (``model_advice``) among the clips models that can lip-sync here; ``installed_only``: among those
    that can run now. None when there is none."""
    from backend_service.helpers.model_advice import recommend
    from backend_service.licence_gate import variant_visible
    from backend_service.mcp_bridge import models as bridge_models

    rows = [v for _, v in bridge_models._installed_variants(state, "video")] if installed_only else [
        v for family in bridge_models._families(state, "video") for v in family.get("variants") or []]
    able = [v for v in rows if can_lip_sync(v) and variant_visible(v)]
    return recommend("clip-from-picture", able, installed_only=installed_only)["best"] if able else None


def lip_sync_gap(request: Any, project: Any, variant: dict[str, Any] | None) -> dict[str, Any] | None:
    """Why the shots with a vocal that still wait for their clip get none: ``variant``, the film's clips model, cannot
    lip-sync. ``{"shotIds", "model", "chosen", "pick"}``: ``chosen`` when the film names the model, ``pick`` the model to
    use (``installed``) or to get, None when none can lip-sync here. None when nothing is wrong."""
    waiting = [s.id for s in project.shots if lip_syncs(s) and not s.locked
               and not (s.status == "done" and s.active() is not None and s.active().clip)]
    return _gap(request, project, variant, waiting) if waiting else None


def lip_sync_refusal(request: Any, project: Any, variant: dict[str, Any] | None) -> str | None:
    """The same as a sentence for a run of any shot with a vocal, also one that has its clip; None when the model can."""
    gap = _gap(request, project, variant, [])
    return lip_sync_sentence(gap) if gap else None


def _gap(request: Any, project: Any, variant: dict[str, Any] | None, shot_ids: list[str]) -> dict[str, Any] | None:
    if can_lip_sync(variant):
        return None
    try:
        pick = lip_sync_model(request.app.state.chaosengine)
    except Exception:  # noqa: BLE001 - what is wrong is said without the way to help it
        pick = None
    return {"shotIds": shot_ids, "model": (variant or {}).get("name"), "chosen": project.defaults.videoModel is not None,
            "pick": pick}


def lip_sync_sentence(gap: dict[str, Any]) -> str:
    """The same in words, for the agent and for a clip that was asked for all the same."""
    pick = gap["pick"]
    said = f"{gap['model']} cannot lip-sync here." if gap["model"] else "No clips model that can lip-sync is ready."
    if pick is None:
        return (f"{said} No model that can runs on this computer: remove the vocal from the shots that have one, and they "
                "play as ordinary clips.")
    size = f" ({pick['sizeGb']:g} GB)" if isinstance(pick.get("sizeGb"), (int, float)) else ""
    if not pick["installed"]:
        return f"{said} {pick['name']} can{size}: get it under Video > Models, then choose it for the film."
    if pick.get("engineMissing"):
        return f"{said} {pick['name']} can. {pick['engineMissing']['message']}"
    return f"{said} {pick['name']} can: choose it as the film's clips model."


def film_model_id(request: Any, project: Any, kind: str) -> str | None:
    """The model id to resolve for ``kind`` (``image`` or ``video``): the film's own, else Automatic's pick, else
    None (the caller's default applies, as before)."""
    own = project.defaults.imageModel if kind == "image" else project.defaults.videoModel
    if own:
        return own
    try:
        from backend_service.mcp_bridge import models as bridge_models

        if kind == "video" and has_vocal(project):
            sings = lip_sync_model(request.app.state.chaosengine, installed_only=True)
            if sings:
                return str(sings["id"])
        picked = bridge_models.film_model(request.app.state.chaosengine, kind, cast=has_look_pictures(project))
    except Exception:  # noqa: BLE001 - the advice is a better default; any lookup problem keeps the usual one
        return None
    return str(picked["id"]) if picked else None
