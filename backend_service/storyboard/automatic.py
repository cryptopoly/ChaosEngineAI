"""Which model a film uses when its setting is Automatic.

A film's own choice always wins. Without one, the pick follows the catalogue's advice (``bridge_models.film_model``):
stills go to an installed model that keeps a character's look from pictures, since a film's shots share people and
places and the cast is often added after the models are fixed, and clips to an installed model that starts from a
picture. A film with no cast yet takes the look model only when it is also ranked for pictures from words; without
one it keeps the quick default. Only installed models are picked, so nothing is ever downloaded here.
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


def film_model_id(request: Any, project: Any, kind: str) -> str | None:
    """The model id to resolve for ``kind`` (``image`` or ``video``): the film's own, else Automatic's pick, else
    None (the caller's default applies, as before)."""
    own = project.defaults.imageModel if kind == "image" else project.defaults.videoModel
    if own:
        return own
    try:
        from backend_service.mcp_bridge import models as bridge_models

        picked = bridge_models.film_model(request.app.state.chaosengine, kind, cast=has_look_pictures(project))
    except Exception:  # noqa: BLE001 - the advice is a better default; any lookup problem keeps the usual one
        return None
    return str(picked["id"]) if picked else None
