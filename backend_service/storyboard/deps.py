"""Which shots are stale: a pure function of the project, never a trigger for regeneration.

A generated take records a fingerprint (``basis``) of what it was made from: the shot's own prompts and
timing, the references it uses, the picture defaults and, for ``startFrom: previous-shot``, the previous
shot's active take and clip hash, and, for a take that used the project's style (``settings.style``), the style as
it went in (S15). A shot is stale when its active take's basis no longer matches, or when
it chains from a shot that is stale (so redoing C marks every chained shot after it), or when its clip was made
from an older still than the take now holds (``clip_outdated``, after Redo still only). Uploaded takes have
no basis and are never stale. The user decides what to re-run.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from backend_service.storyboard.models import Project, Shot, Take

_PICTURE_DEFAULTS = ("width", "height", "fps", "imageModel", "videoModel")


def previous_shot(project: Project, shot: Shot) -> Shot | None:
    index = next((i for i, s in enumerate(project.shots) if s.id == shot.id), 0)
    return project.shots[index - 1] if index > 0 else None


def style_basis(project: Project, shot: Shot, used: str) -> list[Any]:
    """What of the project's style a take used (S15): the first picture of each style when it went in as pictures,
    the style's words and palette when it went in as words, and the brand kit's choice of how styles are used.
    The logo and caption look are left out: they are drawn on the export, not into a shot."""
    from backend_service.storyboard.style import styles_in_use

    styles = [r for r in styles_in_use(project) if r.id not in shot.referenceImages]
    if used == "pictures":
        parts: list[Any] = [[r.id, r.images[0].hash if r.images else None] for r in styles]
    else:
        parts = [[r.id, r.description.strip(), list(r.palette)] for r in styles]
    return [project.brand.styleUse, parts]


def fingerprint(project: Project, shot: Shot, made: Take | None = None) -> str:
    """What a take of ``shot`` made now would be made from, as a short hash. ``made``: the take to read the style and
    lines of, when it is not (yet) the take in use (a variation, B1512); else the take in use."""
    from backend_service.storyboard.cast import effective_references

    refs: list[Any] = []
    # The effective cast (B1309): the same as referenceImages when no character is in every shot, so older takes keep
    # their fingerprint; turning a character's inEveryShot on or off marks the shots it reaches stale.
    for ref_id in [*shot.referenceImages, *(i for i in effective_references(project, shot) if i not in shot.referenceImages)]:
        ref = project.reference(ref_id)
        if ref is None:
            refs.append([ref_id, None])
            continue
        hashes = [img.hash for img in ref.images]
        # One picture keeps the format 2 fingerprint (a bare hash), so old takes do not turn stale.
        refs.append([ref_id, ref.name, ref.description, hashes[0] if len(hashes) == 1 else (hashes or None)])
    basis: dict[str, Any] = {
        "still": shot.stillPrompt,
        "motion": shot.motionPrompt,
        "seed": shot.seed,
        "seconds": shot.seconds,
        "startFrom": shot.startFrom,
        "endImage": shot.endImage,
        "refs": refs,
        "defaults": [getattr(project.defaults, key) for key in _PICTURE_DEFAULTS],
    }
    if shot.vocalClip:  # only set on lip-sync shots, so older takes keep their fingerprint
        basis["vocal"] = shot.vocalClip
        if shot.vocalStart:
            basis["vocalStart"] = shot.vocalStart
        if shot.vocalSinging:  # the singing wording changes the prompt; the take count does not change a take
            basis["vocalSinging"] = True
    take = made if made is not None else shot.active()
    if take is not None and take.speech is not None:  # D0260: a clip that says its lines is stale once they change
        from backend_service.storyboard.clip_lines import on_screen

        basis["lines"] = [[line.id, line.text, line.speaker] for line in on_screen(project, shot)]
    used = (take.settings or {}).get("style") if take is not None else None
    if used in ("pictures", "words"):  # only a take that used the style turns stale when the style changes
        basis["style"] = style_basis(project, shot, str(used))
    if shot.startFrom == "previous-shot":
        prev = previous_shot(project, shot)
        take = prev.active() if prev else None
        basis["previous"] = [prev.id, take.id, take.hashes.get("clip")] if prev and take else None
    raw = json.dumps(basis, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def is_fresh(project: Project, shot: Shot, take: Take) -> bool:
    """The take's fingerprint still matches: nothing it was made from has changed. False when it has none."""
    return take.basis is not None and take.basis == fingerprint(project, shot, take)


def _made_with(take: Take, names: dict[str, str | None]) -> bool:
    """The take's picture and clip were made with the models of these catalogue names (``imageModel``,
    ``videoModel``); a half it does not have cannot differ."""
    settings = take.settings or {}
    for kind, key, file in (("still", "imageModel", take.still), ("clip", "videoModel", take.clip)):
        if key in names and file:
            made = settings.get(f"{kind}Model") or settings.get("model")
            if made is None or made != names[key]:
                return False
    return True


def name_models(project: Project, named: dict[str, str], names: dict[str, str | None] | None = None) -> None:
    """Write model ids over the defaults still on Automatic, without making anything stale by it (ST-1): a take that
    was fresh stays fresh, any take, so one picked later is too; a stale one stays stale. ``names``: the models were
    chosen by hand, so only a take made with the models of these catalogue names stays fresh."""
    named = {k: v for k, v in named.items() if v and getattr(project.defaults, k) is None}
    if not named:
        return
    fresh = [(s, t) for s in project.shots for t in s.takes if is_fresh(project, s, t)]
    project.defaults = project.defaults.model_copy(update=named)
    for shot, take in fresh:
        if names is None or _made_with(take, names):
            take.basis = fingerprint(project, shot, take)


def clip_outdated(shot: Shot) -> bool:
    """The active take's clip was made from another still than the one the take now holds (after Redo still only).

    The clip records the hash of the still it started from (``settings.clipStill``); takes made before that have
    none and are never outdated by this rule."""
    take = shot.active()
    if take is None or not take.clip:
        return False
    made_from = (take.settings or {}).get("clipStill")
    still = take.hashes.get("still")
    return isinstance(made_from, str) and bool(still) and made_from != still


def stale_shots(project: Project) -> set[str]:
    stale: set[str] = set()
    prev: Shot | None = None
    for shot in project.shots:
        take = shot.active()
        if take is not None and take.basis is not None:
            if take.basis != fingerprint(project, shot) or clip_outdated(shot):
                stale.add(shot.id)
            elif shot.startFrom == "previous-shot" and prev is not None and prev.id in stale:
                stale.add(shot.id)
        prev = shot
    return stale


def apply_stale(project: Project) -> None:
    """Flip finished shots between ``done`` and ``stale``; other states are left alone."""
    stale = stale_shots(project)
    for shot in project.shots:
        if shot.status in ("done", "stale"):
            shot.status = "stale" if shot.id in stale else "done"
        elif shot.status == "idle" and shot.active() is not None and shot.id in stale:
            shot.status = "stale"
