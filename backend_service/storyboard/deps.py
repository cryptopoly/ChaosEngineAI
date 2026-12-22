"""Which shots are stale: a pure function of the project, never a trigger for regeneration.

A generated take records a fingerprint (``basis``) of what it was made from: the shot's own prompts and
timing, the references it uses, the picture defaults and, for ``startFrom: previous-shot``, the previous
shot's active take and clip hash, and, for a take that used the project's style (``settings.style``), the style as
it went in (S15). A shot is stale when its active take's basis no longer matches, or when
it chains from a shot that is stale (so redoing C marks every chained shot after it), or when its clip was made
from an older still than the take now holds (``clip_outdated``, after Redo still only). Uploaded takes have
no basis and are never stale. The user decides what to re-run.

The models are judged by what the take was really made with (``is_fresh``): on Automatic any model is fine, a model
named must be the take's own, and a picture or clip the person brought in has none that could differ. What Do the rest
fills in by itself (models, cast, style) makes nothing stale (D0303, ``kept_fresh``).
"""

from __future__ import annotations

import contextvars
import hashlib
import itertools
import json
from contextlib import contextmanager
from typing import Any, Iterator

from backend_service.storyboard.models import Project, Shot, Take

_SIZE = ("width", "height", "fps")
_HALF_MODEL = {"still": "imageModel", "clip": "videoModel"}  # the setting that names each half's model
Models = tuple[Any, Any]  # those two settings, as they are: an id, or None for Automatic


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


def _made_from(project: Project, shot: Shot, made: Take | None = None) -> dict[str, Any]:
    """What a take of ``shot`` made now would be made from, all but the models. ``made`` as in ``fingerprint``."""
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
        "defaults": [getattr(project.defaults, key) for key in _SIZE],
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
    return basis


def _hash(basis: dict[str, Any]) -> str:
    raw = json.dumps(basis, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _digest(basis: dict[str, Any], models: Models) -> str:
    return _hash({**basis, "defaults": [*basis["defaults"], *models]})


def _named(project: Project) -> Models:
    return project.defaults.imageModel, project.defaults.videoModel


def fingerprint(project: Project, shot: Shot, made: Take | None = None) -> str:
    """What a take of ``shot`` made now would be made from, as a short hash. ``made``: the take to read the style and
    lines of, when it is not (yet) the take in use (a variation, B1512); else the take in use."""
    return _digest(_made_from(project, shot, made), _named(project))


def stamp(project: Project, shot: Shot, take: Take, models: Models | None = None) -> None:
    """Write what ``take`` was made from, and beside it the two model settings in that hash ("" for Automatic), so
    they can change later without the take reading as changed (``is_fresh``). ``models``: other settings than now's."""
    models = _named(project) if models is None else models
    take.basis = _digest(_made_from(project, shot, take), models)
    take.settings = {**take.settings, "imageModel": models[0] or "", "videoModel": models[1] or ""}


def _model_name(half: str, model_id: str) -> str | None:
    """The catalogue name of a model id: what a take records it was made with."""
    from backend_service.helpers.images import _find_image_variant
    from backend_service.helpers.video import _find_video_variant

    return ((_find_image_variant if half == "still" else _find_video_variant)(model_id) or {}).get("name")


def _model_id(half: str, name: str) -> str | None:
    """The id of the model with this catalogue name."""
    from backend_service.catalog import IMAGE_MODEL_FAMILIES, LATEST_IMAGE_TRACKED_SEEDS, VIDEO_MODEL_FAMILIES

    families = IMAGE_MODEL_FAMILIES if half == "still" else VIDEO_MODEL_FAMILIES
    rows = [(v["id"], v["name"]) for family in families for v in family["variants"]]
    if half == "still":
        rows += [(seed.get("repo"), seed.get("name")) for seed in LATEST_IMAGE_TRACKED_SEEDS]
    return next((model_id for model_id, row in rows if row == name), None)


def _own_model(take: Take, half: str) -> str | None:
    """The name of the model that made this half of the take; "" when no model of the app did (it is not there, or the
    person brought it in), None when nobody knows (an older take, which only recorded the model used last)."""
    settings = take.settings or {}
    own = settings.get(f"{half}Model")
    if not getattr(take, half):
        return ""
    if own:
        return str(own)
    last = settings.get("model")
    if settings.get("clipModel" if half == "still" else "stillModel") or take.origin == "upload" and (half == "still" or not last):
        return ""
    return str(last) if last and (half == "clip" or not take.clip) else None


def brought_in(take: Take, half: str) -> bool:
    """The person brought this half of the take in (a picture or footage of their own): no model of the app made it."""
    return take.origin == "upload" and bool(getattr(take, half)) and _own_model(take, half) == ""


def models_in(project: Project, shot: Shot, take: Take) -> Models | None:
    """The model settings in the take's fingerprint, when nothing else it was made from has changed; else None. An
    older take did not note them, so the ones it may hold are tried: now's, Automatic, and its own models' ids."""
    if take.basis is None:
        return None
    basis, now, noted = _made_from(project, shot, take), _named(project), take.settings or {}
    if take.basis == _digest(basis, now):
        return now
    if "imageModel" in noted:
        tries = [(noted["imageModel"] or None, noted.get("videoModel") or None)]
    else:
        halves = []
        for half, current in zip(_HALF_MODEL, now):
            own = _own_model(take, half)
            halves.append(dict.fromkeys([current, None, _model_id(half, own) if own else None]))
        tries = list(itertools.product(*halves))
    return next((models for models in tries if take.basis == _digest(basis, models)), None)


def is_fresh(project: Project, shot: Shot, take: Take) -> bool:
    """Nothing the take was made from has changed. False when it has no fingerprint. A model setting that is another
    now is no change on Automatic, for a half no model of the app made, or when it names the take's own model."""
    models = models_in(project, shot, take)
    if models is None:
        return False
    return all(_model_stands(take, half, was, now) for half, was, now in zip(_HALF_MODEL, models, _named(project)))


def _model_stands(take: Take, half: str, was: Any, now: Any) -> bool:
    """The setting for this half's model, ``was`` when the take was made, is no other model for it ``now``."""
    if now is None or now == was:
        return True
    own = _own_model(take, half)
    return own is not None and (not own or own in (now, _model_name(half, now)))


def _picture_from(project: Project, shot: Shot, take: Take) -> dict[str, Any]:
    """The part of ``_made_from`` that the picture is made from: not the movement, the length or the lines."""
    made = _made_from(project, shot, take)
    return {"still": shot.stillPrompt or shot.title, "size": made["defaults"][:2],
            **{key: made.get(key) for key in ("seed", "startFrom", "refs", "style")}}


def note_still(project: Project, shot: Shot, take: Take) -> None:
    """Write what the picture of ``take``, just made, was made from: a clip made from it later keeps the note, so a
    change can be told apart that needs a new picture from one that only needs a new clip (``picture_behind``)."""
    take.settings = {**take.settings, "stillBasis": _hash(_picture_from(project, shot, take)),
                     "stillSetting": project.defaults.imageModel or ""}


def note_older_stills(project: Project) -> None:
    """Note the picture of each take from before pictures were noted that is fresh: called before a change is saved,
    so the app knows from then on whether a change is one of the picture. A take that is stale by now stays without a
    note: nobody knows what changed."""
    for shot in project.shots:
        for take in shot.takes:
            if take.still and "stillBasis" not in (take.settings or {}) and _own_model(take, "still") != "" \
                    and is_fresh(project, shot, take):
                note_still(project, shot, take)


def _still_stands(project: Project, shot: Shot, take: Take) -> bool:
    noted = take.settings or {}
    was = noted.get("stillSetting") or None
    unknown = was is None and _own_model(take, "still") is None  # made on Automatic by a model nobody noted
    return (noted.get("stillBasis") == _hash(_picture_from(project, shot, take))
            and (unknown or _model_stands(take, "still", was, project.defaults.imageModel)))


def picture_behind(project: Project, shot: Shot, take: Take | None = None) -> bool:
    """The app knows that what the picture of ``take`` (else the take in use), made here, was made from has changed:
    a new picture comes first, then the clip. A stale take with no note of its picture keeps it."""
    take = take or shot.active()
    if shot.startFrom != "generate" or take is None or not take.still or _own_model(take, "still") == "":
        return False
    if take.basis is not None and is_fresh(project, shot, take):
        return False  # also a clip the person made from the picture as it is
    return "stillBasis" in (take.settings or {}) and not _still_stands(project, shot, take)


# The app is filling something in by itself in this context (``app_fills_in``): the store then keeps finished shots.
_FILLS_IN: contextvars.ContextVar[bool] = contextvars.ContextVar("storyboard_app_fills_in", default=False)


@contextmanager
def app_fills_in() -> Iterator[None]:
    """Changes saved in here are the app's own, not the person's: they make no finished shot stale (D0303)."""
    token = _FILLS_IN.set(True)
    try:
        yield
    finally:
        _FILLS_IN.reset(token)


def filling_in(project_id: str) -> bool:
    """A change saved now is the app's own: a step of Do the rest, or a tool call of the lead while it drives it."""
    from backend_service.lead.guard import in_rest_run

    return _FILLS_IN.get() or in_rest_run(project_id)


@contextmanager
def kept_fresh(project: Project) -> Iterator[None]:
    """A take (any, so one picked later too) that was fresh before a change of the app's own is fresh after it, when
    only the models, the cast or the style changed: what the app fills in is not a change of the shot (ST-1, D0303).
    A shot whose own words, length or start changed turns stale, and one that was stale stays so."""
    def own(shot: Shot, take: Take) -> dict[str, Any]:
        return {k: v for k, v in _made_from(project, shot, take).items() if k not in ("refs", "style")}

    named = _named(project)
    fresh = [(s.id, t.id, models_in(project, s, t), own(s, t)) for s in project.shots for t in s.takes
             if is_fresh(project, s, t)]
    stills = [(s.id, t.id, own(s, t)) for s in project.shots for t in s.takes if _still_stands(project, s, t)]
    yield
    for shot_id, take_id, before in stills:
        shot = project.shot(shot_id)
        take = shot.take(take_id) if shot is not None else None
        if take is not None and not _still_stands(project, shot, take) and own(shot, take) == before:  # type: ignore[arg-type]
            note_still(project, shot, take)  # type: ignore[arg-type]
    for shot_id, take_id, models, before in fresh:
        shot = project.shot(shot_id)
        take = shot.take(take_id) if shot is not None else None
        if take is not None and not is_fresh(project, shot, take) and own(shot, take) == before:  # type: ignore[arg-type]
            stamp(project, shot, take, models if named == _named(project) else None)  # type: ignore[arg-type]


def name_models(project: Project, named: dict[str, str]) -> None:
    """Write model ids over the defaults still on Automatic, as a start does, without making anything stale by it."""
    named = {k: v for k, v in named.items() if v and getattr(project.defaults, k) is None}
    if named:
        with kept_fresh(project):
            project.defaults = project.defaults.model_copy(update=named)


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
            if not is_fresh(project, shot, take) or clip_outdated(shot):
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
