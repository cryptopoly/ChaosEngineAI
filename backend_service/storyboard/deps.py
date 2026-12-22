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


def _same_shape(size: tuple[int, int], other: tuple[int, int]) -> bool:
    """Two film sizes are one shape (854 x 480 is 16:9 too): a picture or clip made for one fills the other."""
    return abs(size[0] * other[1] / (size[1] * other[0]) - 1) < 0.02


def _picture_note(project: Project, shot: Shot, take: Take) -> str:
    """The film's size, and a hash of what the picture is made from: not the movement, the length or the lines."""
    made = _made_from(project, shot, take)
    d = project.defaults
    return f"{d.width}x{d.height} " + _hash({"still": shot.stillPrompt or shot.title,
                                             **{key: made.get(key) for key in ("seed", "startFrom", "refs", "style")}})


def _note_holds(project: Project, shot: Shot, take: Take, note: Any) -> bool:
    """What the picture is made from is as it was at ``note``, and the film has the same shape."""
    then, now = (str(x or "").split(" ") for x in (note, _picture_note(project, shot, take)))
    return then[-1] == now[-1] and _same_shape(*(tuple(map(int, x[0].split("x"))) for x in (then, now)))  # type: ignore[arg-type]


# What a take holds about its picture: a clip made from the picture keeps these (``batch._STILL_KEYS``).
STILL_NOTES = ("stillFrom", "stillSetting", "stillPicked", "stillUnsure")


def note_still(project: Project, shot: Shot, take: Take) -> None:
    """Write what the picture of ``take``, just made, was made from: a clip made from it later keeps the note, so a
    change can be told apart that needs a new picture from one that only needs a new clip (``picture_behind``)."""
    take.settings = {**{k: v for k, v in take.settings.items() if k not in STILL_NOTES},
                     "stillFrom": _picture_note(project, shot, take), "stillSetting": project.defaults.imageModel or ""}


def note_pick(project: Project, shot: Shot, take: Take) -> None:
    """The person picked this take: its picture is right for the words and the picture model as they are now, whatever
    it was made from, until one of them changes."""
    if take.still and not filling_in(project.id):
        take.settings = {**take.settings, "stillPicked": f"{_picture_note(project, shot, take)} {project.defaults.imageModel or ''}"}


def note_older_stills(project: Project) -> None:
    """Note the picture of each take from before pictures were noted, as things are before the change about to be saved:
    from then on every change of the person is seen. ``stillUnsure`` marks one that may not match by now, since
    something changed before the update and nobody knows what (``picture_unsure``)."""
    for shot in project.shots:
        for take in shot.takes:
            if take.still and "stillFrom" not in (take.settings or {}) and _own_model(take, "still") != "":
                known = take.basis is None or _picture_known(project, shot, take)
                note_still(project, shot, take)
                if not known:
                    take.settings["stillUnsure"] = True


def _picture_known(project: Project, shot: Shot, take: Take) -> bool:
    """The fingerprint of the whole take says that its picture matches the words and the picture model."""
    models = models_in(project, shot, take)
    return models is not None and _model_stands(take, "still", models[0], project.defaults.imageModel)


def _picked(project: Project, shot: Shot, take: Take) -> bool:
    size, made, model = [*str((take.settings or {}).get("stillPicked") or "").split(" ", 2), "", ""][:3]
    return bool(made) and project.defaults.imageModel in (None, model) and _note_holds(project, shot, take, f"{size} {made}")


def _still_stands(project: Project, shot: Shot, take: Take) -> bool:
    noted = take.settings or {}
    return _picked(project, shot, take) or (
        "stillFrom" in noted and _note_holds(project, shot, take, noted["stillFrom"])
        and _model_stands(take, "still", noted.get("stillSetting") or None, project.defaults.imageModel))


def _made_here(shot: Shot, take: Take | None) -> bool:
    """The shot is made from a picture of its own, and a model of the app made the one ``take`` has."""
    return shot.startFrom == "generate" and take is not None and bool(take.still) and _own_model(take, "still") != ""


def picture_behind(project: Project, shot: Shot, take: Take | None = None) -> bool:
    """The app knows that what the picture of ``take`` (else the take in use), made here, was made from has changed:
    a new picture comes first, then the clip. A stale take with no note of its picture keeps it."""
    take = take or shot.active()
    if take is None or not _made_here(shot, take):
        return False
    if take.basis is not None and is_fresh(project, shot, take):
        return False  # also a clip the person made from the picture as it is
    return "stillFrom" in (take.settings or {}) and not _still_stands(project, shot, take)


def picture_unsure(project: Project, shot: Shot) -> bool:
    """The picture in use may not match the shot's words or the picture model: they may have changed before the app
    noted what a picture was made from. The person makes a new one or keeps it (a pick, ``note_pick``)."""
    take = shot.active()
    if take is None or take.basis is None or shot._picture_gone or not _made_here(shot, take):  # noqa: SLF001
        return False
    if _picked(project, shot, take) or picture_behind(project, shot, take):
        return False
    noted = take.settings or {}
    return bool(noted.get("stillUnsure")) if "stillFrom" in noted else not _picture_known(project, shot, take)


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
            unsure = {k: v for k, v in take.settings.items() if k == "stillUnsure"}
            note_still(project, shot, take)  # type: ignore[arg-type]
            take.settings.update(unsure)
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
