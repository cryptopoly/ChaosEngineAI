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
fills in by itself (models, cast, style) makes nothing stale (D0303, ``kept_fresh``). Nor does another size of the same
shape (D0306): the export fits the clip to the film, and Export says which size it was made at (``quality``).
"""

from __future__ import annotations

import contextvars
import hashlib
import itertools
import json
from contextlib import contextmanager
from typing import Any, Iterator

from backend_service.storyboard.formats import ASPECTS, LEGACY_SIZES, RESOLUTIONS, size_for
from backend_service.storyboard.models import Project, Shot, Take

_SIZE = ("width", "height", "fps")
_HALF_MODEL = {"still": "imageModel", "clip": "videoModel"}  # the setting that names each half's model
Size = tuple[int, int]
Models = tuple[Any, Any]  # those two settings, as they are: an id, or None for Automatic
MadeFor = tuple[Any, Any, Size]  # ... and the film's size: what a take was made for
_FILM_SIZES = tuple(dict.fromkeys([*(size_for(a, r) for a in ASPECTS for r in RESOLUTIONS), *sorted(LEGACY_SIZES)]))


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


def _digest(basis: dict[str, Any], made_for: MadeFor) -> str:
    image, video, size = made_for
    return _hash({**basis, "defaults": [*size, basis["defaults"][2], image, video]})


def _named(project: Project) -> Models:
    return project.defaults.imageModel, project.defaults.videoModel


def _size(project: Project) -> Size:
    return project.defaults.width, project.defaults.height


def fingerprint(project: Project, shot: Shot, made: Take | None = None) -> str:
    """What a take of ``shot`` made now would be made from, as a short hash. ``made``: the take to read the style and
    lines of, when it is not (yet) the take in use (a variation, B1512); else the take in use."""
    return _digest(_made_from(project, shot, made), (*_named(project), _size(project)))


def stamp(project: Project, shot: Shot, take: Take, made_for: MadeFor | None = None) -> None:
    """Write what ``take`` was made from, and beside it the two model settings ("" for Automatic) and the film's size in
    that hash, so they can change later without the take reading as changed (``is_fresh``). ``made_for``: others than now's."""
    made_for = made_for or (*_named(project), _size(project))
    take.basis = _digest(_made_from(project, shot, take), made_for)
    _note_setting(take, made_for)


def _note_setting(take: Take, made_for: MadeFor) -> None:
    image, video, size = made_for
    take.settings = {**take.settings, "imageModel": image or "", "videoModel": video or "", "film": "x".join(map(str, size))}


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


def _same_shape(size: Size, other: Size) -> bool:
    """Two film sizes are one shape (854 x 480 is 16:9 too): a picture or clip made for one fills the other."""
    return abs(size[0] * other[1] / (size[1] * other[0]) - 1) < 0.02


def _read_size(text: Any) -> Size | None:
    """The size in a note ("1280x720")."""
    width, _, height = str(text or "").partition("x")
    return (int(width), int(height)) if width.isdigit() and height.isdigit() and int(width) and int(height) else None


def film_size(take: Take, half: str) -> Size | None:
    """The size of the film this half of the take was made for; None when it is not noted (an older take)."""
    noted = take.settings or {}
    return _read_size(str(noted.get("stillFrom") or "").split(" ")[0] if half == "still" else noted.get("film"))


def models_in(project: Project, shot: Shot, take: Take) -> MadeFor | None:
    """The model settings and the film's size in the take's fingerprint, when nothing else it was made from has changed
    and the film still has that shape; else None. An older take did not note them, so the ones it may hold are tried:
    now's, Automatic and its own models' ids, and the sizes a film can have."""
    if take.basis is None:
        return None
    basis, now, size, noted = _made_from(project, shot, take), _named(project), _size(project), take.settings or {}
    if take.basis == _digest(basis, (*now, size)):
        return (*now, size)
    if "imageModel" in noted:
        models = [now, (noted["imageModel"] or None, noted.get("videoModel") or None)]
    else:
        halves = []
        for half, current in zip(_HALF_MODEL, now):
            own = _own_model(take, half)
            halves.append(dict.fromkeys([current, None, _model_id(half, own) if own else None]))
        models = list(itertools.product(*halves))
    made = film_size(take, "clip")
    sizes = [made] if made else [size, *_FILM_SIZES, *(s for k in ("", "still", "clip") if (s := _recorded(noted, k)))]
    tries = ((*m, s) for s in dict.fromkeys(sizes) if _same_shape(s, size) for m in models)
    return next((made_for for made_for in tries if take.basis == _digest(basis, made_for)), None)


def _recorded(noted: dict[str, Any], half: str) -> Size | None:
    """The size a model reported for what it made."""
    keys = (f"{half}Width", f"{half}Height") if half else ("width", "height")
    return _read_size("x".join(str(noted.get(key)) for key in keys))


def is_fresh(project: Project, shot: Shot, take: Take) -> bool:
    """Nothing the take was made from has changed. False when it has no fingerprint. A model setting that is another
    now is no change on Automatic, for a half no model of the app made, or when it names the take's own model."""
    made_for = models_in(project, shot, take)
    if made_for is None:
        return False
    return all(_model_stands(take, half, was, now) for half, was, now in zip(_HALF_MODEL, made_for, _named(project)))


def _model_stands(take: Take, half: str, was: Any, now: Any) -> bool:
    """The setting for this half's model, ``was`` when the take was made, is no other model for it ``now``."""
    if now is None or now == was:
        return True
    own = _own_model(take, half)
    return own is not None and (not own or own in (now, _model_name(half, now)))


def _picture_from(project: Project, shot: Shot, take: Take) -> str:
    """A hash of what the picture is made from: not the movement, the length or the lines."""
    made = _made_from(project, shot, take)
    return _hash({"still": shot.stillPrompt or shot.title,
                  **{key: made.get(key) for key in ("seed", "startFrom", "refs", "style")}})


def _picture_note(project: Project, shot: Shot, take: Take, size: Size | None = None) -> str:
    """The size of the film the picture was made for (now's unless given), and what it is made from."""
    return "x".join(map(str, size or _size(project))) + " " + _picture_from(project, shot, take)


def _note_holds(project: Project, shot: Shot, take: Take, note: Any) -> bool:
    """What the picture is made from is as it was at ``note``, and the film has the same shape."""
    text, _, made = str(note or "").partition(" ")
    size = _read_size(text)
    return size is not None and _same_shape(size, _size(project)) and made == _picture_from(project, shot, take)


# What a take holds about its picture: a clip made from the picture keeps these (``batch._STILL_KEYS``).
STILL_NOTES = ("stillFrom", "stillSetting", "stillPicked", "stillUnsure")
# All a take notes beside its fingerprint: Undo and Redo of a change that wrote them anew put them back with it.
TAKE_NOTES = (*STILL_NOTES, "imageModel", "videoModel", "film")


def note_still(project: Project, shot: Shot, take: Take) -> None:
    """Write what the picture of ``take``, just made, was made from: a clip made from it later keeps the note, so a
    change can be told apart that needs a new picture from one that only needs a new clip (``picture_behind``)."""
    take.settings = {k: v for k, v in take.settings.items() if k not in STILL_NOTES}
    _note_from(project, shot, take)


def _note_from(project: Project, shot: Shot, take: Take, size: Size | None = None) -> None:
    """``size``: the film's when the picture was made, when it is another now."""
    take.settings = {**take.settings, "stillFrom": _picture_note(project, shot, take, size),
                     "stillSetting": project.defaults.imageModel or ""}


def note_pick(project: Project, shot: Shot, take: Take) -> None:
    """The person picked this take: its picture is right for the words and the picture model as they are now, whatever
    it was made from, until one of them changes."""
    if take.still and not filling_in(project.id):
        _note_pick(project, shot, take)


def _note_pick(project: Project, shot: Shot, take: Take) -> None:
    take.settings = {**take.settings, "stillPicked": f"{_picture_note(project, shot, take)} {project.defaults.imageModel or ''}"}


def note_picks_again(project: Project, before: Project) -> None:
    """After a Redo: a pick it put back is noted as things are now. Only the app wrote since that pick (a change of the
    person's ends Redo), such as the picture model a start names in a film on Automatic."""
    for shot in project.shots:
        was = before.shot(shot.id)
        for take in shot.takes:
            old = was.take(take.id) if was is not None else None
            if old is not None and take.settings.get("stillPicked") not in (None, old.settings.get("stillPicked")):
                _note_pick(project, shot, take)


def is_noted(take: Take) -> bool:
    """What the take was made for was noted when it was made, or at the first save after the update."""
    return bool((take.settings or {}).keys() & {"film", "stillFrom"})


def note_older_stills(project: Project) -> None:
    """Note what each take from before the notes was made for, and its picture, as things are before the change about to
    be saved: from then on every change of the person is seen. ``stillUnsure`` marks a picture that may not match by
    now, since something changed before the update and nobody knows what (``picture_unsure``): it holds the fingerprint
    the picture was made with and the picture model set now, so the one in use is noted again as right once the person
    has put that back."""
    for shot in project.shots:
        for take in shot.takes:
            unsure = take.settings.get("stillUnsure")
            if is_noted(take) and not (unsure and take.id == shot.activeTake):
                continue
            made_for = _picture_made_for(project, shot, take)
            known = take.basis is None or _picture_known(project, take, made_for)
            if unsure and not known:
                continue
            if made_for is not None and (not unsure or unsure.split(" ")[0] == take.basis):
                _note_setting(take, made_for)
            if take.still and _own_model(take, "still") != "":
                _note_from(project, shot, take, made_for[2] if made_for else None)
                take.settings = {**{k: v for k, v in take.settings.items() if k != "stillUnsure"},
                                 **({} if known else {"stillUnsure": f"{take.basis} {project.defaults.imageModel or ''}"})}


def _picture_made_for(project: Project, shot: Shot, take: Take) -> MadeFor | None:
    """``models_in`` for the picture of an older take: by the fingerprint it was made with (``stillUnsure``), which a
    clip made from it since does not have."""
    unsure = take.settings.get("stillUnsure")
    if unsure:
        plain = {k: v for k, v in take.settings.items() if k not in TAKE_NOTES}
        take = take.model_copy(update={"basis": str(unsure).split(" ")[0], "settings": plain})
    return models_in(project, shot, take)


def _picture_known(project: Project, take: Take, made_for: MadeFor | None) -> bool:
    """That fingerprint says that the picture matches the words and the picture model. A model the app itself has named
    since the note is no other one: ``stillSetting`` went with it (``kept_fresh``)."""
    if made_for is None:
        return False
    made, now = made_for[0], project.defaults.imageModel
    unsure = take.settings.get("stillUnsure")
    return _model_stands(take, "still", made, now) or bool(unsure) and \
        _model_stands(take, "still", made, unsure.split(" ", 1)[1] or None) and \
        _model_stands(take, "still", take.settings["stillSetting"] or None, now)


def _picked(project: Project, shot: Shot, take: Take) -> bool:
    size, made, model = [*str((take.settings or {}).get("stillPicked") or "").split(" ", 2), "", ""][:3]
    return bool(made) and project.defaults.imageModel in (None, model) and _note_holds(project, shot, take, f"{size} {made}")


def _as_noted(project: Project, shot: Shot, take: Take) -> bool:
    """The picture is what one made now would be made from, by the note of when it was made."""
    noted = take.settings or {}
    return ("stillFrom" in noted and _note_holds(project, shot, take, noted["stillFrom"])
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
    if "stillFrom" not in take.settings or _picked(project, shot, take) or _as_noted(project, shot, take):
        return False
    return not take.settings.get("stillUnsure") or not _picture_known(project, take, _picture_made_for(project, shot, take))


def picture_unsure(project: Project, shot: Shot) -> bool:
    """The picture in use may not match the shot's words or the picture model: they may have changed before the app
    noted what a picture was made from. The person makes a new one or keeps it (a pick, ``note_pick``)."""
    take = shot.active()
    if take is None or take.basis is None or shot._picture_gone or not _made_here(shot, take):  # noqa: SLF001
        return False
    if _picked(project, shot, take) or picture_behind(project, shot, take):
        return False
    noted = take.settings or {}
    return ("stillFrom" not in noted or bool(noted.get("stillUnsure"))) and \
        not _picture_known(project, take, _picture_made_for(project, shot, take))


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
    A shot whose own words, length or start changed turns stale, and one that was stale stays so. A picture that was
    right, by its note or because the person picked it, stays right whatever else the app writes, the film's size
    among it: each of the two is noted again as things are now, and ``stillUnsure`` stays with it."""
    def own(shot: Shot, take: Take) -> dict[str, Any]:
        return {k: v for k, v in _made_from(project, shot, take).items() if k not in ("refs", "style")}

    def words(shot: Shot) -> tuple[Any, ...]:
        return shot.stillPrompt or shot.title, shot.seed, shot.startFrom

    named = _named(project)
    fresh = [(s.id, t.id, models_in(project, s, t), own(s, t)) for s in project.shots for t in s.takes
             if is_fresh(project, s, t)]
    stills = [(s.id, t.id, words(s), _picked(project, s, t), _as_noted(project, s, t)) for s in project.shots for t in s.takes]
    yield
    for shot_id, take_id, before, picked, noted in stills:
        shot = project.shot(shot_id)
        take = shot.take(take_id) if shot is not None else None
        if take is None or words(shot) != before:  # type: ignore[arg-type]
            continue
        if picked and not _picked(project, shot, take):  # type: ignore[arg-type]
            _note_pick(project, shot, take)  # type: ignore[arg-type]
        if noted and not _as_noted(project, shot, take):  # type: ignore[arg-type]
            made = film_size(take, "still")
            _note_from(project, shot, take, made if made and _same_shape(made, _size(project)) else None)  # type: ignore[arg-type]
    for shot_id, take_id, made_for, before in fresh:
        shot = project.shot(shot_id)
        take = shot.take(take_id) if shot is not None else None
        if take is not None and not is_fresh(project, shot, take) and own(shot, take) == before:  # type: ignore[arg-type]
            stamp(project, shot, take, made_for if named == _named(project) else (*_named(project), made_for[2]))  # type: ignore


def clip_in_film(shot: Shot) -> str | None:
    """The id of the take whose clip the film shows for the shot, or showed until a take with no clip yet took its place
    (a new picture); "" when it showed none, None when nobody noted it (an older film)."""
    take = shot.active()
    if take is None:
        return ""
    return take.id if take.clip else take.settings.get("filmClip")


def note_clips_in_film(project: Project, before: dict[str, str | None]) -> None:
    """After a change: a take in use with no clip notes which clip the film had there. ``before``: ``clip_in_film`` of
    each shot before the change."""
    for shot in project.shots:
        was, take = before.get(shot.id, ""), shot.active()
        if was is not None and take is not None and not take.clip and take.settings.get("filmClip") != was:
            take.settings = {**take.settings, "filmClip": was}


def name_models(project: Project, named: dict[str, str]) -> None:
    """Write model ids over the defaults still on Automatic, as a start does, without making anything stale by it."""
    named = {k: v for k, v in named.items() if v and getattr(project.defaults, k) is None}
    if named:
        with kept_fresh(project):
            project.defaults = project.defaults.model_copy(update=named)
        for take in (t for shot in project.shots for t in shot.takes) if "imageModel" in named else ():
            picked = str(take.settings.get("stillPicked") or "")
            if picked.endswith(" "):  # a pick on Automatic whose shot has other words now: Undo may put those back
                take.settings = {**take.settings, "stillPicked": picked + named["imageModel"]}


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
