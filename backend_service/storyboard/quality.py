"""Quality labels (audit change 2): what each take was made at, so a draft is never mistaken for the film.

Read from what the takes already store: ``renderPass`` (draft or final) and the settings a batch records per half
(``stillWidth`` / ``stillHeight``, ``clipWidth`` / ``clipHeight`` / ``clipFps``; takes made before those keys have
only ``width`` / ``height`` / ``fps`` of the half made last). A half is ``stale`` for the current quality choice when
the project's format is another one: another shape (a final half that would not fill the film, a draft half further
off), or another frame rate. Another size of the same shape is not stale (D0306): the export fits the clip to the film,
and ``smallerClips`` says which clips in use were made at the full size of a smaller film. An uploaded take has no
recorded size and is never called stale here. A take whose fingerprint still matches (``deps.is_fresh``, which holds
the film's shape and rate) is not stale either (ST-1).

A model makes a project's size on its own grid (LTX-2.3 makes 1280 x 720 as 1248 x 704): a clip is smaller only when
it is smaller than the size the project's model makes for the film's size (the helper the generators use,
``normalize_video_size`` / ``normalize_image_size``), or than the film's with no known model.

Sizes (the step flow, schema 4): each half is also called ``draft`` or ``full`` by the size it recorded, not by the
take's pass, since a take keeps the pass of its still when a clip at another size completes it. A half counts as a
draft when its area is at most halfway between the draft size and the film's (the rule of
``variations.half_is_draft``), both as they were when it was made (``film_then``); a half with no recorded size, or a
film whose draft is no smaller, falls back to the pass. ``clipSizes`` says it for each shot's clip in use, and
``smallClips`` lists the shots that ask for the full size (``Shot.clipSize``) while the clip in use is a draft.
"""

from __future__ import annotations

from typing import Any

from backend_service.storyboard.assemble_graphs import FILL_TOLERANCE
from backend_service.storyboard.deps import film_size, is_fresh, is_noted, models_in
from backend_service.storyboard.models import Project, Shot, Take

SHAPE_TOLERANCE = 0.1  # a draft is half size on the model's grid (``batch.draft_size``); older drafts were 640 x 384


GRID_SLACK = 1.2  # two draft sizes this close in area differ by the size grids of their models only


def _num(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _half(settings: dict[str, Any], kind: str, last: bool) -> dict[str, int] | None:
    """The recorded size of one half; the plain keys belong to it only when it was the half made last."""
    width = _num(settings.get(f"{kind}Width")) or (_num(settings.get("width")) if last else None)
    height = _num(settings.get(f"{kind}Height")) or (_num(settings.get("height")) if last else None)
    if width is None or height is None:
        return None
    out = {"width": width, "height": height}
    if kind == "clip":
        fps = _num(settings.get("clipFps")) or (_num(settings.get("fps")) if last else None)
        if fps is not None:
            out["fps"] = fps
    return out


def model_sizes(project: Project) -> dict[str, tuple[int, int] | None]:
    """The size the project's still and video models make for the project's size (``None`` for a model that is not
    set or not in the catalog), by the same rounding the generators apply."""
    from backend_service.helpers.generation_limits import (
        normalize_image_size, normalize_video_size, size_limits)

    d = project.defaults
    out: dict[str, tuple[int, int] | None] = {"still": None, "clip": None}
    if d.imageModel:
        from backend_service.helpers.images import _find_image_variant

        variant = _find_image_variant(d.imageModel)
        if variant is not None:
            limits = size_limits(variant).as_kwargs()
            out["still"] = normalize_image_size(d.width, d.height, min_side=size_limits(variant).min_side,
                                                model_name=str(variant.get("name") or ""), **limits)[:2]
    if d.videoModel:
        from backend_service.helpers.video import _find_video_variant

        variant = _find_video_variant(d.videoModel)
        if variant is not None:
            out["clip"] = normalize_video_size(d.width, d.height, str(variant.get("repo") or ""),
                                               model_name=str(variant.get("name") or ""),
                                               **size_limits(variant).as_kwargs())[:2]
    return out


def draft_sizes(project: Project) -> dict[str, tuple[int, int]]:
    """The draft size of stills and clips for the project's size, each kept at or above its model's smallest side and
    on its size grid (the sizes a draft batch is made at, ``routes.storyboard._draft_sizes``)."""
    from backend_service.storyboard.batch import draft_size

    d = project.defaults
    rules = _size_rules(project)
    return {kind: draft_size(d.width, d.height, *rules[kind]) for kind in ("still", "clip")}


def _size_rules(project: Project) -> dict[str, tuple[int | None, int]]:
    """``(minimum side, size grid)`` of the project's still and clip models."""
    from backend_service.helpers.generation_limits import video_size_multiple

    out: dict[str, tuple[int | None, int]] = {"still": (None, 16), "clip": (None, 16)}
    try:
        if project.defaults.imageModel:
            from backend_service.helpers.images import _find_image_variant

            out["still"] = (_num((_find_image_variant(project.defaults.imageModel) or {}).get("minSide")), 16)
        if project.defaults.videoModel:
            from backend_service.helpers.video import _find_video_variant

            variant = _find_video_variant(project.defaults.videoModel) or {}
            # A model's draft floor (D0266) when it has one, else its smallest usable side.
            clip_min = _num(variant.get("draftMinSide")) or _num(variant.get("minSide"))
            out["clip"] = (clip_min, video_size_multiple(str(variant.get("repo") or "")))
    except Exception:  # noqa: BLE001 - a catalog problem keeps the plain half size
        pass
    return out


def size_of(project: Project, size: dict[str, int] | None, draft: tuple[int, int], render_pass: str) -> str:
    """``draft`` or ``full`` for a half of this recorded size; the pass decides when the size is not known."""
    full = project.defaults.width * project.defaults.height
    if size is None or draft[0] * draft[1] >= full:
        return "draft" if render_pass == "draft" else "full"
    return "draft" if size["width"] * size["height"] <= (draft[0] * draft[1] + full) / 2 else "full"


def film_then(project: Project, shot: Shot, take: Take, kind: str) -> Project:
    """The project at the size it had when this half of the take was made; as it is when nobody knows."""
    size = film_size(take, kind)
    if size is None and not is_noted(take):  # an older take: its fingerprint may tell
        made_for = models_in(project, shot, take)
        size = made_for[2] if made_for is not None else None
    if size in (None, (project.defaults.width, project.defaults.height)):
        return project
    return project.model_copy(update={"defaults": project.defaults.model_copy(update={"width": size[0], "height": size[1]})})  # type: ignore[index]


def half_size(project: Project, shot: Shot, take: Take, kind: str,
              sizes: dict[str, tuple[int, int]] | None = None) -> str | None:
    """``draft`` or ``full`` for one half of a take by the size it recorded, in the film as it was then; None when the
    take has no such half. ``sizes``: the draft sizes of the film as it is, when they are at hand."""
    if not getattr(take, kind):
        return None
    film = film_then(project, shot, take, kind)
    if sizes is None or film is not project:
        sizes = draft_sizes(film)
    half = _half(take.settings or {}, kind, last=kind == "clip" or not take.clip)
    return size_of(film, half, sizes[kind], take.renderPass)


def outdoes_draft(project: Project, shot: Shot, take: Take) -> bool:
    """A draft would put a smaller or lower-quality clip in the place of this take's clip (D0306): it was made at the
    full size of the film as it was then, or it is larger than a draft made now."""
    clip = _half(take.settings or {}, "clip", last=True)
    width, height = draft_sizes(project)["clip"]
    return half_size(project, shot, take, "clip") == "full" or \
        clip is not None and clip["width"] * clip["height"] > GRID_SLACK * width * height


def _stale(size: dict[str, int] | None, draft: bool, project: Project) -> bool:
    if size is None:
        return False
    want = project.defaults
    off = abs(size["width"] * want.height / (size["height"] * want.width) - 1)
    return off > SHAPE_TOLERANCE if draft else off > FILL_TOLERANCE or size.get("fps", want.fps) != want.fps


def take_quality(project: Project, shot: Shot, take: Take, sizes: dict[str, tuple[int, int]] | None = None) -> dict[str, Any]:
    """``{"pass", "draft", "still", "clip", "stillStale", "clipStale", "stillSize", "clipSize"}`` for one take (sizes
    None when unknown; ``stillSize`` / ``clipSize`` ``draft`` or ``full``, None for a half the take does not have)."""
    settings = take.settings or {}
    draft = take.renderPass == "draft"
    still = _half(settings, "still", last=not take.clip) if take.still else None
    clip = _half(settings, "clip", last=True) if take.clip else None
    return {"pass": take.renderPass, "draft": draft, "still": still, "clip": clip,
            "stillStale": _stale(still, draft, project), "clipStale": _stale(clip, draft, project),
            "stillSize": half_size(project, shot, take, "still", sizes), "clipSize": half_size(project, shot, take, "clip", sizes)}


def _smaller(project: Project, shot: Shot, take: Take, label: dict[str, Any], aligned: tuple[int, int] | None) -> bool:
    """The clip was made at the full size of a smaller film, and one made now would be larger (a draft is named as one)."""
    clip, d = label["clip"], project.defaults
    width, height = aligned or (d.width, d.height)
    return clip is not None and not label["draft"] and clip["width"] * clip["height"] < 0.95 * width * height \
        and film_then(project, shot, take, "clip") is not project


def quality(project: Project) -> dict[str, Any]:
    """The project's quality block: the film's size and rate, every take's label (``takes[shotId][takeId]``), the
    shots whose active take is a draft, those whose active take no longer matches the format, and the clips in use that
    were made at the full size of a smaller film (``smallerClips``: the shot, and the clip's size; ``smaller`` on a take)."""
    takes: dict[str, dict[str, Any]] = {}
    drafts, stale, small, smaller = [], [], [], []
    clip_sizes: dict[str, str | None] = {}
    aligned = model_sizes(project)["clip"]
    sizes = draft_sizes(project)
    for shot in project.shots:
        labels = {take.id: take_quality(project, shot, take, sizes) for take in shot.takes}
        for take in shot.takes:
            label = labels[take.id]
            if (label["stillStale"] or label["clipStale"]) and is_fresh(project, shot, take):
                label["stillStale"] = label["clipStale"] = False
            label["smaller"] = _smaller(project, shot, take, label, aligned)
        if labels:
            takes[shot.id] = labels
        active = labels.get(shot.activeTake or "")
        clip_sizes[shot.id] = active["clipSize"] if active is not None else None
        if active is None:
            continue
        if active["clipSize"] == "draft" and shot.clipSize == "full":
            small.append(shot.id)
        if active["draft"]:
            drafts.append(shot.id)
        if active["smaller"]:
            smaller.append({"shotId": shot.id, "width": active["clip"]["width"], "height": active["clip"]["height"]})
        if active["stillStale"] or active["clipStale"]:
            stale.append(shot.id)
    from backend_service.storyboard.batch import draft_size

    d = project.defaults
    draft_w, draft_h = draft_size(d.width, d.height)  # before a model's minimum side; a take records its real size
    clip_w, clip_h = sizes["clip"]
    return {"target": {"width": d.width, "height": d.height, "fps": d.fps},
            "draftSize": {"width": draft_w, "height": draft_h}, "draftShots": drafts, "staleShots": stale,
            "takes": takes, "draftClipSize": {"width": clip_w, "height": clip_h}, "clipSizes": clip_sizes,
            "smallClips": small, "smallerClips": smaller}
