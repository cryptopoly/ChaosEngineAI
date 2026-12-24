"""How long, how much memory and how much disk a batch of shots would take, before it runs (D-65 phase 3).

Nothing here is a number of its own. Time per still and per clip comes from this project's own takes made with
the same model (``stillSeconds`` / ``clipSeconds`` that the batch records; a clip's time is taken per second of
clip), else from the catalog's ``estimatedGenerationSeconds`` for that model scaled to the project's size and the
shot's frames from the row's ``estimateRef`` (FU-165, ``helpers.time_estimate``); a row without one is scaled from
its default clip length to the shot's length. Peak memory is the model's catalog footprint for this machine
(``helpers.fit``), the larger of the image and the video model, since a batch unloads one before the other. Disk
is the average size of this project's own stills and clips times the count; without any yet it is unknown.
``basis`` is ``measured`` only when every time came from this machine; a missing model is named, never guessed.
Measured times count only for takes made at about the size asked (ST-13), so a small draft never prices a full still
and Clips, Export and the Overview give one figure for the same clips. Times taken
once the heavy slot was held are preferred; of older ones, which may include a wait in the queue, the shortest. ``passes``
prices both passes at once, drafts (fast model, draft size) and the final pass on the kept shots (quality model).
With no take at that size, the project's takes with the same model at another size (a final pass after drafts)
are scaled to the size asked by the row's own curve (``_scaled_takes``), not by the catalog figure alone. A take made
at another step count than a run would use now is brought to that count (``_steps``, ``_step_scale``). ``tooLong``
names the clips that do not fit the computer's memory at that size (``lead.ready.film_memory_gb``, the figure the
shot list's length cap reads) and the longest length that does.

Reference pictures (the cast and the style a still is made with, ``generators.still_references``) each add about one
picture's time (``reference_factor``): measured times are brought back to a picture with none by the number the take
recorded (``stillRefs``; an older take counts its shot's pictures now), and each still is priced with its own. With no
still of this model yet, the quickest of this project's candidate pictures (the Style and Cast steps) prices the stills
by the curve: the first after a load carries the model's load time.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from backend_service.helpers.step_presets import fast_steps, own_steps
from backend_service.helpers.time_estimate import catalog_seconds_for_host, curve_seconds, default_fixed
from backend_service.storyboard import variations
from backend_service.storyboard.batch import clip_outdated, needs_work, still_only
from backend_service.storyboard.models import Project, Shot, Take
from backend_service.storyboard.quality import _half


# Each reference picture a still model draws from adds about one picture's time: the model reads it as picture tokens
# beside the ones it makes. Measured with FLUX 3 Image Klein (mflux) on a Mac on 2026-12-15: at 1280 x 720 a still with
# 3 reference pictures took 120 to 135 s and one with 1 about 50 s, against a catalogue 30 s with none; 768 x 1024 cast
# pictures with 1 took 50 to 60 s, about twice the style pictures with none.
REFERENCE_SHARE = 1.0


def reference_factor(refs: int) -> float:
    """How many times longer a picture made with ``refs`` reference pictures takes than one made with none."""
    return 1.0 + REFERENCE_SHARE * max(0, int(refs))


def still_refs(project: Project, shot: Shot, folder: Path, variant: dict[str, Any] | None) -> int:
    """How many reference pictures this shot's still would be made with now (0 when they cannot be read)."""
    try:
        from backend_service.storyboard.generators import still_references

        return len(still_references(project, shot, folder, variant, "")[0])
    except Exception:  # noqa: BLE001 - a missing picture file fails the still itself, not its price
        return 0


GUESSED_CAST = 2  # characters a film that names none yet is priced with (``filmPrice.ts`` before the shots are written)


def coming_refs(project: Project, shot: Shot, variant: dict[str, Any] | None) -> int:
    """How many reference pictures this shot's still will be made with once the style and cast pictures still to make
    are there, as Overview and "Do the rest for me" make those first. A step the owner skipped makes none."""
    from backend_service.storyboard.cast import effective_references
    from backend_service.storyboard.generators import MAX_REFERENCE_PATHS
    from backend_service.storyboard.style import picture_slots

    refs = project.references
    used = effective_references(project, shot)
    cast = [r for r in refs.characters if not r.is_empty()]
    guessed = 0 if cast or project.flow.castSkipped else GUESSED_CAST
    coming = {r.id for r in cast if not project.flow.castSkipped} | {r.id for r in refs.styles if not project.flow.styleSkipped}
    count = guessed + sum(len(r.images) or int(r.id in coming) for r in map(project.reference, used) if r is not None)
    if not guessed and not any(r.images or r.id in coming for r in cast) and project.brand.styleUse == "auto":
        # With a cast picture the style goes in as words (``style.style_mode``).
        own = [r for r in refs.styles if r.id not in used]
        count += sum(1 for r in own if r.images) or int(not project.flow.styleSkipped and len(own) == len(refs.styles))
    return min(count, picture_slots(variant), MAX_REFERENCE_PATHS)


def _take_refs(settings: dict[str, Any], shot: Shot, refs: dict[str, int] | None) -> int:
    recorded = settings.get("stillRefs")
    if isinstance(recorded, int) and not isinstance(recorded, bool) and recorded >= 0:
        return recorded
    return (refs or {}).get(shot.id, 0)


def plan_steps(project: Project, what: str, shot_ids: list[str] | None, count: int = 1,
               take_id: str | None = None) -> list[tuple[Shot, str]]:
    """(shot, still|clip) for what a batch would make, as ``Batch.plan`` picks it (skipped steps left out). A
    variation batch (``count`` takes a shot, clips from ``take_id``'s picture) repeats each shot's step."""
    if shot_ids is not None:
        wanted = set(shot_ids)
        shots = [s for s in project.shots if s.id in wanted]
    else:
        shots = [s for s in project.shots if needs_work(s, what) and not s.locked]
    steps: list[tuple[Shot, str]] = []
    if what in variations.VARIATIONS:
        return variations.steps(project, shots, what, count, take_id)
    if what == "final":
        steps += [(shot, "still") for shot in shots if shot.startFrom == "generate"]
        return steps + [(shot, "clip") for shot in shots if shot.startFrom != "upload"]
    if what == "redo-still":
        return [(shot, "still") for shot in shots if shot.startFrom == "generate" and shot.active() is not None]
    if what == "redo-clip":
        return [(shot, "clip") for shot in shots if shot.startFrom != "upload"
                and not (shot.startFrom == "generate" and not (shot.active() and shot.active().still))]  # type: ignore[union-attr]
    for shot in shots:
        behind = still_only(shot) or clip_outdated(shot)
        if what in ("still", "both") and shot.startFrom == "generate" and not (what == "both" and behind and not shot.redo):
            steps.append((shot, "still"))
    for shot in shots:
        if what in ("clip", "both") and shot.startFrom != "upload":
            steps.append((shot, "clip"))
    return steps


def _clip_frames(variant: dict[str, Any], shot: Shot, fps: int) -> int:
    """Frames the batch would ask for, as ``generators.make_clip`` picks them."""
    from backend_service.helpers.generation_limits import shot_clip_frames

    return shot_clip_frames(str(variant.get("repo") or ""), shot.seconds, fps)


def _steps(variant: dict[str, Any], kind: str, render_pass: str) -> int | None:
    """The step count a still or clip of this pass ("draft" or "final") would be made with, as ``generators`` picks it: the
    row's own, and its Fast one for a draft clip. None when the row names none; the curve then counts its own reference's."""
    return own_steps(variant, fast_steps(variant) if kind == "clip" and render_pass == "draft" else None)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _made_steps(settings: dict[str, Any], variant: dict[str, Any], kind: str) -> int | None:
    """The step count that half of a take was made with. A bare ``steps`` is the still's (a clip records none there);
    a take that recorded none is from before drafts had a count of their own, so it counts as a full pass."""
    steps = settings.get(f"{kind}Steps") or (settings.get("steps") if kind == "still" else None)
    return steps if _count(steps) else _steps(variant, kind, "final")


def _step_scale(variant: dict[str, Any], kind: str, size: tuple[int, int], frames: Any, made: int | None,
                now: int | None) -> float:
    """How many times longer the same still or clip takes at ``now`` steps than at ``made``: by the row's curve, else
    (a row with no reference) by its engine's share of time that does not grow with the steps."""
    if not made or not now or made == now:
        return 1.0
    media = "image" if kind == "still" else "video"
    if variant.get("estimateRef"):
        there = curve_seconds(variant, media, *size, frames, made)
        here = curve_seconds(variant, media, *size, frames, now)
        return here / there if here and there else 1.0
    share = default_fixed(media, variant.get("engine"))
    return share + (1.0 - share) * now / made


def _clip_seconds(variant: dict[str, Any], shot: Shot, width: int, height: int, fps: int,
                  render_pass: str = "final") -> float | None:
    """The catalog's time for this shot's clip at this size in this pass: the one place a clip's seconds are worked
    out. A shot with a vocal clip is a lip-sync run, priced from the row's measured lip-sync figures, else as so many
    ordinary clips as it makes takes; a row with no reference is scaled from its default clip length."""
    own = _lip_sync_seconds(variant, shot, width, height, fps)
    if own is not None:
        return own
    seconds = curve_seconds(variant, "video", width, height, _clip_frames(variant, shot, fps), _steps(variant, "clip", render_pass))
    return seconds * _length_scale(variant, shot.seconds) * _takes(shot) if seconds else None


def _takes(shot: Shot) -> int:
    """The takes one clip of the shot is: a sung one is made three times and the best kept (``lipsync_takes``)."""
    from backend_service.lipsync_takes import take_count

    return take_count(shot.vocalTakes, shot.vocalSinging) if shot.vocalClip else 1


def _made_takes(project: Project, shot: Shot, take: Take) -> int:
    """The takes a clip's time covers, as it was made: its shot's number may have changed since. A clip from before they
    were kept says none: as many as the shot makes now while it still fits it, else one."""
    from backend_service.storyboard.deps import is_fresh

    takes = (take.settings or {}).get("clipTakes")
    if _count(takes):
        return takes
    return _takes(shot) if shot.vocalClip and is_fresh(project, shot, take) else 1


def _lip_sync_seconds(variant: dict[str, Any], shot: Shot, width: int, height: int, fps: int) -> float | None:
    """The row's own measured lip-sync figures for this shot, all its takes; None without them, or without a vocal."""
    from backend_service.lipsync_runtime import estimate_seconds

    return estimate_seconds(variant, width, height, _clip_frames(variant, shot, fps), _takes(shot)) if shot.vocalClip else None


def _length_scale(variant: dict[str, Any], seconds: float) -> float:
    """What a clip of ``seconds`` costs against the row's default length, for a row whose curve cannot count frames."""
    base = None if variant.get("estimateRef") else variant.get("defaultDurationSeconds")
    return seconds / float(base) if base else 1.0


SAME_SIZE = 0.1  # a take counts as made at a size when its area is within this share of it (a model rounds to its grid)


def _made_size(kind: str, variant: dict[str, Any], size: tuple[int, int]) -> tuple[int, int]:
    """The size this model really makes for ``size``: its own grid, and its smallest side for a picture."""
    from backend_service.helpers.generation_limits import normalize_image_size, size_limits
    from backend_service.helpers.render_need import video_render_size

    try:
        if kind == "clip":
            return video_render_size(variant, size[0], size[1], None)[:2]
        limits = size_limits(variant)
        return normalize_image_size(size[0], size[1], min_side=limits.min_side, **limits.as_kwargs())[:2]
    except Exception:  # noqa: BLE001 - the size as asked
        return size


def _at_size(take: Take, kind: str, render_pass: str, size: tuple[int, int]) -> bool:
    """Whether that half of the take was made at about ``size``, by the size it recorded and not the pass it is marked
    (a clip made at the draft size on a full picture was marked final). One that recorded no size counts by its pass."""
    made = _half(take.settings or {}, kind, last=kind == "clip" or not take.clip)
    if made is None:
        return (take.renderPass == "draft") == (render_pass == "draft")
    want = size[0] * size[1]
    return abs(made["width"] * made["height"] - want) <= SAME_SIZE * want


def _measured(project: Project, kind: str, variant: dict[str, Any], render_pass: str, size: tuple[int, int],
              refs: dict[str, int] | None = None) -> list[float]:
    """Seconds per still with no reference picture, or per second of clip, from the takes this project made with
    this model at about ``size``, the size the model makes (``_at_size``; ``refs``: each shot's reference pictures
    now, for a take that recorded none), each brought to the step count this pass would use (``_step_scale``).

    Times taken from when the heavy slot was held (``{kind}Clock`` "slot") are used when there are any. Older times may
    include the wait behind other jobs in the queue, which only ever adds time, so of those only the shortest is used."""
    timed: list[float] = []
    older: list[float] = []
    for shot in project.shots:
        for take in shot.takes:
            if not _at_size(take, kind, render_pass, size):
                continue
            settings = take.settings or {}
            took = settings.get(f"{kind}Seconds")
            if not isinstance(took, (int, float)) or took <= 0 or settings.get(f"{kind}Model") != variant.get("name"):
                continue
            if kind == "clip" and not take.measuredSeconds:
                continue
            rate = (float(took) / float(take.measuredSeconds) / _made_takes(project, shot, take) if kind == "clip"  # type: ignore[arg-type]
                    else float(took) / reference_factor(_take_refs(settings, shot, refs)))
            rate *= _step_scale(variant, kind, size, settings.get("frames") if kind == "clip" else 1,
                                _made_steps(settings, variant, kind), _steps(variant, kind, render_pass))
            (timed if settings.get(f"{kind}Clock") == "slot" else older).append(rate)
    return clock_rule(timed, older)


def _scaled_takes(project: Project, kind: str, variant: dict[str, Any], shots: list[Shot], size: tuple[int, int],
                  fps: int, refs: dict[str, int] | None = None, render_pass: str = "final",
                  priced: dict[str, int] | None = None) -> float | None:
    """Seconds for ``shots`` from this project's takes with this model at the size each recorded, scaled to ``size``.

    Each take gives how this computer compares with the catalog curve at the size and steps it was made (its time over
    the curve's time there); the median of those, times the curve's time for each shot here, is the price. So the curve's
    shape (``helpers.time_estimate``, fitted per row: time grows faster than size x frames on large clips) does the
    scaling and the level comes from this machine. A final pass priced this way from its drafts (2026-12-15: drafts at
    960x512 ran 21 % over the catalog) is never priced linearly. Stills count their reference pictures (``refs``: a
    shot's now, for a take that recorded none; ``priced``: the ones ``shots`` are priced with), and with no still of
    this model yet the project's candidate pictures give the level. None without either or a curve."""
    from backend_service.helpers.time_estimate import curve_seconds as curve

    media = "image" if kind == "still" else "video"
    timed: list[float] = []
    older: list[float] = []
    for shot in project.shots:
        for take in shot.takes:
            settings = take.settings or {}
            took, width, height = settings.get(f"{kind}Seconds"), settings.get(f"{kind}Width"), settings.get(f"{kind}Height")
            frames = settings.get("frames") if kind == "clip" else 1
            if settings.get(f"{kind}Model") != variant.get("name") or not isinstance(took, (int, float)) or took <= 0:
                continue
            if not all(isinstance(v, int) and v > 0 for v in (width, height, frames)):
                continue
            there = curve(variant, media, width, height, frames, _made_steps(settings, variant, kind))
            if kind == "still" and there:
                there *= reference_factor(_take_refs(settings, shot, refs))
            elif there:
                there *= _length_scale(variant, take.measuredSeconds or frames / fps) * _made_takes(project, shot, take)
            if there:
                (timed if settings.get(f"{kind}Clock") == "slot" else older).append(float(took) / there)
    if kind == "still" and not timed and not older:
        from backend_service.storyboard.candidates import measured_ratios

        # Few, and the first after a load carries the model's load time (B1579: four cast pictures priced 63 stills at
        # 107 min, real 72): only the quickest one counts, as an older time does.
        older = measured_ratios(project, variant)
    ratios = clock_rule(timed, older)
    if not ratios:
        return None
    ratio = statistics.median(ratios)
    width, height = size
    if kind == "still":
        here = curve(variant, "image", width, height, 1, _steps(variant, kind, render_pass))
        return ratio * here * _weight(shots, priced) if here else None
    total = 0.0
    for shot in shots:
        here = _clip_seconds(variant, shot, width, height, fps, render_pass)
        if not here:
            return None
        # A lip-sync run with measured figures of its own is not brought to this computer by an ordinary clip's.
        total += here * (1.0 if _lip_sync_seconds(variant, shot, width, height, fps) is not None else ratio)
    return total


def _weight(shots: list[Shot], refs: dict[str, int] | None) -> float:
    """The stills ``shots`` stand for in pictures with no reference picture."""
    return sum(reference_factor((refs or {}).get(shot.id, 0)) for shot in shots)


def _too_long(project: Project, variant: dict[str, Any], size: tuple[int, int], shots: list[Shot], fps: int,
              room: float | None) -> dict[str, Any] | None:
    """The clips that do not fit ``room`` GB at this size, by shot number, and the longest length that does."""
    if room is None:
        return None
    from backend_service.lead.ready import longest_fitting

    numbers = {shot.id: n for n, shot in enumerate(project.shots, start=1)}
    over = [shot for shot in shots if _gate_need(variant, "video", size, [shot], fps) > room]
    if not over:
        return None
    return {"shots": sorted(numbers[s.id] for s in over), "shotIds": [s.id for s in over],
            "longest": longest_fitting(variant, size[0], size[1], fps, room), "width": size[0], "height": size[1]}


def clock_rule(timed: list[float], older: list[float]) -> list[float]:
    """The times to price from: those taken once the heavy slot was held, when there are any; else only the shortest
    older one, since an older time may include a wait in the queue, which only ever adds time."""
    return timed or ([min(older)] if older else [])


def _average_size(folder: Path, project: Project, kind: str) -> float | None:
    sizes: list[int] = []
    for shot in project.shots:
        for take in shot.takes:
            rel = take.still if kind == "still" else take.clip
            if not rel:
                continue
            try:
                sizes.append((folder / rel).stat().st_size)
            except OSError:
                continue
    return statistics.mean(sizes) if sizes else None


def estimate(
    project: Project,
    folder: Path,
    *,
    what: str = "both",
    shot_ids: list[str] | None = None,
    image_variant: dict[str, Any] | None,
    video_variant: dict[str, Any] | None,
    missing: list[str],
    hardware: Any = None,
    render_pass: str = "final",
    sizes: dict[str, tuple[int, int]] | None = None,
    count: int = 1,
    take_id: str | None = None,
    planned_refs: int | None = None,
    references_made: bool = False,
) -> dict[str, Any]:
    """The estimate for one batch. ``missing`` holds plain sentences about models that are not installed.

    ``render_pass`` says which takes with no recorded size count; ``sizes`` ({"still"|"clip": (w, h)}) prices a draft size;
    ``planned_refs`` prices every picture with that many reference pictures (shots not written yet, whose cast
    pictures may not exist yet); ``references_made`` prices them as made after the style and the cast (``coming_refs``)."""
    from backend_service.helpers.fit import variant_fit

    steps = plan_steps(project, what, shot_ids, count, take_id)
    stills = [shot for shot, kind in steps if kind == "still"]
    clips = [shot for shot, kind in steps if kind == "clip"]

    seconds: float | None = 0.0
    parts: dict[str, float | None] = {}
    measured_all = bool(steps)
    from_takes = False
    for kind, shots, variant in (("still", stills, image_variant), ("clip", clips, video_variant)):
        if not shots:
            continue
        if variant is None:
            seconds, measured_all, parts[kind] = None, False, None
            continue
        refs = {s.id: still_refs(project, s, folder, variant) for s in project.shots} if kind == "still" else None
        priced = refs
        if refs is not None and (planned_refs is not None or references_made):
            priced = {s.id: planned_refs if planned_refs is not None else coming_refs(project, s, variant) for s in shots}
        size = (sizes or {}).get(kind) or (project.defaults.width, project.defaults.height)
        made = _made_size(kind, variant, size)
        rates = _measured(project, kind, variant, render_pass, made, refs)
        scaled = None if rates else _scaled_takes(project, kind, variant, shots, made, project.defaults.fps, refs,
                                                  render_pass, priced)
        if rates:
            rate = statistics.median(rates)
            part = rate * _weight(shots, priced) if kind == "still" else sum(rate * shot.seconds * _takes(shot) for shot in shots)
        elif scaled is not None:
            measured_all, from_takes = False, True
            part = scaled
        else:
            measured_all = False
            catalog = catalog_seconds_for_host(variant, kind="image" if kind == "still" else None)
            if not isinstance(catalog, (int, float)) or catalog <= 0:
                seconds, parts[kind] = None, None
                continue
            width, height = (sizes or {}).get(kind) or (project.defaults.width, project.defaults.height)
            if kind == "still":
                here = curve_seconds(variant, "image", width, height, 1, _steps(variant, kind, render_pass))
                part = (here or float(catalog)) * _weight(shots, priced)
            else:
                part = sum(_clip_seconds(variant, shot, width, height, project.defaults.fps, render_pass)
                           or float(catalog) * _takes(shot) for shot in shots)
        parts[kind] = part
        if seconds is not None:
            seconds += part

    peak: float | None = None
    total: float | None = None
    too_long: dict[str, Any] | None = None
    try:
        from backend_service.helpers.hardware_class import host_hardware_class
        from backend_service.lead.ready import film_memory_gb

        hw = hardware or host_hardware_class()
        total = film_memory_gb(hw)
        for kind, shots, variant in (("image", stills, image_variant), ("video", clips, video_variant)):
            if shots and variant is not None:
                need = variant_fit(dict(variant), kind, hw).get("needGb")
                if isinstance(need, (int, float)):
                    peak = max(peak or 0.0, float(need))
                if not (hw.kind == "cuda" and not getattr(hw, "unified", False)):
                    # B1462: what the render's own memory gate asks for at the size and length it is made at.
                    part = "still" if kind == "image" else "clip"
                    size = (sizes or {}).get(part) or (project.defaults.width, project.defaults.height)
                    peak = max(peak or 0.0, _gate_need(variant, kind, size, shots, project.defaults.fps))
                    if kind == "video":
                        too_long = _too_long(project, variant, size, shots, project.defaults.fps, total)
    except Exception:  # noqa: BLE001 - an estimate never fails the screen
        peak = None

    disk: float | None = 0.0
    for kind, shots in (("still", stills), ("clip", clips)):
        if not shots:
            continue
        size = _average_size(folder, project, kind)
        if size is None:
            disk = None
            break
        disk += size * len(shots) / 1024**2

    return {
        "what": what,
        "shots": len({shot.id for shot, _ in steps}),
        "stills": len(stills),
        "clips": len(clips),
        "seconds": round(seconds, 1) if seconds is not None and steps else None,
        "peakGb": round(peak, 1) if peak is not None else None,
        "totalGb": total,
        "diskMb": round(disk, 2) if disk is not None and steps else None,
        "basis": ("measured" if measured_all else "estimated") if steps else None,
        "fromTakes": from_takes,  # priced from this project's takes at another size, scaled by the row's curve
        "tooLong": too_long,
        "missing": missing,
        "imageModel": image_variant.get("name") if image_variant else None,
        "videoModel": video_variant.get("name") if video_variant else None,
        "stillSeconds": _round(parts.get("still")) if stills else None,
        "clipSeconds": _round(parts.get("clip")) if clips else None,
    }


def _gate_need(variant: dict[str, Any], kind: str, size: tuple[int, int], shots: list[Shot], fps: int) -> float:
    from backend_service.helpers import render_need
    from backend_service.helpers.generation_limits import shot_clip_frames

    if kind == "image":
        return render_need.image_need_gb(variant, size[0], size[1])
    repo = str(variant.get("repo") or "")
    frames = max(shot_clip_frames(repo, shot.seconds, fps) for shot in shots)
    return render_need.video_need_gb(variant, *render_need.video_render_size(variant, size[0], size[1], frames),
                                     from_picture=render_need.starts_from_picture(variant))


def _round(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None


def passes(
    project: Project,
    folder: Path,
    *,
    shot_ids: list[str] | None,
    draft_variant: dict[str, Any] | None,
    final_variant: dict[str, Any] | None,
    video_variant: dict[str, Any] | None,
    draft_sizes: dict[str, tuple[int, int]],
    hardware: Any = None,
) -> dict[str, Any]:
    """Both passes (S6). ``draft``: stills of the shots a Make would work on (or ``shot_ids``) with the fast model at
    the draft size, and their clips at that size, priced apart (``clipSeconds``) because drafts make clips only when
    asked; its ``seconds`` is the stills. ``final``: the kept shots again with the quality model at the project size
    plus their clips; with no shot kept yet it is priced for the same shots as the drafts (``assumedAllKept``)."""
    draft = estimate(project, folder, what="both", shot_ids=shot_ids, image_variant=draft_variant,
                     video_variant=video_variant, missing=[], hardware=hardware, render_pass="draft", sizes=draft_sizes)
    # Make drafts without clips is a stills batch: a shot that has a still but no clip gets a new draft still too.
    stills = estimate(project, folder, what="still", shot_ids=shot_ids, image_variant=draft_variant, video_variant=None,
                      missing=[], hardware=hardware, render_pass="draft", sizes=draft_sizes)
    draft["stills"], draft["stillSeconds"] = stills["stills"], stills["stillSeconds"]
    draft["seconds"] = draft["stillSeconds"] if draft["stills"] else None
    still = draft_sizes.get("still") or (project.defaults.width, project.defaults.height)
    draft["width"], draft["height"] = still
    draft["clipWidth"], draft["clipHeight"] = draft_sizes.get("clip") or still  # draft clips have their own shape
    kept = [s.id for s in project.shots if s.kept]
    assumed = not kept
    if assumed:  # every shot the drafts cover, or every unlocked one that is not an upload
        kept = shot_ids if shot_ids is not None else [s.id for s in project.shots if not s.locked and s.startFrom != "upload"]
    final = estimate(project, folder, what="final", shot_ids=kept if assumed else None, image_variant=final_variant,
                     video_variant=video_variant, missing=[], hardware=hardware)
    final["assumedAllKept"] = assumed
    final["width"], final["height"] = project.defaults.width, project.defaults.height
    for out in (draft, final):
        out.pop("missing", None)
    return {"draft": draft, "final": final}
