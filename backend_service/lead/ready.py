"""The ready check before a project lead starts (D0230), and the notes on a finished film.

``check`` answers what the Film setup screen asks before Start: is there a pictures model and does it keep a
character's look from a cast picture, is there a clips model and does it fit the film's size on this computer with
the chat model unloaded (it steps aside for a render that needs its memory), is there a music model. Each size the
screen offers gets the same fit mark. The line about the lead's own chat model is the screen's: it knows which
chat models are installed and can load one. ``notes`` says what a finished film fell short on, from the saved
takes and batches, so a shortfall is always told.
"""

from __future__ import annotations

from typing import Any

RESOLUTIONS = ("480p", "720p", "1080p", "1440p", "2160p")
CLIP_SECONDS = 4  # the fit is for a clip this long, as on the format picker
CLIP_LENGTHS = (10.0, 8.0, 6.0, 5.0, 4.0, 3.0)  # the shot lengths tried, longest first
TIGHT_GB = 3.0  # less than this to spare reads as "tight"


def room_gb(state: Any) -> float | None:
    """Memory a render can have here: what is free now plus what the chat model gives back when it steps aside."""
    try:
        from backend_service.keep_going.gpu_swap import AppSwap

        swap = AppSwap(state)
        free = swap.free_gb()
        return None if free is None else float(free) + float(swap.chat_gb() or 0.0)
    except Exception:  # noqa: BLE001 - an unknown figure gives "unknown" marks, never a failed screen
        return None


def steps_aside(state: Any, need_gb: float | None) -> bool | None:
    """Whether the chat model is unloaded for a clip that needs this much: the same choice the run makes before a
    render. None when a figure is unknown or no chat model is loaded."""
    if need_gb is None:
        return None
    try:
        from backend_service.keep_going.gpu_swap import AppSwap, swap_decision

        swap = AppSwap(state)
        chat = swap.chat_gb()
        if not chat:
            return None
        if swap.gate_makes_room():  # no card of its own: the render's memory gate decides
            from backend_service.helpers.chat_room import verdict

            answer = verdict(state, float(need_gb))
            return None if answer == "unknown" else answer == "chat-unloads"
        ram = getattr(swap, "free_ram_gb", None)  # B1303: a CUDA host's system memory too
        choice = swap_decision("auto", job_gb=float(need_gb), free_gb=swap.free_gb(), chat_gb=chat,
                               free_ram_gb=ram() if ram else None, chat_ram_gb=swap.chat_ram_gb() if ram else None,
                               card_gb=swap.card_gb())
        return None if choice.why == "unknown" else choice.swap
    except Exception:  # noqa: BLE001 - unknown: the screen suggests nothing
        return None


def _refused_on_the_way(variant: dict[str, Any]) -> bool:
    """On an NVIDIA card: the system memory cannot hold this model on its way there, so the check before a run refuses
    its clips at every size. The figures the Models page judges it by (``fit.variant_fit``)."""
    from backend_service.helpers import fit
    from backend_service.helpers.hardware_class import host_hardware_class

    hardware = host_hardware_class()
    if hardware.kind != "cuda" or hardware.unified or hardware.total_gb <= 0:
        return False
    load = fit.run_need_gb(variant, hardware)
    return load is not None and load > hardware.total_gb - fit._kept_free_gb(hardware)


def clip_fit(variant: dict[str, Any] | None, width: int, height: int, fps: int, room: float | None,
             seconds: float = CLIP_SECONDS) -> dict[str, Any]:
    """``level`` (safe, tight, wontfit or unknown) and ``needGb`` for a short clip of this size with this model. ``room`` and
    ``needGb`` are the graphics card's memory on an NVIDIA card."""
    if variant is None or room is None:
        return {"level": "unknown", "needGb": None}
    try:
        from backend_service.helpers.generation_limits import shot_clip_frames
        from backend_service.helpers.render_need import starts_from_picture, video_need_gb, video_render_size

        # The frames a shot of this length is made with (rounded up, then trimmed), as the batch asks for them.
        frames = shot_clip_frames(str(variant.get("repo") or ""), seconds, fps)
        render_width, render_height, frames = video_render_size(variant, width, height, frames)
        need = float(video_need_gb(variant, render_width, render_height, frames,
                                   from_picture=starts_from_picture(variant)))
        refused = _refused_on_the_way(variant)
    except Exception:  # noqa: BLE001
        return {"level": "unknown", "needGb": None}
    level = "wontfit" if refused or need > room else "tight" if need > room - TIGHT_GB else "safe"
    return {"level": level, "needGb": round(need, 1)}


def size_that_fits(fits: dict[str, dict[str, Any]]) -> str | None:
    """The largest film size with memory to spare, else the largest that only just fits, from ``clip_fit`` per size."""
    return next((size for level in ("safe", "tight") for size in reversed(RESOLUTIONS)
                 if fits.get(size, {}).get("level") == level), None)


def film_memory_gb(hardware: Any = None) -> float | None:
    """The one memory figure a film is planned and priced against: what a model can occupy on this computer
    (``fit.media_usable_gb``, the total the project estimate shows). The shot list's length cap
    (``longest_clip``) and the estimate's fit (``storyboard.estimate``) both read it, so a plan never proposes a shot
    the estimate then calls too big for the film's size. The render's own gate still checks what is free when it runs
    (the chat model steps aside for it). None when unknown."""
    try:
        from backend_service.helpers.fit import media_usable_gb
        from backend_service.helpers.hardware_class import host_hardware_class

        hw = hardware or host_hardware_class()
        return round(float(media_usable_gb(hw)), 1) if hw.usable_gb > 0 else None
    except Exception:  # noqa: BLE001 - unknown: no cap, no fit mark
        return None


def longest_fitting(variant: dict[str, Any] | None, width: int, height: int, fps: int, room: float | None) -> float | None:
    """The longest of ``CLIP_LENGTHS`` whose clip of this size fits in ``room`` GB; None when none does or a figure
    is unknown."""
    for seconds in CLIP_LENGTHS:
        level = clip_fit(variant, width, height, fps, room, seconds)["level"]
        if level == "unknown":
            return None
        if level in ("safe", "tight"):
            return seconds
    return None


def longest_clip(app_request: Any, project: Any) -> float | None:
    """The longest shot of the film's size this computer can render, for the shot list: a 1080p clip of 4 s can fit
    where one of 5 s does not. None when any usual length fits, when none does (the ready check says so), or when
    the figures are unknown. Judged against ``film_memory_gb``, the estimate's own figure."""
    from backend_service.routes.storyboard import _project_variant
    from backend_service.storyboard.automatic import film_model_id

    try:
        d = project.defaults
        variant = _project_variant(app_request, "video", film_model_id(app_request, project, "video"))[0]
        room = film_memory_gb()
        if clip_fit(variant, d.width, d.height, d.fps, room, CLIP_LENGTHS[0])["level"] != "wontfit":
            return None
        return longest_fitting(variant, d.width, d.height, d.fps, room)
    except Exception:  # noqa: BLE001 - the shot list is written without a limit, and the render gate still decides
        return None


def _size_fits(video: dict[str, Any] | None, preset: str, fps: int, room: float | None) -> dict[str, dict[str, Any]]:
    """``clip_fit`` of each size the screens offer, in the film's shape."""
    from backend_service.storyboard.formats import size_for

    fits: dict[str, dict[str, Any]] = {}
    for resolution in RESOLUTIONS:
        try:
            width, height = size_for(preset, resolution)
        except Exception:  # noqa: BLE001
            continue
        fits[resolution] = clip_fit(video, width, height, fps, room)
    return fits


def new_film_sizes(app_request: Any, preset: str, fps: int, video_model: str | None) -> dict[str, Any]:
    """The sizes of a film that is not there yet (the New project dialog), judged as ``check`` judges the film once it
    is: ``resolutions``, and the clips model they are for (SF-07)."""
    from backend_service.mcp_bridge.models import one_catalogue
    from backend_service.routes.storyboard import _project_variant
    from backend_service.storyboard.automatic import film_model_id
    from backend_service.storyboard.models import Project

    film = Project(id="0" * 16, name="New", defaults={"exportPreset": preset, "fps": fps, "videoModel": video_model})
    with one_catalogue():
        video, _why = _project_variant(app_request, "video", film_model_id(app_request, film, "video"))
        fits = _size_fits(video, preset, fps, room_gb(app_request.app.state.chaosengine))
    return {"model": (video or {}).get("name"), "modelId": (video or {}).get("id"), "resolutions": fits}


def _keeps_look(variant: dict[str, Any] | None) -> bool:
    from backend_service.storyboard.style import picture_slots

    return picture_slots(variant) > 0


def recommended(state: Any, kind: str, job: str) -> dict[str, Any] | None:
    """The catalogue's best pick for ``job`` on this computer, installed or not (``helpers.model_advice``): ``id``,
    ``name``, ``reason``, ``installed``, ``sizeGb`` (the download), ``gated``, ``tight``, ``thin`` and ``licence``
    when it limits commercial use. None when no ranked model runs here."""
    try:
        from backend_service.mcp_bridge import models as bridge_models

        for family in bridge_models._families(state, kind):
            for variant in family.get("variants") or []:
                for pick in variant.get("advice") or []:
                    if pick["job"] == job and pick["pick"] == "best":
                        return pick
    except Exception:  # noqa: BLE001 - advice is an extra line; the check never fails for it
        pass
    return None


def lead_recommended(state: Any) -> dict[str, Any] | None:
    """The chat model recommended to lead a film on this computer, installed or not (job ``film-lead``): one that
    uses tools, judged on its own memory since the lead steps aside for renders. None when none runs here."""
    try:
        from backend_service.helpers.discovery import _model_family_payloads

        for family in _model_family_payloads(state._system_snapshot(), state._library()):
            for variant in family.get("variants") or []:
                for pick in variant.get("advice") or []:
                    if pick["job"] == "film-lead" and pick["pick"] == "best":
                        return pick
    except Exception:  # noqa: BLE001 - advice is an extra line; the check never fails for it
        pass
    return None


def _no_model(state: Any, line_id: str, kind: str, chosen: str | None) -> dict[str, Any]:
    """The line of a kind no model is used for: none installed, or (``waiting``, ``waiting_model``) the chosen one not
    installed or not offered any more, or one on the disk that waits for its engine or is probably too large for Automatic
    to take."""
    from backend_service.mcp_bridge.models import waiting_model

    waiting = waiting_model(state, kind, chosen)
    if waiting:
        return {"id": line_id, "level": "stop", "code": waiting.get("absent") or ("engine-missing" if waiting.get("engineMissing") else "too-large"),
                "model": waiting["name"],
                "modelId": waiting["id"], "waiting": waiting}
    return {"id": line_id, "level": "stop", "code": "missing" if chosen is None else "not-installed", "model": chosen}


def check(app_request: Any, project: Any) -> dict[str, Any]:
    from backend_service.mcp_bridge.models import one_catalogue

    with one_catalogue():
        return _check(app_request, project)


def _check(app_request: Any, project: Any) -> dict[str, Any]:
    from backend_service.helpers.media_input import picture_input
    from backend_service.mcp_bridge import models as bridge_models
    from backend_service.routes.storyboard import _final_model, _project_variant
    from backend_service.storyboard.automatic import film_model_id, lip_sync_gap

    state = app_request.app.state.chaosengine
    d = project.defaults
    lines: list[dict[str, Any]] = []

    # Automatic follows the advice: a film with a cast gets an installed model that keeps a look, when there is one.
    image, _why = _project_variant(app_request, "image", film_model_id(app_request, project, "image"))
    final = _project_variant(app_request, "image", _final_model(app_request, project))[0] if image else None
    # What to recommend on each line, installed or not: the screen offers one button to switch to it or get it.
    # A film's shots share people and places, so its pictures job is always the one that keeps a look.
    advice = {"recommended": recommended(state, "image", "pictures-look")}
    if image is None:
        lines.append({**_no_model(state, "pictures", "image", d.imageModel), **advice})
    else:
        keeps = _keeps_look(image)
        # Chosen for the film although it is probably too large: used, with the figures (the run's own check decides).
        large = bridge_models.too_large_model(state, "image", d.imageModel and image.get("id"))
        lines.append({"id": "pictures", "level": "ok" if keeps and not large else "warn", "code": "keeps-look" if keeps else "words-only",
                      "model": image.get("name"), "modelId": image.get("id"),
                      "finalModel": (final or {}).get("name"), "finalModelId": (final or {}).get("id"),
                      "cast": [r.name for r in project.references.characters if r.name.strip()][:6],
                      "pictureInput": picture_input(image, "image"), "tooLarge": large, **advice})

    room = room_gb(state)
    aside: bool | None = None
    video, _why = _project_variant(app_request, "video", film_model_id(app_request, project, "video"))
    advice = {"recommended": recommended(state, "video", "clip-from-picture")}
    fits = _size_fits(video, d.exportPreset, d.fps, room)
    gap = lip_sync_gap(app_request, project, video)
    if gap and gap["pick"]:
        advice = {"recommended": gap["pick"]}
    if video is None:
        lines.append({**_no_model(state, "clips", "video", d.videoModel), **advice})
    else:
        own = clip_fit(video, d.width, d.height, d.fps, room)
        aside = steps_aside(state, own["needGb"])
        level = {"safe": "ok", "tight": "warn", "wontfit": "stop", "unknown": "ok"}[own["level"]]
        fallback = size_that_fits(fits)
        takes = picture_input(video, "video")
        words_only = takes["use"] != "start"  # a shot's clip cannot start from its picture
        large = bridge_models.too_large_model(state, "video", d.videoModel and video.get("id"))
        lines.append({"id": "clips", "level": "warn" if (words_only or large) and level == "ok" else level, "code": own["level"],
                      "model": video.get("name"), "modelId": video.get("id"), "needGb": own["needGb"],
                      "fitsAt": fallback if level == "stop" else None, "wordsOnly": words_only,
                      "pictureInput": takes, "tooLarge": large, **advice})
    if gap:  # a shot has a vocal its clip cannot follow: said before the pictures are made
        lines[-1].update(level="stop", lipSync=gap)

    try:
        music, score = bridge_models.music_model(state, instrumental=True), bridge_models.score_advice(state)
    except Exception:  # noqa: BLE001
        music, score = None, None
    lines.append({"id": "music", "level": "ok" if music else "warn", "code": "ok" if music else "missing",
                  "model": (music or {}).get("name"), "modelId": (music or {}).get("id"),
                  # Most films want a score, so the pick is for music without vocals.
                  "recommended": score})

    look_models = []
    if image is not None and not _keeps_look(image):
        for row in bridge_models.installed_models(state, "image"):
            variant = _project_variant(app_request, "image", str(row["id"]))[0]
            if variant is not None and _keeps_look(variant):
                look_models.append({"id": row["id"], "name": row["name"]})
    return {
        "lines": lines,
        "resolutions": fits,
        "roomGb": round(room, 1) if room is not None else None,
        "stepsAside": aside,
        "lookModels": look_models[:8],
        "leadRecommended": lead_recommended(state),
        "canStart": not any(line["level"] == "stop" for line in lines),
    }


def pin_models(app_request: Any, project: Any) -> dict[str, Any]:
    """The ``defaults`` to save when the lead starts, so the film's models are named, never "Automatic": the
    stills model, the final-pass one (the same unless the owner chose another) and the clips model."""
    from backend_service.routes.storyboard import _project_variant

    d = project.defaults
    out: dict[str, Any] = {}
    from backend_service.storyboard.automatic import film_model_id

    image = _project_variant(app_request, "image", film_model_id(app_request, project, "image"))[0]
    video = _project_variant(app_request, "video", film_model_id(app_request, project, "video"))[0]
    if d.imageModel is None and image is not None:
        out["imageModel"] = str(image["id"])
    if d.finalImageModel is None and image is not None:
        out["finalImageModel"] = str(image["id"])
    if d.videoModel is None and video is not None:
        out["videoModel"] = str(video["id"])
    return out


def notes(project: Any) -> list[dict[str, Any]]:
    """What the film fell short on, as codes the screen words: no music because nothing here can make it, pictures
    made without the cast picture, shots that took more than one try, shots that still failed."""
    from backend_service.keep_going.project_state import no_music_model

    out: list[dict[str, Any]] = []
    if project.song is None and not any(a.kind == "music" for a in project.audio) and no_music_model():
        out.append({"code": "no-music"})
    from backend_service.storyboard.cast import note_reason

    words_only: dict[str, int] = {}  # why: the cast picture was not made yet, or the model takes none
    for shot in project.shots:
        take = shot.active()
        note = str(take.settings.get("castNote") or "") if take is not None else ""
        if note:
            why = note_reason(note)
            words_only[why] = words_only.get(why, 0) + 1
    for why in ("not-made", "model"):
        if words_only.get(why):
            out.append({"code": "cast-words", "shots": words_only[why], "why": why})
    tries: dict[str, int] = {}
    failed: set[str] = set()
    for batch in project.batches:
        if batch.what.startswith("more-"):
            continue  # variations are extra takes to pick from, not tries at the shot's take in use
        for result in batch.results:
            if result.state in ("done", "failed"):
                tries[result.shotId] = tries.get(result.shotId, 0) + (1 if result.kind == "clip" else 0)
            if result.state == "failed":
                failed.add(result.shotId)
            elif result.state == "done":
                failed.discard(result.shotId)
    order = {shot.id: n for n, shot in enumerate(sorted(project.shots, key=lambda s: s.order), start=1)}
    for shot_id, count in tries.items():
        if count > 1 and shot_id in order:
            out.append({"code": "tries", "shot": order[shot_id], "tries": count})
    still_failed = sorted(order[s] for s in failed if s in order)
    if still_failed:
        out.append({"code": "failed", "shots": still_failed[:20]})
    return out[:12]
