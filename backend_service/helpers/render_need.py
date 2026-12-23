"""What a render needs in free memory, in one place (B1462).

The memory gates of the image, video and music routes take their figures from the ``*_terms`` functions here, and
the plan card, the project estimate and the chat-model swap read the same figures through the ``*_need_gb``
functions, so a card can never promise 17 GB for a clip its gate then refuses at 25 GB.

``room_verdict`` says what happens to a render of that size now: it fits, it fits once the chat model has stepped
aside (``chat_room`` does that at the gate), or it does not fit even then.
"""

from __future__ import annotations

from typing import Any


def _on_a_card() -> bool:
    """An NVIDIA card with memory of its own: a model draws there, and passes through the system memory on its way."""
    from backend_service.helpers.hardware_class import host_hardware_class

    hardware = host_hardware_class()
    return hardware.kind == "cuda" and not hardware.unified


def _own_size_gb(variant: dict[str, Any]) -> float | None:
    """What the model takes at its own size where it draws, as the fit label says it: a size above that is charged a share
    of it. On an NVIDIA card this is the card's figure, not the system memory that ``model_memory_gb`` asks for."""
    from backend_service.helpers.fit import media_need_gb
    from backend_service.helpers.hardware_class import host_hardware_class

    return media_need_gb(variant, host_hardware_class())


def image_terms(variant: dict[str, Any], width: int | None, height: int | None, *, resident: bool = False) -> dict[str, Any]:
    """The image gate's model and size arguments for ``variant`` at the size that will render."""
    from backend_service.helpers.generation_limits import reference_pixels
    from backend_service.helpers.memory_gate import model_memory_gb

    return {
        "model_gb": None if resident else model_memory_gb(variant),
        "model_name": variant.get("name"),
        "width": width,
        "height": height,
        "reference_pixels": reference_pixels(variant),
        "footprint_gb": _own_size_gb(variant),
    }


def _measured_clip_terms(variant: dict[str, Any], width: int, height: int, frames: int | None,
                         from_picture: bool) -> dict[str, Any] | None:
    """The size arguments of a row with measured clip peaks (``clipMemoryGb``: for ``words`` and ``picture``, pairs of
    million pixels x frames and GB), or None without them. Between two measurements the peak is read off the line
    through them; past the last one the line goes on, so a longer or larger clip than any measured is an estimate."""
    from backend_service.helpers.generation_limits import reference_frames
    from backend_service.helpers.memory_gate import EXTRA_SHARE_PER_MEGAPIXEL

    points = (variant.get("clipMemoryGb") or {}).get("picture" if from_picture else "words")
    if not points:
        return None
    frames = frames or reference_frames(variant) or 1
    load = width * height * frames / 1e6
    base_load, base_gb = points[0]
    if load <= base_load:
        return {"model_gb": base_gb, "footprint_gb": base_gb}
    low, high = next(((a, b) for a, b in zip(points, points[1:]) if load <= b[0]), (points[-2], points[-1]))
    peak = low[1] + (load - low[0]) * (high[1] - low[1]) / (high[0] - low[0])
    if peak <= base_gb:
        return {"model_gb": base_gb, "footprint_gb": base_gb}
    # Said in the gate's own terms, so its refusal can name the size that does fit: the model's load is the smallest
    # measured clip, and the rest is charged for the pixels above that clip's size at this length.
    pixels = int(base_load * 1e6 / frames)
    megapixels = (width * height - pixels) / (1024 * 1024)
    return {"model_gb": base_gb, "reference_pixels": pixels,
            "footprint_gb": (peak - base_gb) / megapixels / EXTRA_SHARE_PER_MEGAPIXEL}


def starts_from_picture(variant: dict[str, Any]) -> bool:
    """A film's clip starts from its shot's picture whenever the model can."""
    from backend_service.helpers.media_input import picture_input

    return picture_input(variant, "video")["use"] == "start"


def video_terms(variant: dict[str, Any], width: int | None = None, height: int | None = None,
                frames: int | None = None, *, resident: bool = False, from_picture: bool = False) -> dict[str, Any]:
    """The video gate's model and size arguments. Without a size only the model's own load is judged (a preload)."""
    from backend_service.helpers.generation_limits import reference_frames, reference_pixels
    from backend_service.helpers.memory_gate import model_memory_gb

    terms: dict[str, Any] = {"model_gb": None if resident else model_memory_gb(variant), "model_name": variant.get("name")}
    measured = _measured_clip_terms(variant, width, height, frames, from_picture) if width and height else None
    if measured is not None:
        terms.update(measured, width=width, height=height, frames=frames)
        if resident:
            # B1497: the measured peaks include the model, which a warm worker already holds (counted as used).
            terms["model_gb"] = None
    elif width and height:
        terms.update(width=width, height=height, frames=frames, reference_pixels=reference_pixels(variant),
                     reference_frames=reference_frames(variant), footprint_gb=_own_size_gb(variant))
    return terms


def video_render_size(variant: dict[str, Any], width: int, height: int, frames: int | None) -> tuple[int, int, int | None]:
    """The size and length a clip really renders at (the model's multiples and limits), as the route resolves them."""
    from backend_service.helpers.generation_limits import align_video_frames, normalize_video_size, size_limits

    repo = str(variant.get("repo") or "")
    render_width, render_height, _ = normalize_video_size(width, height, repo, **size_limits(variant).as_kwargs())
    return render_width, render_height, (align_video_frames(repo, frames)[0] if frames else None)


def music_terms(variant: dict[str, Any], *, lane: str | None, resident: bool = False, sound: bool = False) -> dict[str, Any]:
    """The music gate's peak and idle figures for a song or a sound on this lane."""
    from backend_service.helpers.memory_gate import MUSIC_GENERATION_GB, MUSIC_IDLE_GB

    estimates = variant.get("estimates") or {}
    if sound:
        peak_gb, idle_gb = float(estimates.get("peakGb") or 6.0), float(estimates.get("idleGb") or 4.0)
    else:
        # B1412: the row's own measured peak; the 23 GB budget only stands in for a row without one.
        peak_gb = float(estimates.get("peakGb") or MUSIC_GENERATION_GB)
        idle_gb = float(estimates.get("idleGb") or min(MUSIC_IDLE_GB, peak_gb))
    if lane == "cuda":
        # FU-139, FU-274: on an NVIDIA GPU the weights live in VRAM; the gate checks system RAM, so it uses the
        # worker's measured host-RAM figures, not the Mac's unified-memory peak.
        cuda = estimates.get("cuda") or {}
        peak_gb = float(cuda.get("hostPeakGb") or CUDA_HOST_PEAK_GB)
        idle_gb = float(cuda.get("hostIdleGb") or min(idle_gb, peak_gb))
    terms: dict[str, Any] = {"peak_gb": peak_gb, "idle_gb": idle_gb, "resident": resident, "model_name": variant.get("name")}
    if sound:
        terms["noun"] = "a sound"
    else:
        terms["large"] = bool(variant.get("large"))
    return terms


# Host RAM a CUDA music run needs when the row has no measured figure (the model sits in VRAM).
CUDA_HOST_PEAK_GB = 8.0


def _picture_need(terms: dict[str, Any], own_gb: float | None, floor_gb: float) -> float:
    from backend_service.helpers.memory_gate import size_extra_gb

    load = terms.get("model_gb") or 0.0
    if load and own_gb and _on_a_card():
        load = own_gb
    extra = 0.0
    if terms.get("width") and terms.get("height") and terms.get("reference_pixels"):
        extra = size_extra_gb(terms["width"], terms["height"], reference_pixels=terms["reference_pixels"],
                              footprint_gb=terms.get("footprint_gb") or terms.get("model_gb"),
                              frames=terms.get("frames"), reference_frames=terms.get("reference_frames"))
    return max(floor_gb, load + extra)


def image_need_gb(variant: dict[str, Any], width: int | None, height: int | None, *, resident: bool = False) -> float:
    """Free memory a picture of this size takes where it is drawn: the image gate's figure, or on an NVIDIA card what the
    fit label says of the card (the gate asks for the system memory beside it as well, ``image_terms``)."""
    from backend_service.helpers.memory_gate import IMAGE_MIN_AVAILABLE_GB

    return _picture_need(image_terms(variant, width, height, resident=resident), _own_size_gb(variant), IMAGE_MIN_AVAILABLE_GB)


def video_need_gb(variant: dict[str, Any], width: int | None = None, height: int | None = None,
                  frames: int | None = None, *, resident: bool = False, from_picture: bool = False) -> float:
    """Free memory a clip of this size and length takes where it is drawn, as ``image_need_gb``."""
    from backend_service.helpers.memory_gate import VIDEO_MIN_AVAILABLE_GB

    return _picture_need(video_terms(variant, width, height, frames, resident=resident, from_picture=from_picture),
                         _own_size_gb(variant), VIDEO_MIN_AVAILABLE_GB)


def music_need_gb(variant: dict[str, Any], *, lane: str | None, resident: bool = False, sound: bool = False) -> float:
    terms = music_terms(variant, lane=lane, resident=resident, sound=sound)
    return max(0.0, terms["peak_gb"] - terms["idle_gb"]) if resident else terms["peak_gb"]


def room_verdict(need_gb: float | None, free_gb: float | None, chat_gb: float | None, comfort_gb: float = 0.0) -> str:
    """``fits`` now (beside a chat model that could step aside: with ``comfort_gb`` to spare), ``chat-unloads`` (fits
    once the chat model has stepped aside), ``short`` (not even then), or ``unknown`` when a figure is missing."""
    if not need_gb or free_gb is None:
        return "unknown"
    if chat_gb and free_gb - comfort_gb < need_gb <= free_gb + chat_gb:
        return "chat-unloads"
    return "fits" if need_gb <= free_gb else "short"
