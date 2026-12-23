"""Pre-flight memory gates for chat / image / video / music generation.

Phase 2.0.5-B: refuses generation requests when free system memory is below
a safety floor, before the runtime gets a chance to OOM and wedge the host.
The gate is intentionally conservative — it doesn't try to predict exact
working-set size (the model is already loaded, KV pressure varies with
context length) — it just bails when the system is already memory-starved.

Decision factors:
  * `available_gb` — `psutil.virtual_memory().available`, the kernel's own
    estimate of memory that can be allocated without forcing major GC or
    swap, which is the right measure on every supported OS.
  * `pressure_percent` — the share of memory that is not available, from the
    same available figure. Swap is left out on purpose: macOS and Linux keep
    pages in swap long after the memory is free again, so counting swap as
    "in use" reported 100% pressure on a Mac the OS itself rated normal.

If either signal trips its limit, refuse with a structured message the UI
can render verbatim. Callers receive `None` on success or a dict with `code`
and `message`.

How old a reading can be: system memory (``available_memory_gb``,
``snapshot_memory_signals``) is read anew for every caller and never kept, so
no gate judges an old figure. That is affordable because macOS is asked by
system call; it started a program and walked every process on the machine for
each reading before. Free GPU memory (``cuda_free_vram_gb``) is kept for two
seconds unless the caller asks for ``fresh``.
"""

from __future__ import annotations

import functools
import os
from typing import Any


# Minimum free memory required to start a chat generation. Smaller than the
# image/video gates because chat KV growth per turn is typically <1 GB; the
# model itself is already resident.
CHAT_MIN_AVAILABLE_GB = 1.0
# Combined-pressure ceiling. macOS unified memory routinely sits at 90-97%
# pressure during normal use because the kernel aggressively compresses
# pages — the original 92% threshold turned out to be too strict and
# refused generations that would have completed comfortably. We now treat
# `available_gb` as the primary signal and only fall back to the pressure
# ceiling at near-OOM levels (98%+). Raise this only if the available-GB
# floor proves insufficient.
CHAT_MAX_PRESSURE_PERCENT = 98.0

# Phase 2.0.5-H: image generation typically needs 4-12 GB working set on
# top of the already-resident pipeline (latents, attention buffers, VAE
# decode). The gate is a backstop — refuses when the host is already
# strained enough that an OOM during inference would wedge the laptop.
IMAGE_MIN_AVAILABLE_GB = 4.0
# Weights are mapped into memory twice while a pipeline loads, so a model
# needs more free memory than its on-disk size. A figure that is a whole peak
# is asked for as the screens show it (``render_need.image_terms``).
IMAGE_MODEL_HEADROOM = 1.1
IMAGE_MAX_PRESSURE_PERCENT = 95.0

# Video gen working set scales with frame count + resolution. Strictest
# of the three gates — a hung video gen on Apple Silicon will typically
# swap-thrash for minutes before recovering.
VIDEO_MIN_AVAILABLE_GB = 6.0
VIDEO_MAX_PRESSURE_PERCENT = 92.0
# Video rows carry a runtime footprint that is already the generation peak.
VIDEO_MODEL_HEADROOM = 1.0

# Larger-than-reference sizes (estimated, not measured; same model as the Studio's own
# warning in src/utils/images.ts). A catalog footprint describes a run at the variant's
# recommended resolution. Attention, latents and the VAE decode grow with the pixel count,
# so every megapixel above that resolution is charged this share of the model's footprint.
# `scripts/measure-image-ceiling.py` measures the real figure on a machine.
EXTRA_SHARE_PER_MEGAPIXEL = 0.15
COMFORT_SHARE, COMFORT_MAX_GB = 1 / 8, 8.0  # of the machine's memory, left free when two big models share it
# Stand-in footprint for a variant that has none, so its size still counts.
UNKNOWN_FOOTPRINT_GB = 10.0
_MEGAPIXEL = 1024 * 1024


def _gb_per_megapixel(footprint_gb: float | None, frames: int | None, reference_frames: int | None) -> float:
    """Extra GB per megapixel above the reference resolution."""
    rate = EXTRA_SHARE_PER_MEGAPIXEL * (footprint_gb or UNKNOWN_FOOTPRINT_GB)
    if frames and reference_frames and frames > reference_frames:
        rate *= frames / reference_frames
    return rate


def size_extra_gb(
    width: int,
    height: int,
    *,
    reference_pixels: int | None,
    footprint_gb: float | None,
    frames: int | None = None,
    reference_frames: int | None = None,
) -> float:
    """Extra memory in GB a size above the reference resolution needs. 0 at or below it.

    Video clips longer than the reference length scale the extra by the length ratio.
    """
    if not reference_pixels or width * height <= reference_pixels:
        return 0.0
    extra_megapixels = (width * height - reference_pixels) / _MEGAPIXEL
    return _gb_per_megapixel(footprint_gb, frames, reference_frames) * extra_megapixels


def _fitting_size(
    width: int,
    height: int,
    *,
    allowed_gb: float,
    reference_pixels: int,
    footprint_gb: float | None,
    frames: int | None,
    reference_frames: int | None,
) -> tuple[int, int]:
    """The requested aspect ratio at the largest area (multiples of 64) that fits ``allowed_gb``."""
    rate = _gb_per_megapixel(footprint_gb, frames, reference_frames)
    pixels = reference_pixels + max(0.0, allowed_gb) / rate * _MEGAPIXEL
    scale = min(1.0, (pixels / (width * height)) ** 0.5)
    return max(256, int(width * scale) // 64 * 64), max(256, int(height * scale) // 64 * 64)


def total_memory_gb() -> float:
    """All the memory this computer has, in GB."""
    import psutil

    return psutil.virtual_memory().total / (1024 ** 3)


def _model_refusal(*, code: str, label: str, noun: str, purpose: str, close: str, need_gb: float, available_gb: float,
                   total_gb: float | None, run_anyway: bool) -> dict[str, Any] | None:
    """Refusal for a model whose own figure is above the free memory. A yes lifts it (``run_anyway``), except for one
    larger than all the memory there is: that ends in a killed backend or a frozen computer."""
    if available_gb >= need_gb:
        return None
    if total_gb is not None and need_gb > total_gb:
        return {
            "code": code,
            "message": (
                f"{label} needs about {need_gb:.0f} GB of free memory {purpose}, and this computer has {total_gb:.0f} GB "
                f"in all, so it cannot run here. Pick a smaller or quantized {noun} model."
            ),
        }
    if run_anyway:
        return None
    return {
        "code": code,
        "message": (
            f"{label} needs about {need_gb:.0f} GB of free memory {purpose}, but only {available_gb:.1f} GB is "
            f"available. {close} pick a smaller or quantized {noun} model."
        ),
    }


def _size_refusal(
    *,
    code: str,
    noun: str,
    label: str,
    width: int,
    height: int,
    available_gb: float,
    load_gb: float,
    extra_gb: float,
    reference_pixels: int,
    footprint_gb: float | None,
    frames: int | None,
    reference_frames: int | None,
    memory_name: str = "memory",
    total_gb: float | None = None,
    run_anyway: bool = False,
) -> dict[str, Any] | None:
    """Refusal for a size that does not fit in the free memory, or None when it does (``run_anyway`` and ``total_gb`` as
    in ``_model_refusal``)."""
    need_gb = load_gb + extra_gb
    if extra_gb <= 0 or available_gb >= need_gb:
        return None
    over_total = total_gb is not None and need_gb > total_gb
    if run_anyway and not over_total:
        return None
    fit_w, fit_h = _fitting_size(
        width, height,
        allowed_gb=max(0.0, available_gb - load_gb),
        reference_pixels=reference_pixels,
        footprint_gb=footprint_gb,
        frames=frames,
        reference_frames=reference_frames,
    )
    sized_for = f"the {reference_pixels / 1_000_000:.1f} megapixels {label} is sized for"
    need_text = (
        f"about {need_gb:.0f} GB of free {memory_name} ({load_gb:.0f} GB to load the model and {extra_gb:.0f} GB "
        f"because the size is above {sized_for})"
        if load_gb > 0
        else f"about {extra_gb:.0f} GB of free {memory_name} on top of the loaded model, because the size is above {sized_for}"
    )
    return {
        "code": code,
        "message": (
            f"A {width}x{height} {noun} with {label} needs {need_text}, "
            + (f"and this computer has {total_gb:.0f} GB in all. Try {fit_w}x{fit_h} or smaller."
               if over_total else
               f"but only {available_gb:.1f} GB is available. Try {fit_w}x{fit_h} or smaller, or close other apps and "
               "unload models.")
        ),
    }


def model_memory_gb(variant: dict[str, Any], *, apple_silicon: bool | None = None) -> float | None:
    """Memory an image / video catalog variant needs once loaded, in GB.

    On Apple Silicon the catalog's MPS runtime footprint (or the generic one)
    is the measured or estimated peak. Elsewhere the weights pass through
    system RAM on their way to the GPU, so the larger of the download size
    and the runtime footprint is used. Without a graphics card the model runs
    in system RAM: the figure is the one the Models page shows (``helpers.fit``).
    ``None`` when the row has neither.
    """
    if apple_silicon is None:
        import platform

        apple_silicon = platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64")
        if not apple_silicon:
            from backend_service.helpers import fit, hardware_class

            hardware = hardware_class.host_hardware_class()
            if hardware.kind == "cpu":
                return fit.media_need_gb(variant, hardware)

    def number(key: str) -> float | None:
        value = variant.get(key)
        return float(value) if isinstance(value, (int, float)) and value > 0 else None

    if apple_silicon:
        if number("warmFootprintMpsGb"):
            from backend_service.image_runtime.mflux_engine import warm_footprint_gb

            warm = warm_footprint_gb(variant)  # B1468: the warm worker holds more than a one-off process
            if warm:
                return warm
        return number("runtimeFootprintMpsGb") or number("runtimeFootprintGb") or number("sizeGb")
    # A row whose files on disk are larger than what loads (Wan 2.2 TI2V-5B stores its transformer in fp32 and loads
    # it as bf16: 34 GB on disk, ~22 GB in memory) says so; the disk size would refuse a 64 GB PC with 30 GB free.
    declared = number("loadMemoryGb")
    if declared:
        return declared
    candidates = [v for v in (number("sizeGb"), number("runtimeFootprintGb")) if v]
    return max(candidates) if candidates else None


def gate_chat_generation(
    available_gb: float,
    pressure_percent: float,
    *,
    min_available_gb: float = CHAT_MIN_AVAILABLE_GB,
    max_pressure_percent: float = CHAT_MAX_PRESSURE_PERCENT,
) -> dict[str, Any] | None:
    """Decide whether a chat generation may proceed.

    Returns `None` when the system has enough headroom. Returns a refusal
    dict with `code` and `message` when memory is too tight. The message is
    user-facing — the UI surfaces it directly via the standard chat error
    path.
    """
    if available_gb < min_available_gb:
        return {
            "code": "memory_gate_low_available",
            "message": (
                f"Only {available_gb:.1f} GB of RAM available — at least "
                f"{min_available_gb:.1f} GB free is required to start a "
                "generation safely. Try unloading any warm models or "
                "closing other applications, then retry."
            ),
        }
    if pressure_percent > max_pressure_percent:
        return {
            "code": "memory_gate_high_pressure",
            "message": (
                f"System memory pressure is {pressure_percent:.0f}% — generation "
                "would risk swap thrashing or an OOM kill. Free some memory "
                "(unload warm models, close apps) and retry."
            ),
        }
    return None


def gate_image_generation(
    available_gb: float,
    pressure_percent: float,
    *,
    min_available_gb: float = IMAGE_MIN_AVAILABLE_GB,
    max_pressure_percent: float = IMAGE_MAX_PRESSURE_PERCENT,
    model_gb: float | None = None,
    model_name: str | None = None,
    width: int | None = None,
    height: int | None = None,
    reference_pixels: int | None = None,
    footprint_gb: float | None = None,
    headroom: float = IMAGE_MODEL_HEADROOM,
    size_available_gb: float | None = None,
    reuse_resident: bool = False,
    total_gb: float | None = None,
    run_anyway: bool = False,
) -> dict[str, Any] | None:
    """Pre-flight check for image generation. Returns refusal or None.

    ``reuse_resident``: the pipeline is already loaded and is reused. The caller has already credited
    the memory that pipeline holds (``adjust_for_resident``), so the normal floor and pressure ceiling
    judge the real headroom; the flag changes nothing here and is kept for call-site clarity.

    Image inference can OOM swap-thrash for minutes before recovering, so
    we require materially more headroom than chat. Same shape as
    `gate_chat_generation` so call sites can render the message uniformly.

    ``model_gb`` is the weight size of a model that is not resident yet. A
    model larger than free memory is killed by the OS mid-load, which takes
    the whole backend down with it, so it is refused up front instead.

    ``width`` / ``height`` are the size that will actually render and
    ``reference_pixels`` the area the footprint describes (the variant's
    recommended resolution); a size above it is charged extra memory
    (``size_extra_gb``) and refused when the free memory cannot hold it.
    ``footprint_gb`` is the model's footprint, resident or not (default: ``model_gb``).
    ``headroom`` multiplies the model's size for the load check; a footprint that is already a
    measured process peak passes 1.0, as video does, so it is not counted twice.
    ``size_available_gb`` is the free GPU memory on a CUDA host: the size term is then judged
    against it (the extra memory a large size needs lives on the card, not in system RAM) and the
    model's own load is left to the card's offload modes.
    ``run_anyway`` is the person's yes to this one run: it lifts the two estimates of what the run takes (the model's
    figure and the size's extra), which may be too high. It never lifts the floor of free memory, the pressure ceiling,
    or a run that takes more than all of ``total_gb``: past those the computer itself stops working. (A full graphics
    card is an error the run survives, so the size's extra there is not held to a total.)
    """
    refusal = _model_refusal(
        code="memory_gate_image_model_too_large", label=model_name or "This image model", noun="image", purpose="to load",
        close="Close other apps, or", need_gb=(model_gb or 0.0) * headroom, available_gb=available_gb, total_gb=total_gb,
        run_anyway=run_anyway,
    ) if model_gb else None
    if refusal is not None:
        return refusal
    if width and height and reference_pixels:
        refusal = _size_refusal(
            code="memory_gate_image_size_too_large",
            noun="image",
            label=model_name or "this image model",
            width=width,
            height=height,
            available_gb=available_gb if size_available_gb is None else size_available_gb,
            load_gb=0.0 if size_available_gb is not None else (model_gb or 0.0) * headroom,
            extra_gb=size_extra_gb(
                width, height, reference_pixels=reference_pixels, footprint_gb=footprint_gb or model_gb
            ),
            reference_pixels=reference_pixels,
            footprint_gb=footprint_gb or model_gb,
            frames=None,
            reference_frames=None,
            memory_name="GPU memory" if size_available_gb is not None else "memory",
            total_gb=None if size_available_gb is not None else total_gb,
            run_anyway=run_anyway,
        )
        if refusal is not None:
            return refusal
    if available_gb < min_available_gb:
        return {
            "code": "memory_gate_image_low_available",
            "message": (
                f"Only {available_gb:.1f} GB of RAM available — image "
                f"generation needs at least {min_available_gb:.1f} GB free "
                "to run safely. Unload warm models or close other apps "
                "before retrying."
            ),
        }
    if pressure_percent > max_pressure_percent:
        return {
            "code": "memory_gate_image_high_pressure",
            "message": (
                f"Memory pressure is {pressure_percent:.0f}% — image "
                "generation would risk swap thrashing. Free some memory "
                "before retrying."
            ),
        }
    return None


def gate_video_generation(
    available_gb: float,
    pressure_percent: float,
    *,
    min_available_gb: float = VIDEO_MIN_AVAILABLE_GB,
    max_pressure_percent: float = VIDEO_MAX_PRESSURE_PERCENT,
    model_gb: float | None = None,
    model_name: str | None = None,
    width: int | None = None,
    height: int | None = None,
    frames: int | None = None,
    reference_pixels: int | None = None,
    reference_frames: int | None = None,
    footprint_gb: float | None = None,
    size_available_gb: float | None = None,
    reuse_resident: bool = False,
    total_gb: float | None = None,
    run_anyway: bool = False,
) -> dict[str, Any] | None:
    """Pre-flight check for video generation. Returns refusal or None.

    ``reuse_resident`` works as for images (a no-op: the caller credits the resident memory).

    Video working sets scale with frame count + resolution, so the floor
    is the strictest of the three gates. A hung diffusion loop on a memory
    -starved Apple Silicon machine has historically taken the whole host
    down — this gate is the cheapest possible defence.

    ``model_gb`` is the peak memory of a model that is not resident yet; one
    that does not fit is refused before loading, as for images. The size
    arguments work as for images; a clip longer than ``reference_frames``
    scales the extra memory for a size above the reference by the length ratio.
    ``size_available_gb`` works as for images (free GPU memory on a CUDA host), and so do ``total_gb`` and ``run_anyway``.
    """
    refusal = _model_refusal(
        code="memory_gate_video_model_too_large", label=model_name or "This video model", noun="video", purpose="to run",
        close="Close other apps or unload the chat model, or", need_gb=(model_gb or 0.0) * VIDEO_MODEL_HEADROOM,
        available_gb=available_gb, total_gb=total_gb, run_anyway=run_anyway,
    ) if model_gb else None
    if refusal is not None:
        return refusal
    if width and height and reference_pixels:
        refusal = _size_refusal(
            code="memory_gate_video_size_too_large",
            noun="video",
            label=model_name or "this video model",
            width=width,
            height=height,
            available_gb=available_gb if size_available_gb is None else size_available_gb,
            load_gb=0.0 if size_available_gb is not None else (model_gb or 0.0) * VIDEO_MODEL_HEADROOM,
            extra_gb=size_extra_gb(
                width, height, reference_pixels=reference_pixels, footprint_gb=footprint_gb or model_gb,
                frames=frames, reference_frames=reference_frames,
            ),
            reference_pixels=reference_pixels,
            footprint_gb=footprint_gb or model_gb,
            frames=frames,
            reference_frames=reference_frames,
            memory_name="GPU memory" if size_available_gb is not None else "memory",
            total_gb=None if size_available_gb is not None else total_gb,
            run_anyway=run_anyway,
        )
        if refusal is not None:
            return refusal
    if available_gb < min_available_gb:
        return {
            "code": "memory_gate_video_low_available",
            "message": (
                f"Only {available_gb:.1f} GB of RAM available — video "
                f"generation needs at least {min_available_gb:.1f} GB free "
                "to avoid swap thrashing. Unload warm models or close "
                "other apps before retrying."
            ),
        }
    if pressure_percent > max_pressure_percent:
        return {
            "code": "memory_gate_video_high_pressure",
            "message": (
                f"Memory pressure is {pressure_percent:.0f}% — video "
                "generation would likely OOM. Free some memory before "
                "retrying."
            ),
        }
    return None


# Music (ACE-Step spike, ProjectHub progress/plans/music-spike.md 4.3): budget 23 GB for a generation and 15 GB
# for an idle worker; a worker that already holds the model only needs the difference.
MUSIC_GENERATION_GB = 23.0
MUSIC_IDLE_GB = 15.0
MUSIC_MAX_PRESSURE_PERCENT = 95.0


def gate_music_generation(
    available_gb: float,
    pressure_percent: float,
    *,
    peak_gb: float = MUSIC_GENERATION_GB,
    idle_gb: float = MUSIC_IDLE_GB,
    resident: bool = False,
    model_name: str | None = None,
    large: bool = False,
    max_pressure_percent: float = MUSIC_MAX_PRESSURE_PERCENT,
    noun: str = "music",
) -> dict[str, Any] | None:
    """Pre-flight check for a music generation. Returns a refusal (``code``, ``message``, ``fix``) or None.

    ``resident`` means the worker already holds this model, so only ``peak_gb - idle_gb`` must be free.
    Memory hardly changes with the track length (spike 3.2), so the fix is always to free memory, never
    a shorter track. ``large`` (the XL model) names the 64 GB rule in the message.
    """
    label = model_name or "This music model"
    need = max(0.0, peak_gb - idle_gb) if resident else peak_gb
    if available_gb < need:
        fix = (
            "Everything else was unloaded first; close other apps, or use ACE-Step 1.5 turbo."
            if large
            else "Unload the chat, image or video model, or close other apps, then try again."
        )
        return {
            "code": "memory_gate_music_low_available",
            "message": (
                f"{label} needs about {need:.0f} GB of free memory to make {noun}, but only "
                f"{available_gb:.1f} GB is available. {fix}"
            ),
            "fix": "use-turbo" if large else "unload-models",
            "needGb": round(need, 1),
            "availableGb": round(available_gb, 1),
        }
    if pressure_percent > max_pressure_percent:
        return {
            "code": "memory_gate_music_high_pressure",
            "message": (
                f"Memory pressure is {pressure_percent:.0f}%; making {noun} now would risk swapping. "
                "Unload a model or close other apps, then try again."
            ),
            "fix": "unload-models",
            "needGb": round(need, 1),
            "availableGb": round(available_gb, 1),
        }
    return None


def _macos_reclaimable_gb(total_bytes: int) -> float | None:
    """Memory macOS itself counts as available to apps, in GB (None elsewhere).

    ``psutil``'s "available" leaves out file cache that sits in the active list,
    so after a large model download or read it can report 28 GB free on a 64 GB
    Mac that the OS would hand over without a swap. ``kern.memorystatus_level``
    is the percentage the OS uses for its own memory-pressure decisions.
    """
    import sys

    if sys.platform != "darwin":
        return None
    level = _memorystatus_level()
    if level is None or not 0 < level <= 100:
        return None
    return total_bytes * level / 100.0 / (1024 ** 3)


@functools.lru_cache(maxsize=1)
def _libsystem() -> Any:
    """macOS's C library (Darwin only)."""
    import ctypes

    return ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)


def macos_sysctl(name: str) -> int | None:
    """A whole number the macOS kernel keeps, asked by call and not by a program; None when it cannot be read."""
    try:
        import ctypes

        value = ctypes.c_int64(0)  # room for both sizes; a 32-bit answer fills the low half
        size = ctypes.c_size_t(ctypes.sizeof(value))
        failed = _libsystem().sysctlbyname(
            name.encode(), ctypes.byref(value), ctypes.byref(size), None, ctypes.c_size_t(0),
        )
        return None if failed else value.value
    except Exception:
        return None


def _memorystatus_level() -> int | None:
    """``kern.memorystatus_level`` in percent (Darwin only); None when it cannot be read."""
    return macos_sysctl("kern.memorystatus_level")


_PROC_PPID_ONLY = 6  # sys/proc_info.h: list the processes whose parent is the given one
_MAX_CHILDREN = 4096


def _macos_direct_children(pid: int) -> list[int]:
    """The processes ``pid`` started, asked of the kernel in one call. Raises OSError when it cannot answer."""
    import ctypes

    pids = (ctypes.c_int * _MAX_CHILDREN)()
    ctypes.set_errno(0)
    size = _libsystem().proc_listpids(
        ctypes.c_uint32(_PROC_PPID_ONLY), ctypes.c_uint32(pid), ctypes.byref(pids), ctypes.c_int(ctypes.sizeof(pids)),
    )
    # 0 is "no children" as well as "failed"; only errno tells them apart.
    if size <= 0 and ctypes.get_errno():
        raise OSError(ctypes.get_errno(), "proc_listpids")
    return [child for child in pids[:max(0, size) // ctypes.sizeof(ctypes.c_int)] if child > 0]


def direct_child_pids(pid: int) -> list[int]:
    """The processes ``pid`` started itself, without what those started. Asked as in ``child_pids``, for the same cost."""
    import sys

    if sys.platform == "darwin":
        try:
            return _macos_direct_children(pid)
        except Exception:  # noqa: BLE001 - psutil below still knows
            pass
    import psutil

    return [child.pid for child in psutil.Process(pid).children(recursive=False)]


def child_pids(pid: int) -> list[int]:
    """Every process below ``pid``, its children's children too.

    ``psutil`` asks each process on the machine for its parent to answer this (64 ms of CPU with 1,300 processes,
    against 0.5 ms), so on macOS the kernel is asked instead; ``psutil`` answers elsewhere, and when that fails.
    """
    import sys

    if sys.platform == "darwin":
        try:
            found: list[int] = []
            to_ask = [pid]
            while to_ask:
                fresh = [child for child in _macos_direct_children(to_ask.pop()) if child not in found]
                found += fresh
                to_ask += fresh
            return found
        except Exception:  # noqa: BLE001 - psutil below still knows
            pass
    import psutil

    return [child.pid for child in psutil.Process(pid).children(recursive=True)]


def _worker_footprint_gb() -> float:
    """Physical footprint of this backend's child processes (model workers and servers), in GB."""
    try:
        children = child_pids(os.getpid())
    except Exception:
        return 0.0
    return sum(process_footprint_bytes(pid) for pid in children) / (1024 ** 3)


def available_memory_gb(total_bytes: int, psutil_available_bytes: int) -> float:
    """Memory a new allocation can get without swapping, in GB.

    The larger of psutil's figure and the level macOS uses for its own
    memory-pressure decisions (see ``_macos_reclaimable_gb``), less what the
    model workers hold: that level barely moves when MLX loads (54.4 GB with an
    18.8 GB worker, 55.7 GB without, while psutil fell 39.9 to 27.2), so a
    loaded model was counted as free and then credited again.
    """
    available_gb = psutil_available_bytes / (1024 ** 3)
    level_gb = _macos_reclaimable_gb(total_bytes)
    if level_gb is None:
        return available_gb
    return max(available_gb, level_gb - _worker_footprint_gb())


def pressure_percent_from_available(total_gb: float, available_gb: float) -> float:
    """Percent of memory that is not available. 0 when the total is unknown."""
    if total_gb <= 0:
        return 0.0
    return min(100.0, max(0.0, (1.0 - available_gb / total_gb) * 100.0))


def cuda_free_vram_gb(*, fresh: bool = False) -> float | None:
    """Free GPU memory in GB on a CUDA host, None everywhere else (Mac, CPU-only, unreadable). ``fresh`` skips the
    two-second kept reading."""
    try:
        from backend_service.helpers.hardware_class import host_hardware_class

        if host_hardware_class().kind != "cuda":
            return None
        from backend_service.helpers.gpu import get_device_vram_free_gb

        return get_device_vram_free_gb(fresh=fresh)
    except Exception:
        return None


def process_footprint_bytes(pid: int) -> int:
    """macOS physical footprint of process ``pid`` in bytes (0 elsewhere or when unreadable).

    Metal buffers (Splash's and MLX's weights) count here but not in the resident set: Splash's engine held 24 GB
    with a 1.6 GB resident set. Read with ``proc_pid_rusage``, as ``footprint`` does.
    """
    import sys

    if sys.platform != "darwin":
        return 0
    try:
        import ctypes

        # rusage_info_v2: a 16-byte uuid, then uint64 fields; ri_phys_footprint is the eighth.
        buffer = (ctypes.c_uint64 * 32)()
        if _libsystem().proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(2), ctypes.byref(buffer)) != 0:
            return 0
        return int(buffer[2 + 7])
    except Exception:
        return 0


def process_rss_gb() -> float:
    """Resident memory of this backend process in GB (0 when unreadable)."""
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 ** 3)
    except Exception:
        return 0.0


def process_vram_reserved_gb() -> float:
    """GPU memory this process holds in GB. Reads torch only when it is already imported."""
    import sys

    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            return torch.cuda.memory_reserved() / (1024 ** 3)
    except Exception:
        pass
    return 0.0


def adjust_for_resident(
    available_gb: float,
    pressure_percent: float,
    *,
    loaded_repo: str | None,
    requested_repo: str | None,
    loaded_estimate_gb: float | None,
    total_gb: float | None = None,
    vram_free_gb: float | None = None,
    rss_gb: float | None = None,
    vram_reserved_gb: float | None = None,
) -> dict[str, Any]:
    """Account for a pipeline this backend already holds, as the swap will actually behave.

    The kernel's available figure counts the resident pipeline as used. A request for the same
    pipeline reuses it (``reuse`` True: nothing to load, the caller drops the load term). Either way
    the resident pipeline's memory counts as free: the smaller of this process's resident memory and
    the loaded model's catalog footprint (never more than is really held; the backend's own baseline
    stays counted), so the pipeline itself never reads as host pressure and only genuinely low
    headroom (other apps) refuses. A swap also adds the GPU memory this process reserved to the free
    VRAM; a reuse keeps it, since the pipeline stays on the card.
    Returns ``available_gb``, ``pressure_percent``, ``size_available_gb`` and ``reuse``.
    """
    if not loaded_repo:
        return {"available_gb": available_gb, "pressure_percent": pressure_percent,
                "size_available_gb": vram_free_gb, "reuse": False}
    rss = process_rss_gb() if rss_gb is None else rss_gb
    reuse = loaded_repo == requested_repo
    if loaded_estimate_gb:
        reclaim = min(rss, loaded_estimate_gb)
    else:
        reclaim = rss if reuse else 0.0
    if total_gb is None:
        try:
            import psutil

            total_gb = psutil.virtual_memory().total / (1024 ** 3)
        except Exception:
            total_gb = 0.0
    new_available = available_gb + reclaim
    if total_gb:
        new_available = min(new_available, total_gb)
    vram = vram_free_gb
    if vram is not None and not reuse:
        vram += process_vram_reserved_gb() if vram_reserved_gb is None else vram_reserved_gb
    return {
        "available_gb": new_available,
        "pressure_percent": pressure_percent_from_available(total_gb, new_available) if total_gb else pressure_percent,
        "size_available_gb": vram,
        "reuse": reuse,
    }


def comfort_gb() -> float:
    """Memory that must stay free when two big models are in memory together. With less, the system swaps
    and the render loses more time than an unload and a reload cost."""
    import psutil

    return min(COMFORT_MAX_GB, psutil.virtual_memory().total / 1024 ** 3 * COMFORT_SHARE)


def credited(available_gb: float, pressure_percent: float, credit_gb: float) -> tuple[float, float]:
    """The signals as they would read with ``credit_gb`` more free (a model that is about to be unloaded), or less
    when it is negative (room that should be left over)."""
    if not credit_gb:
        return available_gb, pressure_percent
    try:
        import psutil

        total_gb = psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        return available_gb + credit_gb, pressure_percent
    available = max(0.0, min(total_gb, available_gb + credit_gb))
    return available, pressure_percent_from_available(total_gb, available)


def snapshot_memory_signals() -> tuple[float, float]:
    """Read current available-RAM + pressure-percent signals.

    Same figures the system snapshot exposes, but cheaper to call
    repeatedly — no model catalog refresh, no GPU probing. Suitable for the
    per-request gate.
    """
    import psutil

    memory = psutil.virtual_memory()
    available_gb = available_memory_gb(memory.total, memory.available)
    total_gb = memory.total / (1024 ** 3)
    return round(available_gb, 1), round(pressure_percent_from_available(total_gb, available_gb), 1)
