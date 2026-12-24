"""Studio time estimates scaled from a row's catalog figure to the size, frames and steps asked for (FU-165).

``seconds = catalog x (fixed + (1 - fixed) x steps/ref_steps x w(T)/w(T_ref))`` with ``w(T) = T + T^2/quad`` and
``T = W/16 x H/16 x F/4`` (images: F = 1). ``fixed`` is the share of the catalog time that does not grow with the
work (load, text encoding, decode); ``quad`` sets how fast attention cost overtakes the linear part. The catalog row
says what its figure was measured at in ``estimateRef`` (``width``, ``height``, ``frames``, ``steps``, optional
``fixed``, ``quad`` and ``ignoresSteps`` for engines that run a set schedule). Without a reference the flat catalog
figure is returned. Pure and import-light: ``src/utils/timeEstimate.ts`` mirrors it and both are checked against
``tests/fixtures/time_estimate_cases.json``.
"""

from __future__ import annotations

import math
from typing import Any

# Fitted on four Wan 2.2 TI2V runs on an RTX 4090 (within 5 %), FU-165.
VIDEO_FIXED = 0.04
DEFAULT_QUAD = 53300.0
# Image rows that were not timed: diffusers on CUDA fits about 0.6 (FLUX.2 Klein, 1024 vs 2048 px). mflux on an
# M4 Max measured 0.01 (FLUX 3 Klein), 0.1 and 0.35 (Qwen-Image-2.1 base and Turbo) and 0.25 (Iris-3B); 0.1 is the
# middle (ProjectHub research/time-estimate-fit-2026-11.md).
IMAGE_FIXED = 0.6
MFLUX_FIXED = 0.1


def default_fixed(kind: str, engine: str | None = None) -> float:
    """The engine default share for a row with no measured ``fixed`` of its own."""
    if kind == "video":
        return VIDEO_FIXED
    if engine == "mflux":
        return MFLUX_FIXED
    return IMAGE_FIXED


def _positive(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _round1(value: float) -> float:
    """Half-up to one decimal, the same as ``Math.round(x * 10) / 10`` in the TypeScript mirror."""
    return math.floor(value * 10 + 0.5) / 10


def _work(width: float, height: float, frames: float, quad: float) -> float:
    tokens = width / 16 * height / 16 * frames / 4
    return tokens + tokens * tokens / quad


def scaled_seconds(
    catalog_seconds: Any,
    ref: Any,
    width: Any,
    height: Any,
    frames: Any = 1,
    steps: Any = None,
    fixed: float | None = None,
    quad: float | None = None,
) -> float | None:
    """Seconds for this run, or ``None`` when the row has no catalog time. Never raises.

    A missing or broken reference, or a missing size, gives the flat catalog figure. ``frames`` / ``steps`` left
    out (or not positive) count as the reference's. The row's own ``fixed`` / ``quad`` win over the arguments.
    """
    catalog = _positive(catalog_seconds)
    if catalog is None:
        return None
    try:
        if not isinstance(ref, dict):
            return _round1(catalog)
        ref_w, ref_h = _positive(ref.get("width")), _positive(ref.get("height"))
        ref_f, ref_s = _positive(ref.get("frames")), _positive(ref.get("steps"))
        w, h = _positive(width), _positive(height)
        if None in (ref_w, ref_h, ref_f, ref_s, w, h):
            return _round1(catalog)
        f = _positive(frames) or ref_f
        s = ref_s if ref.get("ignoresSteps") else (_positive(steps) or ref_s)
        share = _positive(ref.get("fixed")) or _positive(fixed)
        share = VIDEO_FIXED if share is None else min(share, 1.0)
        q = _positive(ref.get("quad")) or _positive(quad) or DEFAULT_QUAD
        ratio = (s / ref_s) * (_work(w, h, f, q) / _work(ref_w, ref_h, ref_f, q))
        seconds = catalog * (share + (1.0 - share) * ratio)
        if not math.isfinite(seconds):
            return _round1(catalog)
        return _round1(seconds)
    except Exception:  # noqa: BLE001 - an estimate never fails the caller
        return _round1(catalog)


def timed_off_nvidia(row: dict[str, Any]) -> bool:
    """Whether the row's plain catalogue time (``estimatedGenerationSeconds``) was taken on a computer without an NVIDIA
    card. A row can say so (``secondsMeasuredOn``); otherwise only the engines that run natively there carry such a
    figure: mflux and the other MLX engines, and stable-diffusion.cpp rows not marked as measured on a card, or with the
    card's own figure beside it. A torch pipeline's figure is an NVIDIA one."""
    if row.get("secondsMeasuredOn"):
        return row["secondsMeasuredOn"] != "cuda"
    engine = str(row.get("engine") or "").lower()
    if engine == "mflux" or "mlx" in str(row.get("runtime") or "").lower():
        return True
    return engine == "sdcpp" and (bool(row.get("estimatedGenerationSecondsCuda")) or row.get("footprintMeasuredOn") != "cuda")


def catalog_seconds_for_host(variant: dict[str, Any], hardware_kind: str | None = None, kind: str | None = None) -> Any:
    """The row's catalog figure for this machine: ``estimatedGenerationSecondsCuda`` on an NVIDIA GPU when the
    row has one (a cross-platform row's plain figure may come from a Mac), else ``estimatedGenerationSeconds``. With no
    ``hardware_kind`` it is asked for the computer the app runs on, where a Vulkan build has no known time.

    ``kind="image"``: None as well when the only figure was taken on the other kind of computer (``timed_off_nvidia``),
    since it can be ten times off. The clip rows do not say where theirs come from."""
    if hardware_kind is None:
        from backend_service.helpers.engine_presence import on_vulkan

        if on_vulkan(variant):
            return None
    plain = variant.get("estimatedGenerationSeconds")
    cuda = variant.get("estimatedGenerationSecondsCuda")
    if hardware_kind is None:
        try:
            from backend_service.helpers.hardware_class import host_hardware_class

            hardware_kind = host_hardware_class().kind
        except Exception:  # noqa: BLE001 - an estimate never fails the caller
            return plain
    if hardware_kind == "cpu":  # no row was timed without a card: a figure from a card or a Mac says seconds for minutes
        return None
    if hardware_kind == "cuda" and _positive(cuda) is not None:
        return cuda
    # A row that does not say what it runs on says nothing about where its time comes from either.
    if kind == "image" and variant.get("runtime") and timed_off_nvidia(variant) == (hardware_kind == "cuda"):
        return None
    return plain


def _run_seconds(variant: dict[str, Any], figure: Any, kind: str, width: Any, height: Any, frames: Any, steps: Any) -> float | None:
    return scaled_seconds(
        figure,
        variant.get("estimateRef"),
        width,
        height,
        1 if kind == "image" else frames,
        steps,
        fixed=default_fixed(kind, variant.get("engine")),
    )


def variant_seconds(
    variant: dict[str, Any] | None,
    kind: str,
    width: Any,
    height: Any,
    frames: Any = 1,
    steps: Any = None,
    hardware_kind: str | None = None,
) -> float | None:
    """A catalog row's time for these settings on this computer (or a ``hardware_kind``), with the engine default share
    when the row has none."""
    if not variant:
        return None
    return _run_seconds(variant, catalog_seconds_for_host(variant, hardware_kind, kind), kind, width, height, frames, steps)


def curve_seconds(variant: dict[str, Any] | None, kind: str, width: Any, height: Any, frames: Any = 1,
                  steps: Any = None) -> float | None:
    """``variant_seconds`` for comparing two sizes of a model, or two models, never for a time that is shown: where none is
    known for this kind of computer, the row's time on a card or a Mac still says how much longer one takes than the other."""
    known = variant_seconds(variant, kind, width, height, frames, steps)
    if known is not None or not variant:
        return known
    figure = variant.get("estimatedGenerationSecondsCuda") or variant.get("estimatedGenerationSeconds")
    return _run_seconds(variant, figure, kind, width, height, frames, steps)
