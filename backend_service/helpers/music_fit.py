"""The ``fit`` answer for a music catalog variant (``helpers.fit.variant_fit`` with kind ``music``).

Music is judged on the catalog's generation peak, not on a size heuristic: ``estimates.peakGb`` (the
measured process peak on Apple Silicon) or ``estimates.cuda.peakGb`` (a model-card figure on an NVIDIA
GPU), against the machine's usable memory with the same 70 % / 92 % bands as image and video. The row's
``platforms`` list is the platform gate, and ``minMemoryGb`` refuses smaller Macs outright (the XL model).
"""

from __future__ import annotations

from typing import Any

from backend_service.helpers.fit import SENTENCES, _positive, _unknown, classify_share
from backend_service.helpers.hardware_class import HardwareClass
from backend_service.helpers.said import beside, said

# A 64 GB Mac reports a total a little under 64 (GiB rounding); allow for it.
_TOTAL_MEMORY_TOLERANCE_GB = 1.0


def cuda_figures(estimates: dict[str, Any], vram_gb: float | None) -> dict[str, Any]:
    """``estimates.cuda`` for a card with ``vram_gb``. A model that loads smaller weights on a smaller card lists
    those figures under ``smallerCards``, each with the ``belowGb`` it applies to; the smallest match wins."""
    cuda = {k: v for k, v in (estimates.get("cuda") or {}).items()}
    tiers = sorted(cuda.pop("smallerCards", None) or [], key=lambda tier: tier["belowGb"])
    tier = next((t for t in tiers if vram_gb and vram_gb < t["belowGb"]), None)
    return {**cuda, **{k: v for k, v in (tier or {}).items() if k != "belowGb"}}


def music_need(variant: dict[str, Any], hardware: HardwareClass) -> tuple[float, str, str] | str:
    """``(need GB, reason, basis)`` for a music variant, or the reason it is ``unknown`` here."""
    platforms = {str(p) for p in variant.get("platforms") or []}
    estimates = variant.get("estimates") or {}
    if hardware.kind == "apple":
        if "apple-silicon" not in platforms:
            return said(SENTENCES, "musicNotOnApple")
        peak = _positive(estimates.get("peakGb"))
        if peak is None:
            return said(SENTENCES, "musicNoMemory")
        idle = _positive(estimates.get("idleGb"))
        basis = "measured" if estimates.get("basis") == "measured" else "estimated"
        key = f"music{basis.capitalize()}{'Idle' if idle else ''}"
        return peak, said(SENTENCES, key, gb=peak, idle=idle), basis
    if hardware.kind == "cuda":
        if "cuda" not in platforms:
            return said(SENTENCES, "musicNotOnNvidia")
        cuda = cuda_figures(estimates, hardware.usable_gb)
        peak = _positive(cuda.get("peakGb"))
        if peak is None:
            return said(SENTENCES, "musicNoVram")
        if cuda.get("basis") == "measured":
            return peak, said(SENTENCES, "musicVramMeasured", gb=peak), "measured"
        source = cuda.get("source")
        return peak, said(SENTENCES, "musicVramSmaller" if source else "musicVramCard", gb=peak, source=source), "estimated"
    return said(SENTENCES, "musicNeedsEither")


def music_fit(variant: dict[str, Any], hardware: HardwareClass) -> dict[str, Any]:
    """The ``fit`` dict (same keys as every other kind)."""
    need = music_need(variant, hardware)
    if isinstance(need, str):
        return _unknown(hardware, need)
    need_gb, reason, basis = need
    usable = hardware.usable_gb
    if usable <= 0:
        return _unknown(hardware, said(SENTENCES, "memoryNotRead"))
    minimum = _positive(variant.get("minMemoryGb"))
    if hardware.kind == "apple" and minimum and hardware.total_gb + _TOTAL_MEMORY_TOLERANCE_GB < minimum:
        status = "wont-fit"
        reason = said(SENTENCES, "musicBiggerMac", gb=minimum, reason=reason)
    else:
        status = classify_share(need_gb, usable)
        if status == "wont-fit" and basis == "measured" and need_gb <= usable:
            status = "tight"  # a measured peak did run on this kind of machine
    if variant.get("unloadsOthers"):
        reason = said(SENTENCES, "musicUnloadsAll", reason=reason)
    fit: dict[str, Any] = {
        "status": status,
        "needGb": round(need_gb, 1),
        "usableGb": round(usable, 1),
        "headroomPct": round((usable - need_gb) / usable * 100),
        "reason": reason,
        **beside(reason),
        "basis": basis,
    }
    if hardware.kind == "apple" and need_gb > hardware.total_gb:
        fit["overTotal"] = True  # as for pictures and clips: the check before a run never lets it start
    return fit
