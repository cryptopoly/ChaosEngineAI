"""How many steps and how much guidance a picture or clip runs with (M4, M5).

Every catalogue row names the steps (``defaultSteps``) and the guidance (``cfgOverride``) its authors ask for. A request
that names neither runs those; one that does runs what it says, except on a row whose engine sets both itself
(``fixedSteps``), where the answer is what the engine does. Nothing is swapped behind the screen. The quality
presets, the draft clips of a film and the drafts in Chat take their step count from here too, so one row gives one
answer everywhere.
"""

from __future__ import annotations

from typing import Any

# Every row at or below this is a distilled model: fewer steps than its own break the picture, more rarely help.
FEW_STEPS = 12


def step_presets(variant: dict[str, Any] | None) -> dict[str, int] | None:
    """Steps for Fast, Balanced and High quality, or None for a row that names no step count of its own.

    Balanced is the row's own count. Fast is about half of it (``fastSteps`` when the row names one), never below what
    a distilled model needs. High quality is half as many again, and never below the authors' count (``authorSteps``,
    set only on a row that starts lower than they say). Two presets may be equal; the screens then show one.
    """
    own = _count((variant or {}).get("defaultSteps"))
    if variant is None or own is None:
        return None
    few = own <= FEW_STEPS
    fast = _count(variant.get("fastSteps")) or (own if few else round(own / 2))
    quality = max(_count(variant.get("authorSteps")) or own, own if few else round(own * 1.5))
    return {"fast": fast, "balanced": own, "quality": min(100, quality)}


def fast_steps(variant: dict[str, Any] | None) -> int | None:
    """The step count of a quick draft of this row."""
    presets = step_presets(variant)
    return presets["fast"] if presets else None


def own_steps(variant: dict[str, Any], asked: Any = None) -> int | None:
    """The steps a run of this row takes when asked for ``asked`` (None: nothing asked); None when nobody says."""
    own = _count(variant.get("defaultSteps"))
    return own if own is not None and (asked is None or variant.get("fixedSteps")) else _count(asked)


def run_steps(variant: dict[str, Any], request: Any) -> int:
    """The steps a request runs: its own when it names a count and the engine reads it, else the row's."""
    ays = _ays_steps(variant, getattr(request, "sampler", None))
    if ays:
        return ays
    own = own_steps(variant, request.steps if "steps" in request.model_fields_set else None)
    return own if own is not None else int(request.steps)


def run_guidance(variant: dict[str, Any], request: Any, takes_guidance: bool = True) -> float:
    """The guidance a request runs: its own when it names one and the model reads it, else the row's."""
    own = variant.get("cfgOverride")
    ignored = variant.get("fixedSteps") or not takes_guidance
    if own is not None and (ignored or "guidance" not in request.model_fields_set):
        return float(own)
    return float(request.guidance)


def _ays_steps(variant: dict[str, Any], sampler: str | None) -> int | None:
    """The length of an Align Your Steps sampler's own schedule, which runs whatever the step count says."""
    if not str(sampler or "").startswith("ays_") or variant.get("engine"):
        return None
    from backend_service.image_runtime import _AYS_TIMESTEPS, _SAMPLER_REGISTRY, _is_flow_matching_repo

    entry = _SAMPLER_REGISTRY.get(str(sampler))
    if entry is None or _is_flow_matching_repo(str(variant.get("repo") or "")):
        return None  # the engine leaves the sampler out for these
    return len(_AYS_TIMESTEPS.get(entry[1].get("_ays_family") or "", ())) or None


def _count(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None
