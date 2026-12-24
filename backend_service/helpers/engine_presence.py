"""Whether the program a picture or clip model runs on is installed: the one place that knows (M1, M11).

Some catalogue rows do not run in the app's own Python but on another program: stable-diffusion.cpp, mflux, the
LTX-2.3 MLX engine, mlx-video, or the Nunchaku package. Without it the weights are of no use. The payload builders
mark every row (``mark_missing_engines``), and the recommendations, the pickers, a film's Automatic, the chat tools
and the screens all read that mark, so none of them has a rule of its own.

An engine the app can install (``installable``) keeps its models recommended: one click brings it, and the pick says
so. One it cannot install keeps its models out of every recommendation. A downloaded model stays listed either way,
so its files can be deleted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Engine:
    name: str
    # Whether the app has an installer for it; ``can_install`` also asks whether this computer can use it.
    installable: bool
    # What the message tells the user to do.
    action: str
    # What the installer downloads, GB, when it is known.
    download_gb: float | None = None


ENGINES: dict[str, Engine] = {
    # Whether this computer has a build, and how large it is, is ``sdcpp_release.choose``'s to say (D0297).
    "sdcpp": Engine("stable-diffusion.cpp", True, "Press Install in Image Studio, Video Studio or Settings > Accelerators."),
    "mflux": Engine("mflux", True, "Install it from Image Studio.", 1.3),
    "ltx2-mlx": Engine("LTX-2.3 MLX", True, "Install it from Video Studio.", 1.0),
    "mlx-video": Engine("mlx-video", True, "Install it from Video Studio."),
    # Set up by hand (``_MANUAL_INSTALL_MESSAGES`` in routes/setup): there is no release the app could install.
    "nunchaku": Engine("Nunchaku", False, "It needs a manual set-up: ChaosEngineAI cannot install it."),
}


def engine_of(variant: dict[str, Any]) -> str | None:
    """The other program this row runs on (a key of ``ENGINES``), or None when the app's own Python runs it."""
    engine = str(variant.get("engine") or "").lower()
    if engine in ENGINES:
        return engine
    if variant.get("nunchakuRepo"):
        return "nunchaku"
    runtime = str(variant.get("runtime") or "").lower()
    if runtime.startswith("ltx-2-mlx"):
        return "ltx2-mlx"
    return "mlx-video" if runtime.startswith("mlx-video") else None


def installed(engine: str) -> bool:
    """Whether the engine is here now: a file or package check. Only stable-diffusion.cpp's program is also started, once
    a file, since one that cannot run here is no engine (``sd_starts``). A check that fails counts as here, so a fault in
    it hides no model."""
    try:
        if engine == "sdcpp":
            from backend_service.sdcpp_image_runtime import _resolve_sd_binary

            return _resolve_sd_binary() is not None
        if engine == "mflux":
            from backend_service.image_runtime.mflux_engine import is_installed

            return is_installed()
        if engine == "ltx2-mlx":
            from backend_service.ltx2_mlx_runtime import is_installed as ltx2_installed

            return ltx2_installed()
        if engine == "mlx-video":
            from importlib.util import find_spec

            return bool(find_spec("mlx_video"))
        if engine == "nunchaku":
            from backend_service.inference.accelerators import nunchaku_available

            return nunchaku_available()
    except Exception:  # noqa: BLE001 - see the docstring
        logger.warning("Could not tell whether the %s engine is installed", engine, exc_info=True)
    return True


def _install_facts(engine: str) -> tuple[bool, str, dict[str, Any]]:
    """Whether the app can install it here, what to tell the user, and the figures the screens show."""
    facts = ENGINES[engine]
    if engine != "sdcpp":
        return facts.installable, facts.action, {"reasonCode": None, "downloadGb": facts.download_gb, "diskGb": None}
    from backend_service import sdcpp_release

    build, code = sdcpp_release.choose(sdcpp_release.read_host())
    # Without its path, which the scrubber of a film's errors would cut to a stub; the screens name it.
    broken = "There is a build of your own, but it does not start on this computer. " if sdcpp_release.broken_build() else ""
    if build is None:
        return False, broken + sdcpp_release.REASONS[code], {"reasonCode": code, "downloadGb": None, "diskGb": None}
    return True, broken + facts.action, {"reasonCode": None, "downloadGb": build.download_bytes / 1e9, "diskGb": build.disk_bytes / 1e9}


def can_install(engine: str) -> tuple[bool, str]:
    """Whether the app can install this engine on this computer, and what to tell the user: how, or why not."""
    return _install_facts(engine)[:2]


def _gap(engine: str) -> dict[str, Any]:
    """What the screens are told about a missing engine. ``reasonCode`` says why this computer has no build (a key of
    ``sdcpp_release.REASONS``, for which the screens have their own words); ``diskGb`` is the free space an install
    asks for, where it is known. ``_outdated`` adds ``build`` and ``minBuild``."""
    installable, action, figures = _install_facts(engine)
    name = ENGINES[engine].name
    return {
        "engine": engine,
        "name": name,
        "installable": installable,
        **figures,
        "message": f"It needs the {name} engine, which is not installed. {action}",
    }


def _outdated(variant: dict[str, Any]) -> dict[str, Any] | None:
    """The gap of a row that needs a newer stable-diffusion.cpp than the one in use, with both build numbers, or None.
    An install closes it, unless ``CHAOSENGINE_SDCPP_BIN`` names the program: that one stays in use."""
    from backend_service import sdcpp_release
    from backend_service.sdcpp_image_runtime import _MIN_SD_BUILDS, outdated_binary_message, sd_build_number

    repo = str(variant.get("repo"))
    source, program = (sdcpp_release.resolve() if repo in _MIN_SD_BUILDS else None) or (None, None)
    message = outdated_binary_message(program, repo, str(variant.get("name"))) if program else None
    if message is None:
        return None
    gap = _gap("sdcpp") | {"message": message, "build": sd_build_number(program), "minBuild": _MIN_SD_BUILDS[repo]}
    return gap | {"installable": False, "downloadGb": None, "diskGb": None} if source == "bundled" else gap


def missing_card(variant: dict[str, Any], hardware: Any = None) -> dict[str, Any] | None:
    """The gap of a row that runs on an NVIDIA card only (``needsNvidia``) on a computer without one, or None. No
    install closes it, so the row is marked, never recommended and never started, like one without its engine."""
    from backend_service.helpers.gpu import nvidia_gpu_present
    from backend_service.helpers.hardware_class import host_hardware_class

    if not variant.get("needsNvidia") or (hardware or host_hardware_class()).kind == "cuda":
        return None
    if hardware is None and nvidia_gpu_present():  # a card is there, only its memory could not be read just now
        return None
    return {"engine": "nvidia", "name": "NVIDIA", "installable": False, "reasonCode": None, "downloadGb": None, "diskGb": None,
            "message": "It needs an NVIDIA graphics card, and none was found in this computer."}


def missing_engine(variant: dict[str, Any]) -> dict[str, Any] | None:
    """What this row lacks to run (see ``_gap`` and ``missing_card``), or None."""
    card = missing_card(variant)
    if card is not None:
        return card
    engine = engine_of(variant)
    if engine is not None and not installed(engine):
        return _gap(engine)
    return _outdated(variant) if engine == "sdcpp" else None


def mark_missing_engines(families: list[dict[str, Any]], missing: Any = None, hardware: Any = None) -> list[dict[str, Any]]:
    """Set ``engineMissing`` (see ``missing_engine``, None when nothing is) on every row of these payload families and
    return them. Each engine is looked up once. ``missing`` names the absent engines instead of looking them up,
    ``hardware`` the computer when it is not this one."""
    gaps: dict[str | None, dict[str, Any] | None] = {None: None}
    for family in families:
        for variant in family.get("variants") or []:
            engine = engine_of(variant)
            if engine not in gaps:
                here = installed(engine) if missing is None else engine not in missing
                gaps[engine] = None if here else _gap(engine)
            variant["engineMissing"] = gaps[engine] or (_outdated(variant) if engine == "sdcpp" and missing is None else None)
            if missing is None and variant["engineMissing"] is None:
                variant["engineMissing"] = missing_card(variant, hardware)
    return families


def sdcpp_device() -> str | None:
    """What stable-diffusion.cpp computes on here: ``mps``, ``cuda``, ``vulkan`` or ``cpu`` of the program in use, else
    of the build the app would install; None when there is neither."""
    from backend_service import sdcpp_release

    found = sdcpp_release.resolve()
    if found:
        from backend_service.sdcpp_video_runtime import sd_binary_device

        return sd_binary_device(found[1])
    build, _code = sdcpp_release.choose(sdcpp_release.read_host())
    return {"metal": "mps"}.get(build.kind, build.kind) if build else None


def on_vulkan(variant: dict[str, Any]) -> bool:
    """Whether this row runs on Vulkan here, where nothing timed or measured with CUDA holds."""
    return engine_of(variant) == "sdcpp" and sdcpp_device() == "vulkan"


def mark_engine_device(families: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Set ``engineDevice`` (``sdcpp_device``) on every stable-diffusion.cpp row of these payload families. On Vulkan the
    row also loses its times, and its figure for the whole model becomes an estimate where it was measured on an NVIDIA
    card: it is the peak of the same program and files, far nearer than what the download's size suggests."""
    rows = [v for f in families for v in f.get("variants") or [] if engine_of(v) == "sdcpp"]
    device = sdcpp_device() if rows else None
    for variant in rows:
        variant["engineDevice"] = device
        if device != "vulkan":
            continue
        variant.update(estimatedGenerationSeconds=None, estimatedGenerationSecondsCuda=None)
        if variant.get("footprintMeasuredOn") == "cuda":
            variant.update(runtimeFootprintCudaGb=None, footprintBasis="estimated", footprintMeasuredOn=None)
    return families


def cannot_be_installed(variant: dict[str, Any]) -> bool:
    """True for a marked row that no recommendation may name: its engine is missing and the app cannot install it."""
    gap = variant.get("engineMissing")
    return bool(gap) and not gap.get("installable")


def download_refused(rows: list[dict[str, Any]]) -> str | None:
    """Why these models' files are not downloaded: every one of them needs an engine the app cannot install here."""
    gaps = [missing_engine(row) for row in rows]
    if not gaps or any(gap is None or gap["installable"] for gap in gaps):
        return None
    return f"{rows[0].get('name') or 'This model'} would not run here. {gaps[0]['message']}"
