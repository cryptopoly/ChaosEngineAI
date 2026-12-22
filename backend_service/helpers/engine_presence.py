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
import platform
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
    # D0297: with an Install button, ``installable=True`` here is all that puts these models back in the
    # recommendations of every computer that has a build (``can_install``); the button itself goes in
    # ``src/components/EngineMissingNotice.tsx``.
    "sdcpp": Engine("stable-diffusion.cpp", False, "This copy of ChaosEngineAI does not include it."),
    "mflux": Engine("mflux", True, "Install it from Image Studio.", 1.3),
    "ltx2-mlx": Engine("LTX-2.3 MLX", True, "Install it from Video Studio.", 1.0),
    "mlx-video": Engine("mlx-video", True, "Install it from Video Studio."),
    # Set up by hand (``_MANUAL_INSTALL_MESSAGES`` in routes/setup): there is no release the app could install.
    "nunchaku": Engine("Nunchaku", False, "It needs a manual set-up: ChaosEngineAI cannot install it."),
}

NO_BUILD = (
    "There is no build of it for this computer: it needs macOS 26 or newer on Apple Silicon, or Windows or Linux on "
    "an x86_64 processor."
)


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
    """Whether the engine is here now: a file or package check, never a start. A check that fails counts as here,
    so a fault in it hides no model."""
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
            from backend_service.mlx_video_wan_convert import is_mlx_video_available

            return is_mlx_video_available()
        if engine == "nunchaku":
            from backend_service.inference.accelerators import nunchaku_available

            return nunchaku_available()
    except Exception:  # noqa: BLE001 - see the docstring
        logger.warning("Could not tell whether the %s engine is installed", engine, exc_info=True)
    return True


def _sdcpp_build_exists() -> bool:
    """Whether stable-diffusion.cpp's release page has a build for this computer."""
    system, machine = platform.system(), platform.machine().lower()
    if system == "Darwin":
        # Darwin 25 is macOS 26. The kernel's number, since macOS tells some older programs that 26 is "16".
        return machine == "arm64" and int(platform.release().split(".")[0] or 0) >= 25
    return system in ("Windows", "Linux") and machine in ("x86_64", "amd64")


def can_install(engine: str) -> tuple[bool, str]:
    """Whether the app can install this engine on this computer, and what to tell the user: how, or why not."""
    facts = ENGINES[engine]
    if facts.installable and engine == "sdcpp" and not _sdcpp_build_exists():
        return False, NO_BUILD
    return facts.installable, facts.action


def _gap(engine: str) -> dict[str, Any]:
    facts = ENGINES[engine]
    installable, action = can_install(engine)
    return {
        "engine": engine,
        "name": facts.name,
        "installable": installable,
        "noBuild": action == NO_BUILD,
        "downloadGb": facts.download_gb,
        "message": f"It needs the {facts.name} engine, which is not installed. {action}",
    }


def missing_engine(variant: dict[str, Any]) -> dict[str, Any] | None:
    """What this row lacks to run (``engine``, ``name``, ``installable``, ``noBuild``, ``downloadGb``, ``message``),
    or None."""
    engine = engine_of(variant)
    return _gap(engine) if engine is not None and not installed(engine) else None


def mark_missing_engines(families: list[dict[str, Any]], missing: Any = None) -> list[dict[str, Any]]:
    """Set ``engineMissing`` (see ``missing_engine``, None when nothing is) on every row of these payload families and
    return them. Each engine is looked up once. ``missing`` names the absent engines instead of looking them up."""
    known: dict[str, bool] = {} if missing is None else {name: name not in missing for name in ENGINES}
    for family in families:
        for variant in family.get("variants") or []:
            engine = engine_of(variant)
            if engine is not None and engine not in known:
                known[engine] = installed(engine)
            variant["engineMissing"] = _gap(engine) if engine is not None and not known[engine] else None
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
