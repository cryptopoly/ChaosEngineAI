"""MTPLX install and status endpoints.

The install runs ``scripts/install-mtplx.sh`` as a background job, see
``_script_install_job``.

The ``/api/setup/mtplx-status`` endpoint is a lightweight probe that checks
whether MTPLX is installed (version file + import smoke-test) without
triggering a full install. Used by RuntimeControls to decide whether to show
the MTPLX toggle or the install chip.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from backend_service.helpers.addon_python import python_gone_reason
from backend_service.routes.setup._script_install_job import ScriptInstallJob, read_version_file, run_install_script

router = APIRouter()

_CHAOSENGINE_BIN_DIR = Path.home() / ".chaosengine" / "bin"
_MTPLX_VENV_DIR = Path.home() / ".chaosengine" / "mtplx-venv"
_MTPLX_VERSION_FILE = _CHAOSENGINE_BIN_DIR / "mtplx.version"
_INSTALL_SCRIPT = Path(__file__).parents[3] / "scripts" / "install-mtplx.sh"


class _MtplxJobState(ScriptInstallJob):
    JOB_ID = "mtplx-install"
    ENGINE = "MTPLX"
    RUNS_CHAT = True


_JOB = _MtplxJobState()
_JOB_LOCK = threading.Lock()


def _is_installed() -> bool:
    python = _MTPLX_VENV_DIR / "bin" / "python"
    return _MTPLX_VERSION_FILE.exists() and python.exists()


def _job_worker() -> None:
    run_install_script(_JOB, _INSTALL_SCRIPT, _MTPLX_VENV_DIR, _MTPLX_VERSION_FILE)


def _detect_fan_control() -> dict[str, Any]:
    """Look for fan-control daemons MTPLX's ``--max`` burst can drive.

    MTPLX warns ``FAN CONTROL DID NOT TAKE EFFECT`` when ``--max`` runs
    without ThermalForge or TG Pro present, falling back to silent
    operation but losing the fan-boost that lets the GPU hold full
    clocks for longer. Surface this so the Setup tab can suggest the
    install rather than silently capping speedup.
    """
    import os as _os
    import shutil as _shutil

    thermalforge = _shutil.which("thermalforge") is not None or Path(
        "/Applications/ThermalForge.app"
    ).exists()
    tg_pro = Path("/Applications/TG Pro.app").exists() or Path(
        _os.path.expanduser("~/Applications/TG Pro.app")
    ).exists()
    return {
        "thermalforge": thermalforge,
        "tgPro": tg_pro,
        "anyAvailable": thermalforge or tg_pro,
        "recommendedAction": (
            None
            if thermalforge or tg_pro
            else "Install ThermalForge (free, MTPLX-recommended) to enable "
                 "fan boost during burst-mode generation: run "
                 "`~/.chaosengine/mtplx-venv/bin/mtplx max --install`. "
                 "Without it, --max requests succeed but the GPU thermally "
                 "throttles after a few seconds of sustained load."
        ),
    }


@router.get("/api/setup/mtplx-status")
def mtplx_status() -> dict[str, Any]:
    """Lightweight probe: is MTPLX installed and what version?"""
    installed = _is_installed()
    version, installed_at, _pinned = read_version_file(_MTPLX_VERSION_FILE)
    return {
        "installed": installed,
        "version": version,
        "installedAt": installed_at,
        "venvPath": str(_MTPLX_VENV_DIR) if installed else None,
        "reason": python_gone_reason("MTPLX", _MTPLX_VENV_DIR),
        # FU-MTPLX-thermal: surface fan-control availability so the UI
        # can prompt for ThermalForge install before the user hits the
        # silent-throttle ceiling on burst-mode runs.
        "fanControl": _detect_fan_control(),
    }


@router.post("/api/setup/install-mtplx")
def start_mtplx_install() -> dict[str, Any]:
    """Start the MTPLX install job. Returns immediately; poll status endpoint."""
    return _JOB.start(_JOB_LOCK, _MTPLX_VENV_DIR, _job_worker)


@router.get("/api/setup/install-mtplx/status")
def mtplx_install_status() -> dict[str, Any]:
    """Poll the running install job."""
    return _JOB.to_dict()
