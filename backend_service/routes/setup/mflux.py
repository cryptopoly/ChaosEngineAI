"""mflux install and status endpoints.

The install runs ``scripts/install-mflux.sh`` as a background job, see ``_script_install_job``.

``/api/setup/mflux-status`` is a lightweight probe (version file + venv files,
no subprocess); Image Studio uses it to decide between the model and its
install button.
"""

from __future__ import annotations

import platform
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from backend_service.image_runtime.mflux_engine import (
    MFLUX_REQUIRED_VERSION,
    MFLUX_VENV_DIR,
    MFLUX_VERSION_FILE,
    is_installed,
    mflux_version_is_outdated,
    supported_repos,
)
from backend_service.routes.setup._script_install_job import ScriptInstallJob, read_version_file, run_install_script

router = APIRouter()

_INSTALL_SCRIPT = Path(__file__).parents[3] / "scripts" / "install-mflux.sh"


class _MfluxJobState(ScriptInstallJob):
    JOB_ID = "mflux-install"
    ENGINE = "mflux"


_JOB = _MfluxJobState()
_JOB_LOCK = threading.Lock()


def _apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _job_worker() -> None:
    run_install_script(_JOB, _INSTALL_SCRIPT, MFLUX_VENV_DIR, MFLUX_VERSION_FILE)


@router.get("/api/setup/mflux-status")
def mflux_status() -> dict[str, Any]:
    """Lightweight probe: is mflux installed, and can this machine run it?"""
    installed = is_installed()
    version, installed_at, pinned = read_version_file(MFLUX_VERSION_FILE)
    return {
        "installed": installed,
        "version": version if installed else None,
        "installedAt": installed_at if installed else None,
        "pinned": pinned if installed else None,
        # An install older than the release the app expects lacks newer
        # models; the Image Studio offers to update it.
        "requiredVersion": MFLUX_REQUIRED_VERSION,
        "outdated": installed and mflux_version_is_outdated(version),
        "venvPath": str(MFLUX_VENV_DIR) if installed else None,
        "supported": _apple_silicon(),
        # Catalog repos the engine can run (checkpoints it has a command for).
        "repos": sorted(supported_repos()),
    }


@router.post("/api/setup/install-mflux")
def start_mflux_install() -> dict[str, Any]:
    """Start the mflux install job. Returns immediately; poll the status endpoint."""
    return _JOB.start(_JOB_LOCK, MFLUX_VENV_DIR, _job_worker)


@router.get("/api/setup/install-mflux/status")
def mflux_install_status() -> dict[str, Any]:
    """Poll the running install job."""
    return _JOB.to_dict()
