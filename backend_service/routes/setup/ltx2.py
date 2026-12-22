"""LTX-2.3 MLX engine (ltx-2-mlx) install and status endpoints.

The install runs ``scripts/install-ltx2-mlx.sh`` as a background job, see ``_script_install_job``.

``/api/setup/ltx2-status`` is a lightweight probe (version file + venv files,
no subprocess); Video Studio uses it to decide between the model and its
install button.
"""

from __future__ import annotations

import platform
import sys
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from backend_service.ltx2_mlx_runtime import (
    LTX2_VENV_DIR,
    LTX2_VERSION_FILE,
    SUPPORTED_REPOS,
    is_installed,
)
from backend_service.routes.setup._script_install_job import ScriptInstallJob, read_version_file, run_install_script

router = APIRouter()

_INSTALL_SCRIPT = Path(__file__).parents[3] / "scripts" / "install-ltx2-mlx.sh"


class _Ltx2JobState(ScriptInstallJob):
    JOB_ID = "ltx2-install"
    ENGINE = "ltx-2-mlx"


_JOB = _Ltx2JobState()
_JOB_LOCK = threading.Lock()


def _apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _job_worker() -> None:
    run_install_script(_JOB, _INSTALL_SCRIPT, LTX2_VENV_DIR, LTX2_VERSION_FILE)


@router.get("/api/setup/ltx2-status")
def ltx2_status() -> dict[str, Any]:
    """Lightweight probe: is the LTX-2.3 MLX engine installed, and can this machine run it?"""
    installed = is_installed()
    version, installed_at, pinned = read_version_file(LTX2_VERSION_FILE)
    return {
        "installed": installed,
        "version": version if installed else None,
        "installedAt": installed_at if installed else None,
        "pinned": pinned if installed else None,
        "venvPath": str(LTX2_VENV_DIR) if installed else None,
        "supported": _apple_silicon(),
        # Catalog repos the engine can run.
        "repos": sorted(SUPPORTED_REPOS),
    }


@router.post("/api/setup/install-ltx2")
def start_ltx2_install() -> dict[str, Any]:
    """Start the ltx-2-mlx install job. Returns immediately; poll the status endpoint."""
    return _JOB.start(_JOB_LOCK, LTX2_VENV_DIR, _job_worker)


@router.get("/api/setup/install-ltx2/status")
def ltx2_install_status() -> dict[str, Any]:
    """Poll the running install job."""
    return _JOB.to_dict()
