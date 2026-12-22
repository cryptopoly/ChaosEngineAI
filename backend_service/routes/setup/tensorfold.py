"""TensorFold install and status endpoints.

The install of the Python engine runs ``scripts/install-tensorfold.sh`` as a
background job, see ``_script_install_job``.

The POST body may name optional extras (``{"extras": ["vision"]}``): image
input and structured output. The installer adds them to the existing install
instead of replacing it, and records them on the version file.

``/api/setup/tensorfold-status`` is a lightweight probe (version file + venv
files, no subprocess). The launch settings use it to decide between the
TensorFold toggle and its install button.
"""

from __future__ import annotations

import platform
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend_service.inference._tensorfold import OPTIONAL_EXTRAS, read_install_extras
from backend_service.routes.setup._script_install_job import ScriptInstallJob, read_version_file, run_install_script

router = APIRouter()

_CHAOSENGINE_BIN_DIR = Path.home() / ".chaosengine" / "bin"
_TENSORFOLD_VENV_DIR = Path.home() / ".chaosengine" / "tensorfold-venv"
_TENSORFOLD_VERSION_FILE = _CHAOSENGINE_BIN_DIR / "tensorfold.version"
_INSTALL_SCRIPT = Path(__file__).parents[3] / "scripts" / "install-tensorfold.sh"


@dataclass
class _TensorfoldJobState(ScriptInstallJob):
    JOB_ID = "tensorfold-install"
    ENGINE = "TensorFold"

    extras: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "extras": list(self.extras)}


_JOB = _TensorfoldJobState()
_JOB_LOCK = threading.Lock()


def _is_installed() -> bool:
    python = _TENSORFOLD_VENV_DIR / "bin" / "python"
    script = _TENSORFOLD_VENV_DIR / "bin" / "tensorfold"
    return _TENSORFOLD_VERSION_FILE.exists() and python.exists() and script.exists()


def _apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _use_native_status() -> bool:
    """Native 1.x status everywhere, except a Mac that has only the old Python install."""
    if not _apple_silicon():
        return True
    from backend_service.inference import _tensorfold_native as native

    return native.find_binary() is not None or not _is_installed()


def _job_worker(extras: list[str]) -> None:
    run_install_script(
        _JOB, _INSTALL_SCRIPT, _TENSORFOLD_VENV_DIR, _TENSORFOLD_VERSION_FILE,
        env={"TENSORFOLD_EXTRAS": ",".join(extras)} if extras else None, on_installed=_refresh_capabilities,
    )


def _refresh_capabilities() -> None:
    """Make the running backend see the fresh install without a full re-probe."""
    try:
        from backend_service.inference.capabilities import refresh_install_detection

        refresh_install_detection()
    except Exception:  # noqa: BLE001 - best effort; the next probe picks it up
        pass


@router.get("/api/setup/tensorfold-status")
def tensorfold_status() -> dict[str, Any]:
    """Lightweight probe: is TensorFold installed, and can this machine run it?"""
    if _use_native_status():
        from backend_service.routes.setup.tensorfold_native import native_status

        state = native_status()
        return {
            "installed": state["installed"],
            "version": state["version"],
            "installedAt": None,
            "ref": None,
            "venvPath": state["binary"],
            # On a Mac the binary carries image input and grammar itself.
            "extras": ["vision", "grammar"] if _apple_silicon() and state["installed"] else [],
            "supported": state["gate"]["offered"],
            "engine": "native",
            "gate": state["gate"],
            "families": state["families"],
        }
    installed = _is_installed()
    version, installed_at, ref = read_version_file(_TENSORFOLD_VERSION_FILE)
    return {
        "installed": installed,
        "version": version if installed else None,
        "installedAt": installed_at if installed else None,
        "ref": ref if installed else None,
        "venvPath": str(_TENSORFOLD_VENV_DIR) if installed else None,
        # Optional extras on this install ("vision", "grammar").
        "extras": list(read_install_extras(_TENSORFOLD_VERSION_FILE)) if installed else [],
        # The Mac engine needs Apple Silicon; the UI hides the whole
        # affordance elsewhere, this lets a caller explain why.
        "supported": _apple_silicon(),
    }


class InstallTensorfoldRequest(BaseModel):
    # Optional extras to add: any of ``OPTIONAL_EXTRAS``. Empty = the base install.
    extras: list[str] = Field(default_factory=list)
    # Mac only: install the older Python engine (0.6.6) instead of the native binary.
    legacy: bool = False


@router.post("/api/setup/install-tensorfold")
def start_tensorfold_install(body: InstallTensorfoldRequest | None = None) -> dict[str, Any]:
    """Start the TensorFold install job. Returns immediately; poll the status endpoint."""
    # Every platform installs the native 1.x binary (no venv, no bash). Only a
    # Mac can ask for the older Python install (``legacy``), which three model
    # families the native binary does not serve still need.
    if not (body is not None and body.legacy and _apple_silicon()):
        from backend_service.routes.setup.tensorfold_native import start_install

        return start_install()
    extras = [extra for extra in OPTIONAL_EXTRAS if body is not None and extra in body.extras]
    unknown = sorted(set(body.extras) - set(OPTIONAL_EXTRAS)) if body is not None else []
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown TensorFold extra(s): {', '.join(unknown)}. Known: {', '.join(OPTIONAL_EXTRAS)}.",
        )
    return _JOB.start(_JOB_LOCK, _TENSORFOLD_VENV_DIR, _job_worker, extras, extras=extras)


@router.get("/api/setup/install-tensorfold/status")
def tensorfold_install_status() -> dict[str, Any]:
    """Poll the running install job."""
    if _JOB.started_at:
        return _JOB.to_dict()
    from backend_service.routes.setup.tensorfold_native import job_state

    return job_state()
