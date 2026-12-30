"""Install vLLM into its own environment on native Linux (the WSL bridge's counterpart, ``vllm_wsl.py``).

One background job: POST starts it, GET polls it, and a second POST while it runs returns the running job. Steps:

  1. **preflight**: an NVIDIA GPU that answers, a supported Python, what the venv and Triton need, free disk.
  2. **venv**: ``python -m venv ~/.chaosengine/vllm-venv`` (an existing one is updated in place; one whose
     install stopped part-way starts over).
  3. **pip-upgrade**: pip itself.
  4. **pip-vllm**: the pinned vLLM with the torch and the rest it was tested with; pip's output is streamed.
  5. **verify**: imports vLLM's server in the venv, checks that its torch sees the GPU, then writes the marker
     that makes the install count.

``GET /api/setup/vllm-status`` says what is installed, including a vLLM an earlier version of the app put into the
shared packages folder. That one is only reported: nothing of it is deleted.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend_service import vllm_venv
from backend_service.i18n import localized_detail

router = APIRouter()

_PHASES: dict[str, str] = {
    "preflight": "Check GPU, Python and disk",
    "venv": "Create vLLM's environment",
    "pip-upgrade": "Upgrade pip",
    "pip-vllm": f"Install vLLM {vllm_venv.VLLM_VERSION}",
    "verify": "Verify vLLM and its GPU access",
}
# The finished environment plus pip's downloads and temporary files while it is built.
_MIN_FREE_GB = 25.0
_OUTPUT_LINES = 200


@dataclass
class _VllmJobState:
    id: str = ""
    phase: str = "idle"  # idle | preflight | installing | done | error
    message: str = ""
    package_current: str | None = None
    package_index: int = 0
    percent: float = 0.0
    target_dir: str | None = None
    error: str | None = None
    started_at: float = 0.0
    finished_at: float = 0.0
    attempts: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "phase": self.phase,
            "message": self.message,
            "packageCurrent": self.package_current,
            "packageIndex": self.package_index,
            "packageTotal": len(_PHASES),
            "percent": round(self.percent, 1),
            "targetDir": self.target_dir,
            "error": self.error,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "attempts": [dict(attempt) for attempt in self.attempts],
            "done": self.done,
        }


_JOB = _VllmJobState()
_LOCK = threading.Lock()


def _begin(phase: str) -> dict[str, Any]:
    """Move the job to ``phase`` and return its output row, which fills while the step runs."""
    index = list(_PHASES).index(phase)
    label = _PHASES[phase]
    _JOB.package_index = index
    _JOB.percent = index / len(_PHASES) * 100.0
    _JOB.package_current = label
    _JOB.message = f"Running: {label}"
    row = {"phase": phase, "package": label, "ok": True, "output": ""}
    _JOB.attempts.append(row)
    return row


def _run(row: dict[str, Any], command: list[str]) -> str:
    """Run one command, streaming its output into ``row``; raises ``RuntimeError`` when it fails."""
    process = subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", env=vllm_venv.install_env(),
    )
    lines: list[str] = []
    for line in process.stdout or []:
        lines.append(line.rstrip())
        del lines[:-_OUTPUT_LINES]
        row["output"] = "\n".join(lines)[-8000:]
    if process.wait() != 0:
        raise RuntimeError(f"{_PHASES[row['phase']]} failed. See the output above.")
    return "\n".join(lines)


def _preflight(row: dict[str, Any]) -> str:
    """Check the host; returns the Python the venv is built from."""
    reason = vllm_venv.unsupported_reason()
    if reason:
        raise RuntimeError(reason)
    try:
        smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15, check=False)
        listed, gpu_ok = (smi.stdout + smi.stderr).strip(), smi.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        listed, gpu_ok = str(exc), False
    row["output"] = listed
    if not gpu_ok:
        from backend_service.helpers.gpu import DRIVER_RESTART, nvidia_driver_needs_restart

        if nvidia_driver_needs_restart():
            raise RuntimeError(DRIVER_RESTART)
        raise RuntimeError("The NVIDIA driver is not answering (nvidia-smi failed), so vLLM could not use the GPU.")
    if not vllm_venv.MIN_PYTHON <= sys.version_info[:2] <= vllm_venv.MAX_PYTHON:
        low, high = (".".join(map(str, v)) for v in (vllm_venv.MIN_PYTHON, vllm_venv.MAX_PYTHON))
        raise RuntimeError(
            f"vLLM needs Python {low} to {high}; the backend runs on {sys.version_info[0]}.{sys.version_info[1]}."
        )
    root = vllm_venv.venv_dir().parent
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / 1e9
    row["output"] += f"\n{free_gb:.0f} GB free in {root}"
    if free_gb < _MIN_FREE_GB:
        raise RuntimeError(f"Only {free_gb:.0f} GB free in {root}; installing vLLM needs about {_MIN_FREE_GB:.0f} GB.")

    from backend_service.voice_env import _base_python

    python = _base_python()
    missing = vllm_venv.missing_prerequisites(python)
    row["output"] += f"\nPython: {python}\nMissing: {', '.join(missing) or 'nothing'}"
    if missing:
        raise RuntimeError(vllm_venv.missing_prerequisites_message(missing))
    return python


def _verified_versions(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        try:
            found = json.loads(line)
        except ValueError:
            continue
        if isinstance(found, dict) and found.get("vllm"):
            return found
    raise RuntimeError("The vLLM check printed no versions.")


def _install() -> None:
    python = _preflight(_begin("preflight"))

    row = _begin("venv")
    for name in ("tmp", "cache"):
        (vllm_venv.work_dir() / name).mkdir(parents=True, exist_ok=True)
    venv_python = str(vllm_venv.venv_python())
    # An install that stopped part-way starts over, from its kept downloads; any other environment is updated in place.
    clear = ["--clear"] if vllm_venv.left_unfinished() else []
    _run(row, [python, "-m", "venv", *clear, str(vllm_venv.venv_dir())])
    row["output"] = row["output"] or str(vllm_venv.venv_dir())

    _run(_begin("pip-upgrade"), [venv_python, "-m", "pip", "install", "--upgrade", "pip"])

    row = _begin("pip-vllm")
    _JOB.message = f"Installing vLLM {vllm_venv.VLLM_VERSION}: several GB, so this can take a while."
    vllm_venv.mark_unfinished()
    _run(row, vllm_venv.install_command())

    versions = _verified_versions(_run(_begin("verify"), [venv_python, "-I", "-c", vllm_venv.VERIFY_CODE]))
    vllm_venv.write_marker(versions)
    shutil.rmtree(vllm_venv.work_dir(), ignore_errors=True)
    _JOB.message = f"vLLM {versions['vllm']} is ready (torch {versions.get('torch')})."


def _job_worker(state: Any) -> None:
    try:
        _install()
        _JOB.phase, _JOB.percent = "done", 100.0
    except Exception as exc:  # noqa: BLE001 - shown to the user with the step's output
        if _JOB.attempts:
            _JOB.attempts[-1]["ok"] = False
        _JOB.phase, _JOB.error, _JOB.message = "error", str(exc), str(exc)
    if state is not None:
        try:
            # Before ``done``, so the poll that sees the end also sees vLLM as installed.
            state.runtime.refresh_capabilities(force=True)
        except Exception:  # noqa: BLE001 - a failed re-probe must not break the job
            pass
    _JOB.finished_at = time.time()
    _JOB.done = True


def _refuse(request: Request, status: int, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail=localized_detail(request, message))


def _serving_from_venv(state: Any) -> bool:
    from backend_service.inference.vllm_venv_engine import VllmVenvEngine

    runtime = getattr(state, "runtime", None)
    engines = [getattr(runtime, "engine", None), *(e for e, _info in (getattr(runtime, "_warm_pool", None) or {}).values())]
    return any(isinstance(engine, VllmVenvEngine) and engine.process_pid() for engine in engines)


@router.post("/api/setup/install-vllm")
def start_install_vllm(request: Request) -> dict[str, Any]:
    """Start the vLLM install (or join the running one). Returns at once; poll the status route."""
    reason = vllm_venv.unsupported_reason()
    if reason:
        raise _refuse(request, 400, reason)
    state = getattr(request.app.state, "chaosengine", None)
    if _serving_from_venv(state):
        raise _refuse(request, 409, "A model is loaded with vLLM. Unload it first, then start the install.")
    with _LOCK:
        if _JOB.phase in {"preflight", "installing"}:
            return _JOB.to_dict()
        _JOB.__init__()  # type: ignore[misc]
        _JOB.id = f"vllm-{int(time.time() * 1000)}"
        _JOB.phase = "installing"
        _JOB.message = "Starting the vLLM install..."
        _JOB.target_dir = str(vllm_venv.venv_dir())
        _JOB.started_at = time.time()
        threading.Thread(target=_job_worker, args=(state,), name="chaosengine-vllm-install", daemon=True).start()
    return _JOB.to_dict()


@router.get("/api/setup/install-vllm/status")
def vllm_install_status() -> dict[str, Any]:
    """The newest install job; ``phase="idle"`` before any was started in this backend session."""
    return _JOB.to_dict()


@router.get("/api/setup/vllm-status")
def vllm_status() -> dict[str, Any]:
    """What vLLM this Linux host has: its own environment, and any copy left in the shared packages folder."""
    marker = vllm_venv.read_marker() or {}
    version = vllm_venv.installed_version()
    reason = vllm_venv.unsupported_reason()
    return {
        "supported": reason is None,
        "reason": reason,
        "installed": version is not None,
        "version": version,
        "torchVersion": marker.get("torch") if version else None,
        "pinnedVersion": vllm_venv.VLLM_VERSION,
        "updateAvailable": version is not None and version != vllm_venv.VLLM_VERSION,
        "venvPath": str(vllm_venv.venv_dir()),
        "sharedInstall": vllm_venv.shared_install(),
    }
