"""An install script as a background job: the state its routes answer with, and the run that fills it.

mflux, LTX-2.3 MLX, MTPLX and TensorFold for Python each install through a ``scripts/install-*.sh``. Their route modules
keep what is their own (the job record, the folders, the routes); what is the same for all four stands here. POST starts
a thread and answers at once, GET polls, and a POST while the job runs answers with the running state.

The script prints ``PHASE:<name>`` where a phase starts and ``FAIL:<reason>`` when it gives up:
  idle -> preflight -> creating-venv -> installing -> verifying -> done | error
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from backend_service.helpers.addon_python import installer_env, python_is_gone


@dataclass
class ScriptInstallJob:
    """The install of one engine that runs or ran last. Each engine has a subclass with its own names."""

    JOB_ID: ClassVar[str]
    ENGINE: ClassVar[str]  # as the user reads it

    phase: str = "idle"
    message: str = ""
    package_current: str | None = None
    package_index: int = 0
    package_total: int = 4
    percent: float = 0.0
    target_dir: str | None = None
    error: str | None = None
    started_at: float = 0.0
    finished_at: float = 0.0
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        phase = self.phase  # read first: the run sets it last, when all the rest is there
        return {
            "id": self.JOB_ID,
            "phase": phase,
            "message": self.message,
            "packageCurrent": self.package_current,
            "packageIndex": self.package_index,
            "packageTotal": self.package_total,
            "percent": round(self.percent, 1),
            "targetDir": self.target_dir,
            "error": self.error,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "attempts": list(self.attempts),
            "done": phase in ("done", "error"),
        }

    def label(self, phase: str) -> str:
        return {
            "preflight": "Checking Python environment",
            "creating-venv": "Creating isolated venv",
            "installing": f"Installing {self.ENGINE}",
            "verifying": "Verifying install",
        }.get(phase, phase)

    def start(self, lock: threading.Lock, venv_dir: Path, worker: Callable[..., None], *args: Any, **fields: Any) -> dict[str, Any]:
        """Run ``worker(*args)`` in a thread, unless an install runs already; the state either way."""
        with lock:
            if self.phase in ("idle", "done", "error"):
                self.__init__(  # type: ignore[misc]
                    phase="preflight", package_current=self.label("preflight"), target_dir=str(venv_dir), started_at=time.time(), **fields)
                threading.Thread(target=worker, args=args, daemon=True).start()
        return self.to_dict()


def read_version_file(path: Path) -> tuple[str | None, str | None, str | None]:
    """(version, installed at, pinned release) as the script wrote them, or Nones."""
    try:
        lines = [line.strip() or None for line in path.read_text(encoding="utf-8").splitlines()]
    except OSError:
        return None, None, None
    version, installed_at, pinned = [*lines, None, None, None][:3]
    return version, installed_at, pinned


def python_gone_reason(engine: str, venv_dir: Path) -> str | None:
    """Why an install that is still on disk no longer counts: an app update took the Python it was made with."""
    if not python_is_gone(venv_dir):
        return None
    return f"{engine} no longer works: the Python it was installed with is gone. Install it again from the launch settings."


def _look_for_the_engine() -> None:
    """MTPLX and TensorFold are chosen from capabilities the backend keeps for minutes: read them anew."""
    try:
        from backend_service.inference.capabilities import refresh_install_detection

        refresh_install_detection()
    except Exception:  # noqa: BLE001 - best effort; the next probe picks it up
        pass


def run_install_script(
    job: ScriptInstallJob, script: Path, venv_dir: Path, version_file: Path, env: dict[str, str] | None = None,
) -> None:
    """Run ``script`` to its end and keep ``job`` up to date with what it prints."""
    from backend_service.helpers.homebrew_path import with_homebrew_path
    from backend_service.inference._utils import _isolated_child_env

    output: list[str] = []  # of the phase that runs

    def push_attempt(ok: bool) -> None:
        job.attempts.append({
            "phase": job.phase,
            "package": job.label(job.phase),
            "ok": ok,
            "output": "\n".join(output)[-8000:],
        })
        output.clear()

    def next_phase(name: str) -> None:
        if job.package_index:
            push_attempt(ok=True)
        job.package_index += 1
        job.phase = name
        job.package_current = job.label(name)
        job.percent = (job.package_index - 1) / job.package_total * 100

    try:
        # The packaged app exports PYTHONHOME / PYTHONPATH / DYLD_* for its own runtime; the script builds a venv and
        # must not see them.
        process = subprocess.Popen(
            ["bash", str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=with_homebrew_path(_isolated_child_env(installer_env() | (env or {}))),
        )
        for line in process.stdout:  # type: ignore[union-attr]
            line = line.rstrip("\n")
            if line.startswith("PHASE:"):
                next_phase(line.removeprefix("PHASE:").strip())
                continue
            if line.startswith("FAIL:"):
                job.error = line.removeprefix("FAIL:").strip() or "Install failed"
            output.append(line)
            del output[:-400]
        if process.wait() != 0 or job.error:
            raise RuntimeError(job.error or f"{script.name} exited with code {process.returncode}")
        push_attempt(ok=True)
        _look_for_the_engine()
        job.percent = 100.0
        job.message = f"{job.ENGINE} {read_version_file(version_file)[0] or 'installed'} ready in {venv_dir}"
        outcome = "done"
    except Exception as exc:  # noqa: BLE001 - shown to the user with the output
        push_attempt(ok=False)
        job.error = str(exc)
        outcome = "error"
    job.finished_at = time.time()
    job.phase = outcome  # last: from here on the next install may have the record
