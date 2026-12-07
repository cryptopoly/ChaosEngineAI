"""Splash (Mac only): install and status endpoints (D0219).

A Python thread downloads the pinned release archive (``_splash.ARCHIVE_URL``),
checks it against the sha256 pinned in ``_splash.ARCHIVE_SHA256``, unpacks it
into ``~/.chaosengine/splash/<version>/`` and runs the engine's own
``device-check`` before it records the install. Nothing else is fetched: the
archive carries its own Python and packages.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from backend_service.inference import _splash
from backend_service.routes.setup.tensorfold_native import InstallError, _download, safe_extract, sha256_file

router = APIRouter()


class SplashEnabled(BaseModel):
    enabled: bool

_PHASES = ("preflight", "downloading", "verifying", "unpacking", "checking")


@dataclass
class _Job:
    phase: str = "idle"
    message: str = ""
    percent: float = 0.0
    error: str | None = None
    started_at: float = 0.0
    finished_at: float = 0.0
    done: bool = False
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        index = _PHASES.index(self.phase) + 1 if self.phase in _PHASES else 0
        return {
            "id": "splash-install",
            "phase": self.phase,
            "message": self.message,
            "packageCurrent": self.message or None,
            "packageIndex": index,
            "packageTotal": len(_PHASES),
            "percent": round(self.percent, 1),
            "targetDir": str(_splash.install_root()),
            "error": self.error,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "attempts": list(self.attempts),
            "done": self.done,
            "extras": [],
        }


_JOB = _Job()
_JOB_LOCK = threading.Lock()


def install_release(progress) -> Path:
    """Download, verify and unpack the pinned release; returns its folder."""
    final = _splash.release_dir()
    with tempfile.TemporaryDirectory(prefix="chaosengine-splash-") as work:
        archive = Path(work) / _splash.ARCHIVE
        progress("downloading", 0.0, f"Downloading Splash {_splash.VERSION}")
        _download(_splash.ARCHIVE_URL, archive, lambda pct: progress("downloading", pct, f"Downloading Splash {_splash.VERSION}"))
        progress("verifying", 0.0, "Checking the download")
        digest = sha256_file(archive)
        if digest != _splash.ARCHIVE_SHA256:
            raise InstallError(
                f"The Splash download does not match its pinned checksum (got {digest[:12]}…); nothing was installed."
            )
        progress("unpacking", 0.0, "Unpacking")
        staging = Path(work) / "unpacked"
        safe_extract(archive, staging)
        unpacked = staging / _splash.ARCHIVE_ROOT
        if not (unpacked / "engine" / "splash").is_file():
            raise InstallError("The Splash archive has no engine/splash; nothing was installed.")
        if final.exists():
            shutil.rmtree(final)
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(unpacked), str(final))
    _splash.write_install_record(version=_splash.VERSION, root=final, sha256=_splash.ARCHIVE_SHA256)
    return final


def _refresh_capabilities() -> None:
    try:
        from backend_service.inference.capabilities import refresh_install_detection

        refresh_install_detection()
    except Exception:  # noqa: BLE001 - best effort; the next probe picks it up
        pass


def _worker() -> None:
    job = _JOB

    def progress(phase: str, percent: float, message: str) -> None:
        job.phase, job.percent, job.message = phase, percent, message

    try:
        if not _splash.platform_supported():
            raise InstallError("Splash runs only on Apple silicon Macs.")
        root = install_release(progress)
        progress("checking", 90.0, "Checking this Mac")
        refusal = _splash.device_check(root)
        job.attempts.append({"phase": "checking", "package": "device-check", "ok": refusal is None, "output": refusal or "ok"})
        if refusal:
            raise InstallError(refusal)
        job.phase, job.percent, job.done = "done", 100.0, True
        job.message = f"Splash {_splash.VERSION} ready at {root}"
        _refresh_capabilities()
    except InstallError as exc:
        job.phase, job.error, job.done = "error", str(exc), True
    except Exception as exc:  # noqa: BLE001 - a network or disk error becomes the job's message
        job.phase, job.error, job.done = "error", f"{type(exc).__name__}: {exc}", True
    finally:
        job.finished_at = time.time()


def start_install() -> dict[str, Any]:
    with _JOB_LOCK:
        if _JOB.phase not in ("idle", "done", "error"):
            return _JOB.to_dict()
        _JOB.__init__()  # type: ignore[misc]
        _JOB.phase = "preflight"
        _JOB.message = "Checking this machine"
        _JOB.started_at = time.time()
    threading.Thread(target=_worker, daemon=True).start()
    return _JOB.to_dict()


def splash_status() -> dict[str, Any]:
    root = _splash.find_release()
    record = _splash.read_install_record() or {}
    return {
        "platformSupported": _splash.platform_supported(),
        "installed": root is not None,
        "version": record.get("version") if root is not None else None,
        "enabled": _splash.enabled(),
        "pinnedVersion": _splash.VERSION,
        "path": str(root) if root is not None else None,
        "families": [family.name for family in _splash.FAMILIES],
    }


@router.get("/api/setup/splash-status")
def get_splash_status() -> dict[str, Any]:
    return splash_status()


@router.post("/api/setup/splash-enabled")
def post_splash_enabled(body: SplashEnabled) -> dict[str, Any]:
    _splash.set_enabled(body.enabled)
    return splash_status()


@router.post("/api/setup/install-splash")
def post_install_splash() -> dict[str, Any]:
    return start_install()


@router.get("/api/setup/install-splash/status")
def get_install_splash_status() -> dict[str, Any]:
    return _JOB.to_dict()
