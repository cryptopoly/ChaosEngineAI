"""The ACE Music pack: its own program and Python environment, the job that installs them, and the model files it needs.

ACE Music V1 Flash does not run in the music venv. Its makers publish one program (``acemusic``, Apache-2.0) that
holds the HTTP service and starts the model processes, and ``acemusic setup`` builds the Python environment those
need from the release's own lock file: vLLM and PyTorch on an NVIDIA GPU, MLX on Apple Silicon. The install job
downloads the pinned release archive for this platform, checks it against the sha256 pinned here, unpacks it and
runs that setup with every folder pointed inside ``~/.chaosengine/ace-music`` (``CHAOSENGINE_ACEMUSIC_DIR``), so
nothing lands in the user's own config or data folders. The weights are a normal model download at the pinned
Hugging Face revision; ``model_folders`` says which of the repository's folders this computer loads.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from backend_service import music_env
from backend_service.helpers.pack_install_job import PackInstallJob

PACK_DIR = Path(os.environ.get("CHAOSENGINE_ACEMUSIC_DIR") or Path.home() / ".chaosengine" / "ace-music")
VERSION = "0.3.2"
RELEASE_URL = f"https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/v{VERSION}"
# (system, machine) -> (archive, sha256 published beside it, checked by download for Linux on 2026-12-14).
ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ("Linux", "x86_64"): (
        "acemusic-linux-x86_64.tar.gz", "7d6b237f8deed6f32804f02652492567bae4bafd5c1d1ea9d03cf8726e9080ce"),
    ("Windows", "x86_64"): (
        "acemusic-windows-amd64.zip", "c476960e47935408309f48ba114c11283d430b8120856990b6b7d4a9c5c31154"),
    ("Darwin", "arm64"): (
        "acemusic-darwin-arm64.tar.gz", "7a6e8156911ef95fe5fb66a4d0d2a1c4b1b073caad935a5873495be19fd15595"),
}
ENGINE_VERSION = f"acemusic {VERSION}"
_SCHEMA = 1
_MIN_FREE_GB = {"cuda": 20.0, "mlx": 5.0}

# The language model's weight folder for a card of at least this many GB; the first match wins. The makers' own
# table (docs, v0.1.2) picks 16-bit from 24 GB, 8-bit from 10 GB and 4-bit below; FP8 on an 8 GB RTX 40 card is
# left out, since they say nothing yet checks that the installed vLLM runs it.
_CUDA_LM = ((21.0, "lm", "bf16"), (9.0, "lm-int8", "int8"), (0.0, "lm-int4", "int4"))
_MLX_LM = ("lm-mlx-4bit", "int4")


def _platform_key() -> tuple[str, str]:
    machine = platform.machine().lower()
    return platform.system(), {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)


def lane() -> str:
    """``mlx`` or ``cuda`` where the music lane exists and a program is published for it, else ``unsupported``."""
    return music_env.lane() if _platform_key() in ASSETS else "unsupported"


def lane_unavailable_reason() -> str | None:
    return None if lane() != "unsupported" else music_env.UNSUPPORTED_PLATFORM_REASON


def lane_unavailable_code() -> str | None:
    return None if lane() != "unsupported" else music_env.UNSUPPORTED_PLATFORM_CODE


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def _vram_gb() -> float:
    from backend_service.helpers.hardware_class import host_hardware_class

    return float(host_hardware_class().usable_gb or 0.0)


def language_model() -> tuple[str, str]:
    """``(folder, precision)`` of the language model this computer loads."""
    if lane() == "mlx":
        return _MLX_LM
    vram = _vram_gb()
    return next((folder, precision) for least, folder, precision in _CUDA_LM if vram >= least)


def model_folders() -> list[str]:
    """The repository folders this computer loads. Only MLX uses the published draft model as it is."""
    folders = [language_model()[0], "dit", "decoder"]
    return folders + ["drafter"] if lane() == "mlx" else folders


def download_patterns() -> list[str]:
    return [f"{folder}/*" for folder in model_folders()] + ["LICENSE", "README.md"]


def models_dir(variant: dict[str, Any]) -> Path | None:
    """The downloaded snapshot at the pinned revision when every folder holds weights, else ``None``."""
    snapshot = music_env.hf_snapshot(str(variant["repo"]), str(variant["revision"]))
    if snapshot is None or not all(music_env.has_weights(snapshot / folder) for folder in model_folders()):
        return None
    return snapshot


# ---------------------------------------------------------------------------
# Layout and environment
# ---------------------------------------------------------------------------

def program() -> Path:
    return PACK_DIR / "program" / VERSION / ("acemusic.exe" if os.name == "nt" else "acemusic")


def songs_dir() -> Path:
    """Where the service keeps its own copy of a song while it is made; the app moves the result to the library."""
    return PACK_DIR / "songs"


def service_env() -> dict[str, str]:
    """Environment for the program: its folders inside the pack, no update check, no usage reports, no token."""
    from backend_service.inference._utils import _isolated_child_env

    env = _isolated_child_env({
        "PYTHONUNBUFFERED": "1",
        "ACEMUSIC_RUNTIME_DIR": str(PACK_DIR / "runtime"),
        "XDG_DATA_HOME": str(PACK_DIR / "data"),
        "XDG_CONFIG_HOME": str(PACK_DIR / "config"),
        "XDG_CACHE_HOME": str(PACK_DIR / "cache"),
        "UV_CACHE_DIR": str(PACK_DIR / "uv-cache"),
        "UV_PYTHON_INSTALL_DIR": str(PACK_DIR / "python"),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
    })
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "ACEMUSIC_HOST", "ACEMUSIC_PYTHON"):
        env.pop(name, None)
    return env


def write_settings() -> None:
    """The program's own settings file: never look for updates (the version is pinned here)."""
    path = PACK_DIR / "config" / "acemusic" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"check_updates": False, "onboarded": True}, indent=2), encoding="utf-8")


def _marker_path() -> Path:
    return PACK_DIR / "pack.json"


def read_marker() -> dict[str, Any] | None:
    try:
        data = json.loads(_marker_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_installed() -> bool:
    marker = read_marker()
    return bool(
        marker
        and marker.get("schema") == _SCHEMA
        and marker.get("version") == VERSION
        and marker.get("lane") == lane()
        and marker.get("dir") == str(PACK_DIR)
        and program().is_file()
    )


# ---------------------------------------------------------------------------
# Install job
# ---------------------------------------------------------------------------

class _Job(PackInstallJob):
    PHASES = {
        "preflight": "Checking this machine",
        "downloading": "Downloading ACE Music",
        "installing": "Installing its packages",
        "verifying": "Checking the install",
    }

    def end(self, process: subprocess.Popen) -> None:
        from backend_service.music_acemusic_client import kill_tree

        kill_tree(process)


_JOB = _Job()
_JOB_LOCK = threading.Lock()


def job_status() -> dict[str, Any]:
    return _JOB.to_dict()


def start_install() -> dict[str, Any]:
    with _JOB_LOCK:
        if not _JOB.running:
            _JOB.start(_run_install)
        return _JOB.to_dict()


def cancel_install() -> dict[str, Any]:
    return _JOB.stop()


def _set_phase(name: str) -> None:
    _JOB.check_cancel()
    _JOB.enter(name)


def _run(command: list[str]) -> str:
    return _JOB.run(command, service_env(), f"acemusic {command[1]}", stdin=subprocess.DEVNULL, cwd=str(PACK_DIR))


def _install_program() -> None:
    """Download, check and unpack the pinned program; kept when it is already there."""
    from backend_service.routes.setup.tensorfold_native import _download, safe_extract, sha256_file

    target = program()
    if target.is_file():
        return
    archive_name, wanted = ASSETS[_platform_key()]

    def progress(share: float) -> None:
        _JOB.check_cancel()
        _JOB.percent = (1 + min(1.0, share)) / len(_JOB.PHASES) * 100

    with tempfile.TemporaryDirectory(prefix="chaosengine-acemusic-") as work:
        archive = Path(work) / archive_name
        _download(f"{RELEASE_URL}/{archive_name}", archive, progress)
        digest = sha256_file(archive)
        if digest != wanted:
            raise RuntimeError(
                f"The ACE Music download does not match its pinned checksum (got {digest[:12]}…); nothing was installed.")
        unpacked = Path(work) / "unpacked"
        safe_extract(archive, unpacked)
        found = next((p for p in unpacked.rglob(target.name) if p.is_file()), None)
        if found is None:
            raise RuntimeError(f"The ACE Music archive has no {target.name}; nothing was installed.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found, target)
        if os.name != "nt":
            target.chmod(0o755)


def _run_install() -> None:
    with _JOB.steps():
        reason = lane_unavailable_reason()
        if reason:
            raise RuntimeError(reason)
        PACK_DIR.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(PACK_DIR).free / 1e9
        need_gb = _MIN_FREE_GB[lane()]
        if not is_installed() and free_gb < need_gb:
            raise RuntimeError(f"Only {free_gb:.1f} GB free; the ACE Music pack needs about {need_gb:.0f} GB.")
        write_settings()

        _set_phase("downloading")
        _install_program()

        _set_phase("installing")
        _run([str(program()), "setup", "--json"])

        _set_phase("verifying")
        version = _run([str(program()), "--version"]).strip()
        if VERSION not in version:
            raise RuntimeError(f"The installed program reports {version!r}, not {VERSION}.")
        shutil.rmtree(PACK_DIR / "uv-cache", ignore_errors=True)  # wheels already linked into the environment
        _marker_path().write_text(json.dumps({
            "schema": _SCHEMA, "version": VERSION, "lane": lane(), "dir": str(PACK_DIR),
            "installedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }), encoding="utf-8")
        _JOB.finish("ACE Music pack installed.")
