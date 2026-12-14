"""vLLM's own environment on native Linux: where it lives, what it holds, and what a host needs to build it.

vLLM pins its own torch and pulls a newer huggingface-hub than the app uses, so in the shared extras folder it
replaced the GPU runtime's. It installs into ``~/.chaosengine/vllm-venv`` instead (the path the WSL bridge uses
inside WSL) and runs from there as a separate server (``inference/vllm_venv_engine.py``). The job that builds the
environment is ``routes/setup/vllm_venv.py``. Nothing here imports vLLM: an install counts once the job's check
passed and wrote the marker file.

Windows keeps the WSL bridge and its own pin (``routes/setup/vllm_wsl.py``); there is no vLLM for macOS.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# The release this lane was run on (RTX 4090, native Linux). Bump it with ``vllm_constraints.txt`` (the packages
# that run resolved to) after a real install, load, chat and unload.
VLLM_VERSION = "0.35.0"
CONSTRAINTS = Path(__file__).with_name("vllm_constraints.txt")
_CONSTRAINTS_PYTHON = (3, 12)
MIN_PYTHON, MAX_PYTHON = (3, 11), (3, 14)

_MARKER_NAME = "chaosengine-vllm.json"
_SCHEMA = 1

# Runs inside the venv (``-I``). The server module is imported too: ``import vllm`` alone is lazy and passes with
# half of the server's packages missing.
VERIFY_CODE = (
    "import json, sys, torch, vllm, vllm.entrypoints.cli.main, vllm.entrypoints.openai.api_server\n"
    "from importlib.metadata import version\n"
    "assert torch.cuda.is_available(), 'torch ' + torch.__version__ + ' sees no CUDA GPU'\n"
    "print(json.dumps({'vllm': version('vllm'), 'torch': torch.__version__, 'cuda': torch.version.cuda, "
    "'transformers': version('transformers'), 'huggingfaceHub': version('huggingface-hub'), "
    "'python': '.'.join(map(str, sys.version_info[:3]))}))\n"
)


def venv_dir() -> Path:
    return Path.home() / ".chaosengine" / "vllm-venv"


def venv_python() -> Path:
    return venv_dir() / "bin" / "python"


def work_dir() -> Path:
    """pip's temporary files and download cache while an install runs; removed once it is verified.

    Beside the venv because ``/tmp`` is often kept in memory on Linux and the wheels are several GB; kept after a
    failure so a retry does not download them again.
    """
    return Path.home() / ".chaosengine" / "vllm-install"


def unsupported_reason() -> str | None:
    """Why this host has no vLLM environment of its own, or ``None`` where Setup can build one."""
    if sys.platform != "linux":
        return "vLLM installs into its own environment on Linux only."
    if platform.machine().lower() not in ("x86_64", "amd64", "aarch64", "arm64"):
        return f"vLLM has no build for this processor ({platform.machine()})."
    from backend_service.helpers.gpu import nvidia_gpu_present

    if not nvidia_gpu_present():
        return "vLLM needs an NVIDIA GPU with its driver installed (nvidia-smi was not found)."
    return None


def read_marker() -> dict[str, Any] | None:
    try:
        data = json.loads((venv_dir() / _MARKER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("schema") == _SCHEMA else None


def write_marker(versions: dict[str, Any]) -> None:
    (venv_dir() / _MARKER_NAME).write_text(
        json.dumps({"schema": _SCHEMA, "installedAt": time.strftime("%Y-%m-%dT%H:%M:%S"), **versions}, indent=1),
        encoding="utf-8",
    )


def mark_unfinished() -> None:
    """From here until ``write_marker`` the environment is between two states and does not count as installed."""
    (venv_dir() / _MARKER_NAME).write_text(json.dumps({"schema": _SCHEMA, "unfinished": True}), encoding="utf-8")


def left_unfinished() -> bool:
    """Whether our last install stopped part-way. pip would take its half-written packages as already there."""
    return bool((read_marker() or {}).get("unfinished"))


def installed_version() -> str | None:
    """The vLLM in a finished install on this Linux host, read from files only; ``None`` when there is none."""
    if sys.platform != "linux":
        return None
    marker = read_marker()
    if marker is None or marker.get("unfinished") or not venv_python().exists():  # follows the link: a venv whose Python is gone cannot run
        return None
    return str(marker.get("vllm") or "") or None


def shared_install() -> dict[str, str] | None:
    """A vLLM that an earlier Setup put into the shared packages folder: its version and that folder."""
    if sys.platform != "linux":
        return None
    from backend_service.runtime_paths import extras_site_package_candidates

    for folder in extras_site_package_candidates():
        if not (folder / "vllm").is_dir():
            continue
        found = sorted(folder.glob("vllm-*.dist-info"))
        version = found[-1].name[len("vllm-"):-len(".dist-info")] if found else "unknown"
        return {"version": version, "path": str(folder)}
    return None


def missing_prerequisites(python: str) -> list[str]:
    """Debian and Ubuntu package names for what ``python`` lacks to build the venv and run every model.

    Hybrid models run Triton kernels, which compile a small C file on first use, so a compiler and ``Python.h``
    are needed although ``import vllm`` passes without them (the WSL bridge checks the same three).
    """
    missing: list[str] = []
    code = (
        "import importlib.util as u, os, sysconfig\n"
        "print(int(u.find_spec('ensurepip') is not None), "
        "int(os.path.isfile(os.path.join(sysconfig.get_paths()['include'], 'Python.h'))))"
    )
    try:
        probe = subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, timeout=30, check=False,
                               env=child_env())
        has_pip, has_header = (part == "1" for part in probe.stdout.split())
    except (OSError, subprocess.SubprocessError, ValueError):
        has_pip = has_header = False
    if not has_pip:
        missing.append("python3-venv")
    if not (os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")):
        missing.append("build-essential")
    if not has_header:
        missing.append("python3-dev")
    return missing


def missing_prerequisites_message(missing: list[str]) -> str:
    return (
        "This computer is missing system packages vLLM needs. Open a terminal and run:\n"
        f"    sudo apt update && sudo apt install -y {' '.join(missing)}\n"
        "then start the install again. (On a distribution other than Debian or Ubuntu, install the equivalent "
        "packages.)"
    )


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for anything run from the venv: none of the app's own package folders, nor the user's."""
    from backend_service.inference._utils import _isolated_child_env

    return _isolated_child_env({
        "PYTHONNOUSERSITE": "1",
        # ``python -m`` would put the working folder first on the import path.
        "PYTHONSAFEPATH": "1",
        "PYTHONUNBUFFERED": "1",
        "PATH": os.pathsep.join([str(venv_dir() / "bin"), os.environ.get("PATH", "")]),
        **(extra or {}),
    })


def install_env() -> dict[str, str]:
    return child_env({"TMPDIR": str(work_dir() / "tmp"), "PIP_CACHE_DIR": str(work_dir() / "cache")})


def install_command(python_version: tuple[int, ...] | None = None) -> list[str]:
    """The pip command: the exact vLLM, and on Python 3.12 the exact packages it was run with."""
    command = [str(venv_python()), "-m", "pip", "install", "--progress-bar", "off", f"vllm=={VLLM_VERSION}"]
    if tuple((python_version or sys.version_info)[:2]) == _CONSTRAINTS_PYTHON:
        command += ["--constraint", str(CONSTRAINTS)]
    return command
