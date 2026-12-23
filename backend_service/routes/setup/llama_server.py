"""llama-server status + upgrade-hint endpoint (FU-047 follow-up).

Reads the installed llama-server binary's ``--version`` and ``--help``
output, reports the build number + whether it advertises the
``draft-mtp`` spec-decoding type that PR #22673 added on 2026-05-16,
and supplies a platform-aware upgrade command the UI can surface as a
one-click action or copy-to-clipboard hint.

We deliberately don't ship a background-job installer here (yet). The
upgrade path on macOS is ``brew upgrade llama.cpp``.
On Linux and Windows the app ships its own llama-server and installs the
NVIDIA CUDA build itself, so the hint there points at the app's Install
button. This endpoint stays read-only.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from backend_service.helpers.llama_cuda import LLAMA_CPP_TAG

router = APIRouter()


import os as _os

_HOMEBREW_PATHS = [
    Path("/opt/homebrew/bin/llama-server"),
    Path("/usr/local/bin/llama-server"),
]


def _resolve_llama_server() -> Path | None:
    """Find the standard llama-server binary (not the turbo fork).

    Priority matches ``backend_service.inference.binaries._resolve_llama_server``:
    explicit env override first (set by the Tauri shell pointing at the
    bundled binary, or by a developer pointing at a freshly-built one),
    then homebrew, then PATH.
    """
    override = _os.environ.get("CHAOSENGINE_LLAMA_SERVER")
    if override:
        path = Path(override).expanduser()
        if path.exists() and path.is_file():
            return path
    for candidate in _HOMEBREW_PATHS:
        if candidate.exists() and candidate.is_file():
            return candidate
    which = shutil.which("llama-server")
    return Path(which) if which else None


def _version_string(binary: Path) -> tuple[str | None, str | None]:
    """Return (full version line, build number) from llama-server --version."""
    try:
        proc = subprocess.run(
            [str(binary), "--version"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    # llama-server emits ``version: 9150 (15f786e65)`` on stderr in
    # recent builds, on stdout in older builds. Search both.
    blob = (proc.stdout or "") + "\n" + (proc.stderr or "")
    match = re.search(r"version:\s*(\d+)\s*\(([a-f0-9]+)\)", blob)
    if match:
        return f"{match.group(1)} ({match.group(2)})", match.group(1)
    # b12649 and later: ``version: 1.0.0-dev (build 12649, commit 1f8baae28)``.
    match = re.search(r"\(build\s+(\d+),\s*commit\s+([a-f0-9]+)\)", blob)
    if match:
        return f"{match.group(1)} ({match.group(2)})", match.group(1)
    # Fallback — return the first non-empty line containing 'version'
    for line in blob.splitlines():
        if "version" in line.lower():
            return line.strip(), None
    return None, None


def _supports_draft_mtp(binary: Path) -> bool:
    """True when ``--help`` lists ``draft-mtp`` among --spec-type values."""
    try:
        proc = subprocess.run(
            [str(binary), "--help"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    blob = (proc.stdout or "") + "\n" + (proc.stderr or "")
    # Look for the --spec-type line and check its value list.
    for line in blob.splitlines():
        if "--spec-type" in line and "draft-mtp" in line:
            return True
    return False


def _upgrade_command() -> dict[str, Any]:
    """Platform-aware upgrade hint."""
    system = platform.system()
    if system == "Darwin":
        return {
            "platform": "macOS",
            "manager": "homebrew",
            "command": "brew upgrade llama.cpp",
            "manualInstall": "brew install llama.cpp",
            "note": (
                "Homebrew bottles trail ggml-org master by a few hours. "
                "If draft-mtp is missing after upgrade, wait for the next "
                "bottle (usually <24h) or build from source: "
                "git clone https://github.com/ggml-org/llama.cpp && "
                "cd llama.cpp && cmake -B build -DGGML_METAL=ON && "
                "cmake --build build --target llama-server"
            ),
        }
    if system in ("Linux", "Windows"):
        # ChaosEngineAI ships llama-server in its bundle and installs the NVIDIA CUDA build itself.
        return {
            "platform": system,
            "manager": "chaosengine",
            "command": None,
            "manualInstall": (
                "With an NVIDIA GPU, use Install (or Reinstall) under Settings > Accelerators > "
                "CUDA build for chat models (NVIDIA)."
            ),
            "note": "Otherwise the llama-server bundled with ChaosEngineAI is used, and it updates with the app.",
        }
    return {
        "platform": system,
        "manager": "unknown",
        "command": None,
        "manualInstall": "See https://github.com/ggml-org/llama.cpp for build instructions.",
        "note": None,
    }


@router.get("/api/setup/llama-server-status")
def llama_server_status() -> dict[str, Any]:
    """Report whether the resolved llama-server supports MTP + how to upgrade."""
    binary = _resolve_llama_server()
    if binary is None:
        return {
            "installed": False,
            "path": None,
            "version": None,
            "build": None,
            "supportsDraftMtp": False,
            "upgrade": _upgrade_command(),
            "message": (
                "llama-server was not found. Install it to enable GGUF generation + MTP speculative "
                "decoding (see upgrade.manualInstall)."
            ),
        }

    version_line, build = _version_string(binary)
    supports_mtp = _supports_draft_mtp(binary)
    pinned_build = int(LLAMA_CPP_TAG.lstrip("b"))
    # Older than the tag the app is tested with: newer model families fail to load on it (Qwen 4 on b13044
    # stopped at "unknown pre-tokenizer", B1424).
    outdated = build is not None and int(build) < pinned_build
    message: str | None = None
    if not supports_mtp:
        message = (
            f"Installed llama-server (build {build or '?'}) predates ggml-org/llama.cpp "
            "PR #22673 (merged 2026-05-16). Upgrade to enable GGUF MTP speculative "
            "decoding for the MTP-bearing Qwen3.6 GGUFs."
        )
    elif outdated:
        message = (
            f"Installed llama-server is build {build}, older than llama.cpp {LLAMA_CPP_TAG}, which "
            "ChaosEngineAI is tested with. Newer models may not load on it; update it."
        )

    return {
        "installed": True,
        "path": str(binary),
        "version": version_line,
        "build": build,
        "pinnedBuild": pinned_build,
        "outdated": outdated,
        "supportsDraftMtp": supports_mtp,
        "upgrade": _upgrade_command(),
        "message": message,
    }
