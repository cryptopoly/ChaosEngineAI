"""Splash (incoai/splash): facts, install record, gate and command line for the Mac-only engine.

Splash serves a handful of Qwen-family GGUF and MLX checkpoints on Apple
silicon with DFlash 2 drafting and its own Metal kernels (D0219). It ships a
self-contained release archive (its own Python, the ``engine/splash`` binary
and the ``install``/``server`` packages); we unpack one pinned release into
``~/.chaosengine/splash/<version>/`` and run ``install/launcher.py serve``
with that Python. Its data (resolved models, runtime records, the SSD cache
index) goes to ``~/.chaosengine/splash/data`` through ``SPLASH_DATA_DIR``.

The engine refuses machines older than an M3 or macOS 26.4; its own
``device-check`` decides, so the gate here only adds the platform test.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

VERSION = "1.7.8"
ARCHIVE = f"splash-{VERSION}-arm64-macos26.tar.gz"
ARCHIVE_URL = f"https://github.com/incoai/splash/releases/download/{VERSION}/{ARCHIVE}"
ARCHIVE_SHA256 = "6d92a0fdf7b4347e19290519750496b11f365ee4033ed5fdb457a72dc63fa1c2"
# The archive unpacks into one folder of this name.
ARCHIVE_ROOT = f"splash-{VERSION}-arm64-macos26"

INSTALL_RECORD = "install.json"


@dataclass(frozen=True)
class Family:
    """A model family Splash serves (``engine/splash families``) and how we recognise its checkpoints."""

    name: str
    pattern: str  # matched against the lower-cased repo id, folder and file name
    draft_hint: str  # how its DFlash 2 draft folder is named, lower-cased


# Order matters: the first match wins, so a longer name comes before its prefix.
FAMILIES: tuple[Family, ...] = (
    Family("Qwen4-35B-A3B", r"qwen-?4-35b-a3b", "qwen4-35b-a3b"),
    Family("Qwen3.8-Flash-Next", r"qwen-?3\.8-flash-next", "qwen3.8-flash-next"),
    Family("Qwen3.8-27B", r"qwen-?3\.8-27b", "qwen3.8-27b"),
    Family("Qwen3.6-35B-A3B", r"qwen-?3\.6-35b-a3b", "qwen3.6-35b-a3b"),
    Family("Qwen3.5-122B-A10B", r"qwen-?3\.5-122b-a10b|ornith-1\.5-122b", "122b"),
    Family("Flint", r"(^|[/_-])flint([/_.-]|$)", "flint"),
    Family("Inkling-2-Mini", r"inkling-?2-mini", "inkling-2-mini"),
)



def install_root() -> Path:
    return Path.home() / ".chaosengine" / "splash"


def data_dir() -> Path:
    return install_root() / "data"


def release_dir(version: str = VERSION) -> Path:
    return install_root() / version / f"splash-{version}-arm64-macos26"


def enabled() -> bool:
    """Whether an installed Splash takes eligible GGUF loads; off leaves them on llama.cpp (D0223)."""
    return not (install_root() / "off").exists()


def set_enabled(on: bool) -> None:
    marker = install_root() / "off"
    if on:
        marker.unlink(missing_ok=True)
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def platform_supported() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def read_install_record() -> dict | None:
    try:
        record = json.loads((install_root() / INSTALL_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def write_install_record(*, version: str, root: Path, sha256: str) -> None:
    install_root().mkdir(parents=True, exist_ok=True)
    (install_root() / INSTALL_RECORD).write_text(
        json.dumps({"version": version, "root": str(root), "sha256": sha256}, indent=2), encoding="utf-8"
    )


def find_release() -> Path | None:
    """The installed release folder (holds ``engine/splash`` and ``python/bin/python3``), or None."""
    if not platform_supported():
        return None
    record = read_install_record() or {}
    root = Path(record["root"]) if isinstance(record.get("root"), str) else release_dir()
    if (root / "engine" / "splash").is_file() and (root / "python" / "bin" / "python3").is_file():
        return root
    return None


def device_check(root: Path) -> str | None:
    """None when the engine can run on this Mac, else its refusal (M3 or newer, macOS 26.4+)."""
    try:
        result = subprocess.run(
            [str(root / "engine" / "splash"), "device-check"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Splash could not run its device check ({exc})."
    if result.returncode == 0:
        return None
    detail = (result.stderr or result.stdout or "").strip().splitlines()
    reason = detail[-1].removeprefix("error:").strip() if detail else f"exit code {result.returncode}"
    return f"Splash cannot run on this Mac: {reason}. It needs an Apple M3 or newer on macOS 26.4 or later."


def _names(*values: str | None) -> str:
    return " ".join(v.lower() for v in values if v)


def match_family(*names: str | None) -> Family | None:
    """The Splash family of a checkpoint, from its repo id, folder or file name; None for drafts and others."""
    text = _names(*names)
    # A draft model's own repo ("...-DFlash2") is not a target.
    if not text or re.search(r"dflash|dspark|eagle", text):
        return None
    for family in FAMILIES:
        if re.search(family.pattern, text):
            return family
    return None


def gguf_file(target: str | None) -> Path | None:
    """The GGUF file to serve: ``target`` itself, or the one quantised file in a folder (projectors excluded)."""
    if not target:
        return None
    path = Path(target).expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        return path
    if path.is_dir():
        files = sorted(
            p for p in path.glob("*.gguf") if not p.name.lower().startswith(("mmproj", "mtp-", "dflash-", "dspark-", "eagle3-"))
        )
        # Split GGUFs: the first part names the whole model.
        first = [p for p in files if re.search(r"-0*1-of-\d+\.gguf$", p.name.lower())]
        if first:
            return first[0]
        if len(files) == 1:
            return files[0]
    return None


def find_local_draft(family: Family, model_file: Path) -> Path | None:
    """A DFlash 2 draft folder for ``family`` next to the model library, if one is downloaded.

    Looks two levels up from the GGUF (``<library>/<owner>/<repo>/<file>``) and in
    the Hugging Face cache. Splash downloads the draft itself when none is found.
    """
    candidates: list[Path] = []
    library = model_file.parent.parent.parent if model_file.parent.parent != model_file.parent else None
    if library is not None and library.is_dir():
        candidates += [p for p in library.glob("*/*") if p.is_dir()]
    try:
        from backend_service.helpers.hf_cache_paths import _hf_repo_snapshot_dir  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        _hf_repo_snapshot_dir = None  # type: ignore[assignment]
    for folder in candidates:
        name = folder.name.lower()
        if family.draft_hint in name and "dflash" in name and (folder / "config.json").is_file():
            if any(folder.glob("*.safetensors")):
                return folder
    if _hf_repo_snapshot_dir is not None:
        for owner in ("RadixArk", "z-lab", "incoai"):
            for suffix in ("DFlash2", "Dflash2", "DFlash"):
                repo = f"{owner}/{family.name}-{suffix}"
                snapshot = _hf_repo_snapshot_dir(repo)
                if snapshot is not None and (snapshot / "config.json").is_file():
                    return snapshot
    return None


def draft_label(draft_dir: Path) -> str:
    """The draft's repo id (``z-lab/Qwen3.8-27B-DFlash2``) for the note and badge.

    A Hugging Face cache draft is a ``models--owner--repo/snapshots/<commit>`` folder, whose own name is the
    commit hash (B-6); a library draft sits at ``<library>/<owner>/<repo>``.
    """
    if draft_dir.parent.name == "snapshots" and draft_dir.parent.parent.name.startswith("models--"):
        parts = draft_dir.parent.parent.name.split("--")[1:]
        if len(parts) >= 2:
            return f"{parts[0]}/{'--'.join(parts[1:])}"
    return f"{draft_dir.parent.name}/{draft_dir.name}" if draft_dir.parent.name else draft_dir.name


def find_mmproj(model_file: Path) -> Path | None:
    projectors = sorted(model_file.parent.glob("mmproj*.gguf"))
    return projectors[0] if projectors else None


def build_serve_command(
    root: Path,
    model_file: Path,
    *,
    port: int,
    served_name: str,
    api_key: str,
    context: int | None,
    draft_dir: Path | None,
    mmproj: Path | None,
) -> list[str]:
    command = [
        str(root / "python" / "bin" / "python3"),
        "-I",
        str(root / "install" / "launcher.py"),
        "serve",
        "--model",
        served_name,
        "--model-dir",
        str(model_file),
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--api-key",
        api_key,
        "--no-webui",
        "--idle-release",
        "off",
    ]
    if draft_dir is not None:
        # Every file is local, so Splash never needs the Hub.
        command += ["--draft-model", str(draft_dir), "--offline"]
    if mmproj is not None:
        command += ["--mmproj", str(mmproj)]
    else:
        command.append("--language-only")
    if context:
        command += ["--max-context", str(context)]
    return command
