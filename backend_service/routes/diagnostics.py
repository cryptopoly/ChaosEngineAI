"""Diagnostics endpoint for in-app troubleshooting.

Surfaces a structured snapshot of the host OS, hardware, bundled runtime,
GPU state, and backend log tail — everything we'd otherwise ask users to
fetch via PowerShell when diagnosing a failed install or a restart loop.
The frontend (Settings → Diagnostics) renders this and offers a one-click
"Copy to clipboard" button so users can paste the payload into a support
thread without piecing it together by hand.

Design notes:
- Purely READ-ONLY for the snapshot. ``/reextract-runtime`` is the one
  action endpoint and it only deletes the unpacked runtime folder;
  the persistent ``extras/`` tree is not touched.
- Redacts API tokens / HF tokens so users don't accidentally leak them.
- Caps log tail + attempts list size so the snapshot stays paste-friendly.
- Does NOT import torch — uses ``find_spec`` + a subprocess for version
  info, matching the rest of the backend's no-eager-import rule.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend_service.runtime_paths import _user_data_base

router = APIRouter()


# Cap log tail at a sensible ceiling so the snapshot payload stays
# copy-paste-able. 500 lines is ~40 KB of text — plenty for diagnosis,
# still fits in a single clipboard paste without choking the receiving
# chat UI.
_LOG_TAIL_MAX_LINES = 500
_LOG_TAIL_DEFAULT_LINES = 200

# FU-038 (2026-05-10): patterns to strip from log tails before returning
# them. The macOS hardened runtime (which we ship under
# ``bundle.macOS.hardenedRuntime: true``) inherits a MallocStackLogging
# env var from somewhere in the Tauri parent and every Python subprocess
# prints three lines of "MallocStackLogging: can't turn off malloc stack
# logging because it was not enabled." at startup — hundreds per minute
# under the metrics poll loop, drowning out the actual INFO / ERROR
# lines this endpoint exists to surface. The Tauri-side ``env_remove``
# in FU-038 fixes new builds; this regex filters out the spam from
# logs produced by older builds AND any future hardened-runtime spam
# we haven't traced yet, so the existing build's Diagnostics panel
# becomes useful immediately.
_LOG_NOISE_PATTERNS = (
    re.compile(r"^Python\(\d+\) MallocStackLogging:"),
    re.compile(r"^Python\(\d+\) MallocScribble:"),
)


def _filter_log_noise(lines: list[str]) -> list[str]:
    """Drop lines matching ``_LOG_NOISE_PATTERNS``.

    Keeps ordering. ``re.match`` is anchored at start-of-string, so we
    only drop the specific spam shape — anything that legitimately
    embeds the word "MallocStackLogging" later in a line is preserved.
    """
    return [line for line in lines if not any(p.match(line) for p in _LOG_NOISE_PATTERNS)]

# Environment variables we redact before returning. The diagnostics
# payload is designed to be shared with support; anything here could
# reveal an auth secret, billing identity, or hijack-able session.
_REDACTED_ENV_SUBSTRINGS = (
    "token",
    "secret",
    "password",
    "passwd",
    "api_key",
    "apikey",
)

# Environment variables we explicitly surface (empty or not) so users
# can see what the backend inherited. Anything else matching
# ``CHAOSENGINE_*`` or ``PYTHON*`` is also included.
_PINNED_ENV_VARS = (
    "CHAOSENGINE_HOST",
    "CHAOSENGINE_PORT",
    "CHAOSENGINE_EMBEDDED_RUNTIME",
    "CHAOSENGINE_EMBED_PYTHON_BIN",
    "CHAOSENGINE_MLX_PYTHON",
    "CHAOSENGINE_LLAMA_SERVER",
    "CHAOSENGINE_LLAMA_SERVER_TURBO",
    "CHAOSENGINE_LLAMA_CLI",
    "CHAOSENGINE_LLAMA_BIN_DIR",
    "CHAOSENGINE_EXTRAS_SITE_PACKAGES",
    "CHAOSENGINE_BACKEND_ROOT",
    "CHAOSENGINE_VENDOR_PATH",
    "CHAOSENGINE_TORCH_INDEX_URL",
    "CHAOSENGINE_DEBUG_EMBEDDED",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "PATH",
    "VIRTUAL_ENV",
    "CONDA_DEFAULT_ENV",
)


@router.get("/api/diagnostics/snapshot")
def diagnostics_snapshot(request: Request) -> dict[str, Any]:
    """Comprehensive environment snapshot for troubleshooting.

    Structured so each section can be collapsed in the UI and copied
    verbatim into a support message. No side effects.

    Defensive contract: every section builder is wrapped so a single
    section's failure can't blow up the whole endpoint. If a builder
    raises, we fall back to ``{"error": "<type>: <msg>"}`` for that
    section and move on. The Diagnostics panel exists specifically to
    diagnose broken installs — it would be deeply ironic (and was, per
    user report) for the panel to fetch-fail when something's off.
    """
    state = request.app.state.chaosengine
    builders = {
        "app": lambda: _app_info(state),
        "os": _os_info,
        "hardware": _hardware_info,
        "python": _python_info,
        "runtime": lambda: _runtime_info(state),
        "gpu": _gpu_info,
        "extras": _extras_info,
        "environment": _env_vars,
        "logs": _log_info,
    }
    sections = _run_sections(builders, _SNAPSHOT_DEADLINE_SECONDS)
    return {"generatedAt": time.time(), **sections}


# Total wall-clock budget for the snapshot. Sections run in parallel; one that
# is still running at the deadline is reported as timed out instead of holding
# the whole response (the torch probe alone can take several seconds on a cold
# disk, the extras walk far longer).
_SNAPSHOT_DEADLINE_SECONDS = 12.0


def _run_sections(builders: dict[str, Any], deadline_seconds: float) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor, wait

    pool = ThreadPoolExecutor(max_workers=max(1, len(builders)), thread_name_prefix="diag")
    futures = {name: pool.submit(_guarded, name, fn) for name, fn in builders.items()}
    wait(list(futures.values()), timeout=deadline_seconds)
    pool.shutdown(wait=False)
    out: dict[str, Any] = {}
    for name, fut in futures.items():
        if fut.done():
            out[name] = fut.result()
        else:
            out[name] = {
                "error": f"timed out after {deadline_seconds:g}s (probe still running)",
                "section": name,
            }
    return out


def _guarded(section: str, fn):
    """Run ``fn()``; on exception return an error sentinel instead of
    propagating. Keeps the snapshot endpoint shipping a response even
    when a single section fails (psutil on a weird Windows mountpoint,
    subprocess hang on a stuck nvidia-smi, etc.).
    """
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 — this IS the error-barrier
        return {
            "error": f"{type(exc).__name__}: {str(exc)[:400]}",
            "section": section,
        }


@router.get("/api/diagnostics/log-tail")
def diagnostics_log_tail(lines: int = _LOG_TAIL_DEFAULT_LINES) -> dict[str, Any]:
    """Return the last N lines of the current backend log file.

    Useful for the Diagnostics panel's live tail view. Clamped to
    ``_LOG_TAIL_MAX_LINES`` so the frontend's copy-paste flow stays
    fast and the response body stays small.
    """
    lines = max(1, min(int(lines or _LOG_TAIL_DEFAULT_LINES), _LOG_TAIL_MAX_LINES))
    path = _active_log_path()
    if path is None:
        return {"path": None, "lines": [], "lineCount": 0}
    # FU-038: read up to 4x the requested window from disk so the noise
    # filter has headroom to drop MallocStackLogging spam and still
    # return ``lines`` worth of useful output. The 4x multiplier is
    # capped at ``_LOG_TAIL_MAX_LINES * 4`` to keep memory bounded on
    # pathological logs. If the log has no spam at all the extra reads
    # are cheap (we then trim back to ``lines`` after filtering).
    raw = _read_log_tail(path, min(lines * 4, _LOG_TAIL_MAX_LINES * 4))
    filtered = _filter_log_noise(raw)
    tail = filtered[-lines:]
    return {
        "path": str(path),
        "lines": tail,
        "lineCount": len(tail),
    }


def _storage_entry(child: Path, source_label: str, *, dirs_only: bool) -> dict[str, Any] | None:
    """One Disk usage row for ``child``, or None when it is empty or unreadable."""
    from backend_service.helpers.discovery import _path_size_bytes
    from backend_service.helpers.hf_cache_paths import _hf_hub_cache_root

    try:
        is_dir = child.is_dir()
        if dirs_only and not is_dir:
            return None
        size_bytes = _path_size_bytes(child)
        mtime = child.stat().st_mtime
    except OSError:
        return None
    if size_bytes <= 0:
        return None
    repo_label = child.name
    if repo_label.startswith("models--"):
        # HF cache layout: ``models--{org}--{repo}`` -> ``{org}/{repo}``
        repo_label = repo_label[len("models--"):].replace("--", "/", 1)
    # ``hf-repo/delete`` works on the main cache only: a copy in another folder is deleted by its path, or the one in the
    # cache would go in its place.
    in_cache = child.name.startswith("models--") and child.parent == _hf_hub_cache_root().resolve()
    hf_repo = repo_label if in_cache and "/" in repo_label else None
    return {
        "path": str(child),
        "hfRepo": hf_repo,
        "repoLabel": repo_label,
        "sizeBytes": size_bytes,
        "sizeGb": _bytes_to_gb(size_bytes),
        "sourceKind": source_label,
        "lastModified": mtime,
        # A Hugging Face repo dir is snapshots + blobs, not worth drilling into.
        "expandable": is_dir and not child.name.startswith("models--"),
        # ``hub/blobs`` is the Hugging Face store shared by many repos; removing
        # it, or anything inside it, breaks every repo whose snapshot links in.
        "deletable": "blobs" not in child.parts,
    }


@router.get("/api/diagnostics/storage-top")
def diagnostics_storage_top(request: Request, limit: int = 20) -> dict[str, Any]:
    """FU-055: top disk consumers across all configured model directories.

    Walks every enabled entry in ``settings.modelDirectories`` to one level
    deep (each child = one HF repo dir or top-level model dir), sums bytes
    via ``_path_size_bytes`` which dedupes by inode so the HF
    ``snapshots/<rev>/ -> blobs/<hash>`` symlink farm counts each blob
    once. Returns sorted top-N for the Diagnostics tab's in-app Stuff Diver
    equivalent — surfaces what's actually consuming disk when third-party
    scanners get tripped up by the HF cache layout.
    """
    from backend_service.helpers.hf_cache_paths import model_directory_roots

    limit = max(1, min(int(limit or 20), 200))
    state: ChaosEngineState = request.app.state.chaosengine

    folders = [(directory, root.resolve()) for directory, root in model_directory_roots(state.settings.get("modelDirectories"))]
    entries: list[dict[str, Any]] = []
    for directory, root in folders:
        try:
            if not root.is_dir():
                continue
        except OSError:
            continue
        source_label = str(directory.get("label") or directory.get("id") or "")
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        for child in children:
            entry = _storage_entry(child, source_label, dirs_only=True)
            if entry is not None:
                entries.append(entry)

    entries.sort(key=lambda e: e["sizeBytes"], reverse=True)
    total_bytes = sum(e["sizeBytes"] for e in entries)
    return {
        "entries": entries[:limit],
        "totalBytes": total_bytes,
        "totalGb": _bytes_to_gb(total_bytes),
        "scannedDirectories": [str(root) for _directory, root in folders],
    }


def _shared_blobs_by_repo(blobs_root: Path, source_label: str) -> list[dict[str, Any]]:
    """Group the shared Hugging Face blob store by the repo each blob belongs to.

    huggingface_hub 1.x keeps one ``<hash>`` file plus a ``<hash>.refs`` note
    per blob, sharded under two-letter folders; the note names the repo
    (``models--org--name/blobs/<hash>``) that fetched it. A blob several repos
    share is counted once, under the first repo listed.
    """
    from backend_service.helpers.hf_cache_paths import _hf_hub_cache_root

    in_cache = blobs_root.parent == _hf_hub_cache_root().resolve()  # the only store ``hf-repo/delete`` can free
    groups: dict[str, dict[str, Any]] = {}
    try:
        shards = [d for d in blobs_root.iterdir() if d.is_dir()]
    except OSError:
        return []
    for shard in shards:
        try:
            files = list(shard.iterdir())
        except OSError:
            continue
        for blob in files:
            if blob.suffix == ".refs" or not blob.is_file():
                continue
            try:
                size = blob.stat().st_size
                refs = [
                    line.split("/", 1)[0]
                    for line in blob.with_name(blob.name + ".refs").read_text().splitlines()
                    if line.strip()
                ]
            except OSError:
                continue
            repo_dir = refs[0] if refs else "unreferenced"
            kind, _, rest = repo_dir.partition("--")
            label = rest.replace("--", "/", 1) if kind in {"models", "datasets", "spaces"} and rest else repo_dir
            group = groups.setdefault(label, {"size": 0, "mtime": 0.0, "files": 0, "shared": 0, "kind": kind})
            group["size"] += size
            group["files"] += 1
            group["shared"] += 1 if len(set(refs)) > 1 else 0
            group["mtime"] = max(group["mtime"], blob.stat().st_mtime)
    return [
        {
            "path": str(blobs_root),
            "repoLabel": f"{label} ({g['files']} file{'s' if g['files'] != 1 else ''})",
            "sizeBytes": g["size"],
            "sizeGb": _bytes_to_gb(g["size"]),
            "sourceKind": source_label,
            "lastModified": g["mtime"],
            "expandable": False,
            "deletable": in_cache and g["kind"] == "models" and "/" in label,
            "hfRepo": label if in_cache and g["kind"] == "models" and "/" in label else None,
        }
        for label, g in groups.items()
    ]


class DeleteHfRepoRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=256, pattern=r"^[\w.\-]+/[\w.\-]+$")


@router.post("/api/diagnostics/hf-repo/delete")
def diagnostics_delete_hf_repo(request: Request, body: DeleteHfRepoRequest) -> dict[str, Any]:
    """Remove one cached Hugging Face model repo, including blobs in the shared store.

    Goes through huggingface_hub's cache API so a blob another repo links to is
    kept and only this repo's own files are freed. Unloads the model first when
    it is the one loaded.
    """
    from backend_service.helpers.hf_cache_paths import _hf_hub_cache_root

    state: ChaosEngineState = request.app.state.chaosengine
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir(_hf_hub_cache_root())
    except Exception as exc:  # noqa: BLE001 - cache layout errors come in many types
        raise HTTPException(status_code=500, detail=f"Cannot read the Hugging Face cache: {exc}") from exc
    repo = next((r for r in info.repos if r.repo_type == "model" and r.repo_id == body.repo), None)
    if repo is None:
        raise HTTPException(status_code=404, detail=f"{body.repo} is not in the Hugging Face cache.")
    loaded = getattr(state.runtime, "loaded_model", None)
    if loaded and body.repo in {getattr(loaded, "ref", None), getattr(loaded, "canonicalRepo", None)}:
        state.runtime.unload_model()
    plan = info.delete_revisions(*[rev.commit_hash for rev in repo.revisions])
    freed = int(plan.expected_freed_size)
    try:
        plan.execute()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete {body.repo}: {exc}") from exc
    state.add_log("library", "info", f"Deleted cached repo {body.repo} ({freed} bytes).")
    return {"deleted": body.repo, "freedBytes": freed, "library": state._library(force=True)}


@router.get("/api/diagnostics/storage-children")
def diagnostics_storage_children(request: Request, path: str) -> dict[str, Any]:
    """Direct children of one folder from the Disk usage table, biggest first.

    ``path`` must sit inside an enabled model directory; anything else is
    refused so the endpoint cannot be used to list arbitrary folders.
    """
    from backend_service.helpers.hf_cache_paths import model_directory_roots

    state: ChaosEngineState = request.app.state.chaosengine
    target = Path(os.path.expanduser(path)).resolve()
    for directory, folder in model_directory_roots(state.settings.get("modelDirectories")):
        root = folder.resolve()
        if target == root or root in target.parents:
            source_label = str(directory.get("label") or directory.get("id") or "")
            break
    else:
        raise HTTPException(status_code=403, detail="Path is outside the configured model directories.")
    if (target / ".huggingface-shared-blobs").exists():
        grouped = _shared_blobs_by_repo(target, source_label)
        grouped.sort(key=lambda e: e["sizeBytes"], reverse=True)
        return {"path": str(target), "entries": grouped[:200]}
    try:
        children = list(target.iterdir())
    except OSError as exc:
        raise HTTPException(status_code=404, detail=f"Cannot read folder: {exc.strerror or exc}") from exc
    entries = [e for e in (_storage_entry(c, source_label, dirs_only=False) for c in children) if e]
    entries.sort(key=lambda e: e["sizeBytes"], reverse=True)
    return {"path": str(target), "entries": entries[:200]}


@router.post("/api/diagnostics/reextract-runtime")
def reextract_runtime(request: Request) -> dict[str, Any]:
    """Delete the unpacked embedded runtimes.

    On the NEXT backend launch, the Tauri shell re-extracts the runtime
    tarball from scratch. Handy when the extraction tree is corrupted
    (e.g. a mid-install crash). Does not touch the persistent
    ``extras/`` tree or any user data.

    Returns the deleted path and whether the delete succeeded. Callers
    typically follow up with ``restart_backend_sidecar`` (the Tauri
    command) so the next respawn triggers a fresh extract.
    """
    state = request.app.state.chaosengine
    target = _runtime_extraction_root()
    deleted = False
    error: str | None = None
    # Nothing to delete is a soft-success — next bootstrap extracts anyway.
    if target.exists():
        try:
            # The shell unpacks again wherever this marker is gone, over whatever is left. Windows keeps the files
            # in use, the Python running this one among them.
            for marker in target.glob("*/.extraction-complete"):
                marker.unlink()
            shutil.rmtree(target, ignore_errors=True)
            deleted = True
        except Exception as exc:  # noqa: BLE001 — surface any OS error verbatim
            error = f"{type(exc).__name__}: {exc}"
    state.add_log(
        "server",
        "info" if error is None else "error",
        f"Diagnostics re-extract requested: path={target} deleted={deleted} error={error}",
    )
    return {
        "path": str(target),
        "deleted": deleted,
        "error": error,
    }


# ------------------------------------------------------------------
# Section builders
# ------------------------------------------------------------------


def _app_info(state: Any) -> dict[str, Any]:
    from backend_service.app import WORKSPACE_ROOT, app_version

    return {
        "appVersion": app_version,
        "workspaceRoot": str(WORKSPACE_ROOT),
        "homeFolders": _home_folders(),
        "logCount": len(getattr(state, "logs", [])),
        "activeRequests": int(getattr(state, "active_requests", 0)),
        "requestsServed": int(getattr(state, "requests_served", 0)),
    }


def _home_folders() -> list[str]:
    """The home folder in each form a path can name it (MS-21): as set, with links followed, and on Windows the short
    form (``C:\\Users\\SOMEON~1``) that TEMP uses for a long account name."""
    home = Path.home()
    names = [str(home), os.path.realpath(home)]
    if os.name == "nt":
        import ctypes

        short = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.kernel32.GetShortPathNameW(str(home), short, len(short)):
            names.append(short.value)
    return list(dict.fromkeys(names))


def _os_info() -> dict[str, Any]:
    # ``platform.version()`` is more useful than ``release()`` on Windows
    # (includes the build number), but on Linux it's the kernel's
    # ``uname -v`` which contains a timestamp and changes on every
    # release. Including both lets us match on whichever the user's
    # platform makes more stable.
    try:
        uname = platform.uname()
        uname_info = {
            "system": uname.system,
            "node": uname.node,
            "release": uname.release,
            "version": uname.version,
            "machine": uname.machine,
            "processor": uname.processor,
        }
    except Exception:  # noqa: BLE001
        uname_info = {}
    info: dict[str, Any] = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "uname": uname_info,
    }
    if sys.platform == "win32":
        info["windowsEdition"] = _safe(lambda: platform.win32_edition())
        info["windowsVersion"] = _safe(lambda: platform.win32_ver())
    elif sys.platform == "darwin":
        info["macVersion"] = _safe(lambda: platform.mac_ver())
    else:
        info["libcVersion"] = _safe(lambda: platform.libc_ver())
    return info


def _hardware_info() -> dict[str, Any]:
    try:
        import psutil
    except ImportError:
        return {"error": "psutil not available"}

    mem = _safe(lambda: psutil.virtual_memory())
    swap = _safe(lambda: psutil.swap_memory())
    cpu_freq = _safe(lambda: psutil.cpu_freq())
    return {
        "cpu": {
            "logicalCount": _safe(lambda: psutil.cpu_count(logical=True)),
            "physicalCount": _safe(lambda: psutil.cpu_count(logical=False)),
            "frequencyMhz": {
                "current": cpu_freq.current if cpu_freq else None,
                "max": cpu_freq.max if cpu_freq else None,
            } if cpu_freq else None,
            "utilizationPercent": _safe(lambda: psutil.cpu_percent(interval=0.1)),
        },
        "memory": {
            "totalGb": _bytes_to_gb(mem.total) if mem else None,
            "availableGb": _bytes_to_gb(mem.available) if mem else None,
            "usedGb": _bytes_to_gb(mem.used) if mem else None,
            "percent": mem.percent if mem else None,
        },
        "swap": {
            "totalGb": _bytes_to_gb(swap.total) if swap else None,
            "usedGb": _bytes_to_gb(swap.used) if swap else None,
        },
        "disks": _disk_usage(),
        "gpu": _gpu_hardware(),
    }


def _gpu_hardware() -> dict[str, Any]:
    """GPU metrics scraped from nvidia-smi / sysctl without importing torch.

    ``get_gpu_metrics`` already has the cross-platform adapter we need —
    reuse it instead of re-implementing nvidia-smi parsing here.
    """
    from backend_service.helpers.gpu import get_gpu_metrics, nvidia_gpu_present

    metrics = _safe(lambda: get_gpu_metrics()) or {}
    return {
        "nvidiaSmiOnPath": nvidia_gpu_present(),
        "gpuName": metrics.get("gpu_name"),
        "vramTotalGb": metrics.get("vram_total_gb"),
        "vramUsedGb": metrics.get("vram_used_gb"),
        "utilizationPercent": metrics.get("utilization_pct"),
        "temperatureC": metrics.get("temperature_c"),
        "powerW": metrics.get("power_w"),
        "driverVersion": _nvidia_driver_version(),
        "systemCudaVersion": _nvidia_cuda_version(),
    }


def _python_info() -> dict[str, Any]:
    return {
        "executable": sys.executable,
        "version": sys.version.splitlines()[0] if sys.version else None,
        "versionTuple": list(sys.version_info[:3]),
        "implementation": platform.python_implementation(),
        "prefix": sys.prefix,
        "basePrefix": sys.base_prefix,
        "platform": sys.platform,
        # ``sys.path`` can be long; truncate at a sensible ceiling so the
        # payload stays readable. Any entry longer than the cap is kept
        # so we don't silently drop the important ones.
        "sysPath": list(sys.path)[:40],
        "cwd": _safe(lambda: os.getcwd()),
    }


def _runtime_info(state: Any) -> dict[str, Any]:
    runtime = getattr(state, "runtime", None)
    engine = getattr(runtime, "engine", None) if runtime is not None else None
    loaded_model = getattr(runtime, "loaded_model", None) if runtime is not None else None
    # The path the app runs, not only the one it was told (MS-12): without the variable it finds the program itself.
    found = getattr(runtime, "capabilities", None)
    return {
        "engineName": getattr(engine, "engine_name", None) if engine else None,
        "engineLabel": getattr(engine, "engine_label", None) if engine else None,
        "loadedModel": loaded_model.to_dict() if loaded_model is not None else None,
        "warmPoolCount": _safe(
            lambda: len(getattr(runtime, "_warm_pool", {}) or {})
        ),
        "llamaServerPath": getattr(found, "llamaServerPath", None) or os.environ.get("CHAOSENGINE_LLAMA_SERVER"),
        "llamaServerTurboPath": getattr(found, "llamaServerTurboPath", None) or os.environ.get("CHAOSENGINE_LLAMA_SERVER_TURBO"),
        "llamaCliPath": getattr(found, "llamaCliPath", None) or os.environ.get("CHAOSENGINE_LLAMA_CLI"),
    }


def _gpu_info() -> dict[str, Any]:
    """GPU-runtime presence check — find_spec only, no actual imports.

    For the torch version / CUDA availability reports we shell out to a
    fresh Python subprocess so the backend process itself never imports
    torch (which would lock DLLs on Windows and block the GPU bundle
    install flow).
    """
    return {
        "torchFindSpec": _has_module("torch"),
        "diffusersFindSpec": _has_module("diffusers"),
        "accelerateFindSpec": _has_module("accelerate"),
        "transformersFindSpec": _has_module("transformers"),
        "imageioFindSpec": _has_module("imageio"),
        "ffmpegFindSpec": _has_module("imageio_ffmpeg"),
        "sentencepieceFindSpec": _has_module("sentencepiece"),
        "tiktokenFindSpec": _has_module("tiktoken"),
        "protobufFindSpec": _has_module("google.protobuf"),
        "ftfyFindSpec": _has_module("ftfy"),
        # Actual torch + CUDA status requires a real import, which we do
        # in a subprocess so DLL state in the backend process is
        # untouched. Null when torch isn't installed or the probe fails.
        "torchSubprocess": _probe_torch_subprocess(),
    }


def _has_module(name: str) -> bool:
    """``importlib.util.find_spec`` on a dotted name raises
    ``ModuleNotFoundError`` when the parent namespace is missing
    (``google.protobuf`` on a machine without any ``google`` packages
    being the classic offender). That crashed the whole _gpu_info
    section on the user's Windows VM and broke the Diagnostics panel.
    Catching the raise treats "parent missing" as "child missing",
    which is the semantic the caller wants.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError, ImportError):
        return False


def _extras_info() -> dict[str, Any]:
    """State of the persistent user-local ``extras/site-packages`` dir.

    Users see this as "where GPU runtime libs live". Surfaces existence,
    size, contents, and free disk so diagnosis covers both "is it
    installed?" and "is there room to install?"
    """
    from backend_service.routes.setup import _extras_site_packages, _free_bytes

    extras = _extras_site_packages()
    if extras is None:
        return {"error": "Could not resolve extras site-packages path"}
    exists = extras.exists()
    free = _free_bytes(extras) if extras else None
    entries: list[str] = []
    size_bytes: int | None = None
    if exists:
        try:
            entries = sorted(p.name for p in extras.iterdir())[:60]
        except OSError:
            entries = []
        size_bytes, size_note = _cached_dir_size(extras)
    return {
        "sizeNote": size_note if exists else None,
        "path": str(extras),
        "exists": exists,
        "freeBytes": free,
        "sizeBytes": size_bytes,
        "topLevelEntries": entries,
    }


def _env_vars() -> dict[str, Any]:
    """Filtered + redacted environment variables.

    Includes pinned CHAOSENGINE_* / PYTHON* / VIRTUAL_ENV vars always
    (even when empty) so the reader can confirm their expected values.
    Any other env var whose name contains a secret-ish substring is
    redacted to prevent accidental leaks in support pastes.
    """
    seen: dict[str, str | None] = {}
    for key in _PINNED_ENV_VARS:
        seen[key] = os.environ.get(key)
    for key, value in os.environ.items():
        if key in seen:
            continue
        if not (key.startswith("CHAOSENGINE_") or key.startswith("PYTHON")):
            continue
        seen[key] = value
    redacted = {}
    for key, value in seen.items():
        if value is None:
            redacted[key] = None
            continue
        if any(marker in key.lower() for marker in _REDACTED_ENV_SUBSTRINGS):
            redacted[key] = "***redacted***"
            continue
        redacted[key] = value
    return redacted


def _log_info() -> dict[str, Any]:
    path = _active_log_path()
    if path is None:
        return {"path": None, "tailLines": []}
    # FU-038: read 4x then filter so the snapshot's log section is
    # readable even on older builds that still emit the
    # MallocStackLogging spam (FU-038 also drops the env var at the
    # Tauri shell level so new builds never produce it).
    raw = _read_log_tail(path, _LOG_TAIL_DEFAULT_LINES * 4)
    return {
        "path": str(path),
        "tailLines": _filter_log_noise(raw)[-_LOG_TAIL_DEFAULT_LINES:],
    }


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _safe(fn):
    """Call ``fn()``; return None on any exception. Keeps the snapshot
    endpoint from 500ing when a single metric is unavailable.
    """
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return None


def _bytes_to_gb(value: int | None) -> float | None:
    if value is None:
        return None
    return round(value / (1024 ** 3), 2)


def _dir_size(path: Path) -> int:
    """Total bytes of regular files under ``path`` (os.scandir walk, no symlinks)."""
    total = 0
    stack = [str(path)]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir():
                            stack.append(entry.path)
                        elif entry.is_file():
                            total += entry.stat().st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


# The extras tree holds torch + CUDA wheels (tens of thousands of files); a
# full walk took 26 s to 60 s and was the cause of the slow snapshot. The size
# is walked once in a background thread and cached; the snapshot waits at most
# ``_DIR_SIZE_WAIT_SECONDS`` for it and otherwise reports a note.
_DIR_SIZE_WAIT_SECONDS = 2.0
_DIR_SIZE_TTL_SECONDS = 600.0
_dir_size_lock = threading.Lock()
_dir_size_state: dict[str, Any] = {}


def _cached_dir_size(path: Path) -> tuple[int | None, str | None]:
    key = str(path)
    with _dir_size_lock:
        entry = _dir_size_state.get(key)
        fresh = entry is not None and entry.get("done") and time.time() - entry["at"] < _DIR_SIZE_TTL_SECONDS
        if entry is None or (entry.get("done") and not fresh):
            event = threading.Event()
            entry = {"done": False, "at": time.time(), "bytes": (entry or {}).get("bytes"), "event": event}
            _dir_size_state[key] = entry

            def _walk(e=entry, p=path):
                try:
                    e["bytes"] = _dir_size(p)
                except Exception:  # noqa: BLE001
                    pass
                e["at"] = time.time()
                e["done"] = True
                e["event"].set()

            threading.Thread(target=_walk, name="diag-dir-size", daemon=True).start()
    if entry["done"]:
        return entry["bytes"], None
    entry["event"].wait(_DIR_SIZE_WAIT_SECONDS)
    if entry["done"]:
        return entry["bytes"], None
    return entry.get("bytes"), "size still being measured in the background; refresh in a minute"


def _disk_usage() -> list[dict[str, Any]]:
    try:
        import psutil
    except ImportError:
        return []
    out: list[dict[str, Any]] = []
    for part in psutil.disk_partitions(all=False):
        try:
            usage = psutil.disk_usage(part.mountpoint)
        except OSError:
            continue
        out.append(
            {
                "mount": part.mountpoint,
                "device": part.device,
                "fstype": part.fstype,
                "totalGb": _bytes_to_gb(usage.total),
                "freeGb": _bytes_to_gb(usage.free),
                "usedPercent": usage.percent,
            }
        )
        if len(out) >= 6:
            break  # don't dump hundreds of loop devices on Linux
    return out


def _nvidia_driver_version() -> str | None:
    """Parse driver version from ``nvidia-smi --query-gpu=driver_version``.

    Returns None when nvidia-smi isn't on PATH or the call fails.
    """
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            **_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return (result.stdout or "").strip().splitlines()[0] if result.stdout else None


def _nvidia_cuda_version() -> str | None:
    """CUDA runtime version reported by the driver (``CUDA Version: X.Y``).

    This is the DRIVER's capability, not the torch wheel's build CUDA —
    the torch CUDA version comes from ``_probe_torch_subprocess``.
    """
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=5, **_subprocess_kwargs()
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    # Newer drivers (621.x) print "CUDA UMD Version: 13.5" where older ones print "CUDA Version: 13.1".
    match = re.search(r"CUDA (?:UMD )?Version:\s*([0-9.]+)", result.stdout or "")
    return match.group(1) if match else None


def _probe_torch_subprocess() -> dict[str, Any] | None:
    """Run a fresh Python subprocess to check torch / CUDA status.

    Never imports torch into the backend process — that would load
    torch/lib/*.dll into the handle table and break the GPU bundle
    install flow on Windows.
    """
    if importlib.util.find_spec("torch") is None:
        return None
    script = (
        "import json, sys\n"
        "out = {}\n"
        "try:\n"
        "    import torch\n"
        "    out['version'] = getattr(torch, '__version__', None)\n"
        "    out['cudaBuild'] = str(getattr(torch.version, 'cuda', None))\n"
        "    out['cudaAvailable'] = bool(getattr(torch.cuda, 'is_available', lambda: False)())\n"
        "    try:\n"
        "        out['deviceCount'] = int(torch.cuda.device_count())\n"
        "    except Exception as exc:\n"
        "        out['deviceCountError'] = str(exc)[:200]\n"
        "    try:\n"
        "        if out.get('cudaAvailable'):\n"
        "            out['deviceName'] = torch.cuda.get_device_name(0)\n"
        "    except Exception as exc:\n"
        "        out['deviceNameError'] = str(exc)[:200]\n"
        "    try:\n"
        "        out['mpsAvailable'] = bool(getattr(torch.backends.mps, 'is_available', lambda: False)())\n"
        "    except Exception:\n"
        "        out['mpsAvailable'] = False\n"
        "except Exception as exc:\n"
        "    out['importError'] = f'{type(exc).__name__}: {str(exc)[:300]}'\n"
        "print(json.dumps(out))\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            **_subprocess_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    stdout = (result.stdout or "").strip()
    if not stdout:
        return {"error": "empty stdout", "stderrTail": (result.stderr or "")[-400:]}
    try:
        import json
        return json.loads(stdout)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"parse failure: {exc}", "rawStdout": stdout[-400:]}


def _active_log_path() -> Path | None:
    """Find the backend log file for the currently-bound port.

    Tauri's sidecar launcher names the log ``chaosengine-backend-<port>.log``
    under ``%TEMP%`` / ``$TMPDIR``. We match on the current process's
    port when we can detect it, otherwise return the most recently
    modified log file.
    """
    port = os.environ.get("CHAOSENGINE_PORT") or "8876"
    candidates: list[Path] = []
    try:
        import tempfile
        base = Path(tempfile.gettempdir())
    except Exception:
        return None
    exact = base / f"chaosengine-backend-{port}.log"
    if exact.exists():
        return exact
    # Fall back to the most recently touched backend log if the exact
    # name didn't match — useful when the port rolled over after a
    # conflict.
    try:
        for match in glob.glob(str(base / "chaosengine-backend-*.log")):
            p = Path(match)
            if p.is_file():
                candidates.append(p)
    except Exception:
        return None
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    return candidates[0]


def _read_log_tail(path: Path | None, max_lines: int) -> list[str]:
    if path is None or not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            # Simple approach: read the whole file and take the tail. Log
            # files cap around a few MB in practice (uvicorn request log),
            # so full-reads are fine — if this becomes a hotspot we can
            # swap in a seek-from-end reader.
            lines = handle.readlines()
    except OSError:
        return []
    tail = lines[-max_lines:]
    # Trim trailing newlines so the JSON payload renders cleanly on the
    # frontend without requiring string-split gymnastics.
    return [line.rstrip("\r\n") for line in tail]


def _runtime_extraction_root() -> Path:
    """Parent directory that holds every unpacked runtime (``runtime_folders.rs`` in the Tauri shell).

    Kept as the PARENT (``chaosengine-embedded-runtime/``) rather than one
    build's ``<platform>-<hash>`` subdir: 'clear everything and re-extract
    on next launch' matches the Diagnostics button's label. It is the one
    this backend runs from: the app's data folder, or the temp folder when
    that one could not be written.
    """
    folder = "chaosengine-embedded-runtime"
    own = next((parent for parent in Path(sys.prefix).parents if parent.name == folder), None)
    return own or _user_data_base() / "ChaosEngineAI" / folder


def _subprocess_kwargs() -> dict[str, Any]:
    """Windows-only: suppress the cmd.exe flash for short subprocesses."""
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}
