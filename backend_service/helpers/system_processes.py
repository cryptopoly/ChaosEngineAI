"""System process inspection — Activity Monitor-style memory + LLM scan.

``_describe_process`` names one process and says what it holds: on macOS the
physical footprint (``memory_gate.process_footprint_bytes``), the figure
Activity Monitor and ``top`` show. ``psutil``'s ``rss`` misses the Metal GPU
memory of MLX models, and is the figure on Linux and Windows.

``_list_llm_processes`` finds the running model programs by LLM-related
keywords (``mlx_worker``, ``llama-server``, ``llama-cli``) and returns up to
``limit`` rows ranked by memory + CPU.

Extracted from ``backend_service/helpers/system.py`` as part of the
v0.8.0 refactor. Re-exported from ``helpers.system`` so existing
``from backend_service.helpers.system import _describe_process``
imports keep working.
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from typing import Any

import psutil

from backend_service.helpers.formatting import _bytes_to_gb
from backend_service.helpers.memory_gate import process_footprint_bytes


def _parse_top_mem_value(mem_str: str) -> float | None:
    normalized = mem_str.strip().rstrip("+-")
    if not normalized:
        return None
    try:
        if normalized.endswith("T"):
            return float(normalized[:-1]) * 1024
        if normalized.endswith("G"):
            return float(normalized[:-1])
        if normalized.endswith("M"):
            return float(normalized[:-1]) / 1024
        if normalized.endswith("K"):
            return float(normalized[:-1]) / (1024 * 1024)
        return float(normalized) / (1024 ** 3)
    except ValueError:
        return None


def _get_top_memory_map() -> dict[int, float]:
    """Use macOS `top` to get real memory (including GPU/compressed) per PID.

    psutil's RSS misses Metal GPU memory used by MLX models. macOS `top`
    reports the full footprint that matches Activity Monitor.
    """
    try:
        result = subprocess.run(
            ["top", "-l", "1", "-stats", "pid,mem", "-o", "mem", "-n", "120"],
            capture_output=True, text=True, timeout=10,
        )
        mem_map: dict[int, float] = {}
        for line in result.stdout.strip().split("\n"):
            line = line.strip()
            if not line or not line[0].isdigit():
                continue
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            parsed = _parse_top_mem_value(parts[1])
            if parsed is None:
                continue
            mem_map[pid] = parsed
        return mem_map
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return {}


def _get_top_memory_for_pid(pid: int) -> float | None:
    """Query a single PID via macOS `top` for a more reliable live footprint."""
    if platform.system() != "Darwin":
        return None
    try:
        result = subprocess.run(
            ["top", "-l", "1", "-stats", "pid,mem", "-pid", str(int(pid))],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError, ValueError):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.strip().split("\n"):
        line = line.strip()
        if not line or not line[0].isdigit():
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        try:
            current_pid = int(parts[0])
        except ValueError:
            continue
        if current_pid != int(pid):
            continue
        return _parse_top_mem_value(parts[1])
    return None


def _describe_process(
    pid: int,
    *,
    kind_hint: str | None = None,
    owner_hint: str | None = None,
) -> dict[str, Any] | None:
    """Describe a single process for dashboard display.

    ``kind_hint`` and ``owner_hint`` let callers surface runtime-managed workers
    even when the generic LLM process scan missed them.
    """
    try:
        process = psutil.Process(int(pid))
        name = (process.name() or "").lower()
        cmdline_parts = process.cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError, OSError, ValueError):
        return None

    cmdline = " ".join(cmdline_parts).lower()
    haystack = f"{name} {cmdline}"

    if any(
        marker in haystack
        for marker in ("chaosengine", "backend_service.mlx_worker", "chaosengine-embedded")
    ):
        owner = "ChaosEngineAI"
    else:
        owner = owner_hint or "System"

    kind = "other"
    if "mlx_worker" in cmdline or "backend_service.mlx_worker" in cmdline:
        kind = "mlx_worker"
    elif "llama-server" in name or "llama-server" in cmdline:
        kind = "llama_server"
    elif "backend_service.app" in cmdline:
        kind = "backend"
    elif kind_hint:
        kind = kind_hint

    held = process_footprint_bytes(int(pid))  # 0 off macOS
    if not held:
        try:
            held = process.memory_info().rss
        except (psutil.Error, AttributeError, OSError):
            held = 0
    mem_gb = round(_bytes_to_gb(held), 1)

    try:
        cpu_percent = round(float(process.cpu_percent() or 0.0), 1)
    except (psutil.Error, OSError):
        cpu_percent = 0.0

    # Started by this backend (a child, or a child's child)? Another backend's workers match the same markers,
    # but only this backend's own may be stopped from here (``RuntimeController.stop_process``).
    try:
        own_pid = os.getpid()
        owned_here = any(parent.pid == own_pid for parent in process.parents())
    except (psutil.Error, OSError):
        owned_here = False

    return {
        "pid": int(pid),
        "name": name or "process",
        "owner": owner,
        "memoryGb": mem_gb,
        "cpuPercent": cpu_percent,
        "kind": kind,
        "ownedHere": owned_here,
    }


SCAN_ATTRS = ("pid", "name", "cmdline")

# Reading every command line on the machine is the dear part of a UI poll (0.19 s of CPU with 1,300 processes), so the
# model programs found are kept this long. What each of them holds and does is read anew every time.
_SCAN_SECONDS = 10.0
_LAST_SCAN: tuple[float, list[psutil.Process]] | None = None


def _model_processes() -> list[psutil.Process]:
    """The model programs running on this machine; one started elsewhere can take ten seconds to appear."""
    global _LAST_SCAN
    now = time.monotonic()
    if _LAST_SCAN is not None and now - _LAST_SCAN[0] < _SCAN_SECONDS:
        return [process for process in _LAST_SCAN[1] if process.is_running()]
    # Process-name keywords that indicate an LLM-related process.
    # Intentionally excludes the desktop app name itself, which is too broad
    # and can match the shell/UI process instead of the actual model worker.
    name_keywords = ("mlx", "llama-server", "llama-cli")
    # Match real model workers by their command line too so bundled workers
    # still show up even if their executable name is not literally "python".
    # Only the program and its first two arguments count (``python -m
    # backend_service.mlx_worker``), and only words without spaces: a marker
    # anywhere else is a path or a prompt of some other program, which listed
    # unrelated tools here.
    cmdline_markers = ("backend_service.mlx_worker", "mlx_worker", "llama-server", "llama-cli")
    found: list[psutil.Process] = []
    try:
        # Only what the filter reads. ``_describe_process`` fetches memory and CPU for
        # the few matches. Asking for memory_info / cpu_percent here opened every
        # process on the machine (0.44 s for 290 processes on Windows, against 0.01 s),
        # holding the GIL on each UI poll of /api/workspace and slowing a running
        # image or video generation by 13 to 16 % (FU-173).
        for process in psutil.process_iter(SCAN_ATTRS):
            name = (process.info.get("name") or "").lower()
            cmdline_parts = process.info.get("cmdline") or []
            # Words with spaces are prose (a prompt), never a module or a binary.
            cmdline = " ".join(part for part in cmdline_parts[:3] if " " not in part).lower()
            # Check if this is an LLM process by name
            is_llm = any(keyword in name for keyword in name_keywords)
            if not is_llm:
                is_llm = any(marker in cmdline for marker in cmdline_markers)
            if is_llm:
                found.append(process)
    # SystemError: on macOS psutil's C reader can fail on a process that changes while it is read
    # ("proc_cmdline returned a result with an exception set"); the scan must not take the snapshot down.
    except (psutil.Error, PermissionError, OSError, SystemError):
        return []
    _LAST_SCAN = (now, found)
    return found


def _list_llm_processes(limit: int = 12) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for process in _model_processes():
        try:
            described = _describe_process(process.pid)
        except (psutil.Error, PermissionError, OSError, SystemError):
            continue
        if described is not None:
            matches.append(described)
    matches.sort(key=lambda item: (item["memoryGb"], item["cpuPercent"]), reverse=True)
    return matches[:limit]
