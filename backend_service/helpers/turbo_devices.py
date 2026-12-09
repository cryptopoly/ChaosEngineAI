"""Whether the installed llama-server-turbo can use this machine's NVIDIA GPU.

A turbo build made without the CUDA toolkit on PATH comes out CPU-only (``GGML_CUDA=OFF``): it starts and serves,
so it looks installed, but every token runs on the CPU. ``llama-server-turbo --list-devices`` then prints
"Available devices:" followed by "(none)". The probe runs the binary once per build (keyed on its path, size and
modification time), so the system snapshot the app polls never starts it again for the same file.
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

_LOCK = threading.Lock()
# (path, size, mtime_ns) -> device lines, or None when the probe could not run.
_CACHE: dict[tuple[str, int, int], list[str] | None] = {}


def parse_devices(output: str) -> list[str] | None:
    """The device lines under "Available devices:"; an empty list for "(none)"; None without that heading."""
    lines = output.splitlines()
    for index, line in enumerate(lines):
        if line.strip().lower().startswith("available devices"):
            devices = []
            for entry in lines[index + 1:]:
                text = entry.strip()
                if not text:
                    break
                if text.lower() == "(none)":
                    return []
                devices.append(text)
            return devices
    return None


def _probe(binary: Path) -> list[str] | None:
    try:
        proc = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_devices(f"{proc.stdout or ''}\n{proc.stderr or ''}")


def turbo_devices(binary: str | None) -> list[str] | None:
    """The turbo binary's devices, probed once per build; None when it is missing or the probe failed."""
    if not binary:
        return None
    path = Path(binary)
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
    devices = _probe(path)
    with _LOCK:
        # A rebuilt binary has a new key; the old entry is dropped so the cache holds one build per path.
        for old in [k for k in _CACHE if k[0] == key[0] and k != key]:
            del _CACHE[old]
        _CACHE[key] = devices
    return devices


def turbo_cpu_only(binary: str | None, *, nvidia_gpu: bool) -> bool:
    """True when an NVIDIA GPU is present but the turbo build lists no GPU device (a build without CUDA)."""
    if not nvidia_gpu:
        return False
    devices = turbo_devices(binary)
    if devices is None:
        return False  # the probe failed: say nothing rather than guess
    return not any(not device.upper().startswith("CPU") for device in devices)


def reset_cache() -> None:
    with _LOCK:
        _CACHE.clear()
