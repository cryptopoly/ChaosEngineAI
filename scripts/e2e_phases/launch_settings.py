"""E2E checks for the launch settings: the defaults (32K context, Vision off), the Vision switch on a GGUF with a
vision projector, and the TurboQuant card's "CPU-only build" flag for a turbo binary built without CUDA.

Each function takes the suite module ``h`` and returns ``(status, reason, detail)``. Nothing here downloads or
installs: a check that needs a model or a binary that is not on this machine skips with the reason.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

from e2e_phases.rtx4090_pass import _call, _repo_root_on_path


def defaults(h: Any) -> tuple[str, str, dict[str, Any]]:
    """Phase 0: a fresh launch starts at a 32K context with Vision off. Reads the saved preferences, so a user who
    changed them sees their own values: only the keys' presence and types are required then."""
    code, body = _call(h, "GET", "/api/settings", timeout=30.0)
    if code != 200 or not isinstance(body, dict):
        return "fail", f"/api/settings HTTP {code}", {}
    prefs = (body.get("settings") or body).get("launchPreferences") or {}
    if not isinstance(prefs.get("vision"), bool):
        return "fail", f"launchPreferences has no Vision setting: {sorted(prefs)[:12]}", {}
    if not isinstance(prefs.get("contextTokens"), int):
        return "fail", "launchPreferences has no context", {}
    _repo_root_on_path()
    from backend_service.helpers.settings import DEFAULT_LAUNCH_PREFERENCES  # the backend's own defaults

    if DEFAULT_LAUNCH_PREFERENCES.get("contextTokens") != 32768 or DEFAULT_LAUNCH_PREFERENCES.get("vision") is not False:
        return "fail", f"defaults are {DEFAULT_LAUNCH_PREFERENCES.get('contextTokens')} / vision "\
            f"{DEFAULT_LAUNCH_PREFERENCES.get('vision')}", {}
    return "pass", "", {"contextTokens": prefs["contextTokens"], "vision": prefs["vision"]}


def turbo_cpu_only(h: Any) -> tuple[str, str, dict[str, Any]]:
    """Phase 0: on an NVIDIA machine the TurboQuant strategy carries ``turboCpuOnly`` exactly when the installed
    llama-server-turbo lists no GPU device (``--list-devices`` run here, outside the app)."""
    code, workspace = _call(h, "GET", "/api/workspace", timeout=60.0)
    if code != 200 or not isinstance(workspace, dict):
        return "fail", f"/api/workspace HTTP {code}", {}
    system = workspace.get("system") or {}
    binary = system.get("llamaServerTurboPath")
    if not binary:
        return "skip", "llama-server-turbo is not installed", {}
    if shutil.which("nvidia-smi") is None:
        return "skip", "no NVIDIA GPU (nvidia-smi not on PATH)", {}
    try:
        proc = subprocess.run([binary, "--list-devices"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return "skip", f"could not run {binary}: {exc}", {}
    _repo_root_on_path()
    from backend_service.helpers.turbo_devices import parse_devices

    devices = parse_devices(f"{proc.stdout}\n{proc.stderr}")
    if devices is None:
        return "skip", "llama-server-turbo printed no device list", {}
    expected = not any(not d.upper().startswith("CPU") for d in devices)
    turbo = next((s for s in system.get("availableCacheStrategies") or [] if s.get("id") == "turboquant"), None)
    if turbo is None:
        return "skip", "no TurboQuant strategy listed", {}
    flagged = turbo.get("turboCpuOnly") is True
    detail = {"devices": devices, "turboCpuOnly": flagged, "systemFlag": system.get("llamaServerTurboCpuOnly")}
    if flagged != expected or bool(system.get("llamaServerTurboCpuOnly")) != expected:
        return "fail", f"devices {devices} but turboCpuOnly={flagged}", detail
    return "pass", "CPU-only build flagged" if expected else "CUDA build, Ready", detail


def vision_switch(h: Any, cap: Any) -> tuple[str, str, dict[str, Any]]:
    """Phase 1: the smallest GGUF with a vision projector beside it loads without the projector by default
    (``visionEnabled`` false, ``visionAvailable`` true) and with it when Vision is on."""
    if not cap.gguf_available:
        return "skip", "GGUF backend not available", {}
    code, workspace = _call(h, "GET", "/api/workspace", timeout=60.0)
    if code != 200 or not isinstance(workspace, dict):
        return "fail", f"/api/workspace HTTP {code}", {}
    rows = [
        item for item in workspace.get("library") or []
        if item.get("visionProjector") is True and str(item.get("format", "")).upper() == "GGUF" and not item.get("broken")
    ]
    if not rows:
        return "skip", "no GGUF with a vision projector on disk", {}
    row = min(rows, key=lambda item: float(item.get("loadSizeGb") or item.get("sizeGb") or 1e9))
    if float(row.get("loadSizeGb") or row.get("sizeGb") or 0) > 40:
        return "skip", f"smallest projector GGUF is {row.get('sizeGb')} GB", {}
    common = dict(path=row["path"], backend="gguf", cache_strategy="native", context=8192, max_tokens=24,
                  prompt="Reply with one word: what colour is the sky on a clear day?", load_timeout=900.0)
    status, reason, off = h._load_unload_prompt(row["name"], **common)
    if status != "pass":
        return status, f"Vision off: {reason}", off
    if off.get("visionEnabled") or not off.get("visionAvailable"):
        return "fail", f"Vision off loaded visionEnabled={off.get('visionEnabled')} "\
            f"visionAvailable={off.get('visionAvailable')}", off
    status, reason, on = h._load_unload_prompt(row["name"], vision=True, **common)
    if status != "pass":
        return status, f"Vision on: {reason}", on
    if not on.get("visionEnabled"):
        return "fail", "Vision on did not load the projector", on
    return "pass", f"{row['name']}: off {off.get('tokS')} tok/s, on {on.get('tokS')} tok/s", {"off": off, "on": on}


def memory_check_agrees(h: Any) -> tuple[str, str, dict[str, Any]]:
    """Phase 0: the launch preview's fit label and the pre-load memory check judge a mixture-of-experts GGUF the same
    way (card need against free memory less llama.cpp's 1 GB), and with "None, all on the GPU" picked the check's
    message gives one-decimal figures and says what llama.cpp's fit will move instead of "several times slower".
    Two GET requests, no load."""
    if shutil.which("nvidia-smi") is None:
        return "skip", "no NVIDIA GPU (nvidia-smi not on PATH)", {}
    code, workspace = _call(h, "GET", "/api/workspace", timeout=60.0)
    if code != 200 or not isinstance(workspace, dict):
        return "fail", f"/api/workspace HTTP {code}", {}
    rows = [
        item for item in workspace.get("library") or []
        if str(item.get("format", "")).upper() == "GGUF" and item.get("path") and not item.get("broken")
    ]
    # Qwen4 first (the case this was found on), then the largest, which is the likeliest to fill the card.
    rows.sort(key=lambda item: ("qwen4" not in str(item.get("name", "")).lower(), -float(item.get("sizeGb") or 0)))
    from urllib.parse import urlencode

    for row in rows[:6]:
        base = {"model_path": row["path"], "context_tokens": 32768, "bits": 8, "strategy": "native", "fp16_layers": 0,
                "speculative": "true"}
        code, preview = _call(h, "GET", f"/api/cache/preview?{urlencode(base)}", timeout=60.0)
        if code != 200 or not isinstance(preview, dict) or not preview.get("moeOffload"):
            continue
        memory, moe = preview.get("memory") or {}, preview["moeOffload"]
        if memory.get("kind") != "vram" or memory.get("freeGb") is None:
            return "skip", "the preview has no free card memory", {}
        usable = float(memory["freeGb"]) + float(memory.get("reclaimableGb") or 0) - 1.0
        need = float(moe["allGpuGb"])
        check_query = {**base, "weights_gb": float(row.get("loadSizeGb") or row.get("sizeGb") or 1), "moe_cpu_layers": 0}
        code, check = _call(h, "GET", f"/api/models/memory-check?{urlencode(check_query)}", timeout=60.0)
        if code != 200 or not isinstance(check, dict):
            return "fail", f"memory-check HTTP {code}", {"preview": moe}
        detail = {"model": row.get("name"), "needGb": need, "usableGb": round(usable, 2), "check": {
            k: check.get(k) for k in ("verdict", "neededGb", "availableGb", "fitMovesExperts", "message")}}
        if abs(need - usable) < 0.2:
            return "skip", "need and usable memory are too close to compare between two requests", detail
        preview_over = need > usable
        if preview_over != (check.get("verdict") == "may_not_fit"):
            return "fail", f"preview says {'over' if preview_over else 'within'} {usable:.1f} GB usable, "\
                f"memory check says {check.get('verdict')}", detail
        message = check.get("message") or ""
        if preview_over:
            import re

            if not re.search(r"about \d+\.\d GB of (card|GPU) memory", message) or "GB is usable" not in message:
                return "fail", "the memory-check message lacks one-decimal need and usable figures", detail
            if check.get("fitMovesExperts") and "several times slower" in message:
                return "fail", "an expert spill is called several times slower", detail
        return "pass", f"{row.get('name')}: need {need:.1f} GB, usable {usable:.1f} GB, "\
            f"check {check.get('verdict')}", detail
    return "skip", "no mixture-of-experts GGUF on disk", {}
