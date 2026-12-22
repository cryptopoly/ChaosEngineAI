"""E2E phase 11: Music. ``suite`` is the suite module (helpers, result types, capability probe)."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from e2e_phases import rtx4090_pass as _rtx4090


def run(cap: Any, suite: Any) -> Any:
    """Music: runtime and catalog shape, estimate, validation, library CRUD on a synthetic item, and a
    real 20 s generation that skips unless the music pack and the turbo weights are installed."""
    import uuid

    phase = suite.PhaseResult(phase=11, name="Music")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 11", "skip", reason="backend not reachable"))
        return phase

    def _call(method: str, path: str, payload: Any = None, timeout: float = 60.0) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, data = suite._voice_http(method, f"/api/music{path}", body=body,
                                 content_type="application/json" if body else None, timeout=timeout)
        try:
            return code, json.loads(data.decode("utf-8")) if data.strip() else None
        except (ValueError, UnicodeDecodeError):
            return code, data

    def _ranged(path: str, first: int, last: int) -> tuple[int, bytes, str]:
        base = f"http://{suite._HOST}:{suite._PORT}"
        with urllib.request.urlopen(f"{base}/api/auth/session", timeout=5.0) as resp:
            token = (json.loads(resp.read().decode("utf-8")) or {}).get("apiToken")
        request = urllib.request.Request(f"{base}/api/music{path}")
        request.add_header("Range", f"bytes={first}-{last}")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request, timeout=30.0) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Range", "")

    code, runtime = _call("GET", "/runtime")
    if code == 404:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 11", "skip", reason="music not present in this build"))
        return phase
    runtime = (runtime or {}).get("runtime") or {}
    state: dict[str, Any] = {"cleanup": []}

    def _runtime_shape():
        missing = [k for k in ("lane", "installed", "workerRunning", "loadedModel", "install", "engineVersion",
                               "libraryDir") if k not in runtime]
        return ("fail", f"runtime is missing {missing}", {}) if missing else ("pass", "", {"lane": runtime["lane"]})

    def _catalog():
        code, body = _call("GET", "/catalog")
        rows = {v["id"]: v for f in (body or {}).get("families", []) for v in f["variants"]}
        turbo = rows.get("ACE-Step/Ace-Step1.5")
        if code != 200 or turbo is None:
            return "fail", f"catalog HTTP {code} without the turbo row", {}
        licence = turbo.get("licence") or {}
        if (licence.get("name"), licence.get("commercial"), licence.get("gated")) != ("MIT", "yes", False) \
                or not licence.get("summaryLines") or not licence.get("url"):
            return "fail", f"licence fields wrong: {licence}", {}
        for key in ("makes", "platforms", "taskSupport", "estimates", "fit", "defaultSettings"):
            if key not in turbo:
                return "fail", f"turbo row has no {key}", {}
        state["turbo"] = turbo
        return "pass", "", {"fit": turbo["fit"]["status"], "available": turbo.get("availableLocally")}

    def _estimate_and_validation():
        code, body = _call("POST", "/estimate", {"seconds": 60, "variations": 2})
        estimate = (body or {}).get("estimate") or {}
        if code != 200 or not estimate.get("seconds") or estimate.get("basis") not in ("measured", "estimated"):
            return "fail", f"estimate: HTTP {code} {str(body)[:160]}", {}
        for payload in ({"caption": "x", "instrumental": True, "seconds": 5},
                        {"caption": "x", "instrumental": True, "seconds": 30, "variations": 3},
                        {"caption": "x", "seconds": 30},
                        {"caption": "x", "instrumental": True, "seconds": 30, "reference_audio": "/tmp/a.wav"}):
            code, _ = _call("POST", "/generate", payload)
            if code != 422:
                return "fail", f"generate {payload} answered {code}, wanted 422", {}
        return "pass", "", {"estimateSeconds": estimate["seconds"]}

    def _sound_steps():
        """D-74: sound rows carry a steps range; the estimate scales with the steps and out-of-range steps are refused (422)."""
        code, body = _call("GET", "/catalog")
        rows = {v["id"]: v for f in (body or {}).get("families", []) for v in f["variants"]}
        full = rows.get("stabilityai/stable-audio-open-1.0")
        if full is None or not full.get("stepsOptions"):
            return "skip", "no sound row with a steps range in this build", {}
        low, high = full["stepsOptions"]["min"], full["stepsOptions"]["max"]
        base = {"modelId": full["id"], "seconds": 5}
        code, default = _call("POST", "/estimate", base)
        code_half, half = _call("POST", "/estimate", {**base, "steps": max(low, full["defaultSettings"]["steps"] // 2)})
        if code != 200 or code_half != 200:
            return "fail", f"estimate with steps: HTTP {code}/{code_half}", {}
        if not half["estimate"]["seconds"] < default["estimate"]["seconds"] or half["estimate"]["basis"] != "estimated":
            return "fail", f"half the steps did not shorten an estimated time: {default['estimate']} vs {half['estimate']}", {}
        for steps in (low - 1, high + 1):
            code, _ = _call("POST", "/estimate", {**base, "steps": steps})
            code_gen, _ = _call("POST", "/sound/generate", {"caption": "e2e", "seconds": 2, "modelId": full["id"], "steps": steps})
            if (code, code_gen) != (422, 422):
                return "fail", f"steps {steps} answered {code}/{code_gen}, wanted 422", {}
        return "pass", "", {"default": default["estimate"]["seconds"], "half": half["estimate"]["seconds"]}

    def _library_crud():
        folder = Path(str(runtime.get("libraryDir") or ""))
        if not folder.is_absolute():
            return "skip", "runtime did not report the library folder", {}
        folder.mkdir(parents=True, exist_ok=True)
        item_id = f"{int(time.time())}_{uuid.uuid4().hex[:8]}"
        audio = b"fLaC" + bytes(range(256)) * 4
        (folder / f"{item_id}.flac").write_bytes(audio)
        (folder / f"{item_id}.json").write_text(json.dumps({
            "id": item_id, "kind": "track", "title": "E2E synthetic", "caption": "e2e", "tags": [],
            "createdAt": int(time.time()), "updatedAt": int(time.time()), "audio": ".flac"}), encoding="utf-8")
        state["cleanup"].append(item_id)
        code, listed = _call("GET", "/library?q=E2E%20synthetic")
        if code != 200 or item_id not in [i["id"] for i in listed["items"]]:
            return "fail", "the synthetic item is not listed", {}
        code, updated = _call("POST", f"/library/{item_id}", {"title": "E2E renamed", "tags": ["e2e"]})
        if code != 200 or (updated["title"], updated["tags"]) != ("E2E renamed", ["e2e"]):
            return "fail", f"rename / tag: HTTP {code} {updated}", {}
        status, part, content_range = _ranged(f"/library/{item_id}/audio", 4, 103)
        if status != 206 or part != audio[4:104] or not content_range.startswith("bytes 4-103/"):
            return "fail", f"Range: HTTP {status}, {len(part)} bytes, {content_range!r}", {}
        if _call("GET", "/library/..%2F..%2Fetc/audio")[0] not in (400, 404) or _call("GET", "/library/1_x")[0] != 400:
            return "fail", "a bad id was not refused", {}
        code, _ = _call("DELETE", f"/library/{item_id}")
        if code != 200 or (folder / f"{item_id}.flac").exists():
            return "fail", f"delete: HTTP {code}", {}
        state["cleanup"].remove(item_id)
        return "pass", "", {}

    def _title_and_folder():
        """B1522: a title names the file and its tags, a chosen folder gets the copy (e2e_phases/music_title_folder.py)."""
        from e2e_phases.music_title_folder import check

        return check(_call)

    def _real_generation():
        turbo = state.get("turbo") or {}
        if not runtime.get("installed") or not turbo.get("availableLocally"):
            return "skip", "music pack or ACE-Step 1.5 turbo weights not installed", {}
        started = time.perf_counter()
        code, body = _call("POST", "/generate", {"caption": "e2e check, soft piano", "instrumental": True,
                                                 "seconds": 20, "seed": 7, "title": "E2E music"}, timeout=600.0)
        if code != 200 or not (body or {}).get("items"):
            return "fail", f"generate: HTTP {code} {str(body)[:200]}", {}
        item = body["items"][0]
        state["cleanup"].append(item["id"])
        code, data = suite._voice_http("GET", f"/api/music/library/{item['id']}/audio", timeout=60.0)
        if code != 200 or not data.startswith(b"fLaC"):
            return "fail", f"audio: HTTP {code}", {}
        if item.get("tagged") and b"chaosengine:{" not in data[:65536]:
            return "fail", "the FLAC has no chaosengine tag", {}
        if (item.get("sampleRate"), item.get("channels")) != (48000, 2) or abs(float(item.get("durationS") or 0) - 20) > 0.1:
            return "fail", f"track facts wrong: {item}", {}
        peak = body.get("peakFootprintGb")
        if isinstance(peak, (int, float)) and peak > 26:
            return "fail", f"peak footprint {peak} GB is above the 26 GB guard", {}
        vram = (body.get("timings") or {}).get("vram_peak_gb")
        if runtime.get("lane") == "cuda" and not (isinstance(vram, (int, float)) and 0 < vram <= 24):
            # FU-139: the CUDA lane reports the torch VRAM peak; the 2B turbo measured 8.6 GB on a 4090.
            return "fail", f"CUDA VRAM peak missing or above 24 GB: {vram!r}", {}
        return "pass", "", {"wallSeconds": round(time.perf_counter() - started, 1), "jobSeconds": body.get("seconds"),
                            "peakFootprintGb": peak, "vramPeakGb": vram, "lane": runtime.get("lane"), "bytes": len(data)}

    def _platform_reason():
        """FU-139: the lane matches the host; without a lane install is refused (checks in e2e_phases/music_platform.py)."""
        from e2e_phases.music_platform import check

        return check(_call, runtime)

    def _real_sound():
        """FU-274: one real Stable Audio 3 clip on CUDA (checks in e2e_phases/music_platform.py)."""
        from e2e_phases.music_platform import real_sound

        return real_sound(lambda m, p, b=None: _call(m, p, b, timeout=600.0),
                          lambda path: suite._voice_http("GET", path, timeout=60.0), runtime, state["cleanup"])

    def _ace_music():
        """ACE Music: row, licence link, limits and, when installed, a real song (e2e_phases/music_platform.py)."""
        from e2e_phases.music_platform import ace_music

        return ace_music(lambda m, p, b=None: _call(m, p, b, timeout=2400.0),
                         lambda path: suite._voice_http("GET", path, timeout=60.0), runtime, state["cleanup"])

    try:
        for name, fn in [
            ("runtime route shape", _runtime_shape),
            ("lane matches the host: MLX, CUDA (music and sounds) or one reason and install refused", _platform_reason),
            ("catalog row carries the licence and UI fields", _catalog),
            ("estimate answers; out-of-range requests are refused", _estimate_and_validation),
            ("sound steps: range in the catalog, scaled estimate, out-of-range refused", _sound_steps),
            ("library list, rename, tag, Range audio and delete on a synthetic item", _library_crud),
            ("a title names the file and the FLAC tags, a chosen folder gets the copy; a bad folder is refused (B1522)",
             _title_and_folder),
            ("Copy now: weight-copy status fields, Cancel with nothing running (D-100)",
             lambda: _rtx4090.weight_copy_status(suite)),
            ("a real 20 s instrumental on MLX or CUDA (skips without the music pack or weights)", _real_generation),
            ("a real 5 s Stable Audio 3 sound on CUDA (skips elsewhere or without the sounds pack or weights)", _real_sound),
            ("ACE Music: licence link, text limit and, with its pack and weights, a real 20 s song", _ace_music),
        ]:
            phase.checks.append(suite._check(name, fn))
    finally:
        for item_id in state["cleanup"]:
            _call("DELETE", f"/library/{item_id}")
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase
