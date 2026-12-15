"""The Timeline step's music (WP6) against a live backend: a film's music info (its length is the film's and 10 s
more, the models it can use, a measured or estimated time), the take routes' bounds (1, 2 or 4 takes; a take id that
is not one), and taking the music out of a film with none. When a music model can run, one real take is made
without placing it, picked onto the music lane at 0 with the fade, and taken off again; with none, that part is
skipped and the reason given.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import json
import time
from typing import Any


def check(suite: Any):
    def api(method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 15.0) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=timeout)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, None

    code, created = api("POST", "/api/storyboard/projects", {"name": "e2e timeline music", "defaults": {}})
    project = ((created or {}).get("project") or {}) if isinstance(created, dict) else {}
    pid = project.get("id")
    if code != 200 or not pid:
        return "fail", f"could not make a project: HTTP {code}", {}
    base = f"/api/storyboard/projects/{pid}"
    try:
        code, payload = api("POST", f"{base}/ops", {"revision": project["revision"], "op": "add_shot", "args": {"stillPrompt": "a gate in fog"}})
        if code != 200:
            return "fail", f"add_shot: HTTP {code}", {}
        code, info = api("GET", f"{base}/score")
        if code == 404:
            return "skip", "the Timeline step's music is not in this build", {}
        if code != 200 or not isinstance(info, dict):
            return "fail", f"GET score: HTTP {code}", {}
        if info.get("spareSeconds") != 10 or abs(float(info.get("seconds") or 0) - (float(info.get("filmSeconds") or 0) + 10)) > 1:
            return "fail", f"the music's length is not the film's and 10 s: {info.get('seconds')} for {info.get('filmSeconds')}", {}
        if not isinstance(info.get("models"), list) or not isinstance(info.get("takes"), list):
            return "fail", f"GET score has no models or takes list: {sorted(info)}", {}
        estimate = info.get("estimate")
        if info.get("model") and (not estimate or estimate.get("basis") not in {"measured", "estimated"}):
            return "fail", f"a model can run but the time is not measured or estimated: {estimate}", {}
        code, _ = api("POST", f"{base}/score", {"count": 3})
        if code != 422:
            return "fail", f"3 takes accepted (HTTP {code})", {}
        code, _ = api("POST", f"{base}/score/pick", {"itemId": "../etc"})
        if code != 422:
            return "fail", f"a bad take id accepted (HTTP {code})", {}
        code, cleared = api("POST", f"{base}/score/pick", {"itemId": None})
        if code != 200:
            return "fail", f"taking the music out of a film with none: HTTP {code}", {}
        code, effects = api("GET", f"{base}/effects?seconds=4")
        if code != 200 or not isinstance((effects or {}).get("models"), list):
            return "fail", f"GET effects: HTTP {code}", {}
        detail: dict[str, Any] = {"filmSeconds": info.get("filmSeconds"), "models": [m.get("id") for m in info["models"]],
                                  "model": (info.get("model") or {}).get("id"), "estimate": estimate}
        if not info.get("model"):
            detail["realTake"] = f"skipped: no music model can run ({info.get('reason') or 'none installed'})"
            return "pass", "", detail
        started = time.monotonic()
        code, made = api("POST", f"{base}/score", {"count": 1, "caption": "Slow low strings and a soft piano, calm, building a little, ending quietly.", "place": False}, timeout=900.0)
        took = round(time.monotonic() - started, 1)
        if code != 200 or not (made or {}).get("made"):
            return "fail", f"one real take: HTTP {code} {str(made)[:200]}", {}
        take_id = made["made"][0]
        if any(a.get("kind") == "music" for a in (made.get("project") or {}).get("audio") or []):
            return "fail", "a take made with place false went on the music lane", {}
        code, picked = api("POST", f"{base}/score/pick", {"itemId": take_id})
        music = [a for a in ((picked or {}).get("project") or {}).get("audio") or [] if a.get("kind") == "music"]
        if code != 200 or len(music) != 1 or music[0].get("start") != 0 or not music[0].get("fadeOut"):
            return "fail", f"the picked take is not on the music lane at 0 with a fade: HTTP {code} {music}", {}
        code, info2 = api("GET", f"{base}/score")
        if not any(t.get("id") == take_id and t.get("onLane") for t in (info2 or {}).get("takes") or []):
            return "fail", "the picked take is not marked as in the film", {}
        code, cleared = api("POST", f"{base}/score/pick", {"itemId": None})
        if code != 200 or any(a.get("kind") == "music" for a in ((cleared or {}).get("project") or {}).get("audio") or []):
            return "fail", f"taking the music out left it on the lane: HTTP {code}", {}
        detail["realTake"] = {"id": take_id, "seconds": took}
        return "pass", "", detail
    finally:
        api("DELETE", f"/api/storyboard/projects/{pid}")
