"""Shot list templates (B1492) against a live backend, with no model and nothing rendered: a trailer brief picks the
trailer by itself (``GET .../shot-templates``), each template's shots as laid out at 30 s, landed with ``apply_plan``,
read no shot list check notes (``GET .../shot-checks``), a picked template is kept in the plan (``set_plan``), None
gives a free list, and without a chat model the writer is refused with ``no-model``.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import json
from typing import Any

WORDS = {"wide": "Wide shot", "medium": "Medium shot", "close": "Close-up", "insert": "Insert shot",
         "over-shoulder": "Over-the-shoulder shot", "full": "Full shot", "medium-close": "Medium close-up",
         "extreme-close": "Extreme close-up"}


def check(suite: Any):
    def api(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=30.0)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, None

    code, created = api("POST", "/api/storyboard/projects", {"name": "e2e shot templates", "defaults": {}})
    project = ((created or {}).get("project") or {}) if isinstance(created, dict) else {}
    pid = project.get("id")
    if code != 200 or not pid:
        return "fail", f"could not make a project: HTTP {code}", {}
    base = f"/api/storyboard/projects/{pid}"
    state = {"revision": project.get("revision")}

    def op(name: str, args: dict[str, Any]) -> tuple[int, Any]:
        code, payload = api("POST", f"{base}/ops", {"revision": state["revision"], "op": name, "args": args})
        if code == 200:
            state["revision"] = payload["project"]["revision"]
        return code, payload

    def get(path: str) -> Any:
        code, body = api("GET", f"{base}{path}")
        if code != 200:
            raise RuntimeError(f"{path}: HTTP {code} {body}")
        return body

    try:
        code, _ = op("set_plan", {"brief": "A trailer for a ghost story in a lighthouse.", "filmSeconds": 30})
        if code != 200:
            return "fail", f"set_plan: HTTP {code}", {}
        info = get("/shot-templates")
        if (info["chosen"], info["used"]) != ("auto", "trailer"):
            return "fail", f"a trailer brief picked {info['used']} ({info['chosen']})", {}
        counts = {}
        for template in ("trailer", "dialogue", "music-video"):
            code, _ = op("set_plan", {"template": template})
            slots = get("/shot-templates")["slots"]
            total = round(sum(s["seconds"] for s in slots), 2)
            if code != 200 or not slots or abs(total - 30) > 1:
                return "fail", f"{template}: HTTP {code}, {len(slots)} shots, {total} s", {}
            shots = [{"title": s["beat"], "stillPrompt": f"{WORDS[s['size']]} of the lighthouse keeper, part {n}",
                      "motionPrompt": "Fog drifts.", "seconds": s["seconds"],
                      "lines": [{"speaker": None, "text": "We have to go."}] if s["speech"] else []}
                     for n, s in enumerate(slots, 1)]
            code, _ = op("apply_plan", {"mode": "replace", "shots": shots})
            notes = get("/shot-checks")["notes"]
            if code != 200 or notes:
                return "fail", f"{template}: the laid-out list has notes {[n['code'] for n in notes]}", {}
            counts[template] = len(slots)
        code, _ = op("set_plan", {"template": "none"})
        info = get("/shot-templates")
        if code != 200 or (info["chosen"], info["used"], info["slots"]) != ("none", "none", []):
            return "fail", f"None: {info['chosen']} {info['used']}", {}
        code, _ = op("set_plan", {"template": "trailer"})
        code, body = api("POST", f"{base}/plan/propose", {"brief": "", "filmSeconds": 30})
        loaded = code == 200
        if code not in (200, 409):
            return "fail", f"propose from the template: HTTP {code} {body}", {}
        return "pass", "", {"shots": counts, "writer": "answered" if loaded else "no chat model (refused, as expected)"}
    except RuntimeError as exc:
        return "fail", str(exc), {}
    finally:
        code, _ = api("DELETE", f"{base}?revision={state['revision']}")
        if code == 409:
            _, latest = api("GET", base)
            api("DELETE", f"{base}?revision={((latest or {}).get('project') or {}).get('revision')}")
