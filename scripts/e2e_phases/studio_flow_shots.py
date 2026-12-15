"""The Shots step (WP4) against a live backend, with no model and nothing rendered: the plan status names the longest
shot to plan (``shotCap``); a written shot list lands as the film's shots (``apply_plan`` replace, as Suggest shots
does) and one Undo takes it away; Extend adds a shot that starts from the one before with the same cast; who is in a
shot is set with ``set_shot_cast``; "Spread N s over the shots" (``set_lengths``) brings the shots to the film's
length in one Undo, and the Shots step then reads done; a shot with no words reads ``blank``.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import json
from typing import Any


def check(suite: Any):
    def api(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=30.0)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, None

    code, created = api("POST", "/api/storyboard/projects", {"name": "e2e studio flow shots", "defaults": {}})
    project = ((created or {}).get("project") or {}) if isinstance(created, dict) else {}
    pid = project.get("id")
    if code != 200 or not pid:
        return "fail", f"could not make a project: HTTP {code}", {}
    base = f"/api/storyboard/projects/{pid}"
    state = {"revision": project.get("revision"), "payload": created}

    def op(name: str, args: dict[str, Any]) -> tuple[int, Any]:
        code, payload = api("POST", f"{base}/ops", {"revision": state["revision"], "op": name, "args": args})
        if code == 200:
            state["revision"], state["payload"] = payload["project"]["revision"], payload
        return code, payload

    def undo() -> tuple[int, Any]:
        code, payload = api("POST", f"{base}/undo", {"revision": state["revision"]})
        if code == 200:
            state["revision"], state["payload"] = payload["project"]["revision"], payload
        return code, payload

    def shots_stage() -> dict[str, Any]:
        stages = ((state["payload"].get("guide") or {}).get("stages") or {}).get("stages") or []
        return next((s for s in stages if s.get("id") == "shots"), {})

    try:
        code, status = api("GET", f"{base}/plan/status")
        cap = (status or {}).get("shotCap") or {}
        if code != 200 or not 0 < float(cap.get("seconds") or 0) <= 10 or cap.get("reason") not in ("memory", "model"):
            return "fail", f"plan status has no shot cap: HTTP {code} {status}", {}
        for name, args in (("set_plan", {"brief": "A lighthouse keeper lights the lamp in a storm.", "filmSeconds": 30}),
                           ("add_reference", {"kind": "character", "name": "Mia", "description": "a keeper in a yellow coat"})):
            code, payload = op(name, args)
            if code != 200:
                return "fail", f"{name}: HTTP {code} {payload}", {}
        mia = state["payload"]["project"]["references"]["characters"][0]["id"]
        written = [{"title": f"Shot {n}", "stillPrompt": f"Mia, picture {n}", "motionPrompt": "slow push in", "seconds": 4,
                    "referenceImages": [mia] if n != 2 else []} for n in (1, 2, 3)]
        code, payload = op("apply_plan", {"mode": "replace", "shots": written})
        if code != 200 or len(payload["project"]["shots"]) != 3:
            return "fail", f"Suggest shots did not land: HTTP {code}", {}
        code, payload = undo()
        if code != 200 or payload["project"]["shots"]:
            return "fail", f"one Undo did not take the written shots away: HTTP {code}", {}
        code, payload = api("POST", f"{base}/redo", {"revision": state["revision"]})
        if code != 200 or len(payload["project"]["shots"]) != 3:
            return "fail", f"Redo did not bring the shots back: HTTP {code}", {}
        state["revision"], state["payload"] = payload["project"]["revision"], payload
        first, second = (s["id"] for s in payload["project"]["shots"][:2])
        code, payload = op("extend_shot", {"shotId": first})
        added = (payload or {}).get("project", {}).get("shots", [{}, {}])[1] if code == 200 else {}
        if code != 200 or added.get("startFrom") != "previous-shot" or added.get("referenceImages") != [mia]:
            return "fail", f"Extend: HTTP {code} {added}", {}
        code, payload = op("set_shot_cast", {"shotId": second, "characters": [mia]})
        if code != 200 or next(s for s in payload["project"]["shots"] if s["id"] == second)["referenceImages"] != [mia]:
            return "fail", f"set_shot_cast: HTTP {code}", {}
        if shots_stage().get("short", {}).get("code") != "length":
            return "fail", f"16 s of 30 should read as a length to fix: {shots_stage()}", {}
        lengths = {s["id"]: 7.5 for s in state["payload"]["project"]["shots"]}
        code, payload = op("set_lengths", {"seconds": lengths})
        if code != 200 or shots_stage().get("status") != "done":
            return "fail", f"Spread to 30 s: HTTP {code} {shots_stage()}", {}
        code, payload = undo()
        if code != 200 or sum(s["seconds"] for s in payload["project"]["shots"]) != 16:
            return "fail", f"one Undo did not bring every length back: HTTP {code}", {}
        code, payload = op("add_shot", {})
        if code != 200 or shots_stage().get("short", {}).get("code") != "blank":
            return "fail", f"a shot with no words should read blank: {shots_stage()}", {}
        return "pass", "", {"shotCap": cap, "shots": len(state["payload"]["project"]["shots"])}
    finally:
        code, _ = api("DELETE", f"{base}?revision={state['revision']}")
        if code == 409:  # the revision moved: read it and delete
            _, latest = api("GET", base)
            api("DELETE", f"{base}?revision={((latest or {}).get('project') or {}).get('revision')}")
