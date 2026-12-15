"""The Clips step's sizes (WP5) against a live backend, with no model and nothing rendered: every shot starts at the
draft size, ``set_clip_size`` switches one shot or all of them in one Undo each, the guide's quality block names the
draft clip size, the clip size in use per shot and the shots that ask for the full size with a draft in the film, and
the estimate prices clips at either size and says which ones do not fit.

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

    code, created = api("POST", "/api/storyboard/projects", {"name": "e2e clip sizes", "defaults": {}})
    project = (created or {}).get("project") if isinstance(created, dict) else None
    if code != 200 or not project:
        return "fail", f"could not make a project: HTTP {code}", {}
    pid = project["id"]
    base = f"/api/storyboard/projects/{pid}"
    state = {"revision": project["revision"]}

    def op(name: str, args: dict[str, Any]) -> tuple[int, Any]:
        code, body = api("POST", f"{base}/ops", {"revision": state["revision"], "op": name, "args": args})
        if code == 200:
            state["revision"] = body["project"]["revision"]
        return code, body

    try:
        for n in range(3):
            code, body = op("add_shot", {"stillPrompt": f"a lighthouse at dusk {n}", "seconds": 4})
            if code != 200:
                return "fail", f"add_shot: HTTP {code}", {}
        shots = [s["id"] for s in body["project"]["shots"]]
        if [s.get("clipSize") for s in body["project"]["shots"]] != ["draft"] * 3:
            return "fail", "new shots do not start at the draft size", {}
        quality = (body.get("guide") or {}).get("quality") or {}
        if not {"draftClipSize", "clipSizes", "smallClips"} <= set(quality):
            return "skip", "the clip sizes are not in this build's guide", {}
        code, body = op("set_clip_size", {"size": "full", "shotIds": None})
        if code != 200 or [s["clipSize"] for s in body["project"]["shots"]] != ["full"] * 3:
            return "fail", f"all to full: HTTP {code}", {}
        code, body = op("set_clip_size", {"size": "draft", "shotIds": [shots[1]]})
        sizes = [s["clipSize"] for s in body["project"]["shots"]] if code == 200 else None
        if sizes != ["full", "draft", "full"]:
            return "fail", f"one shot to draft: HTTP {code} {sizes}", {}
        code, undone = api("POST", f"{base}/undo", {"revision": state["revision"]})
        if code != 200 or [s["clipSize"] for s in undone["project"]["shots"]] != ["full"] * 3:
            return "fail", f"undo of one shot's size: HTTP {code}", {}
        state["revision"] = undone["project"]["revision"]
        code, bad = api("POST", f"{base}/ops", {"revision": state["revision"], "op": "set_clip_size", "args": {"size": "huge"}})
        if code not in (400, 422):  # the op route refuses bad args before anything changes
            return "fail", f"a size that is not draft or full answered HTTP {code}", {}
        quality = undone["guide"]["quality"]
        draft, target = quality["draftClipSize"], quality["target"]
        if not (0 < draft["width"] * draft["height"] < target["width"] * target["height"]):
            return "fail", f"the draft clip size {draft} is not smaller than the film's {target}", {}
        if quality["clipSizes"] != {sid: None for sid in shots} or quality["smallClips"] != []:
            return "fail", f"sizes in use before any clip: {quality['clipSizes']} {quality['smallClips']}", {}
        priced = {}
        for size in (True, False):
            code, est = api("POST", f"{base}/estimate", {"what": "clip", "shotIds": shots, "draft": size})
            if code != 200 or est.get("clips") != 3 or "tooLong" not in est or est.get("basis") not in ("measured", "estimated", None):
                return "fail", f"clip estimate (draft={size}): HTTP {code} {est}", {}
            priced["draft" if size else "full"] = est.get("seconds")
        return "pass", "", {"draftClipSize": draft, "target": target, "seconds": priced}
    finally:
        api("DELETE", f"{base}?revision={state['revision']}")
