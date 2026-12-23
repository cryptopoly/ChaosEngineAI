"""Studio flow, Overview (WP1) against a live backend, with no model and nothing rendered: a new project's defaults
carry a model for every kind (music, effects, the writer, null as Automatic and "none" as none), Overview's length
choices save from 15 s to 5 min and anything from 5 to 600 s, longer or shorter is refused, the time estimates
"What it takes" reads answer with a Measured or Estimated basis, two equal shots cost what each costs alone (so Clips,
Export and Overview agree, ST-13), and "Tidy it up for me" refuses an empty brief and,
with no chat model loaded, says so instead of guessing.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import json
from typing import Any

from e2e_phases.clean_up import removes_projects

LENGTHS = (15, 30, 45, 60, 90, 120, 180, 300, 75)


@removes_projects
def check(suite: Any, projects: list[str]):
    def api(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=30.0)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, None

    defaults = {"musicModel": "none", "soundModel": None, "chatModel": None}
    code, made = api("POST", "/api/storyboard/projects", {"name": "e2e flow overview", "defaults": defaults})
    project = (made or {}).get("project") if isinstance(made, dict) else None
    if code != 200 or not project:
        return "fail", f"could not make a project: HTTP {code} {made}", {}
    pid = project["id"]
    projects.append(pid)
    try:
        d = project["defaults"]
        if d.get("musicModel") != "none" or "soundModel" not in d or "chatModel" not in d:
            return "fail", f"a new project's defaults miss a model kind: {d}", {}
        base = f"/api/storyboard/projects/{pid}"

        def op(name: str, args: dict[str, Any], want: int = 200) -> Any:
            nonlocal project
            code, out = api("POST", f"{base}/ops", {"revision": project["revision"], "op": name, "args": args})
            if code != want:
                raise AssertionError(f"{name} {args}: HTTP {code} {out}")
            if code == 200:
                project = out["project"]
            return out

        op("edit_project", {"defaults": {"musicModel": None, "soundModel": "none", "chatModel": "e2e-writer"}})
        d = project["defaults"]
        if (d.get("musicModel"), d.get("soundModel"), d.get("chatModel")) != (None, "none", "e2e-writer"):
            return "fail", f"the Models card's choices did not save: {d}", {}
        for seconds in LENGTHS:
            op("set_plan", {"filmSeconds": seconds})
            if project["plan"].get("filmSeconds") != seconds:
                return "fail", f"length {seconds} s saved as {project['plan'].get('filmSeconds')}", {}
        for bad in (4, 601):
            op("set_plan", {"filmSeconds": bad}, want=400)
        op("add_shot", {"title": "One", "stillPrompt": "a frozen lake at dawn", "seconds": 5})
        ids = [shot["id"] for shot in project["shots"]]
        for what, draft in (("still", False), ("clip", True), ("clip", False)):
            code, est = api("POST", f"{base}/estimate", {"what": what, "shotIds": ids, "draft": draft})
            if code != 200 or (est or {}).get("basis") not in ("measured", "estimated", None):
                return "fail", f"estimate {what} draft={draft}: HTTP {code} {est}", {}
        op("add_shot", {"title": "Two", "stillPrompt": "a fox on the ice", "seconds": 5})
        both = [shot["id"] for shot in project["shots"]]
        costs = []
        for shot_ids in ([both[0]], [both[1]], both):
            code, est = api("POST", f"{base}/estimate", {"what": "clip", "shotIds": shot_ids, "draft": False})
            costs.append((est or {}).get("seconds") if code == 200 else f"HTTP {code}")
        one, two, total = costs
        if (one, two) == (None, None):  # no time known for this model: then the total has none either
            agree = total is None
        else:
            agree = all(isinstance(c, (int, float)) for c in costs) and one == two and abs(total - one - two) <= 1
        if not agree:
            return "fail", f"two equal shots cost {costs}: together they should cost the sum of each alone", {}
        code, out = api("POST", f"{base}/brief/tidy", {"brief": "   "})
        if code == 404:
            return "skip", "the brief writer is not in this build", {}
        if code != 400 or ((out or {}).get("detail") or {}).get("code") != "no-brief":
            return "fail", f"tidy with no brief: HTTP {code} {out}", {}
        _, workspace = api("GET", "/api/workspace")
        loaded = ((workspace or {}).get("runtime") or {}).get("loadedModel")
        if not loaded:
            code, out = api("POST", f"{base}/brief/tidy", {"brief": "a fox crosses a lake"})
            if code != 409 or ((out or {}).get("detail") or {}).get("code") != "no-model":
                return "fail", f"tidy with no chat model loaded: HTTP {code} {out}", {}
        return "pass", "", {"lengths": list(LENGTHS), "writerLoaded": bool(loaded), "clipSeconds": costs}
    except AssertionError as exc:
        return "fail", str(exc), {}
