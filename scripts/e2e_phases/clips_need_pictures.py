"""Clips wait for their pictures (B1525 fix D) against a live backend, with nothing rendered.

A film with a character in every shot and no shot picture: the lead's ``storyboard_generate`` with what "clip" is
refused in words (make the stills first) and starts no batch, Do the rest's plan is on the pictures step, and the
guide lists no clip made without its picture (``guide.noPicture``). In process, on the step the live plan reports, the
lead's rules refuse a plain ``generate_image`` the film would not use (B1525 fix K).

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

from typing import Any

from e2e_phases.clean_up import removes_projects
from e2e_phases.studio_flow import _Api


@removes_projects
def check(suite: Any, made: list[str]):
    api = _Api(suite)
    code, access = api.call("GET", "/api/agent/access")
    if code == 404:
        return "skip", "agent bridge not present in this build", {}
    was_on = bool(isinstance(access, dict) and access.get("enabled"))
    try:
        pid = api.create("e2e clips need pictures")
        made.append(pid)
        api.op("set_flow", {"styleSkipped": True})
        api.op("add_reference", {"kind": "character", "name": "Iris", "description": "a woman in her seventies",
                                 "inEveryShot": True})
        for n in range(2):
            api.op("add_shot", {"title": f"Shot {n + 1}", "stillPrompt": "Iris at the kitchen table", "seconds": 3})
        api.call("POST", "/api/agent/access", {"enabled": True})
        code, called = api.call("POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "storyboard_generate",
            "arguments": {"project_id": pid, "revision": api.project["revision"], "what": "clip"}}})
        result = (called or {}).get("result") or {}
        text = str(((result.get("content") or [{}])[0]).get("text"))
        if code != 200 or not result.get("isError") or "Make the stills first" not in text:
            return "fail", f"a clip with no shot picture should be refused: HTTP {code} {text[:200]}", {}
        code, body = api.call("GET", f"/api/storyboard/projects/{pid}")
        project, guide = (body or {}).get("project") or {}, (body or {}).get("guide") or {}
        if project.get("batches"):
            return "fail", f"the refused call started a batch: {project.get('batches')}", {}
        if guide.get("noPicture") != []:
            return "fail", f"no clip is made, so none lacks its picture: {guide.get('noPicture')}", {}
        code, lead = api.call("GET", f"/api/storyboard/projects/{pid}/lead")
        current = ((lead or {}).get("rest") or {}).get("current")
        if code == 200 and current not in (None, "cast", "pictures"):
            return "fail", f"Do the rest should be on the cast or pictures step, not {current}", {}
        off_plan = None
        if current:
            from backend_service.lead.guard import LeadGuard

            refused = LeadGuard(pid, lambda kind: ["m"], rest_step=lambda: current).check(
                "generate_image", {"prompt": "Portrait of Iris"})
            off_plan = refused.text if refused else None
            if not off_plan or "does not use" not in off_plan:
                return "fail", f"a plain generate_image on the {current} step should be refused: {off_plan}", {}
        return "pass", "", {"refusal": text[:120], "restStep": current, "offPlan": (off_plan or "")[:120]}
    finally:
        api.call("POST", "/api/agent/access", {"enabled": was_on})
