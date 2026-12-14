"""The project lead (D0230) against a live backend, with no model and nothing rendered: a project has one lead
thread that never shows in the chat list, the ready check answers with its lines and sizes, Start without a loaded
chat model is refused, bad grants are refused, Stop on an idle lead is harmless, a plain chat gets no Studio tools
and has no way to start a run, and deleting the project drops its lead thread.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import json
from typing import Any


def check(suite: Any):
    def api(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, path, body=body, content_type="application/json" if body else None, timeout=15.0)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, None

    code, created = api("POST", "/api/storyboard/projects", {"name": "e2e project lead", "defaults": {}})
    pid = ((created or {}).get("project") or {}).get("id") if isinstance(created, dict) else None
    if code != 200 or not pid:
        return "fail", f"could not make a project: HTTP {code}", {}
    base = f"/api/storyboard/projects/{pid}/lead"
    deleted = False
    try:
        code, lead = api("POST", base)
        if code == 404:
            return "skip", "the project lead is not in this build", {}
        sid = (lead or {}).get("sessionId")
        if code != 200 or sid != f"lead-{pid}" or (lead or {}).get("run") is not None:
            return "fail", f"a new project's lead: HTTP {code} {lead}", {}
        code, workspace = api("GET", "/api/workspace")
        if any(str(s.get("id", "")).startswith("lead-") for s in (workspace or {}).get("chatSessions") or []):
            return "fail", "a lead's thread is in the chat list", {}
        code, ready = api("GET", f"{base}/ready")
        lines = {line.get("id") for line in (ready or {}).get("lines") or []}
        if code != 200 or not {"pictures", "clips"} <= lines or not {"720p", "1080p", "2160p"} <= set((ready or {}).get("resolutions") or {}):
            return "fail", f"ready check: HTTP {code} {ready}", {}
        for bad in ({"grant": "always"}, {"hours": 13}, {"hours": 0}):
            code, _ = api("POST", f"{base}/start", bad)
            if code != 422:
                return "fail", f"start accepted {bad} (HTTP {code})", {}
        _, runtime = api("GET", "/api/workspace")
        loaded = ((runtime or {}).get("runtime") or {}).get("loadedModel")
        if not loaded:
            code, _ = api("POST", f"{base}/start", {"grant": "manual"})
            if code != 409:
                return "fail", f"start with no chat model loaded answered HTTP {code}", {}
        code, stopped = api("POST", f"{base}/stop")
        if code != 200 or ((stopped or {}).get("run") or {}).get("state") not in (None, "stopped"):
            return "fail", f"stop on an idle lead: HTTP {code} {stopped}", {}
        # A plain chat has no run to start: the old start and resume routes are gone.
        code, chat = api("POST", "/api/chat/sessions", {"title": "e2e plain chat"})
        chat_id = ((chat or {}).get("session") or {}).get("id")
        if chat_id:
            try:
                for action in ("start", "resume", "studio-off"):
                    code, _ = api("POST", f"/api/chat/keepgoing/{chat_id}/{action}", {"cap": 5, "grant": "auto", "hours": 2})
                    if code not in (404, 405):
                        return "fail", f"a plain chat could {action} a run (HTTP {code})", {}
            finally:
                api("DELETE", f"/api/chat/sessions/{chat_id}")
        code, _ = api("DELETE", f"/api/storyboard/projects/{pid}")
        deleted = code == 200
        code, statuses = api("GET", "/api/storyboard/lead-status")
        if code != 200 or pid in ((statuses or {}).get("projects") or {}):
            return "fail", f"the lead stayed after its project was deleted: HTTP {code} {statuses}", {}
        return "pass", "", {"sessionId": sid, "readyLines": sorted(lines), "canStart": (ready or {}).get("canStart")}
    finally:
        if not deleted:
            api("DELETE", f"/api/storyboard/projects/{pid}")
