"""Do the rest for me (WP9) against a live backend, with nothing rendered and no turn of a model.

A project with style pictures and a character's pictures, none picked: the lead's snapshot says the rest starts at
Style. With no chat model loaded, "Do the rest" is refused before it picks anything, since the shots after the picks
need the writer (design review B1): nothing is picked and no run starts. A film whose cast the owner skipped keeps it
skipped, and so does the style the owner skipped. A film with no cast (D0244) has its cast to do when a chat model is
loaded (the run asks the writer for it) and skipped when none is. The picks themselves ("Writer's pick", the owner's
own pick taking the mark off) need a run that goes on, so they are checked in pytest and spec 65.

With a chat model loaded the run part is not started (it would send the lead a real turn): the check then reads the
plan and the refusal-free parts only and says so.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

from typing import Any

from e2e_phases.studio_flow import _Api, _own_pictures

def _states(lead: dict[str, Any]) -> dict[str, str]:
    return {s["id"]: s["state"] for s in ((lead or {}).get("rest") or {}).get("steps") or []}


def _delete(api: _Api) -> None:
    """Delete at the project's current revision (the run's picks moved it on since the last op)."""
    if not api.project:
        return
    pid = api.project["id"]
    code, body = api.call("GET", f"/api/storyboard/projects/{pid}")
    revision = ((body or {}).get("project") or {}).get("revision") if code == 200 else None
    if revision is not None:
        api.call("DELETE", f"/api/storyboard/projects/{pid}?revision={revision}")


def check(suite: Any):
    api = _Api(suite)
    other = _Api(suite)
    try:
        pid = api.create("e2e do the rest")
        base = f"/api/storyboard/projects/{pid}/lead"
        api.op("set_plan", {"brief": "A lighthouse keeper keeps the light on through a storm.", "filmSeconds": 30})
        api.op("add_reference", {"kind": "style", "name": "Look", "description": "foggy blue dawn, soft light"})
        style_id = api.project["references"]["styles"][-1]["id"]
        api.op("add_reference", {"kind": "character", "name": "Elara", "description": "a keeper in a yellow coat"})
        char_id = api.project["references"]["characters"][-1]["id"]
        _own_pictures(api, "styles", style_id, 2)
        _own_pictures(api, "characters", char_id, 2)

        code, lead = api.call("GET", base)
        if code != 200 or (lead or {}).get("rest", {}).get("current") != "style":
            return "fail", f"the rest should start at Style: HTTP {code} {(lead or {}).get('rest')}", {}
        if _states(lead).get("cast") != "todo":
            return "fail", f"a character with no picture should be to do: {_states(lead)}", {}

        code, workspace = api.call("GET", "/api/workspace")
        loaded = ((workspace or {}).get("runtime") or {}).get("loadedModel")
        detail: dict[str, Any] = {"chatModelLoaded": bool(loaded)}
        if not loaded:
            code, refused = api.call("POST", f"{base}/start", {"grant": "auto", "hours": 1, "job": "rest"})
            if code != 409:
                return "fail", f"Do the rest with the writer's steps ahead and no chat model should be refused: HTTP {code} {refused}", {}
            code, lead = api.call("GET", base)
            if (lead or {}).get("run") is not None:
                return "fail", f"a refused start should leave no run: {(lead or {}).get('run')}", {}
            code, body = api.call("GET", f"/api/storyboard/projects/{pid}")
            api.project = (body or {}).get("project") or api.project
            style, char = api.ref("styles", style_id), api.ref("characters", char_id)
            picks = (api.project.get("flow") or {}).get("writerPicks") or []
            if style.get("picked") or char.get("picked") or picks:
                return "fail", f"a refused start should pick nothing: style {style.get('picked')}, cast {char.get('picked')}, marks {picks}", {}
            detail["refusedBeforePicks"] = True

        other.create("e2e do the rest, no cast")
        other.op("set_flow", {"styleSkipped": True})
        code, unskipped = other.call("GET", f"/api/storyboard/projects/{other.project['id']}/lead")
        want = "todo" if loaded else "skipped"  # the writer suggests a cast only with a chat model to write it
        if code != 200 or _states(unskipped).get("cast") != want:
            return "fail", f"a film with no cast, chat model loaded {bool(loaded)}: cast should be {want}: {unskipped.get('rest')}", {}
        detail["castWithNoCharacters"] = want
        other.op("set_flow", {"castSkipped": True})
        code, plain = other.call("GET", f"/api/storyboard/projects/{other.project['id']}/lead")
        states = _states(plain)
        if states.get("cast") != "skipped" or states.get("style") != "skipped" or (plain.get("rest") or {}).get("current") != "shots":
            return "fail", f"skipped style and cast should stay skipped: {plain.get('rest')}", {}
        return "pass", "", detail
    except RuntimeError as exc:
        return "fail", str(exc), {}
    finally:
        _delete(api)
        _delete(other)
