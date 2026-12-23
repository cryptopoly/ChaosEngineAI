"""Film sound layers (B1491) against a live backend, with no sound made.

A film of four shots in two places is two scenes: the ambience route lists them, none with a bed, and no clip with
music. The layer volumes, the levelling and the dip under speech are saved and read back, and a value out of range is
refused. Keeping a shot's clip music is saved. With no sound model and no clip sound here, Make the ambience is
refused with the reason; with a sound model ready it is not started (it would make real sound) and the check says so,
but Do the rest's sound step must then count the two beds. A place the brief only mentions gives the bed no words
(checked in process). Turning the beds off leaves nothing to make.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

from typing import Any

from e2e_phases.clean_up import removes_projects
from e2e_phases.studio_flow import _Api


@removes_projects
def check(suite: Any, made: list[str]):
    api = _Api(suite)
    try:
        pid = api.create("e2e sound layers")
        made.append(pid)
        base = f"/api/storyboard/projects/{pid}"
        api.op("add_reference", {"kind": "place", "name": "Pier", "description": "A wooden pier at night."})
        api.op("add_reference", {"kind": "place", "name": "Cabin", "description": "A small cabin by a stove."})
        pier, cabin = (r["id"] for r in api.project["references"]["places"])
        for n, place in enumerate((pier, None, cabin, None)):
            api.op("add_shot", {"title": f"Shot {n + 1}", "stillPrompt": "the sea", "seconds": 3,
                                **({"referenceImages": [place]} if place else {})})

        code, state = api.call("GET", f"{base}/ambience")
        if code != 200 or len((state or {}).get("scenes") or []) != 2 or state.get("left") != 2:
            return "fail", f"two scenes, no bed yet: HTTP {code} {state}", {}
        if [s.get("place") for s in state["scenes"]] != ["Pier", "Cabin"] or state.get("music"):
            return "fail", f"the scenes should follow the places, with no clip music: {state}", {}

        change = {"musicDb": -4, "dialogueDb": 2, "clipDb": -3, "ambienceDb": -6, "duckDb": 6, "levelClips": False}
        api.op("edit_project", {"export": {"sound": change}})
        saved = api.project["export"].get("sound") or {}
        if any(saved.get(k) != v for k, v in change.items()) or saved.get("ambience") is not True:
            return "fail", f"the sound settings should be saved as sent: {saved}", {}
        code, refused = api.call("POST", f"{base}/ops", {"revision": api.project["revision"], "op": "edit_project",
                                                         "args": {"export": {"sound": {"musicDb": 40}}}})
        if code == 200:
            return "fail", f"a layer volume out of range should be refused: {refused}", {}
        first = api.project["shots"][0]["id"]
        api.op("edit_shot", {"shotId": first, "keepClipMusic": True})
        if api.project["shots"][0].get("keepClipMusic") is not True:
            return "fail", "keeping a clip's music should be saved on the shot", {}

        detail: dict[str, Any] = {"how": state.get("how"), "model": (state.get("model") or {}).get("name")}
        if state.get("how") == "model":
            code, lead = api.call("GET", f"{base}/lead")
            sound = next((s for s in ((lead or {}).get("rest") or {}).get("steps") or [] if s.get("id") == "timeline"), {})
            if sound.get("ambience") != 2:
                return "fail", f"Do the rest's sound step should count two beds: {sound}", detail
            detail["make"] = "not tried: a sound model is ready and it would make real sound"
        else:
            code, answer = api.call("POST", f"{base}/ambience/make", {})
            if code != 400:
                return "fail", f"Make the ambience with nothing to make it from should be refused: HTTP {code} {answer}", detail
            detail["make"] = "refused"

        # The bed's words (in process, B1525 fix D): a place the brief only mentions ("move to the city") adds no sound.
        import sys
        from pathlib import Path

        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        from backend_service.storyboard.ambience import brief_here

        kept = brief_here("Ada sits in the kitchen. Ben wants to move to the city; she says no. Rain falls.", {"kitchen"})
        if "city" in kept or "Rain falls." not in kept:
            return "fail", f"the brief's words about the kitchen should leave out the city: {kept!r}", detail

        api.op("edit_project", {"export": {"sound": {"ambience": False}}})
        code, state = api.call("GET", f"{base}/ambience")
        if code != 200 or state.get("left") != 0:
            return "fail", f"with the beds off nothing is left to make: {state}", detail
        return "pass", "", detail
    except RuntimeError as exc:
        return "fail", str(exc), {}
