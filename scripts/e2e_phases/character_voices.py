"""One voice per character (B1489) against a live backend, with no speech made.

A film with two characters and a shot whose lines name them: the lines are saved with the characters' ids, a line with
no speaker is the narrator's, a name not in the cast is refused, and a character's voice is set and read back. The lines
route counts the lines to speak and the voice suggestion route answers without writing anything. Do the rest's plan lists
the lines on the sound step. When no voice can speak, Speak the lines is refused with the reason; when one can, it is not
started (it would make real speech) and the check says so. Removing a character turns their lines into narrator lines.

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
        pid = api.create("e2e character voices")
        made.append(pid)
        base = f"/api/storyboard/projects/{pid}"
        api.op("set_plan", {"brief": "Mara and Tom talk at the harbour.", "filmSeconds": 8})
        api.op("add_characters", {"characters": [{"name": "Mara", "description": "a young woman"},
                                                 {"name": "Tom", "description": "an old man"}]})
        mara, tom = (c["id"] for c in api.project["references"]["characters"])
        api.op("add_shot", {"title": "Harbour", "stillPrompt": "a quiet harbour at dusk", "seconds": 4})
        shot = api.project["shots"][0]["id"]
        api.op("set_lines", {"shotId": shot, "lines": [{"speaker": "mara", "text": "Is the boat back?"},
                                                       {"speaker": "Tom", "text": "Not yet."},
                                                       {"speaker": "", "text": "The tide turned."}]})
        lines = api.project["shots"][0].get("lines") or []
        if [(ln["speaker"], ln["text"]) for ln in lines] != [(mara, "Is the boat back?"), (tom, "Not yet."), (None, "The tide turned.")]:
            return "fail", f"lines should be saved with cast ids and a narrator line: {lines}", {}
        code, refused = api.call("POST", f"{base}/ops", {"revision": api.project["revision"], "op": "set_lines",
                                                         "args": {"shotId": shot, "lines": [{"speaker": "Nobody", "text": "Hi."}]}})
        if code == 200:
            return "fail", f"a speaker not in the cast should be refused: {refused}", {}
        api.op("edit_reference", {"refId": mara, "voice": "af_bella"})
        if api.ref("characters", mara).get("voice") != "af_bella":
            return "fail", f"a character's voice should be saved: {api.ref('characters', mara)}", {}

        code, state = api.call("GET", f"{base}/lines")
        if code != 200 or (state or {}).get("total") != 3 or (state or {}).get("left") != 3:
            return "fail", f"three lines, none spoken: HTTP {code} {state}", {}
        revision = api.project["revision"]
        code, suggested = api.call("POST", f"{base}/voices/suggest", {})
        if code != 200 or not isinstance((suggested or {}).get("voices"), dict):
            return "fail", f"voice suggestion: HTTP {code} {suggested}", {}
        if mara in suggested["voices"]:
            return "fail", f"a character with a voice should not be given another: {suggested}", {}
        code, body = api.call("GET", base)
        if ((body or {}).get("project") or {}).get("revision") != revision:
            return "fail", "the voice suggestion should write nothing", {}

        code, lead = api.call("GET", f"{base}/lead")
        sound = next((s for s in ((lead or {}).get("rest") or {}).get("steps") or [] if s.get("id") == "timeline"), {})
        if sound.get("lines") != 3:
            return "fail", f"Do the rest's sound step should count the lines: {sound}", {}
        detail: dict[str, Any] = {"speech": state.get("speech")}
        if state.get("speech"):
            code, answer = api.call("POST", f"{base}/lines/speak", {})
            if code != 400:
                return "fail", f"Speak the lines with no voice ready should be refused: HTTP {code} {answer}", {}
            detail["speakRefused"] = True
        else:
            detail["speakRefused"] = "not tried: a voice is ready and it would make real speech"

        api.op("remove_reference", {"refId": tom})
        speakers = [ln["speaker"] for ln in api.project["shots"][0]["lines"]]
        if speakers != [mara, None, None]:
            return "fail", f"a removed character's lines should go to the narrator: {speakers}", {}
        return "pass", "", detail
    except RuntimeError as exc:
        return "fail", str(exc), {}
