"""Voices that fit (bug N, check 17 Dec) against a live backend, with no speech made.

Iris, a woman in her seventies, is in every shot, so the clip says her line: the lines route lists no voice need for
her (``noFit`` empty of her) and "Pick voices for me" may suggest one, but only one that fits her (a woman's voice the
list calls old, or "Describe a voice" made from her words). Once her line moves to a voice ("Speak it with a voice
instead"), either a voice here fits her, or the lines route names her under ``noFit`` and Do the rest's sound step
leaves her line out of the lines it speaks, rather than read it in a young voice. Fit is judged in process with
``cast_voices.fits`` against the backend's own voice list, so the check holds whatever voices this machine has.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

from typing import Any

from e2e_phases.clean_up import removes_projects
from e2e_phases.rtx4090_pass import _repo_root_on_path
from e2e_phases.studio_flow import _Api


def _sound_lines(api: _Api, base: str) -> int:
    code, lead = api.call("GET", f"{base}/lead")
    step = next((s for s in ((lead or {}).get("rest") or {}).get("steps") or [] if s.get("id") == "timeline"), {})
    return int(step.get("lines") or 0)


@removes_projects
def check(suite: Any, made: list[str]):
    api = _Api(suite)
    try:
        _repo_root_on_path()
        from backend_service.storyboard import cast_voices

        pid = api.create("e2e voices that fit")
        made.append(pid)
        base = f"/api/storyboard/projects/{pid}"
        api.op("add_reference", {"kind": "character", "name": "Iris", "description": "a retired lighthouse keeper, a "
                                 "woman in her seventies with a grey braid", "inEveryShot": True})
        iris = api.project["references"]["characters"][0]["id"]
        api.op("add_shot", {"title": "Kitchen", "stillPrompt": "Iris at the kitchen table", "seconds": 4})
        shot = api.project["shots"][0]["id"]
        api.op("set_lines", {"shotId": shot, "lines": [{"speaker": "Iris", "text": "The sea is my home."}]})
        code, voices = api.call("GET", "/api/voice/voices")
        listed = {v["id"]: v for v in (voices or {}).get("voices") or []}
        want = {"gender": "female", "age": "old"}

        code, state = api.call("GET", f"{base}/lines")
        if code != 200 or not isinstance((state or {}).get("noFit"), list):
            return "fail", f"the lines route should answer noFit: HTTP {code} {state}", {}
        if state["noFit"]:
            return "fail", f"Iris's line is the clip's: no voice need, so no noFit: {state}", {}
        if state.get("speech"):
            return "pass", "", {"skipped": f"no voice is ready here ({state['speech']}): fit not judged"}

        code, got = api.call("POST", f"{base}/voices/suggest")
        chosen = ((got or {}).get("voices") or {}).get(iris)
        if chosen and chosen != cast_voices.DESIGN_VOICE and not cast_voices.fits(listed.get(chosen) or {}, want):
            return "fail", f"Pick voices for me gave Iris a voice that does not fit her: {chosen}", {}

        api.op("line_voice", {"shotId": shot, "lineIds": [api.project["shots"][0]["lines"][0]["id"]], "useVoice": True})
        code, moved = api.call("GET", f"{base}/lines")
        unfit = [n["refId"] for n in (moved or {}).get("noFit") or []]
        fitting = [v for v in listed.values() if v.get("available") and v.get("kind") in ("builtin", "preset")
                   and cast_voices.fits(v, want)]
        designer = cast_voices.can_design(list(listed.values()))
        if (fitting or designer) and unfit:
            return "fail", f"a voice here fits Iris, yet she is listed under noFit: {moved}", {}
        if not (fitting or designer) and unfit != [iris]:
            return "fail", f"no voice here fits Iris: noFit should name her: {moved}", {}
        lines = _sound_lines(api, base)
        if lines != (0 if unfit else 1):
            return "fail", f"Do the rest should speak {0 if unfit else 1} line, not {lines} (noFit {unfit})", {}
        return "pass", "", {"suggested": chosen, "noFit": unfit, "fitting": [v["id"] for v in fitting][:5],
                            "design": designer}
    except RuntimeError as exc:
        return "fail", str(exc), {}
