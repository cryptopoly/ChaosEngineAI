"""Lines said in the clip (D0260) against a live backend, with nothing rendered.

A film with Iris in every shot and Jonah, who is in no shot: Iris's line is said in the clip (the lines route and Do
the rest's sound step count it under ``inClip`` and leave it out of the lines a voice speaks), while the narrator's
line and Jonah's line, said off screen, stay with a voice. Iris's voice words are saved on her reference and read
back. The clip prompt for her shot, built in process from the saved project, names her, carries her voice words and
the exact line in quotation marks, then the sound of the scene. "Speak it with a voice instead" (``line_voice``) moves
her line back to a voice.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

from typing import Any

from e2e_phases.clean_up import removes_projects
from e2e_phases.rtx4090_pass import _repo_root_on_path
from e2e_phases.studio_flow import _Api

VOICE = "an elderly woman's voice, warm and low, a Scottish accent, slow"


@removes_projects
def check(suite: Any, made: list[str]):
    api = _Api(suite)
    try:
        pid = api.create("e2e lines in the clip")
        made.append(pid)
        base = f"/api/storyboard/projects/{pid}"
        api.op("add_reference", {"kind": "character", "name": "Iris", "description": "a woman in her seventies",
                                 "inEveryShot": True})
        api.op("add_reference", {"kind": "character", "name": "Jonah", "description": "a fisherman"})
        iris, jonah = (c["id"] for c in api.project["references"]["characters"])
        api.op("edit_reference", {"refId": iris, "voiceDescription": f"  {VOICE} "})
        if api.ref("characters", iris).get("voiceDescription") != VOICE:
            return "fail", f"Iris's voice words should be saved: {api.ref('characters', iris)}", {}
        api.op("add_shot", {"title": "Kitchen", "stillPrompt": "Iris at the kitchen table", "seconds": 4})
        shot = api.project["shots"][0]["id"]
        api.op("set_lines", {"shotId": shot, "lines": [{"speaker": "Iris", "text": "You came back."},
                                                       {"speaker": "Jonah", "text": "The sea let me go."},
                                                       {"speaker": "", "text": "The kettle sang."}]})

        code, state = api.call("GET", f"{base}/lines")
        if code != 200 or (state or {}).get("inClip") != 1 or state.get("left") != 2 or state.get("total") != 3:
            return "fail", f"one line in the clip, two for a voice: HTTP {code} {state}", {}
        code, lead = api.call("GET", f"{base}/lead")
        sound = next((s for s in ((lead or {}).get("rest") or {}).get("steps") or [] if s.get("id") == "timeline"), {})
        if sound.get("lines") != 2 or sound.get("inClip") != 1:
            return "fail", f"Do the rest's sound step should speak two lines and leave one to the clip: {sound}", {}

        _repo_root_on_path()
        from backend_service.storyboard import clip_lines
        from backend_service.storyboard.models import Project

        project = Project.model_validate(api.project)
        prompt, said = clip_lines.with_lines(project, project.shots[0], "She looks up from her tea.")
        if [line.text for line in said] != ["You came back."]:
            return "fail", f"only Iris's line should be asked of the clip: {[line.text for line in said]}", {}
        if f'Iris speaks in {VOICE}: "You came back."' not in prompt or "Audio:" not in prompt or "sea let me" in prompt:
            return "fail", f"the clip prompt should carry Iris, her voice and her line: {prompt}", {}

        line_id = api.project["shots"][0]["lines"][0]["id"]
        api.op("line_voice", {"shotId": shot, "lineIds": [line_id], "useVoice": True})
        code, moved = api.call("GET", f"{base}/lines")
        if (moved or {}).get("inClip") != 0 or moved.get("left") != 3:
            return "fail", f"Speak it with a voice instead should hand the line to a voice: {moved}", {}
        return "pass", "", {"prompt": prompt[:200], "jonah": jonah}
    except RuntimeError as exc:
        return "fail", str(exc), {}
