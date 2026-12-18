"""Music video fixes from the first full music-video run (B1567 to B1577) against a live backend, with no model run.

A song attached by path keeps the lyrics sent with it (B1569); the cut plan's shots, cut to the song's beats in equal
lengths, raise no "vary the lengths" note, since those lengths are the beat cut (B1573); the writer's ask for a shot
names its song time and the lyric sung then (B1568); a lone character "in every shot" is left out of a shot whose
picture does not name them (B1570); a song-driven film with no spoken line gets no ambience bed from Do the rest
(B1575). The cast picture wording for a raptor (B1567) and the frame rounding along the song (B1574) are checked in
process, as they need no backend.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from e2e_phases.phase_20 import song_wav
from e2e_phases.rtx4090_pass import _repo_root_on_path
from e2e_phases.studio_flow import _Api
from e2e_phases.studio_flow_rest import _delete

LYRICS = "[verse]\nThe raptor wakes at dawn\n\nShe runs across the field\n[chorus]\nHear the anthem roar"


def _in_process() -> str | None:
    _repo_root_on_path()
    from backend_service.storyboard import candidate_make, kinds
    from backend_service.storyboard.assemble_graphs import placed_frames

    prompt = candidate_make.character_parts("CryptoRaptor", "a green velociraptor in a gold chain", "Neon city look")
    if kinds.kind_of("CryptoRaptor", "a green velociraptor in a gold chain") != "creature" or "not a human" not in " ".join(prompt):
        return f"a raptor's cast picture should be worded as a creature, not a person: {prompt}"
    spans = [(0, 0.0, 2.37) for _ in range(30)]
    frames = placed_frames(spans, [1.0] * 30, 24)
    if abs(sum(frames) - round(30 * 2.37 * 24)) > 1:
        return f"shot frames should add up to the song's length: {sum(frames)} against {round(30 * 2.37 * 24)}"
    return None


def check(suite: Any):
    api = _Api(suite)
    folder = Path(tempfile.mkdtemp(prefix="e2e-mv-"))
    try:
        problem = _in_process()
        if problem:
            return "fail", problem, {}
        pid = api.create("e2e music video fixes")
        base = f"/api/storyboard/projects/{pid}"
        wav = folder / "anthem.wav"
        wav.write_bytes(song_wav(seconds=24.0))
        code, body = api.call("POST", f"{base}/song", {"revision": api.project["revision"], "path": str(wav),
                                                       "lyrics": LYRICS})
        if code == 400 and "not found" in str(body).lower():
            return "skip", "the backend is not on this machine (it cannot read the test file)", {}
        if code == 409 and "ffmpeg" in str(body).lower():
            return "skip", f"no ffmpeg: {str(body)[:120]}", {}
        if code != 200:
            return "fail", f"attach by path: HTTP {code} {str(body)[:200]}", {}
        api.project = body["project"]
        lyrics = api.project["song"]["lyrics"]
        if lyrics != ["The raptor wakes at dawn", "She runs across the field", "Hear the anthem roar"]:
            return "fail", f"the lyrics sent with a song attached by path were not kept: {lyrics}", {}
        code, plan = api.call("POST", f"{base}/cut-plan", {"maxShotSeconds": 4})
        if code != 200 or not (plan or {}).get("shots"):
            return "fail", f"cut plan: HTTP {code} {str(plan)[:200]}", {}
        api.op("apply_plan", {"mode": "replace", "shots": plan["shots"]})
        api.op("set_plan", {"template": "music-video"})
        shots = api.project["shots"]
        code, checks = api.call("GET", f"{base}/shot-checks")
        runs = [n for n in (checks or {}).get("notes") or [] if n.get("code") == "equal-run"]
        if code != 200 or runs:
            return "fail", f"a beat cut should raise no equal-length note: HTTP {code} {runs}", {}
        api.op("add_reference", {"kind": "character", "name": "CryptoRaptor", "inEveryShot": True,
                                 "description": "a green velociraptor in a gold chain"})
        api.op("edit_shot", {"shotId": shots[0]["id"], "stillPrompt": "an empty city street at dawn, neon signs"})
        api.op("edit_shot", {"shotId": shots[1]["id"], "stillPrompt": "the raptor runs across a field"})
        code, lead = api.call("GET", f"{base}/lead")
        steps = {s.get("id"): s for s in ((lead or {}).get("rest") or {}).get("steps") or []}
        if code != 200 or not steps:
            return "fail", f"Do the rest's plan: HTTP {code} {str(lead)[:200]}", {}
        if int((steps.get("timeline") or {}).get("ambience") or 0):
            return "fail", f"a song-driven film with no spoken line should get no ambience bed: {steps.get('timeline')}", {}
        _repo_root_on_path()
        from backend_service.storyboard import cast, song_words
        from backend_service.storyboard.models import Project

        project = Project.model_validate(api.project)
        unseen = cast.unseen(project, project.shots[0])
        raptor = project.references.characters[0].id
        if unseen != [raptor] or cast.unseen(project, project.shots[1]):
            return "fail", f"the lone lead should be out only of the shot that does not name them: {unseen}", {}
        texts = song_words.for_shots(project)
        first = texts.get(project.shots[0].id) or ""
        if "in the song" not in first:
            return "fail", f"the writer's ask should name each shot's song time: {texts}", {}
        return "pass", "", {"shots": len(shots), "lyrics": len(lyrics), "first": first}
    except RuntimeError as exc:
        return "fail", str(exc), {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        _delete(api)
