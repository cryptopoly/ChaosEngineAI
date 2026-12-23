"""Music video fixes from the first full music-video run (B1567 to B1577) against a live backend, with no model run.

A song attached by path keeps the lyrics sent with it (B1569); the cut plan's shots, cut to the song's beats in equal
lengths, raise no "vary the lengths" note, since those lengths are the beat cut (B1573); the writer's ask for a shot
names its song time and the lyric sung then (B1568); a lone character "in every shot" is left out of a shot whose
picture does not name them (B1570); a song-driven film with no spoken line gets no ambience bed from Do the rest
(B1575). Run 2's fixes (B1581 to B1585): a line typed by hand in a song film is kept but never lengthens its shot,
and Do the rest neither speaks it nor makes an ambience bed for it; a project whose writer copied the lyrics into
spoken lines (and whose shots line fit stretched) is offered "Back to the song alone", which takes the lyric lines out,
keeps the hand-typed one and puts the cut lengths back so the film ends with the song. The cast picture wording for a
raptor (B1567), the frame rounding along the song (B1574), the writer's lines refused in a song film (planner and agent
tool), a music video's cast kept to the brief's names (B1584) and no Script Editor banner on macOS (B1583) are checked
in process, as they need no backend.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from e2e_phases.clean_up import removes_projects
from e2e_phases.phase_20 import song_wav
from e2e_phases.rtx4090_pass import _repo_root_on_path
from e2e_phases.studio_flow import _Api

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
    return _in_process_run2()


def _in_process_run2() -> str | None:
    from unittest import mock

    from backend_service.storyboard import longrun, planner, planner_cast
    from backend_service.storyboard.models import Project, Song

    project = Project(id="00000000000000aa", name="x", song=Song(path="media/song/a.wav", seconds=20.0))
    if planner.line_fields(project, {"lines": [{"speaker": "", "text": "The raptor wakes at dawn"}]}):
        return "the writer's lines should be refused in a film cut to its song (B1581)"
    cast = planner_cast.song_cast([
        {"name": "CryptoRaptor", "inEveryShot": True}, {"name": "Bull Trader", "inEveryShot": False},
        {"name": "Whale Diver", "inEveryShot": False}], "The star is the CryptoRaptor; a bull and a bear face off.")
    if [c["name"] for c in cast] != ["CryptoRaptor"]:
        return f"a music video's cast should keep only the lead and the names in the brief (B1584): {cast}"
    with mock.patch.object(longrun.sys, "platform", "darwin"), \
            mock.patch.object(longrun.subprocess, "run") as run:
        if longrun.notify("Your film is ready", "film.mp4") or run.called:
            return "no banner should be posted with osascript on macOS: it opens Script Editor when clicked (B1583)"
    return None


def _run2(api: _Api, base: str) -> str | None:
    """B1581, B1582: lines in a song film never stretch the cut nor get a voice or an ambience bed from Do the rest;
    a project already stretched by lyric lines gets "Back to the song alone"."""
    song_seconds = float(api.project["song"]["seconds"])
    shots = sorted(api.project["shots"], key=lambda s: s["order"])
    before = {s["id"]: s["seconds"] for s in shots}
    api.op("edit_shot", {"shotId": shots[2]["id"], "lines": [
        {"speaker": "", "text": "Welcome to the show, this is a long spoken introduction that needs plenty of time"}]})
    code, lead = api.call("GET", f"{base}/lead")
    sound = {s.get("id"): s for s in ((lead or {}).get("rest") or {}).get("steps") or []}.get("timeline") or {}
    if code != 200 or int(sound.get("lines") or 0) or int(sound.get("ambience") or 0):
        return f"Do the rest should neither speak lines nor make ambience in a song film (B1582): {sound}"
    if {s["id"]: s["seconds"] for s in api.project["shots"]} != before:
        return "a line typed by hand in a song film should not lengthen its shot (B1581)"
    # A project from before the fix: lyric lines on three shots, two of them stretched by line fit.
    for shot, words in zip(shots[3:6], ["The raptor wakes at dawn", "She runs across the field", "Hear the anthem roar"]):
        api.op("set_lines", {"shotId": shot["id"], "lines": [{"speaker": "", "text": words}]})
    api.op("set_lengths", {"seconds": {shots[3]["id"]: before[shots[3]["id"]] + 2.5,
                                       shots[4]["id"]: before[shots[4]["id"]] + 3.0}})
    code, guide = api.call("GET", f"{base}/guide")
    worth = ((guide or {}).get("guide") or {}).get("readiness", {}).get("worthFixing") or []
    item = next((w for w in worth if w.get("code") == "song-lines"), None)
    if code != 200 or item is None or item.get("action") != "song-lines-out" or item["data"].get("lines") != 3:
        return f"Export's check should offer the way back for lyric lines (B1581): HTTP {code} {worth}"
    code, body = api.call("POST", f"{base}/song/lines-out", {"revision": api.project["revision"]})
    if code != 200:
        return f"Back to the song alone: HTTP {code} {str(body)[:200]}"
    api.project = body["project"]
    after = sorted(api.project["shots"], key=lambda s: s["order"])
    if any(s["lines"] for s in after[3:6]) or len(after[2]["lines"]) != 1:
        return f"the lyric lines should go and the hand-typed one stay: {[s['lines'] for s in after[2:6]]}"
    total = sum(float(s["seconds"]) for s in after)
    if {s["id"]: s["seconds"] for s in after} != before or abs(total - song_seconds) > 0.05:
        return f"the cut lengths should be back, the film as long as the song: {total:.2f} s against {song_seconds:.2f} s"
    return None


@removes_projects
def check(suite: Any, made: list[str]):
    api = _Api(suite)
    folder = Path(tempfile.mkdtemp(prefix="e2e-mv-"))
    try:
        problem = _in_process()
        if problem:
            return "fail", problem, {}
        pid = api.create("e2e music video fixes")
        made.append(pid)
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
        problem = _run2(api, base)
        if problem:
            return "fail", problem, {}
        return "pass", "", {"shots": len(shots), "lyrics": len(lyrics), "first": first}
    except RuntimeError as exc:
        return "fail", str(exc), {}
    finally:
        shutil.rmtree(folder, ignore_errors=True)
