"""Phase 22: lip sync (D-103, LTX-2.3 audio to video) through POST /api/video/generate with ``audioPath``.

Called from ``scripts/e2e_test_suite.py`` as ``run(cap, suite)``. The contract checks need only a backend; the real
shot needs an NVIDIA card with the 4-bit LTX-2.3 row downloaded (``OzzyGT/LTX-2.3-Distilled-bnb-nf4``), a Kokoro
voice and an installed image model, and skips with the reason when any is missing. It makes one 5 s shot (about two
minutes on an RTX 4090) and checks the mp4 has the vocal as its sound, the planned length and a picture that moves.
Mouth-to-audio sync itself is not scored here (that needs a face landmarker the app does not ship, FU-334).
Two more contract checks need no model: the ``make_lipsync_shot`` agent tool is listed and refuses a missing still in
words (Agent access is switched on for the call and put back), and a Storyboard shot takes a WAV vocal through
``set_vocal_clip``, refuses a text file and clears it (a throwaway project, deleted afterwards).

Phase 2 (D-110, FU-371 to FU-373): more than 4 takes is refused; a shot keeps its vocal start, sung switch and take
count; "song to shots" gives each shot of a throwaway project its slice of a synthetic song with the 0.4 s lead-in
(no model); and with the real model a second shot runs 2 takes and checks that one is kept and the other is a
gallery clip (the sync score needs MediaPipe, so the takes may come back unscored; the note then says so).

D-132: the sync-scoring add-on's status route answers without the add-on, and when the add-on is installed both
takes of the 2-take shot must carry a score (skipped, with the reason, when it is not installed).

FU-607 / FU-609 (no model): with a synthetic vocal stem, song to shots moves the cut between two sung shots to the
next phrase start and gives a shot whose phrase runs to its end 0.5 s of room that ``trimOut`` cuts off again, so the
film keeps its length.

SF-01 (no model run): a film with a sung shot and the clips model on Automatic names a model that can lip-sync, or says
before anything is made that none is ready, with the model to get; then Do the rest is refused and names nothing.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

CUDA_REPO = "OzzyGT/LTX-2.3-Distilled-bnb-nf4"
LINE = "I never thought the city lights would look this bright tonight, but here we are."


def run(cap: Any, suite: Any):
    phase = suite.PhaseResult(phase=22, name="Lip sync (LTX-2.3 audio to video)")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 22", "skip", reason="backend not reachable"))
        return phase
    root = str(Path(__file__).resolve().parents[2])
    import sys

    if root not in sys.path:
        sys.path.insert(0, root)

    def api(method: str, path: str, body: Any = None, timeout: float = 120.0) -> tuple[int, Any]:
        raw_body = json.dumps(body).encode() if body is not None else None
        code, raw = suite._voice_http(method, path, body=raw_body, content_type="application/json" if raw_body else None,
                                      timeout=timeout)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except (ValueError, UnicodeDecodeError):
            return code, raw

    state: dict[str, Any] = {}

    def catalog_row():
        code, data = api("GET", "/api/video/catalog")
        rows = [v for f in (data or {}).get("families", []) for v in f.get("variants", [])] if code == 200 else []
        row = next((v for v in rows if v.get("repo") == CUDA_REPO), None)
        if row is None:
            check_code, check = api("GET", "/api/models/memory-check?weights_gb=1&context_tokens=1024")
            if code == 200 and not (check_code == 200 and isinstance(check, dict) and check.get("memoryKind") == "gpu"):
                return "skip", f"{CUDA_REPO} is CUDA-only and not listed without an NVIDIA GPU", {}
            return "fail", f"HTTP {code}: no {CUDA_REPO} row", {}
        block = row.get("lipSync") or {}
        if block.get("basis") != "measured" or not block.get("secondsPerShot"):
            return "fail", f"lipSync block missing or unmeasured: {block}", {}
        state["row"] = row
        return "pass", "", {"secondsPerShot": block["secondsPerShot"], "installed": bool(row.get("availableLocally"))}

    def refuses_a_row_without_lip_sync():
        code, data = api("POST", "/api/video/generate", {
            "modelId": "diffusers/LTX-2.3-Distilled-Diffusers", "prompt": "x", "numFrames": 121,
            "startImagePath": "nope.png", "audioPath": "nope.wav"})
        detail = str((data or {}).get("detail") if isinstance(data, dict) else data)
        # 409 when that row is not downloaded (checked first), 400 (cannot lip-sync) when it is.
        if code in (400, 409, 404):
            return "pass", "", {"http": code, "detail": detail[:120]}
        return "fail", f"HTTP {code}: {detail[:200]}", {}

    def real_shot():
        row = state.get("row")
        if not row or not row.get("availableLocally"):
            return "skip", f"{CUDA_REPO} is not downloaded", {}
        from backend_service.helpers.gpu import get_device_vram_total_gb

        card = get_device_vram_total_gb()
        if not card or card < 22.8:
            return "skip", f"needs a 24 GB NVIDIA card (found {card or 'none'})", {}
        folder = Path(tempfile.mkdtemp(prefix="e2e-lipsync-"))
        code, wav = suite._voice_http("POST", "/api/voice/synthesize",
                                      body=json.dumps({"text": LINE, "voice": "af_heart"}).encode(),
                                      content_type="application/json", timeout=300.0)
        if code != 200 or not wav.startswith(b"RIFF"):
            return "skip", f"no Kokoro voice (HTTP {code})", {}
        (folder / "line.wav").write_bytes(wav)
        code, models = api("GET", "/api/images/library")
        rows = sorted((models or {}).get("models", []) if code == 200 else [], key=lambda m: float(m.get("sizeGb") or 1e9))
        image_ids = [m.get("id") for m in rows]  # the smallest first: the still only has to show a face
        if not image_ids:
            return "skip", "no image model installed for the start still", {}
        code, img = api("POST", "/api/images/generate", {
            "modelId": image_ids[0], "prompt": "head-and-shoulders portrait of a woman facing the camera, studio light",
            "width": 768, "height": 512, "seed": 78}, timeout=900.0)
        if code != 200:
            return "fail", f"still: HTTP {code} {str(img)[:200]}", {}
        still = img["artifacts"][0]["imagePath"]
        code, res = api("POST", "/api/video/generate", {
            "modelId": CUDA_REPO, "prompt": "A woman talks to the camera, natural head movement, static camera.",
            "width": 768, "height": 512, "numFrames": 121, "fps": 24, "seed": 42,
            "startImagePath": still, "audioPath": str(folder / "line.wav")}, timeout=3600.0)
        if code == 503:
            return "skip", f"memory gate: {res.get('detail') if isinstance(res, dict) else res}", {}
        if code != 200:
            return "fail", f"HTTP {code}: {str(res)[:300]}", {}
        art = res["artifact"]
        # The page takes this as the engine's state (VID-01): all of the status, with the engine that ran.
        status, whole = res.get("runtime") or {}, api("GET", "/api/video/runtime")[1]["runtime"]
        if set(whole) - set(status) or not str(status.get("activeEngine")).startswith("lipsync-"):
            return "fail", f"the answer's runtime status is not whole or names another engine: {status}", {}
        if not art.get("hasAudio"):
            return "fail", "the clip has no sound track", {}
        if abs(float(art.get("clipDurationSeconds") or 0) - 121 / 24) > 0.01:
            return "fail", f"length {art.get('clipDurationSeconds')} s, planned {121 / 24:.3f}", {}
        motion = _frame_motion(Path(art["videoPath"]))
        if motion is not None and motion < 0.5:
            return "fail", f"the picture barely changes (mean frame difference {motion:.2f})", {}
        state["still"], state["line"] = still, str(folder / "line.wav")
        return "pass", "", {"timings": art.get("timings"), "frameMotion": motion}

    def takes_refused_over_four():
        code, data = api("POST", "/api/video/generate", {
            "modelId": CUDA_REPO, "prompt": "x", "numFrames": 121, "startImagePath": "nope.png", "audioPath": "nope.wav",
            "lipSyncTakes": 5})
        return ("pass", "", {"http": code}) if code == 422 else ("fail", f"HTTP {code}, wanted 422: {str(data)[:200]}", {})

    def real_takes():
        if not state.get("still"):
            return "skip", "no real lip-sync shot was made above", {}
        code, res = api("POST", "/api/video/generate", {
            "modelId": CUDA_REPO, "prompt": "A woman talks to the camera, natural head movement, static camera.",
            "width": 768, "height": 512, "numFrames": 121, "fps": 24, "seed": 42, "lipSyncTakes": 2,
            "startImagePath": state["still"], "audioPath": state["line"]}, timeout=3600.0)
        if code == 503:
            return "skip", f"memory gate: {res.get('detail') if isinstance(res, dict) else res}", {}
        if code != 200:
            return "fail", f"HTTP {code}: {str(res)[:300]}", {}
        art = res["artifact"]
        takes = art.get("lipSyncTakes") or []
        kept = [t for t in takes if t.get("kept")]
        gallery = {o.get("artifactId") for o in res.get("outputs") or []}
        others = [t["artifactId"] for t in takes if not t.get("kept")]
        if len(takes) != 2 or len(kept) != 1 or not all(o in gallery for o in others):
            return "fail", f"takes {takes!r}; other takes in the gallery: {[o in gallery for o in others]}", {}
        state["takes"], state["note"] = takes, str(art.get("runtimeNote"))
        return "pass", "", {"takes": [(t["seed"], (t.get("score") or {}).get("score"), t["kept"]) for t in takes],
                            "note": str(art.get("runtimeNote"))[-200:]}

    def score_addon_status():
        # D-132: the sync-scoring add-on's status route answers without the add-on (no model, no download).
        code, data = api("GET", "/api/setup/lipsync-score/status")
        keys = ("installed", "packagesInstalled", "modelInstalled", "downloadMb", "diskMb", "job")
        if code != 200 or not isinstance(data, dict) or any(k not in data for k in keys):
            return "fail", f"HTTP {code}: {str(data)[:200]}", {}
        state["score_installed"] = bool(data["installed"])
        return "pass", "", {"installed": data["installed"], "diskMb": data["diskMb"], "job": data["job"]["phase"]}

    def takes_scored():
        # With the add-on installed, every take of the 2-take shot carries a sync score and the note names the kept one.
        if not state.get("score_installed"):
            return "skip", "the sync-scoring add-on is not installed (Install sync scoring in the Video Studio)", {}
        if not state.get("takes"):
            return "skip", "no 2-take shot was made above", {}
        unscored = [t["take"] for t in state["takes"] if not t.get("score")]
        if unscored or "the sync score kept take" not in state["note"]:
            return "fail", f"unscored takes {unscored}; note: {state['note'][-200:]}", {}
        return "pass", "", {"scores": [t["score"]["score"] for t in state["takes"]]}

    def song_to_shots():
        # FU-371: a throwaway project with two 4 s shots and a synthetic 12 s song; each shot gets its vocal slice.
        import math
        import struct
        import wave

        code, made = api("POST", "/api/storyboard/projects", {"name": "E2E song to lip-sync shots"})
        if code == 404:
            return "skip", "storyboard not present in this build", {}
        if code != 200:
            return "fail", f"create project: HTTP {code}", {}
        pid, rev = made["project"]["id"], made["project"]["revision"]
        folder = Path(tempfile.mkdtemp(prefix="e2e-song-vocals-"))
        try:
            for _ in range(2):
                code, body = api("POST", f"/api/storyboard/projects/{pid}/ops",
                                 {"revision": rev, "op": "add_shot", "args": {"seconds": 4, "trimOut": 4}})
                if code != 200:
                    return "fail", f"add_shot: HTTP {code}", {}
                rev = body["project"]["revision"]
            song = folder / "song.wav"
            with wave.open(str(song), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 16000)))
                                         for i in range(16000 * 12)))
            code, body = api("POST", f"/api/storyboard/projects/{pid}/song", {"revision": rev, "path": str(song)}, timeout=300)
            if code != 200:
                return "fail", f"attach song: HTTP {code} {str(body)[:200]}", {}
            rev = body["project"]["revision"]
            code, body = api("POST", f"/api/storyboard/projects/{pid}/song/vocals", {"revision": rev}, timeout=300)
            if code != 200:
                return "fail", f"song/vocals: HTTP {code} {str(body)[:200]}", {}
            rev = body["project"]["revision"]
            shots = body["project"]["shots"]
            got = [(s.get("trimIn"), bool(s.get("vocalClip")), s.get("vocalSinging")) for s in shots]
            if got != [(0.0, True, True), (0.4, True, True)] or body["vocals"]["attached"] != 2:
                return "fail", f"shots {got}, vocals {body.get('vocals')}", {}
            code, body = api("POST", f"/api/storyboard/projects/{pid}/ops", {"revision": rev, "op": "edit_shot", "args": {
                "shotId": shots[1]["id"], "vocalStart": 0.2, "vocalTakes": 4}})
            shot = (body or {}).get("project", {}).get("shots", [{}, {}])[1] if code == 200 else {}
            if code != 200 or (shot.get("vocalStart"), shot.get("vocalTakes")) != (0.2, 4):
                return "fail", f"edit_shot vocal fields: HTTP {code} {shot}", {}
            rev = body["project"]["revision"]
            return "pass", "", {"timelineTotal": body["timeline"]["total"]}
        finally:
            api("DELETE", f"/api/storyboard/projects/{pid}?revision={rev}")
            for item in folder.iterdir():
                item.unlink(missing_ok=True)
            folder.rmdir()

    def sung_film_on_automatic():
        return sung_film(api)

    def song_to_shots_phrases():
        # FU-607 / FU-609: two 4 s shots, a 12 s song and a stem sung 0.2-3.3 s and 4.6-12 s. The cut moves from 4.0 to
        # the phrase at 4.6; the second shot's phrase runs to its end, so its slice gets 0.5 s of room past trimOut.
        import math
        import struct
        import wave

        def write(path: Path, sung: list[tuple[float, float]]) -> None:
            with wave.open(str(path), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(b"".join(
                    struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * i / 16000))
                                if any(a <= i / 16000 < b for a, b in sung) else 0) for i in range(16000 * 12)))

        code, made = api("POST", "/api/storyboard/projects", {"name": "E2E sung shots on phrases"})
        if code == 404:
            return "skip", "storyboard not present in this build", {}
        if code != 200:
            return "fail", f"create project: HTTP {code}", {}
        pid, rev = made["project"]["id"], made["project"]["revision"]
        folder = Path(tempfile.mkdtemp(prefix="e2e-song-phrases-"))
        try:
            for _ in range(2):
                code, body = api("POST", f"/api/storyboard/projects/{pid}/ops",
                                 {"revision": rev, "op": "add_shot", "args": {"seconds": 4, "trimOut": 4}})
                if code != 200:
                    return "fail", f"add_shot: HTTP {code}", {}
                rev = body["project"]["revision"]
            write(folder / "song.wav", [(0.0, 12.0)])
            write(folder / "stem.wav", [(0.2, 3.3), (4.6, 12.0)])
            code, body = api("POST", f"/api/storyboard/projects/{pid}/song",
                             {"revision": rev, "path": str(folder / "song.wav")}, timeout=300)
            if code != 200:
                return "fail", f"attach song: HTTP {code} {str(body)[:200]}", {}
            rev = body["project"]["revision"]
            code, body = api("POST", f"/api/storyboard/projects/{pid}/song/vocals",
                             {"revision": rev, "stemPath": str(folder / "stem.wav")}, timeout=300)
            if code != 200:
                return "fail", f"song/vocals: HTTP {code} {str(body)[:200]}", {}
            rev = body["project"]["revision"]
            shots = [(s.get("trimIn"), s.get("trimOut"), s.get("seconds")) for s in body["project"]["shots"]]
            total, snapped = body["timeline"]["total"], body["vocals"].get("snapped")
            if snapped != 1 or shots != [(0.0, 4.6, 4.6), (0.4, 3.8, 4.3)] or abs(total - 8.0) > 0.01:
                return "fail", f"snapped {snapped}, shots {shots}, film {total} s", {}
            return "pass", "", {"shots": shots, "film": total}
        finally:
            api("DELETE", f"/api/storyboard/projects/{pid}?revision={rev}")
            for item in folder.iterdir():
                item.unlink(missing_ok=True)
            folder.rmdir()

    def agent_tool():
        # make_lipsync_shot on the agent bridge: listed, and a missing still is refused in words before any job starts.
        code, access = api("GET", "/api/agent/access")
        if code == 404:
            return "skip", "agent bridge not present in this build", {}
        was_on = bool(isinstance(access, dict) and access.get("enabled"))
        api("POST", "/api/agent/access", {"enabled": True})
        try:
            code, listed = api("POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            names = {t["name"] for t in ((listed or {}).get("result") or {}).get("tools", [])} if code == 200 else set()
            if "make_lipsync_shot" not in names:
                return "fail", f"make_lipsync_shot not in tools/list (HTTP {code})", {}
            code, called = api("POST", "/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "make_lipsync_shot",
                "arguments": {"prompt": "x", "start_image": "e2e-no-such-still.png", "audio": "e2e-no-such-vocal.wav"}}})
            result = (called or {}).get("result") or {}
            text = str(((result.get("content") or [{}])[0]).get("text"))
            if code != 200 or not result.get("isError"):
                return "fail", f"a missing still did not refuse: HTTP {code} {text[:200]}", {}
            return "pass", "", {"refusal": text[:120]}
        finally:
            api("POST", "/api/agent/access", {"enabled": was_on})

    def vocal_clip_op():
        # Storyboard Shot.vocalClip: set_vocal_clip takes a WAV, refuses a file that is not WAV or FLAC, and clears.
        import wave

        code, made = api("POST", "/api/storyboard/projects", {"name": "E2E lip-sync vocal"})
        if code == 404:
            return "skip", "storyboard not present in this build", {}
        if code != 200:
            return "fail", f"create project: HTTP {code}", {}
        pid, rev = made["project"]["id"], made["project"]["revision"]
        folder = Path(tempfile.mkdtemp(prefix="e2e-vocal-"))
        try:
            def op(name: str, args: dict[str, Any]) -> tuple[int, Any]:
                nonlocal rev
                code, body = api("POST", f"/api/storyboard/projects/{pid}/ops", {"revision": rev, "op": name, "args": args})
                if code == 200:
                    rev = body["project"]["revision"]
                return code, body

            code, body = op("add_shot", {"title": "sung line", "seconds": 4})
            sid = body["project"]["shots"][-1]["id"]
            vocal = folder / "vocal.wav"
            with wave.open(str(vocal), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes(b"\x00\x00" * 16000)
            code, body = op("set_vocal_clip", {"shotId": sid, "audio": str(vocal)})
            shot = next((s for s in (body or {}).get("project", {}).get("shots", []) if s["id"] == sid), {}) if code == 200 else {}
            if code != 200 or not str(shot.get("vocalClip") or "").startswith(f"media/{sid}/vocal-"):
                return "fail", f"set_vocal_clip: HTTP {code} vocalClip={shot.get('vocalClip')!r}", {}
            text_file = folder / "notes.txt"
            text_file.write_text("not audio", encoding="utf-8")
            code, body = op("set_vocal_clip", {"shotId": sid, "audio": str(text_file)})
            if code != 400:
                return "fail", f"a text file as the vocal answered HTTP {code}, wanted 400", {}
            code, body = op("set_vocal_clip", {"shotId": sid, "audio": ""})
            shot = next((s for s in (body or {}).get("project", {}).get("shots", []) if s["id"] == sid), {}) if code == 200 else {}
            if code != 200 or shot.get("vocalClip") is not None:
                return "fail", f"clearing the vocal: HTTP {code} vocalClip={shot.get('vocalClip')!r}", {}
            return "pass", "", {"shot": sid}
        finally:
            api("DELETE", f"/api/storyboard/projects/{pid}?revision={rev}")
            for item in folder.iterdir():
                item.unlink(missing_ok=True)
            folder.rmdir()

    for name, fn in [
        ("the 4-bit LTX-2.3 row carries the measured lip-sync figures", catalog_row),
        ("audioPath on a row that cannot lip-sync is refused", refuses_a_row_without_lip_sync),
        ("make_lipsync_shot is on the agent bridge and refuses a missing still in words", agent_tool),
        ("a Storyboard shot takes a WAV vocal, refuses a text file and clears it", vocal_clip_op),
        ("more than 4 lip-sync takes is refused", takes_refused_over_four),
        ("the sync-scoring add-on reports its status", score_addon_status),
        ("song to shots: each shot gets its vocal slice with a 0.4 s lead-in, and keeps its vocal fields", song_to_shots),
        ("song to shots with a stem: cuts move to phrase starts, a phrase that runs on gets room past trimOut",
         song_to_shots_phrases),
        ("a sung film on Automatic takes a clips model that can lip-sync, or says so before anything is made",
         sung_film_on_automatic),
        ("a Kokoro line and a still make a 5 s lip-sync clip with the line as its sound", real_shot),
        ("2 takes of that shot: one kept, the other in the Video Gallery", real_takes),
        ("with sync scoring installed, both takes are scored", takes_scored),
    ]:
        phase.checks.append(suite._check(name, fn))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase


def sung_film(api: Any) -> tuple[str, str, dict[str, Any]]:
    """Two shots, one with a vocal, on a throwaway film. Do the rest is started only where it must be refused, so
    nothing is ever made here."""
    import wave

    from backend_service.lipsync_runtime import engine_for

    code, made = api("POST", "/api/storyboard/projects", {"name": "E2E sung film on Automatic"})
    if code == 404:
        return "skip", "storyboard not present in this build", {}
    if code != 200:
        return "fail", f"create project: HTTP {code}", {}
    pid, project = made["project"]["id"], made["project"]
    url = f"/api/storyboard/projects/{pid}"
    folder = Path(tempfile.mkdtemp(prefix="e2e-sung-film-"))
    try:
        def op(name: str, args: dict[str, Any]) -> None:
            nonlocal project
            code, body = api("POST", f"{url}/ops", {"revision": project["revision"], "op": name, "args": args})
            if code != 200:
                raise RuntimeError(f"{name}: HTTP {code} {str(body)[:200]}")
            project = body["project"]

        def clips() -> dict[str, Any]:
            code, body = api("GET", f"{url}/lead/ready")
            if code != 200:
                raise RuntimeError(f"lead/ready: HTTP {code} {str(body)[:200]}")
            return next(line for line in body["lines"] if line["id"] == "clips")

        for title in ("sung", "a street"):
            op("add_shot", {"title": title, "seconds": 4, "stillPrompt": title})
        ordinary = clips()
        vocal = folder / "vocal.wav"
        with wave.open(str(vocal), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(b"\x00\x00" * 16000 * 4)
        sung = project["shots"][0]["id"]
        op("set_vocal_clip", {"shotId": sung, "audio": str(vocal)})
        line, detail = clips(), {"ordinary": ordinary.get("model")}
        gap = line.get("lipSync")
        if ordinary.get("lipSync"):
            return "fail", "a film without a vocal is told about lip sync", {}
        if gap is None:
            code, data = api("GET", "/api/video/catalog")
            rows = [v for f in (data or {}).get("families", []) for v in f.get("variants", [])] if code == 200 else []
            row = next((v for v in rows if v.get("id") == line.get("modelId")), None)
            if engine_for(row) is None:
                return "fail", f"Automatic takes {line.get('model')!r} for a sung film, which cannot lip-sync", {}
            return "pass", "", {**detail, "sung": line["model"]}
        pick = gap["pick"]
        if gap["shotIds"] != [sung] or line["level"] != "stop" or (pick and not pick.get("name")):
            return "fail", f"the missing lip-sync model is not told right: {line}", {}
        code, body = api("POST", f"{url}/lead/start", {"grant": "auto", "job": "rest"})
        if code != 400:
            return "fail", f"Do the rest started a film whose vocal no model can follow: HTTP {code} {str(body)[:200]}", {}
        code, body = api("GET", url)
        named = body["project"]["defaults"].get("videoModel") if code == 200 else f"HTTP {code}"
        if named is not None:
            return "fail", f"the refused start named the clips model {named!r}", {}
        op("clear_vocals", {"shotIds": [sung]})
        if clips().get("lipSync"):
            return "fail", "the film without its vocals is still told about lip sync", {}
        return "pass", "", {**detail, "toGet": pick and pick["name"], "gb": pick and pick.get("sizeGb")}
    except RuntimeError as exc:
        return "fail", str(exc), {}
    finally:
        code, body = api("GET", url)
        if code == 200:
            api("DELETE", f"{url}?revision={body['project']['revision']}")
        for item in folder.iterdir():
            item.unlink(missing_ok=True)
        folder.rmdir()


def _frame_motion(video: Path) -> float | None:
    """Mean absolute difference between consecutive frames (0-255 scale) at 64x48 grey, or None without ffmpeg."""
    from backend_service.storyboard import ffmpeg_bin

    found = ffmpeg_bin.find_ffmpeg(allow_path=True)
    if found is None:
        return None
    raw = subprocess.run([found[0], "-hide_banner", "-loglevel", "error", "-i", str(video), "-vf", "scale=64:48,format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, timeout=300).stdout
    size = 64 * 48
    frames = [raw[i:i + size] for i in range(0, len(raw) - size + 1, size)]
    if len(frames) < 2:
        return 0.0
    diffs = [sum(abs(a - b) for a, b in zip(f1, f2)) / size for f1, f2 in zip(frames, frames[1:])]
    return round(sum(diffs) / len(diffs), 3)
