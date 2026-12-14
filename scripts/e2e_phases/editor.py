"""Phase 30: the Editor (D0224): the user's own clips, a picture and a song cut into one MP4. No model runs.

Through the backend's API, with media made by the app's ffmpeg in a temporary folder the backend reads (so the
backend must be on this machine): an "Edit my own files" project; three clips of different sizes and frame rates
(one portrait ``.mov``), a picture and a song added in one ``add_media`` op that is one undo step; a split, a
crossfade and the music's volume and fades; a light preview copy for the ``.mov``; an MP4 export whose length,
streams and held picture are read back with ffmpeg; and Save as variant, which shares the media and keeps the
edit. Every project made here is deleted at the end; the source files are checked unchanged.

Called from ``scripts/e2e_test_suite.py`` as ``run(cap, suite)``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Any

PHASE_KEY = 30
ROOT = Path(__file__).resolve().parents[2]
CLIP_SECONDS = 2.0
PICTURE_SECONDS = 3.0
CROSSFADE = 0.5


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(cap: Any, suite: Any):
    phase = suite.PhaseResult(phase=PHASE_KEY, name="Editor")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 30", "skip", reason="backend not reachable"))
        return phase

    def api(method: str, path: str, payload: Any = None, timeout: float = 300.0) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, data = suite._voice_http(method, f"/api/storyboard{path}", body=body,
                                       content_type="application/json" if body else None, timeout=timeout)
        try:
            return code, json.loads(data.decode("utf-8")) if data.strip() else None
        except (ValueError, UnicodeDecodeError):
            return code, data

    code, _ = api("GET", "/projects")
    if code == 404:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 30", "skip", reason="storyboard not present in this build"))
        return phase
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from backend_service.storyboard.ffmpeg_bin import ffmpeg_encoders, ffmpeg_exe, probe

        exe = ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 30", "skip", reason=f"no ffmpeg here: {exc}"))
        return phase

    tmp = tempfile.TemporaryDirectory()
    base = Path(tmp.name)
    made: list[str] = []
    state: dict[str, Any] = {}

    def ff(*args: str) -> None:
        subprocess.run([exe, "-y", "-loglevel", "error", "-nostdin", *args], check=True, capture_output=True)

    def op(name: str, args: dict[str, Any]) -> dict[str, Any]:
        code, body = api("POST", f"/projects/{state['id']}/ops", {"revision": state["rev"], "op": name, "args": args})
        if code != 200:
            raise RuntimeError(f"{name}: HTTP {code} {str(body)[:200]}")
        state["rev"] = body["project"]["revision"]
        return body["project"]

    def media() -> list[Path]:
        files = []
        for i, (size, rate) in enumerate([("640x360", 24), ("1280x720", 30)]):
            clip = base / f"clip{i}.mp4"
            ff("-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d={CLIP_SECONDS}", "-f", "lavfi", "-i",
               f"sine=f={440 + 220 * i}:d={CLIP_SECONDS}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-shortest", str(clip))
            files.append(clip)
        mov = base / "phone.mov"  # portrait, HEVC when this ffmpeg can make it: needs a preview copy either way
        codec = "libx265" if "libx265" in ffmpeg_encoders() else "libx264"
        ff("-f", "lavfi", "-i", f"testsrc2=s=360x640:r=25:d={CLIP_SECONDS}", "-c:v", codec, "-pix_fmt", "yuv420p",
           *(["-tag:v", "hvc1"] if codec == "libx265" else []), str(mov))
        files.append(mov)
        picture = base / "red.png"
        ff("-f", "lavfi", "-i", "color=c=red:s=640x360:d=1", "-frames:v", "1", str(picture))
        files.append(picture)
        song = base / "song.mp3"
        try:
            ff("-f", "lavfi", "-i", "sine=f=330:d=12", "-c:a", "libmp3lame", str(song))
        except subprocess.CalledProcessError:
            song = base / "song.m4a"
            ff("-f", "lavfi", "-i", "sine=f=330:d=12", "-c:a", "aac", str(song))
        files.append(song)
        state["digests"] = {f.name: _digest(f) for f in files}
        return files

    def add_files():
        files = media()
        code, body = api("POST", "/projects", {"name": "E2E editor", "editor": True})
        if code != 200:
            return "fail", f"create: HTTP {code} {str(body)[:160]}", {}
        state["id"], state["rev"] = body["project"]["id"], body["project"]["revision"]
        made.append(state["id"])
        if not body["project"].get("editor"):
            return "fail", "the project is not marked as an editor project", {}
        before = state["rev"]
        p = op("add_media", {"paths": [str(f) for f in files], "pictureSeconds": PICTURE_SECONDS})
        if state["rev"] != before + 1:
            return "fail", f"add_media took {state['rev'] - before} revisions, not one", {}
        if len(p["shots"]) != 4 or not p["shots"][3].get("holdStill"):
            return "fail", f"shots: {[s.get('title') for s in p['shots']]}", {}
        music = [a for a in p["audio"] if a["kind"] == "music"]
        if len(music) != 1:
            return "fail", f"music clips: {len(music)}", {}
        code, undone = api("POST", f"/projects/{state['id']}/undo", {"revision": state["rev"]})
        if code != 200 or undone["project"]["shots"] or undone["project"]["audio"]:
            return "fail", "one undo did not take the whole add back", {}
        code, redone = api("POST", f"/projects/{state['id']}/redo", {"revision": undone["project"]["revision"]})
        if code != 200 or len(redone["project"]["shots"]) != 4:
            return "fail", "redo did not bring the files back", {}
        state["rev"], state["shots"] = redone["project"]["revision"], [s["id"] for s in redone["project"]["shots"]]
        state["music"] = music[0]["id"]
        return "pass", "", {"projectId": state["id"]}

    def edit():
        if "shots" not in state:
            return "skip", "no project", {}
        p = op("split_shot", {"shotId": state["shots"][0], "at": 1.0})
        if len(p["shots"]) != 5:
            return "fail", f"after the split: {len(p['shots'])} shots", {}
        op("edit_shot", {"shotId": state["shots"][1], "transition": {"type": "crossfade", "seconds": CROSSFADE}})
        p = op("edit_audio", {"clipId": state["music"], "gainDb": -10, "fadeIn": 1, "fadeOut": 2})
        clip = next(a for a in p["audio"] if a["id"] == state["music"])
        if (clip["gainDb"], clip["fadeIn"], clip["fadeOut"]) != (-10, 1, 2):
            return "fail", f"music: {clip}", {}
        return "pass", "", {}

    def preview_copies():
        if "shots" not in state:
            return "skip", "no project", {}
        deadline, clips = time.time() + 120, {}
        while time.time() < deadline:
            code, body = api("POST", f"/projects/{state['id']}/proxies")
            if code != 200:
                return "fail", f"proxies: HTTP {code} {str(body)[:160]}", {}
            clips = body["clips"]
            if clips and all(c["state"] in ("ready", "none", "failed") for c in clips.values()):
                break
            time.sleep(1.0)
        ready = [c for c in clips.values() if c["state"] == "ready"]
        if not ready or any(c["state"] == "failed" for c in clips.values()):
            return "fail", f"preview copies: {clips}", {}
        code, raw = suite._voice_http("GET", f"/api/storyboard/projects/{state['id']}/files?path="
                                      f"{urllib.parse.quote(ready[0]['proxy'])}", timeout=60.0)
        if code != 200 or len(raw) < 1000:
            return "fail", f"the preview copy did not download: HTTP {code}", {}
        return "pass", "", {"ready": len(ready), "states": sorted(c["state"] for c in clips.values())}

    def export():
        if "shots" not in state:
            return "skip", "no project", {}
        code, body = api("POST", f"/projects/{state['id']}/render",
                         {"revision": state["rev"], "preview": False, "notify": False})
        if code != 200:
            return "fail", f"render: HTTP {code} {str(body)[:200]}", {}
        deadline, job = time.time() + 300, {}
        while time.time() < deadline:
            _, body = api("GET", f"/projects/{state['id']}/render")
            job = (body or {}).get("render") or {}
            if job.get("state") in ("done", "failed", "cancelled", "interrupted"):
                break
            time.sleep(0.5)
        if job.get("state") != "done":
            return "fail", f"render {job.get('state')}: {job.get('error')}", {}
        code, raw = suite._voice_http("GET", f"/api/storyboard/projects/{state['id']}/files?path="
                                      f"{urllib.parse.quote(job['file'])}", timeout=120.0)
        if code != 200:
            return "fail", f"download: HTTP {code}", {}
        out = base / "out.mp4"
        out.write_bytes(raw)
        info = probe(out)
        expected = 3 * CLIP_SECONDS + PICTURE_SECONDS - CROSSFADE
        if not (info["has_video"] and info["has_audio"]) or abs(info["duration"] - expected) > 0.35:
            return "fail", f"export {info}, expected {expected:.2f} s with sound", {}
        pixel = subprocess.run([exe, "-v", "error", "-nostdin", "-ss", f"{expected - 1:.2f}", "-i", str(out),
                                "-frames:v", "1", "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                               capture_output=True, check=True).stdout
        if len(pixel) < 3 or not (pixel[0] > 180 and pixel[1] < 80 and pixel[2] < 80):
            return "fail", f"the held picture is not on screen at the end: {list(pixel[:3])}", {}
        return "pass", "", {"duration": info["duration"], "size": f"{info['width']}x{info['height']}"}

    def chat_song():
        if "shots" not in state:
            return "skip", "no project", {}
        song = next(base.glob("song.*"))  # what Chat does with an attached song: upload, then name the handle
        code, data = suite._voice_http("POST", "/api/storyboard/uploads/media", body=song.read_bytes(),
                                       content_type="application/octet-stream", timeout=60.0)
        if code != 200:
            return "fail", f"upload: HTTP {code} {data[:160]!r}", {}
        handle = json.loads(data)["handle"]
        code, body = api("POST", f"/projects/{state['id']}/song", {"revision": state["rev"], "path": handle})
        if code != 200 or not (body["project"].get("song") or {}).get("path"):
            return "fail", f"attach: HTTP {code} {str(body)[:200]}", {}
        state["rev"] = body["project"]["revision"]
        return "pass", "", {}

    def variant():
        if "shots" not in state:
            return "skip", "no project", {}
        code, body = api("POST", f"/projects/{state['id']}/variant", {"name": "E2E editor (short)"})
        if code != 200:
            return "fail", f"variant: HTTP {code} {str(body)[:160]}", {}
        copy = body["project"]
        made.append(copy["id"])
        _, source = api("GET", f"/projects/{state['id']}")
        if copy["variantOf"] != state["id"] or len(copy["shots"]) != len(source["project"]["shots"]):
            return "fail", f"variant: variantOf={copy.get('variantOf')} shots={len(copy['shots'])}", {}
        changed = [n for n, d in state["digests"].items() if _digest(base / n) != d]
        if changed:
            return "fail", f"source files changed: {changed}", {}
        return "pass", "", {"variantId": copy["id"]}

    def portrait_posts():
        """A 4:5 and a 3:4 film, each from one green clip made on a model's grid: the export is the film's size and
        the picture reaches every edge (no black bars)."""
        measured: dict[str, Any] = {}
        for aspect, film, grid in (("4:5", (1080, 1350), (1088, 1344)), ("3:4", (1080, 1440), (1088, 1440))):
            clip = base / f"post-{aspect.replace(':', 'x')}.mp4"
            ff("-f", "lavfi", "-i", f"color=c=0x30c060:s={grid[0]}x{grid[1]}:r=24:d=1", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", str(clip))
            code, body = api("POST", "/projects", {"name": f"E2E post {aspect}", "editor": True,
                                                   "defaults": {"aspect": aspect, "resolution": "1080p"}})
            if code != 200:
                return "fail", f"create {aspect}: HTTP {code} {str(body)[:160]}", {}
            pid, rev, d = body["project"]["id"], body["project"]["revision"], body["project"]["defaults"]
            made.append(pid)
            if (d["exportPreset"], d["resolution"], d["width"], d["height"]) != (aspect, "1080p", *film):
                return "fail", f"{aspect} at 1080p reads back as {d}", {}
            code, body = api("POST", f"/projects/{pid}/ops", {"revision": rev, "op": "add_media", "args": {"paths": [str(clip)]}})
            if code != 200:
                return "fail", f"add_media {aspect}: HTTP {code} {str(body)[:160]}", {}
            rev = body["project"]["revision"]
            code, body = api("POST", f"/projects/{pid}/render", {"revision": rev, "preview": False, "notify": False})
            if code != 200:
                return "fail", f"render {aspect}: HTTP {code} {str(body)[:200]}", {}
            deadline, job = time.time() + 300, {}
            while time.time() < deadline:
                _, body = api("GET", f"/projects/{pid}/render")
                job = (body or {}).get("render") or {}
                if job.get("state") in ("done", "failed", "cancelled", "interrupted"):
                    break
                time.sleep(0.5)
            if job.get("state") != "done":
                return "fail", f"render {aspect} {job.get('state')}: {job.get('error')}", {}
            code, raw = suite._voice_http("GET", f"/api/storyboard/projects/{pid}/files?path="
                                          f"{urllib.parse.quote(job['file'])}", timeout=120.0)
            if code != 200:
                return "fail", f"download {aspect}: HTTP {code}", {}
            out = base / f"post-{aspect.replace(':', 'x')}-out.mp4"
            out.write_bytes(raw)
            info = probe(out)
            if (info["width"], info["height"]) != film:
                return "fail", f"{aspect} exported at {info['width']}x{info['height']}, not {film[0]}x{film[1]}", {}
            width, height = film
            frame = subprocess.run([exe, "-v", "error", "-nostdin", "-ss", "0.5", "-i", str(out), "-frames:v", "1",
                                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
            if len(frame) != width * height * 3:
                return "fail", f"{aspect}: the frame read back is {len(frame)} bytes", {}
            dark = [(x, y) for x, y in ((0, height // 2), (width - 1, height // 2), (width // 2, 0), (width // 2, height - 1),
                                        (0, 0), (width - 1, height - 1))
                    if frame[(y * width + x) * 3 + 1] < 100]
            if dark:
                return "fail", f"{aspect}: black at the edge of the picture, at {dark}", {}
            measured[aspect] = {"size": f"{width}x{height}", "bytes": len(raw), "seconds": info["duration"]}
        return "pass", "", measured

    try:
        for name, fn in [
            ("a 4:5 and a 3:4 film export at their own size, with no black bars (portrait posts)", portrait_posts),
            ("add three clips, a picture and a song in one op, one undo step", add_files),
            ("split, crossfade, music volume and fades", edit),
            ("a light preview copy for the portrait .mov", preview_copies),
            ("export MP4: length, picture and sound, the held picture at the end", export),
            ("save as variant; the source files are untouched", variant),
            ("a song uploaded as Chat does it attaches by its handle", chat_song),
        ]:
            phase.checks.append(suite._check(name, fn))
    finally:
        for project_id in reversed(made):
            code, body = api("GET", f"/projects/{project_id}")
            if code == 200:
                suite._voice_http("DELETE", f"/api/storyboard/projects/{project_id}?revision={body['project']['revision']}")
        tmp.cleanup()
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else ("skip" if all(c.status == "skip" for c in phase.checks) else "pass")
    return phase
