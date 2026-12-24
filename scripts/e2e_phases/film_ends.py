"""The ends of a film against a live backend, with no model: a title card in Korean and a cut for an editor that has a
still in it (SF-02, SF-05, SF-08, SF-17).

A film of one's own files, named in Korean, gets a picture; a damaged clip beside it is named by the check before the
add. Export's check knows whether this computer has a font with those letters. With one, the film is exported: the file
keeps its name and the title card has the letters on it. Without one, the check has to name them. Then the cut is
written for an editor (.otio), where the still is a clip on its own picture.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``. The
backend must be on this machine: the files are made here with the app's ffmpeg.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any

from e2e_phases.clean_up import removes_projects

ROOT = Path(__file__).resolve().parents[2]
TITLE = "바다의 등대"
CARD_SECONDS, PICTURE_SECONDS = 2.0, 2.0


@removes_projects
def check(suite: Any, made: list[str]):
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from backend_service.storyboard.ffmpeg_bin import ffmpeg_exe

        exe = ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        return "skip", f"no ffmpeg here: {exc}", {}

    def api(method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        code, raw = suite._voice_http(method, f"/api/storyboard{path}", body=body, content_type="application/json" if body else None, timeout=120.0)
        try:
            return code, json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            return code, None

    code, body = api("POST", "/projects", {"name": TITLE, "editor": True})
    if code != 200:
        return "fail", f"could not make a project: HTTP {code} {body}", {}
    base = f"/projects/{body['project']['id']}"
    made.append(body["project"]["id"])

    def download(file: str) -> bytes:
        code, raw = suite._voice_http("GET", f"/api/storyboard{base}/files?path={urllib.parse.quote(file)}", timeout=120.0)
        if code != 200:
            raise RuntimeError(f"{file} did not download: HTTP {code}")
        return raw

    with tempfile.TemporaryDirectory() as tmp:
        picture, broken = Path(tmp) / "harbour.png", Path(tmp) / "broken.mp4"
        subprocess.run([exe, "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", "color=c=red:s=640x360:d=1",
                        "-frames:v", "1", str(picture)], check=True, capture_output=True)
        broken.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x07" * 400)
        code, answer = api("POST", "/uploads/check", {"paths": [str(picture), str(broken)]})
        if code != 200 or (answer["unreadable"], answer["tooLarge"]) != ([1], []):
            return "fail", f"the damaged clip was not named: HTTP {code} {answer}", {}
        code, body = api("POST", f"{base}/ops", {"revision": body["project"]["revision"], "op": "add_media", "args": {
            "paths": [str(picture)], "pictureSeconds": PICTURE_SECONDS}})
    if code != 200:
        return "fail", f"add_media: HTTP {code} {body}", {}
    code, body = api("POST", f"{base}/ops", {"revision": body["project"]["revision"], "op": "edit_project", "args": {
        "export": {"titleCard": True, "titleText": "", "cardSeconds": CARD_SECONDS}}})
    if code != 200:
        return "fail", f"title card: HTTP {code} {body}", {}
    revision = body["project"]["revision"]

    code, answer = api("POST", f"{base}/otio")
    if code != 200:
        return "fail", f"the cut with a still was not written for an editor: HTTP {code} {answer}", {}
    if TITLE.split()[0] not in unicodedata.normalize("NFC", answer["file"]):
        return "fail", f"the editor file lost the film's name: {answer['file']}", {}
    if ".png" not in download(answer["file"]).decode("utf-8"):
        return "fail", "the editor file has no clip on the still", {}

    _, body = api("GET", base)
    letters = next((item for item in body["guide"]["readiness"]["worthFixing"] if item["code"] == "font-letters"), None)
    if letters is not None:  # a computer with no Korean font: said before the export, and boxes are all it could draw
        return "pass", "", {"otio": answer["file"], "noFontFor": letters["data"]["letters"]}
    code, job = api("POST", f"{base}/render", {"revision": revision, "preview": False, "notify": False})
    if code != 200:
        return "fail", f"render: HTTP {code} {job}", {}
    deadline = time.time() + 300
    while time.time() < deadline:
        _, body = api("GET", f"{base}/render")
        job = (body or {}).get("render") or {}
        if job.get("state") in ("done", "failed", "cancelled", "interrupted"):
            break
        time.sleep(0.5)
    if job.get("state") != "done":
        return "fail", f"render {job.get('state')}: {job.get('error')}", {}
    if TITLE.split()[0] not in unicodedata.normalize("NFC", job["file"]):
        return "fail", f"the film lost its name: {job['file']}", {}
    with tempfile.TemporaryDirectory() as tmp:
        film = Path(tmp) / "film.mp4"
        film.write_bytes(download(job["file"]))
        frame = subprocess.run([exe, "-v", "error", "-nostdin", "-ss", f"{CARD_SECONDS / 2}", "-i", str(film), "-frames:v", "1",
                                "-vf", "scale=320:180", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    if len(frame) != 320 * 180 or max(frame) - min(frame) < 100:
        return "fail", "the title card has no letters on it", {}
    return "pass", "", {"otio": answer["file"], "film": job["file"]}
