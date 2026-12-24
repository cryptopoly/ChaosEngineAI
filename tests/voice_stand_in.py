"""A stand-in for the voice worker, for tests of the real routes, queue and worker client: a small program that writes
down what it is asked and holds its answer for as long as the test wants. No speech package and no model."""

from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service import voice_client, voice_env, voice_library
from backend_service.app import create_app

WAIT_S = 60.0  # only how long a test may hang before it fails

_WORKER = textwrap.dedent(
    """
    import base64, io, json, subprocess, sys, time, wave
    from pathlib import Path
    folder = Path(sys.argv[0]).parent
    print(json.dumps({"id": None, "ok": True, "ready": True}), flush=True)
    sound = io.BytesIO()
    with wave.open(sound, "wb") as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(8000); out.writeframes(b"\\0\\0" * 800)
    for line in sys.stdin:
        req = json.loads(line)
        name = Path(req["path"]).read_text(errors="replace")[:40] if req["cmd"] == "transcribe" else str(req.get("text"))
        reply = {"id": req["id"], "ok": True, "text": name, "segments": [], "durationS": 0.1, "seconds": 0.0,
                 "wavB64": base64.b64encode(sound.getvalue()).decode()}
        if req["cmd"] == "length":
            name, reply["durationS"] = "length", 6.0
        if req["cmd"] == "child":
            reply["pid"] = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"]).pid
        with (folder / "asked.txt").open("a", encoding="utf-8") as log:
            log.write(name + "\\n")
        while (folder / "hold").exists():
            time.sleep(0.01)
        print(json.dumps(reply), flush=True)
    """
)


def until(ready) -> None:
    deadline = time.monotonic() + WAIT_S
    while not ready():
        if time.monotonic() > deadline:
            raise AssertionError("it did not happen in time")
        time.sleep(0.01)


class StandInWorkerCase(unittest.TestCase):
    def setUp(self) -> None:
        # Windows can hold worker.log for a moment after the process exits.
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        script = self.folder / "worker.py"
        script.write_text(_WORKER, encoding="utf-8")
        for patch in (
            mock.patch.object(voice_client, "_WORKER_SCRIPT", script),
            mock.patch.object(voice_client, "_WORKER", None),
            mock.patch.object(voice_env, "is_installed", return_value=True),
            mock.patch.object(voice_env, "tts_data_installed", return_value=True),
            mock.patch.object(voice_env, "venv_python", return_value=Path(sys.executable)),
            mock.patch.object(voice_env, "worker_env", return_value=dict(os.environ)),
            mock.patch.object(voice_env, "VOICE_DATA_DIR", self.folder / "data"),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(voice_client.stop_speech_worker)
        self.client = TestClient(create_app(api_token="t"), headers={"Authorization": "Bearer t"})
        self.addCleanup(self.let_go)

    # -- the stand-in worker -------------------------------------------

    def hold(self) -> None:
        (self.folder / "hold").touch()

    def let_go(self) -> None:
        (self.folder / "hold").unlink(missing_ok=True)

    def asked(self) -> list[str]:
        log = self.folder / "asked.txt"
        return log.read_text(encoding="utf-8").split("\n")[:-1] if log.exists() else []

    # -- the page ------------------------------------------------------

    def _start(self, post) -> dict:
        answer: dict = {}
        thread = answer["thread"] = threading.Thread(target=lambda: answer.update(r=post()))
        thread.start()
        self.addCleanup(thread.join, WAIT_S)
        self.addCleanup(self.let_go)
        return answer

    def speak(self, text: str, run_id: str | None) -> dict:
        return self._start(lambda: self.client.post("/api/voice/speak", json={"text": text, "runId": run_id}))

    def transcribe(self, text: str, run_id: str) -> dict:
        return self._start(lambda: self.client.post(
            "/api/voice/transcribe", files={"audio": (f"{text}.wav", text.encode(), "audio/wav")},
            data={"runId": run_id, "save": "true"}))

    def status(self, answer: dict) -> int:
        answer["thread"].join(WAIT_S)
        return answer["r"].status_code

    def cancel(self, what: str, run_id: str) -> bool:
        return self.client.post(f"/api/voice/{what}/cancel", json={"runId": run_id}).json()["cancelled"]

    def queue(self) -> dict:
        return self.client.get("/api/voice/speak/queue").json()

    def saved(self) -> list[str]:
        return [item["title"] for item in voice_library.list_items()]
