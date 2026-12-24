"""SND-04, SND-10: Cancel with a run id ends that speech or transcript, waiting or running, and nothing else.

The real routes, queue and worker client with a stand-in for the worker process: it writes down what it is asked and
holds its answer for as long as the test wants.
"""

from __future__ import annotations

import json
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

from backend_service import voice_client, voice_env, voice_library, voice_runtime
from backend_service.app import create_app
from backend_service.helpers.job_queue import HEAVY_JOBS
from backend_service.progress import GenerationCancelled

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
        name = Path(req["path"]).read_text() if req["cmd"] == "transcribe" else str(req.get("text"))
        reply = {"id": req["id"], "ok": True, "text": name, "segments": [], "durationS": 0.1, "seconds": 0.0,
                 "wavB64": base64.b64encode(sound.getvalue()).decode()}
        if req["cmd"] == "child":
            reply["pid"] = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"]).pid
        with (folder / "asked.txt").open("a") as log:
            log.write(name + "\\n")
        while (folder / "hold").exists():
            time.sleep(0.01)
        print(json.dumps(reply), flush=True)
    """
)


def _until(ready) -> None:
    deadline = time.monotonic() + WAIT_S
    while not ready():
        if time.monotonic() > deadline:
            raise AssertionError("it did not happen in time")
        time.sleep(0.01)


class RunCancelTests(unittest.TestCase):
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
        return log.read_text().split("\n")[:-1] if log.exists() else []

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

    # -- the tests -----------------------------------------------------

    def test_a_waiting_speech_goes_and_the_transcript_that_runs_ends_well(self) -> None:
        self.hold()
        first = self.transcribe("long file", "file")
        _until(self.asked)
        speech = self.speak("Never said.", "speech")
        _until(lambda: self.queue()["waiting"])
        self.assertEqual({k: self.queue()[k] for k in ("runId", "runningRunId", "runningKind")},
                         {"runId": "speech", "runningRunId": "file", "runningKind": "voice"})
        self.assertTrue(self.cancel("speak", "speech"))
        self.assertEqual(self.status(speech), 499)
        self.let_go()
        self.assertEqual(self.status(first), 200)
        self.assertEqual((first["r"].json()["text"], self.saved(), self.asked()), ("long file", ["long file"], ["long file"]))
        self.assertEqual((self.queue()["waiting"], self.queue()["runningRunId"]), (False, None))

    def test_of_two_windows_only_the_one_that_cancels_ends(self) -> None:
        self.hold()
        mine = self.speak("Window A.", "a")
        _until(self.asked)
        theirs = self.speak("Window B.", "b")
        _until(lambda: self.queue()["waiting"])
        self.assertTrue(self.cancel("speak", "a"))
        self.assertEqual(self.status(mine), 499)  # it runs, so its engine is ended while it is held
        _until(lambda: self.asked()[1:])
        self.assertFalse(self.cancel("speak", "a"))  # a late second click
        self.let_go()
        self.assertEqual(self.status(theirs), 200)
        self.assertEqual(self.asked(), ["Window A.", "Window B."])

    def test_a_running_transcript_ends_at_once_and_is_not_saved(self) -> None:
        self.hold()
        first = self.transcribe("cancelled", "one")
        _until(self.asked)
        second = self.transcribe("next file", "two")
        third = self.transcribe("dropped", "three")
        _until(lambda: len(HEAVY_JOBS.snapshot()["waiting"]) == 2)
        self.assertTrue(self.cancel("transcribe", "three"))
        self.assertTrue(self.cancel("transcribe", "one"))
        self.assertEqual((self.status(first), self.status(third)), (499, 499))
        _until(lambda: self.asked()[1:])  # the engine is free: the next file is in it
        self.let_go()
        self.assertEqual(self.status(second), 200)
        self.assertEqual((self.asked(), self.saved()), (["cancelled", "next file"], ["next file"]))

    def test_a_cancel_that_comes_when_the_engine_is_done_still_saves_nothing(self) -> None:
        def done(*_args, **_kwargs) -> dict:
            self.assertTrue(self.cancel("transcribe", "late"))
            return {"text": "finished", "segments": []}

        with mock.patch.object(voice_runtime, "transcribe_file", side_effect=done):
            self.assertEqual(self.status(self.transcribe("late", "late")), 499)
        self.assertEqual(self.saved(), [])

    def test_a_cancel_before_the_engine_is_asked_asks_it_nothing(self) -> None:
        with HEAVY_JOBS.slot("voice", "ui", "speech", run_id="early"):
            self.assertTrue(self.cancel("speak", "early"))
            with self.assertRaises(GenerationCancelled):
                voice_client.get_worker().request("synthesize", text="never")
        self.assertEqual(self.asked(), [])

    def test_a_sentence_read_in_chat_goes_on_when_the_job_behind_it_is_cancelled(self) -> None:
        """Read-aloud has no place in the queue: it shares only the worker."""
        self.hold()
        said: dict = {}
        chat = threading.Thread(target=lambda: said.update(voice_client.get_worker().request("synthesize", text="chat")))
        chat.start()
        self.addCleanup(chat.join, WAIT_S)
        self.addCleanup(self.let_go)
        _until(self.asked)
        speech = self.speak("Behind the chat.", "speech")
        _until(lambda: self.queue()["runningRunId"] == "speech")
        self.assertTrue(self.cancel("speak", "speech"))
        self.let_go()
        chat.join(WAIT_S)
        self.assertEqual((said["ok"], self.status(speech), self.asked()), (True, 499, ["chat"]))

    def test_the_program_a_worker_started_ends_with_it(self) -> None:
        """Orpheus's llama-server on a PC kept the graphics memory after Cancel."""
        import psutil

        worker = voice_client.get_worker()
        child = psutil.Process(worker.request("child")["pid"])
        self.addCleanup(lambda: child.is_running() and child.kill())
        with mock.patch.object(voice_env, "lane", return_value="portable"):
            worker.interrupt()
        _until(lambda: not child.is_running() or child.status() == psutil.STATUS_ZOMBIE)
        self.assertEqual(worker.request("synthesize", text="again")["text"], "again")

    def test_what_is_no_run_of_this_page_is_left_alone(self) -> None:
        self.assertFalse(self.cancel("speak", "gone"))
        self.assertFalse(self.cancel("transcribe", "gone"))
        self.assertEqual(self.client.post("/api/voice/transcribe/cancel", json={}).status_code, 422)
        self.assertEqual(self.client.post("/api/voice/speak/cancel").json(), {"cancelled": False})
        with HEAVY_JOBS.slot("voice", "agent", "speech", run_id="same"):
            self.assertFalse(self.cancel("speak", "same"))


if __name__ == "__main__":
    unittest.main()
