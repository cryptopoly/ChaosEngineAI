"""SND-04, SND-10: Cancel with a run id ends that speech or transcript, waiting or running, and nothing else.

The real routes, queue and worker client with a stand-in for the worker process (``voice_stand_in``).
"""

from __future__ import annotations

import threading
import unittest
from unittest import mock

from backend_service import voice_client, voice_env, voice_runtime
from backend_service.helpers.job_queue import HEAVY_JOBS
from backend_service.progress import GenerationCancelled
from tests.voice_stand_in import WAIT_S, StandInWorkerCase, until


class RunCancelTests(StandInWorkerCase):
    def test_a_waiting_speech_goes_and_the_transcript_that_runs_ends_well(self) -> None:
        self.hold()
        first = self.transcribe("long file", "file")
        until(self.asked)
        speech = self.speak("Never said.", "speech")
        until(lambda: self.queue()["waiting"])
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
        until(self.asked)
        theirs = self.speak("Window B.", "b")
        until(lambda: self.queue()["waiting"])
        self.assertTrue(self.cancel("speak", "a"))
        self.assertEqual(self.status(mine), 499)  # it runs, so its engine is ended while it is held
        until(lambda: self.asked()[1:])
        self.assertFalse(self.cancel("speak", "a"))  # a late second click
        self.let_go()
        self.assertEqual(self.status(theirs), 200)
        self.assertEqual(self.asked(), ["Window A.", "Window B."])

    def test_a_running_transcript_ends_at_once_and_is_not_saved(self) -> None:
        self.hold()
        first = self.transcribe("cancelled", "one")
        until(self.asked)
        second = self.transcribe("next file", "two")
        third = self.transcribe("dropped", "three")
        until(lambda: len(HEAVY_JOBS.snapshot()["waiting"]) == 2)
        self.assertTrue(self.cancel("transcribe", "three"))
        self.assertTrue(self.cancel("transcribe", "one"))
        self.assertEqual((self.status(first), self.status(third)), (499, 499))
        until(lambda: self.asked()[1:])  # the engine is free: the next file is in it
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
        until(self.asked)
        speech = self.speak("Behind the chat.", "speech")
        until(lambda: self.queue()["runningRunId"] == "speech")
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

        def ended() -> bool:
            try:
                return not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:  # it ended between the two questions
                return True

        until(ended)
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
