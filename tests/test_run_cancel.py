"""IMG-02: Cancel with a run id stops the run it names, wherever it stands, and leaves the other runs alone."""

import threading
import time
import unittest
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers.job_queue import HEAVY_JOBS, HeavyJobQueue
from backend_service.progress import IMAGE_PROGRESS, MUSIC_PROGRESS, VIDEO_PROGRESS, GenerationCancelled

WAIT_S = 30.0  # only how long a test may hang before it fails


def _until(ready) -> None:
    deadline = time.monotonic() + WAIT_S
    while not ready():
        if time.monotonic() > deadline:
            raise AssertionError("it did not happen in time")
        time.sleep(0.01)


class QueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.queue, self.stops = HeavyJobQueue(), []
        self.mine = self.queue.enqueue("image", "ui", "one", run_id="a")
        self.queue.wait_turn(self.mine)
        self.addCleanup(self.queue.release, self.mine)
        self.others = [self.queue.enqueue("image", "ui", name, run_id=name) for name in ("b", "c")]

    def _cancel(self, run_id: str | None, kind: str = "image") -> bool:
        return self.queue.cancel_studio(kind, lambda: self.stops.append("stop") or True, run_id)

    def test_a_waiting_run_is_dropped_and_the_running_one_goes_on(self):
        self.assertTrue(self._cancel("b"))
        self.assertEqual((self.stops, self.mine.stop_asked), ([], False))
        self.assertEqual([ticket.cancelled for ticket in self.others], [True, False])

    def test_the_running_run_is_stopped_and_the_waiting_ones_stay(self):
        self.assertTrue(self._cancel("a"))
        self.assertEqual((self.stops, self.mine.stop_asked), (["stop"], True))
        self.assertEqual([ticket.cancelled for ticket in self.others], [False, False])

    def test_a_run_that_is_over_stops_nothing(self):
        for run_id, kind in (("gone", "image"), ("a", "video")):
            self.assertFalse(self._cancel(run_id, kind))
        self.assertEqual((self.stops, [ticket.cancelled for ticket in self.others]), ([], [False, False]))

    def test_no_run_gets_its_turn_between_the_look_at_the_running_and_at_the_waiting_ones(self):
        """It was in neither then: Cancel said no, and the run went to its end."""
        look, free = self.queue.cancel_waiting, []

        def another_thread() -> None:
            free.append(self.queue._cond.acquire(blocking=False))
            if free[-1]:
                self.queue._cond.release()

        def cancel_waiting(*args, **kwargs):
            thread = threading.Thread(target=another_thread)
            thread.start()
            thread.join()
            return look(*args, **kwargs)

        with mock.patch.object(self.queue, "cancel_waiting", side_effect=cancel_waiting):
            self.assertTrue(self._cancel("b"))
        self.assertEqual(free, [False])

    def test_without_an_id_cancel_works_as_before(self):
        """The run that is being made stops; the ones that wait go only when there is none."""
        self.assertTrue(self._cancel(None))
        self.assertEqual((self.stops, [ticket.cancelled for ticket in self.others]), (["stop"], [False, False]))
        self.queue.release(self.mine)
        self.assertTrue(self.queue.cancel_studio("image", lambda: False))
        self.assertEqual([ticket.cancelled for ticket in self.others], [True, True])

    def test_an_agent_that_uses_the_same_id_is_left_alone(self):
        self.queue.release(self.mine)
        for ticket in self.others:
            self.queue.release(ticket)
        agent = self.queue.enqueue("image", "agent", "poster", run_id="a")
        self.queue.wait_turn(agent)
        self.assertFalse(self._cancel("a"))
        self.queue.release(agent)


IMAGE = ("/api/images/generate", {"modelId": "m", "prompt": "a cat"})
UPSCALE = ("/api/images/upscale", {"path": "/tmp/a.png"})
CLIP = ("/api/video/generate", {"modelId": "m", "prompt": "a cat"})
SONG = ("/api/music/generate", {"caption": "calm", "instrumental": True})
SOUND = ("/api/music/sound/generate", {"caption": "rain"})
STUDIOS = {
    "images": (IMAGE_PROGRESS, (IMAGE, UPSCALE)),
    "video": (VIDEO_PROGRESS, (CLIP,)),
    "music": (MUSIC_PROGRESS, (SONG, SOUND)),
}


class RouteTests(unittest.TestCase):
    """The real routes and queue with a stand-in for the model: it runs until it is cancelled or let go."""

    def setUp(self) -> None:
        self.client = TestClient(create_app(api_token="t"), headers={"Authorization": "Bearer t"})
        self.finish = threading.Event()
        self.addCleanup(self.finish.set)
        for target in ("images._generate_image_locked", "image_upscale._upscale_locked", "video._generate_video_locked",
                       "music.generate_music_locked", "music.generate_sound_locked"):
            tracker = {"image": IMAGE_PROGRESS, "video": VIDEO_PROGRESS, "music": MUSIC_PROGRESS}[
                target.split(".")[0].split("_")[0].rstrip("s")]
            patch = mock.patch(f"backend_service.routes.{target}", side_effect=lambda *_a, _t=tracker, **_k: self._run(_t))
            patch.start()
            self.addCleanup(patch.stop)

    def _run(self, tracker) -> dict:
        tracker.begin(run_label="stand-in", total_steps=4, phase="diffusing")
        try:
            _until(lambda: tracker.is_cancelled() or self.finish.is_set())
            if tracker.is_cancelled():
                raise GenerationCancelled("cancelled")
            return {"made": True}
        finally:
            tracker.finish()

    def _start(self, call, run_id: str) -> dict:
        path, body = call
        answer: dict = {}
        thread = threading.Thread(target=lambda: answer.update(r=self.client.post(path, json={**body, "runId": run_id})))
        thread.start()
        self.addCleanup(thread.join, WAIT_S)
        self.addCleanup(self.finish.set)
        answer["thread"] = thread
        return answer

    def _progress(self, studio: str) -> dict:
        return self.client.get(f"/api/{studio}/progress").json()["progress"]

    def _cancel(self, studio: str, **body) -> bool:
        return self.client.post(f"/api/{studio}/cancel", json=body).json()["cancelled"]

    def test_the_run_that_waits_is_cancelled_and_the_other_ends_well(self):
        for studio, (_tracker, calls) in STUDIOS.items():
            for call in calls:
                with self.subTest(call=call[0]):
                    self.finish.clear()
                    first = self._start(call, "first")
                    _until(lambda: self._progress(studio)["active"])
                    second = self._start(call, "second")
                    _until(lambda: self._progress(studio)["queue"]["waiting"])
                    progress = self._progress(studio)
                    self.assertEqual((progress["runId"], progress["queue"]["runId"]), ("first", "second"))
                    self.assertFalse(self._cancel(studio, runId="unknown"))
                    self.assertTrue(self._cancel(studio, runId="second"))
                    second["thread"].join(WAIT_S)
                    self.assertEqual(second["r"].status_code, 409)
                    self.assertFalse(self._progress(studio)["cancelRequested"])
                    self.finish.set()
                    first["thread"].join(WAIT_S)
                    self.assertEqual((first["r"].status_code, self._progress(studio)["runId"]), (200, None))

    def test_the_run_that_is_being_made_is_cancelled_and_the_waiting_one_follows(self):
        for studio, (_tracker, calls) in STUDIOS.items():
            with self.subTest(studio=studio):
                self.finish.clear()
                first = self._start(calls[0], "first")
                _until(lambda: self._progress(studio)["active"])
                second = self._start(calls[0], "second")
                _until(lambda: self._progress(studio)["queue"]["waiting"])
                self.assertTrue(self._cancel(studio, runId="first"))
                first["thread"].join(WAIT_S)
                self.assertEqual(first["r"].status_code, 409)
                _until(lambda: self._progress(studio)["runId"] == "second")
                self.assertFalse(self._cancel(studio, runId="first"))  # a late second click on Cancel
                self.finish.set()
                second["thread"].join(WAIT_S)
                self.assertEqual(second["r"].status_code, 200)

    def test_cancel_before_the_model_starts_still_stops_the_run(self):
        """While memory is freed no tracker runs, and its start used to drop the cancel."""
        for kind, tracker in (("image", IMAGE_PROGRESS), ("video", VIDEO_PROGRESS), ("music", MUSIC_PROGRESS)):
            studio = "images" if kind == "image" else kind
            with self.subTest(kind=kind), HEAVY_JOBS.slot(kind, "ui", "one", run_id="early"):
                self.assertTrue(self._cancel(studio, runId="early"))
                self.assertTrue(HEAVY_JOBS.stop_wanted(kind))
                with self.assertRaises(GenerationCancelled):
                    self._run(tracker)
            with self.subTest(kind=kind, then="the next run"), HEAVY_JOBS.slot(kind, "ui", "two", run_id="next"):
                self.finish.set()
                self.assertEqual(self._run(tracker), {"made": True})
                self.finish.clear()

    def test_a_cancel_while_the_chat_model_steps_aside_loads_no_picture_or_clip_model(self):
        """The real route up to the model; Cancel comes in the step that frees memory."""
        from backend_service.helpers.images import _find_image_variant
        from backend_service.models import ImageGenerationRequest, VideoGenerationRequest
        from backend_service.routes import images, video

        mock.patch.stopall()
        row = _find_image_variant("stabilityai/stable-diffusion-xl-base-1.0")

        def cancel(*_args, **_kwargs) -> bool:
            return HEAVY_JOBS.cancel_studio(kind, tracker.request_cancel, "early") and False

        request = mock.MagicMock()  # its runtimes hold no model, so the memory of the computer the test runs on is not read
        request.app.state.chaosengine.image_runtime.loaded_repo = None
        request.app.state.chaosengine.video_runtime.capabilities.return_value = {}
        for kind, tracker, route, body in (
            ("image", IMAGE_PROGRESS, images, ImageGenerationRequest(modelId=row["id"], prompt="a cat")),
            ("video", VIDEO_PROGRESS, video, VideoGenerationRequest(modelId="m", prompt="a cat")),
        ):
            make = "_generate_image_artifacts" if kind == "image" else "_generate_video_artifact"
            where = images if kind == "image" else __import__("backend_service.app", fromlist=["app"])
            with self.subTest(kind=kind), HEAVY_JOBS.slot(kind, "ui", "one", run_id="early"), \
                    mock.patch("backend_service.helpers.chat_room.make_room", side_effect=cancel), \
                    mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(60.0, 5.0)), \
                    mock.patch("backend_service.helpers.memory_gate.total_memory_gb", return_value=64.0), \
                    mock.patch.object(images, "_unload_idle_video_runtime_for_image"), \
                    mock.patch.object(video, "_unload_idle_image_runtime_for_video"), \
                    mock.patch.object(video, "_find_video_variant", return_value={**row, "name": "clips"}), \
                    mock.patch.object(video, "_video_variant_available_locally", return_value=True), \
                    mock.patch("backend_service.music_runtime.free_idle_worker"), \
                    mock.patch.object(where, make, side_effect=AssertionError("the model must not start")):
                with self.assertRaises(HTTPException) as caught:
                    getattr(route, f"_generate_{kind}_locked")(request, body)
                self.assertEqual(caught.exception.status_code, 409)

    def test_a_cancel_call_without_a_body_still_works(self):
        for studio in STUDIOS:
            self.assertEqual(self.client.post(f"/api/{studio}/cancel").json(), {"cancelled": False})
            self.assertFalse(self._cancel(studio))

    def test_an_id_that_is_no_id_is_refused(self):
        for run_id in ("", "x" * 65, 7):
            self.assertEqual(self.client.post("/api/images/cancel", json={"runId": run_id}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
