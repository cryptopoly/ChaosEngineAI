"""Music routes and agent tool, end to end through the real worker with the fake engine.

Route -> HEAVY_JOBS slot -> memory gate -> runtime -> client -> worker -> fake engine -> FLAC tags ->
Music Library, plus validation limits, the queue note, cancel, the gate refusal, the audio route's
Range support, the estimate strip, ``make_music`` over ``/mcp``, ``list_models kind music`` and the
unknown-kind fix in ``mcp_bridge/models.py``.
"""

from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import music_client, music_env, music_runtime
from backend_service.helpers.audio_metadata import read_audio_settings
from backend_service.helpers.job_queue import HEAVY_JOBS
from backend_service.progress import MUSIC_PROGRESS
from tests.music_fakes import MusicSandbox

_REAL_LANE_REASON = music_env.lane_unavailable_reason  # the sandbox below replaces it with "supported"

INSTRUMENTAL = {"caption": "warm lo-fi piano", "instrumental": True, "seconds": 30, "seed": 5}


class _RouteBox(unittest.TestCase):
    def setUp(self) -> None:
        from tests.test_video_routes import make_client

        self.client, self._tmp, self._snapshot = make_client()
        self.box = MusicSandbox(flac=True).__enter__()
        self.worker = music_client.MusicWorker()
        self.box.patch(music_client, "get_worker", lambda: self.worker)
        self.box.patch(music_client, "_WORKER", self.worker)
        self.box.patch(music_env, "lane_unavailable_reason", lambda: None)
        self.box.patch(music_runtime, "embed_tag_enabled", lambda: True)
        self.box.patch(music_runtime, "_prepare", lambda variant: None)
        # The fake engine is the music pack's; ACE Music's own pack is not installed here, so a song with lyrics and
        # no model named keeps ACE-Step 1.5 (D0284).
        self.box.patch(music_runtime, "readiness_error",
                       lambda variant: "not installed" if variant.get("engine") == "acemusic" else None)
        # A runner or a busy machine has less free memory than a real generation needs; the gate has its own tests.
        from backend_service.helpers import memory_gate

        self.box.patch(memory_gate, "snapshot_memory_signals", lambda: (64.0, 10.0))
        from backend_service.helpers import music as music_helpers

        self.box.patch(music_helpers, "weights_source", lambda variant: "checkpoints")

    def tearDown(self) -> None:
        from tests.test_video_routes import restore_env

        self.worker.stop()
        self.box.__exit__(None, None, None)
        restore_env(self._snapshot)
        self._tmp.cleanup()


class MusicRouteTests(_RouteBox):
    def test_generate_saves_tagged_tracks_into_the_library(self) -> None:
        response = self.client.post("/api/music/generate", json={**INSTRUMENTAL, "variations": 2, "title": "rain"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual([i["seed"] for i in body["items"]], [5, 6])
        self.assertEqual([i["title"] for i in body["items"]], ["rain (1)", "rain (2)"])
        self.assertEqual(body["seed"], 5)
        self.assertFalse(MUSIC_PROGRESS.snapshot()["active"])
        listed = self.client.get("/api/music/library").json()
        self.assertEqual(listed["count"], 2)
        item = body["items"][0]
        path = music_env.library_dir() / f"{item['id']}.flac"
        settings = read_audio_settings(path)
        self.assertEqual((settings["seed"], settings["model"], settings["machine_generated"]), (5, "ACE-Step/Ace-Step1.5", True))
        self.assertTrue(item["tagged"])
        self.assertFalse(list((self.box.data / "tmp").iterdir()))  # the job folder is cleaned up

    def test_title_names_the_tag_and_the_copy_in_the_chosen_folder(self) -> None:
        from backend_service.helpers.audio_metadata import read_flac_tags

        out = self.box.data / "chosen"
        saved = self.client.post("/api/music/settings", json={"outputDirectory": str(out)})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(self.client.get("/api/music/settings").json()["outputDirectory"], str(out.resolve()))
        item = self.client.post("/api/music/generate", json={**INSTRUMENTAL, "title": "Night: Drive"}).json()["items"][0]
        self.assertEqual(item["title"], "Night: Drive")
        copy = out.resolve() / "Night_ Drive.flac"
        self.assertEqual(item["exportPath"], str(copy))
        self.assertEqual(read_flac_tags(copy)["TITLE"], "Night: Drive")
        self.assertEqual(read_flac_tags(music_env.library_dir() / f"{item['id']}.flac")["TITLE"], "Night: Drive")
        # Clearing the folder stops the copies; the library keeps working.
        self.client.post("/api/music/settings", json={"outputDirectory": ""})
        again = self.client.post("/api/music/generate", json=INSTRUMENTAL).json()["items"][0]
        self.assertNotIn("exportPath", again)

    def test_a_bad_output_folder_is_refused_and_not_remembered(self) -> None:
        for bad in ("relative/path", "/"):
            self.assertEqual(self.client.post("/api/music/settings", json={"outputDirectory": bad}).status_code, 400, bad)
        self.assertEqual(self.client.get("/api/music/settings").json()["outputDirectory"], "")

    def test_title_alone_is_tagged_when_the_machine_tag_is_off(self) -> None:
        from backend_service.helpers.audio_metadata import read_flac_tags

        with mock.patch.object(music_runtime, "embed_tag_enabled", lambda: False):
            item = self.client.post("/api/music/generate", json={**INSTRUMENTAL, "title": "Quiet"}).json()["items"][0]
        self.assertFalse(item["tagged"])
        self.assertEqual(read_flac_tags(music_env.library_dir() / f"{item['id']}.flac"), {"TITLE": "Quiet"})

    def test_the_tag_switch_off_leaves_files_untagged(self) -> None:
        with mock.patch.object(music_runtime, "embed_tag_enabled", lambda: False):
            item = self.client.post("/api/music/generate", json=INSTRUMENTAL).json()["items"][0]
        self.assertFalse(item["tagged"])
        self.assertIsNone(read_audio_settings(music_env.library_dir() / f"{item['id']}.flac"))

    def test_lyrics_are_kept_in_the_library_not_in_the_file(self) -> None:
        item = self.client.post("/api/music/generate", json={"caption": "folk", "lyrics": "[verse]\nsecret line", "seconds": 20}).json()["items"][0]
        self.assertEqual(item["lyrics"], "[verse]\nsecret line")
        flac = (music_env.library_dir() / f"{item['id']}.flac").read_bytes()
        self.assertNotIn(b"secret line", flac)

    def test_the_model_is_told_the_language_only_when_it_is_known(self) -> None:
        real, sent = self.worker.request, []

        def request(cmd, *args, **kwargs):
            if cmd == "generate":
                sent.append(kwargs["vocal_language"])
            return real(cmd, *args, **kwargs)

        song = {"caption": "chanson", "lyrics": "[verse]\nla mer est calme", "seconds": 20}
        with mock.patch.object(self.worker, "request", request):
            for body in (song, {**song, "vocalLanguage": "fr"}, INSTRUMENTAL):
                self.assertEqual(self.client.post("/api/music/generate", json=body).status_code, 200)
        self.assertEqual(sent, ["unknown", "fr", "unknown"])

    def test_validation_limits(self) -> None:
        bad = [
            {**INSTRUMENTAL, "caption": "x" * 513},
            {**INSTRUMENTAL, "caption": "   "},
            {"caption": "song", "lyrics": "x" * 4097, "seconds": 30},
            {"caption": "song", "seconds": 30},  # no lyrics and not instrumental
            {**INSTRUMENTAL, "seconds": 9},
            {**INSTRUMENTAL, "seconds": 601},
            {**INSTRUMENTAL, "variations": 3},
            {**INSTRUMENTAL, "bpm": 29},
            {**INSTRUMENTAL, "bpm": 301},
            {**INSTRUMENTAL, "key": "H minor"},
            {**INSTRUMENTAL, "seed": -1},
            {**INSTRUMENTAL, "seed": 2**31},
            {**INSTRUMENTAL, "task": "cover"},
            {**INSTRUMENTAL, "reference_audio": "/tmp/x.wav"},
            {**INSTRUMENTAL, "timeSignature": 5},
        ]
        for payload in bad:
            self.assertEqual(self.client.post("/api/music/generate", json=payload).status_code, 422, payload)
        ok = self.client.post("/api/music/generate", json={**INSTRUMENTAL, "key": "F# major", "bpm": 300, "seconds": 600,
                                                           "timeSignature": 4, "seed": 2**31 - 1})
        self.assertEqual(ok.status_code, 200, ok.text)

    def test_unknown_model_and_not_ready(self) -> None:
        self.assertEqual(self.client.post("/api/music/generate", json={**INSTRUMENTAL, "modelId": "a/b"}).status_code, 400)
        with mock.patch.object(music_runtime, "readiness_error", lambda variant: "The music pack is not installed."):
            response = self.client.post("/api/music/generate", json=INSTRUMENTAL)
        self.assertEqual((response.status_code, response.json()["detail"]), (409, "The music pack is not installed."))

    def test_memory_gate_refuses_with_the_fix(self) -> None:
        with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(10.0, 60.0)),                 mock.patch.object(music_env, "lane", return_value="mlx"):
            response = self.client.post("/api/music/generate", json=INSTRUMENTAL)
        self.assertEqual(response.status_code, 503)
        self.assertIn("about 23 GB", response.json()["detail"]["message"])
        self.assertIn("Unload", response.json()["detail"]["message"])

    def test_on_cuda_the_memory_gate_reads_host_ram_not_the_mac_peak(self) -> None:
        """FU-139: weights sit in VRAM, so 10 GB of free RAM is enough on CUDA; 2 GB is not."""
        from backend_service.catalog.music_models import music_variants
        from backend_service.routes.music import CUDA_HOST_PEAK_GB

        cuda = music_variants()[0]["estimates"]["cuda"]
        need = float(cuda.get("hostPeakGb") or CUDA_HOST_PEAK_GB)
        self.assertLess(need, 10.0)
        with mock.patch.object(music_env, "lane", return_value="cuda"):
            with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(2.0, 60.0)):
                refused = self.client.post("/api/music/generate", json=INSTRUMENTAL)
            self.assertEqual(refused.status_code, 503)
            self.assertIn(f"about {need:.0f} GB", refused.json()["detail"]["message"])
            with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(10.0, 60.0)):
                made = self.client.post("/api/music/generate", json=INSTRUMENTAL)
            self.assertEqual(made.status_code, 200, made.text)

    def test_queue_note_and_cancel_of_a_waiting_studio_job(self) -> None:
        holder = HEAVY_JOBS.enqueue("image", "agent", "busy")
        HEAVY_JOBS.wait_turn(holder)
        result: dict = {}
        thread = threading.Thread(target=lambda: result.update(r=self.client.post("/api/music/generate", json=INSTRUMENTAL)))
        try:
            thread.start()
            deadline = time.monotonic() + 5
            queue = {}
            while time.monotonic() < deadline:
                queue = self.client.get("/api/music/progress").json()["progress"]["queue"]
                if queue["waiting"]:
                    break
                time.sleep(0.05)
            self.assertEqual(queue, {"waiting": True, "position": 1, "agentAhead": True, "runId": None})
            self.assertTrue(self.client.post("/api/music/cancel").json()["cancelled"])
            thread.join(timeout=10)
        finally:
            HEAVY_JOBS.release(holder)
        self.assertEqual(result["r"].status_code, 409)

    def test_cancel_a_running_studio_job(self) -> None:
        result: dict = {}
        thread = threading.Thread(target=lambda: result.update(
            r=self.client.post("/api/music/generate", json={**INSTRUMENTAL, "caption": "delay=0.4"})))
        thread.start()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and MUSIC_PROGRESS.snapshot()["step"] < 1:
            time.sleep(0.05)
        self.assertTrue(self.client.post("/api/music/cancel").json()["cancelled"])
        thread.join(timeout=15)
        self.assertEqual(result["r"].status_code, 409)
        self.assertEqual(self.client.get("/api/music/library").json()["count"], 0)
        self.assertTrue(self.worker.running())  # a cooperative cancel keeps the worker

    def test_audio_route_supports_range_and_refuses_bad_ids(self) -> None:
        item = self.client.post("/api/music/generate", json=INSTRUMENTAL).json()["items"][0]
        full = self.client.get(f"/api/music/library/{item['id']}/audio")
        self.assertEqual((full.status_code, full.headers["content-type"]), (200, "audio/flac"))
        self.assertEqual(full.headers.get("accept-ranges"), "bytes")
        part = self.client.get(f"/api/music/library/{item['id']}/audio", headers={"Range": "bytes=0-99"})
        self.assertEqual(part.status_code, 206)
        self.assertEqual(len(part.content), 100)
        self.assertTrue(part.headers["content-range"].startswith("bytes 0-99/"))
        self.assertEqual(part.content, full.content[:100])
        self.assertEqual(self.client.get("/api/music/library/..%2F..%2Fetc/audio").status_code, 404)
        self.assertEqual(self.client.get("/api/music/library/123_zzz/audio").status_code, 400)
        self.assertEqual(self.client.get("/api/music/library/123_01234567/audio").status_code, 404)

    def test_library_rename_tag_and_delete_routes(self) -> None:
        item = self.client.post("/api/music/generate", json=INSTRUMENTAL).json()["items"][0]
        updated = self.client.post(f"/api/music/library/{item['id']}", json={"title": "New name", "tags": ["calm"]}).json()
        self.assertEqual((updated["title"], updated["tags"]), ("New name", ["calm"]))
        self.assertEqual(self.client.get("/api/music/library", params={"tag": "calm"}).json()["count"], 1)
        self.assertEqual(self.client.post("/api/music/library/delete", json={"ids": [item["id"]]}).json()["deleted"], [item["id"]])
        self.assertEqual(self.client.get(f"/api/music/library/{item['id']}").status_code, 404)
        self.assertEqual(self.client.post("/api/music/library/delete", json={"ids": ["../x"]}).status_code, 400)

    def test_off_apple_silicon_the_runtime_reports_one_reason_and_a_code(self) -> None:
        for system, machine in (("Windows", "AMD64"), ("Linux", "x86_64")):
            with mock.patch.object(music_env.platform, "system", return_value=system), \
                    mock.patch.object(music_env.platform, "machine", return_value=machine), \
                    mock.patch.object(music_env, "_nvidia_present", return_value=False), \
                    mock.patch.object(music_env, "lane_unavailable_reason", _REAL_LANE_REASON):
                runtime = self.client.get("/api/music/runtime").json()["runtime"]
                self.assertEqual(runtime["unavailableReason"], music_env.UNSUPPORTED_PLATFORM_REASON)
                self.assertEqual(runtime["unavailableCode"], "music.unsupportedPlatform")
                self.assertEqual(runtime["sound"]["unavailableReason"], music_env.UNSUPPORTED_PLATFORM_REASON)
                self.assertEqual(runtime["sound"]["unavailableCode"], "music.unsupportedPlatform")
                with mock.patch.object(music_env.threading, "Thread") as thread:
                    job = self.client.post("/api/music/install").json()
                thread.assert_not_called()
                self.assertEqual((job["phase"], job["error"]), ("error", music_env.UNSUPPORTED_PLATFORM_REASON))
                with mock.patch.object(self.client.app.state.chaosengine, "start_download") as start:
                    refused = self.client.post("/api/music/download", json={"repo": "ACE-Step/Ace-Step1.5"})
                start.assert_not_called()
                self.assertEqual(refused.status_code, 409)
                self.assertEqual(refused.json()["detail"], music_env.UNSUPPORTED_PLATFORM_REASON)

    def test_on_an_nvidia_host_music_and_sounds_run(self) -> None:
        """FU-139 opened music on CUDA; FU-274 opens the sounds lane there too (Stable Audio Open and Stable Audio 3)."""
        with mock.patch.object(music_env.platform, "system", return_value="Windows"), \
                mock.patch.object(music_env.platform, "machine", return_value="AMD64"), \
                mock.patch.object(music_env, "_nvidia_present", return_value=True), \
                mock.patch.object(music_env, "lane_unavailable_reason", _REAL_LANE_REASON):
            runtime = self.client.get("/api/music/runtime").json()["runtime"]
            self.assertEqual((runtime["lane"], runtime["unavailableReason"], runtime["unavailableCode"]), ("cuda", None, None))
            sound = runtime["sound"]
            self.assertEqual((sound["lane"], sound["unavailableReason"], sound["unavailableCode"]), ("cuda", None, None))
            families = {f["id"]: f for f in self.client.get("/api/music/catalog").json()["families"]}
            for family in ("ace-step-1.5", "stable-audio-open", "stable-audio-3"):
                for variant in families[family]["variants"]:
                    self.assertIn("cuda", variant["platforms"])
            with mock.patch.object(self.client.app.state.chaosengine, "start_download", return_value={"state": "downloading"}) as start:
                for repo in ("stabilityai/stable-audio-open-small", "stabilityai/stable-audio-3-small-sfx", "ACE-Step/Ace-Step1.5"):
                    allowed = self.client.post("/api/music/download", json={"repo": repo})
                    self.assertEqual(allowed.status_code, 200, repo)
                self.assertEqual(start.call_count, 3)

    def test_catalog_runtime_estimate_and_unload(self) -> None:
        families = self.client.get("/api/music/catalog").json()["families"]
        variant = families[0]["variants"][0]
        for key in ("licence", "makes", "platforms", "estimates", "fit", "availableLocally", "packInstalled"):
            self.assertIn(key, variant)
        runtime = self.client.get("/api/music/runtime").json()["runtime"]
        for key in ("lane", "installed", "workerRunning", "loadedModel", "install", "engineVersion", "embedTag"):
            self.assertIn(key, runtime)
        lane = mock.patch.object(music_env, "lane", return_value="mlx")  # the Mac table below, on any host
        lane.start()
        self.addCleanup(lane.stop)
        # The Mac lane's memory gate wants about 23 GB free; give it that so a busy host cannot refuse the run.
        memory = mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(64.0, 10.0))
        memory.start()
        self.addCleanup(memory.stop)
        cold = self.client.post("/api/music/estimate", json={"seconds": 60}).json()
        self.assertFalse(cold["estimate"]["warm"])
        self.assertEqual(cold["estimate"]["basis"], "measured")
        self.assertIn("fit", cold)
        made = self.client.post("/api/music/generate", json=INSTRUMENTAL)
        self.assertEqual(made.status_code, 200, made.text)
        warm = self.client.post("/api/music/estimate", json={"seconds": 60}).json()["estimate"]
        self.assertTrue(warm["warm"])
        self.assertEqual(warm["seconds"], 5.9)
        # Do the rest prices its music cold: the pictures and clips before it take the model's memory.
        later = self.client.post("/api/music/estimate", json={"seconds": 60, "cold": True}).json()["estimate"]
        self.assertEqual((later["warm"], later["seconds"]), (False, cold["estimate"]["seconds"]))
        self.assertTrue(self.client.post("/api/music/unload").json()["stopped"])
        self.assertFalse(self.worker.running())

    def test_unload_while_a_track_is_made_is_refused_and_the_job_finishes(self) -> None:
        result: dict = {}
        # The fake engine holds the job after its first step until the gate file exists, so the unload below
        # always lands while the track is being made (a 0.25 s step delay alone failed once under load).
        gate = self.box.root / "gate"

        def make() -> None:
            response = self.client.post("/api/music/generate", json={**INSTRUMENTAL, "caption": f"slow gate={gate}"})
            result["status"] = response.status_code

        thread = threading.Thread(target=make)
        thread.start()
        deadline = time.monotonic() + 30
        while not MUSIC_PROGRESS.snapshot()["step"] and time.monotonic() < deadline:  # past the load, in the song
            time.sleep(0.05)
        try:
            self.assertTrue(self.worker.busy())
            response = self.client.post("/api/music/unload")
            self.assertEqual(response.status_code, 409)
            self.assertIn("Cancel it first", response.json()["detail"])
        finally:
            gate.touch()
        thread.join(timeout=120)
        self.assertEqual(result.get("status"), 200)  # not reported as "worker exited"
        self.assertTrue(self.worker.running())
        self.assertTrue(self.client.post("/api/music/unload").json()["stopped"])  # idle: unload works

    def test_unload_while_the_load_route_starts_the_worker_is_refused(self) -> None:
        real, answers = self.worker._ensure_started, []

        def start():
            answers.append(self.client.post("/api/music/unload").status_code)
            real()

        with mock.patch.object(self.worker, "_ensure_started", start):
            self.assertEqual(self.client.post("/api/music/preload", json={}).status_code, 200)
        self.assertEqual(answers, [409])

    def test_unload_between_the_load_and_the_song_is_refused(self) -> None:
        # The load has answered and the song is not asked for yet: the job still has the worker.
        real, answers = self.worker.request, []

        def request(cmd, *args, **kwargs):
            reply = real(cmd, *args, **kwargs)
            if cmd == "load":
                answers.append(self.client.post("/api/music/unload").status_code)
                answers.append(self.worker.stop_if_idle())
            return reply

        with mock.patch.object(self.worker, "request", request):
            response = self.client.post("/api/music/generate", json=INSTRUMENTAL)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(answers, [409, False])
        self.assertFalse(self.worker.busy())

    def test_unload_says_nothing_stopped_when_the_only_worker_got_a_job_meanwhile(self) -> None:
        self.worker.request("ping")
        job = self.worker.job()

        def busy() -> bool:  # the sounds worker is asked after the music worker answered "idle": a song starts here
            sounds.busy = lambda: False
            job.__enter__()
            return False

        sounds = SimpleNamespace(busy=busy, running=lambda: False, stop=lambda: None, stop_if_idle=lambda: False)
        with mock.patch.object(music_client, "get_sound_worker", lambda: sounds):
            self.assertEqual(music_runtime.unload(), {"stopped": False})
        self.assertTrue(self.worker.running())
        job.__exit__(None, None, None)
        self.assertEqual(music_runtime.unload(), {"stopped": True})

    def test_a_song_replaces_a_warm_worker_that_got_stuck_before_it(self) -> None:
        self.worker.request("load", model="acestep-v15-turbo")
        stuck, real = self.worker.pid, self.worker.request

        def request(cmd, *args, **kwargs):  # no status answer comes in time
            return real(cmd, *args, **({**kwargs, "timeout": -1.0} if cmd == "status" else kwargs))

        with mock.patch.object(self.worker, "request", request):
            made = music_runtime.generate({**INSTRUMENTAL, "model": "ACE-Step/Ace-Step1.5"})
        self.assertEqual(len(made["items"]), 1)
        self.assertNotEqual(self.worker.pid, stuck)

    def test_install_and_download_routes(self) -> None:
        with mock.patch.object(music_env, "start_install", return_value={"phase": "preflight"}):
            self.assertEqual(self.client.post("/api/music/install").json()["phase"], "preflight")
        self.assertIn("phase", self.client.get("/api/music/install/status").json())
        self.assertEqual(self.client.post("/api/music/download", json={"repo": "black-forest-labs/FLUX.1-dev"}).status_code, 400)
        self.assertEqual(self.client.get("/api/music/download/status").json(), {"downloads": []})

    def test_an_idle_music_worker_makes_room_for_images(self) -> None:
        self.worker.request("ping")
        self.assertTrue(music_runtime.free_idle_worker())
        self.assertFalse(self.worker.running())


class MusicAgentTests(_RouteBox):
    def setUp(self) -> None:
        super().setUp()
        import tempfile

        from backend_service.mcp_bridge import access

        self._access_tmp = tempfile.TemporaryDirectory()
        patcher = mock.patch.object(access, "_path", lambda: Path(self._access_tmp.name) / "agent_access.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._access_tmp.cleanup)
        access.set_enabled(True)
        self.headers = {"Authorization": f"Bearer {access.get_token()}"}
        # The list drops a model that will not fit; say what machine this is rather than read the runner's memory (a
        # 7 GB Mac runner listed no model at all).
        from backend_service.helpers.hardware_class import HardwareClass

        host = HardwareClass("apple", "apple-64", "Apple Silicon, 64 GB", 64.0, 51.8)
        fit_patch = mock.patch("backend_service.helpers.fit.host_hardware_class", return_value=host)
        fit_patch.start()
        self.addCleanup(fit_patch.stop)
        # The box says every model is ready, and its stub worker only plays ACE-Step.
        pick = mock.patch("backend_service.mcp_bridge.models.music_model", return_value={"id": "ACE-Step/Ace-Step1.5"})
        pick.start()
        self.addCleanup(pick.stop)

    def _call(self, name: str, arguments: dict) -> tuple[bool, object]:
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        result = self.client.post("/mcp", json=body, headers=self.headers).json()["result"]
        text = result["content"][0]["text"]
        try:
            return result["isError"], json.loads(text)
        except ValueError:
            return result["isError"], text

    def test_list_models_kind_music(self) -> None:
        is_error, out = self._call("list_models", {"kind": "music"})
        self.assertFalse(is_error, out)
        ids = [m["id"] for m in out["models"]]
        self.assertIn("ACE-Step/Ace-Step1.5", ids)
        self.assertEqual(out["models"][0]["licence"], "MIT")

    def test_make_music_job_to_a_fetchable_path(self) -> None:
        is_error, job = self._call("make_music", {"caption": "lo-fi", "instrumental": True, "seconds": 20, "seed": 9})
        self.assertFalse(is_error, job)
        self.assertEqual(job["kind"], "music")
        is_error, done = self._call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 30})
        self.assertEqual(done["state"], "done", done)
        output = done["output"]
        self.assertEqual(output["seed"], 9)
        self.assertTrue(Path(output["path"]).is_relative_to(music_env.library_dir()))
        self.assertIn("download", output)
        fetched = self.client.get(output["download"]["url"])
        self.assertEqual(fetched.status_code, 200, fetched.text)
        self.assertEqual(len(fetched.content), output["download"]["bytes"])

    def test_a_score_for_a_film_is_made_longer_than_the_film(self) -> None:
        """Generated music stops a few seconds before its length is up: a 20 s score left a 20 s film silent at its end."""
        from types import SimpleNamespace

        from backend_service.mcp_bridge.music_tools import film_track_seconds

        film = SimpleNamespace(shots=[SimpleNamespace(seconds=5.0)] * 4)
        with mock.patch("backend_service.routes.storyboard.get_store", lambda: SimpleNamespace(load=lambda pid: film)):
            self.assertEqual(film_track_seconds("p1", 20), 30)
            self.assertEqual(film_track_seconds("p1", 18), 30)
            self.assertEqual(film_track_seconds("p1", 10), 10)  # a track for part of the film
            self.assertEqual(film_track_seconds("p1", 60), 60)  # already long enough
            self.assertEqual(film_track_seconds(None, 20), 20)  # no film
            film.shots = film.shots * 40
            self.assertEqual(film_track_seconds("p1", 600), 600)  # the longest a track can be

    def test_make_music_errors_are_readable(self) -> None:
        self.assertEqual(self._call("make_music", {"caption": "x", "instrumental": True, "variations": 3}),
                         (True, "variations must be 1, 2 or 4."))
        is_error, text = self._call("make_music", {"caption": "x"})
        self.assertTrue(is_error)
        self.assertIn("lyrics", str(text))
        is_error, text = self._call("make_music", {"caption": "x", "instrumental": True, "model": "a/b"})
        self.assertTrue(is_error)
        self.assertIn("not an installed music model", str(text))

    def test_cancel_job_stops_a_running_agent_music_job(self) -> None:
        _, job = self._call("make_music", {"caption": "delay=0.4", "instrumental": True, "seconds": 20})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and MUSIC_PROGRESS.snapshot()["step"] < 1:
            time.sleep(0.05)
        # A Studio Cancel leaves the agent's job alone.
        self.assertFalse(self.client.post("/api/music/cancel").json()["cancelled"])
        self.assertTrue(self._call("cancel_job", {"job_id": job["jobId"]})[1]["cancelRequested"])
        _, done = self._call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 20})
        self.assertEqual(done["state"], "cancelled")


class BridgeModelsTests(unittest.TestCase):
    def test_an_unknown_kind_raises_instead_of_becoming_video(self) -> None:
        from backend_service.mcp_bridge import models

        with self.assertRaises(ValueError):
            models.installed_models(object(), "sculpture")
        with self.assertRaises(ValueError):
            models._families(object(), "sculpture")
        with self.assertRaises(ValueError):
            models.recommend(object(), "sculpture")

    def test_tool_schema_and_roots(self) -> None:
        from backend_service.mcp_bridge import files
        from backend_service.mcp_bridge.tools import HANDLERS, TOOLS

        tool = next(t for t in TOOLS if t["name"] == "make_music")
        self.assertEqual(tool["inputSchema"]["required"], ["caption"])
        self.assertIn("make_music", HANDLERS)
        kind = next(t for t in TOOLS if t["name"] == "list_models")["inputSchema"]["properties"]["kind"]
        self.assertIn("music", kind["enum"])
        self.assertIn(music_env.library_dir().resolve(), files.output_roots())


if __name__ == "__main__":
    unittest.main()


class EstimateTotalTests(unittest.TestCase):
    """The strip's "of N GB": the card on the CUDA lane (the peak is VRAM), system memory everywhere else."""

    def _total(self, lane: str, **hardware) -> float:
        from backend_service.helpers.hardware_class import HardwareClass
        from backend_service.routes.music import estimate_total_gb

        with mock.patch.object(music_env, "lane", return_value=lane):
            return estimate_total_gb(HardwareClass(**hardware))

    def test_a_24_gb_card_in_a_64_gb_pc_reads_24(self) -> None:
        pc = dict(kind="cuda", bucket="cuda-24", label="NVIDIA GPU, 24 GB VRAM", total_gb=63.8, usable_gb=24.0)
        self.assertEqual(self._total("cuda", **pc), 24.0)

    def test_shared_memory_gpus_and_macs_keep_the_system_total(self) -> None:
        spark = dict(kind="cuda", bucket="cuda-128", label="NVIDIA GPU", total_gb=128.0, usable_gb=115.2, unified=True)
        self.assertEqual(self._total("cuda", **spark), 128.0)
        mac = dict(kind="apple", bucket="apple-64", label="Apple Silicon, 64 GB", total_gb=64.0, usable_gb=51.8)
        self.assertEqual(self._total("mlx", **mac), 64.0)
