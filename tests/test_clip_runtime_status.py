"""One contract for every clip answer: ``runtime`` is the whole status ``GET /api/video/runtime`` gives.

The page takes the ``runtime`` of an answer as its new status, so a part of it (a lip-sync clip once sent two fields)
switches Generate off until the app is reloaded, and another engine's probe makes the page believe the wrong memory.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import backend_service.video_runtime as video_runtime
from backend_service import lipsync_runtime
from backend_service.helpers.hardware_class import HardwareClass
from tests.test_video_routes import make_client, restore_env

DIFFUSERS = "Lightricks/LTX-Video"
LTX2_CUDA = "OzzyGT/LTX-2.3-Distilled-bnb-nf4"
LTX2_MLX = "dgrauet/ltx-2.3-mlx-q4"
MLX_VIDEO = "prince-canuma/LTX-2-distilled"
SDCPP = "leejet/MiniMax-H3-GGUF~fl2va-pruned-q4km"
ENGINES = {DIFFUSERS: "diffusers", LTX2_MLX: "ltx2-mlx", MLX_VIDEO: "mlx-video", SDCPP: "sd.cpp"}
MEMORY_GB = 47.5  # what the app reads for this computer; a stand-in engine does not know it


def on_computer(kind: str):
    """This computer with an NVIDIA card (``cuda``), without one (``cpu``) or a Mac (``apple``)."""
    hardware = HardwareClass(kind=kind, bucket=f"{kind}-24", label=kind, total_gb=64.0, usable_gb=24.0)
    return mock.patch("backend_service.helpers.hardware_class.host_hardware_class", return_value=hardware)


class _Engine:
    """A clip engine that knows its own name and nothing about the computer, as the real probes do."""

    def __init__(self, name: str) -> None:
        self.name = name

    def probe(self):
        return video_runtime.VideoRuntimeStatus(activeEngine=self.name, realGenerationAvailable=True, message=self.name)

    def generate(self, config, **_kwargs):
        return video_runtime.GeneratedVideo(
            seed=1, bytes=b"clip", extension="mp4", mimeType="video/mp4", durationSeconds=1.0, frameCount=config.numFrames,
            fps=config.fps, width=config.width, height=config.height, runtimeLabel=self.name, runtimeNote=None,
        )

    def preload(self, repo):
        return self.probe()

    def unload(self, repo=None):
        return self.probe()

    def release(self, reason=""):
        return False


class ClipRoutesCase(unittest.TestCase):
    """The clip routes with stand-in engines and folders of their own."""

    def setUp(self) -> None:
        self.client, tempdir, snapshot = make_client()
        self.addCleanup(tempdir.cleanup)
        self.addCleanup(restore_env, snapshot)
        self.state = self.client.app.state.chaosengine
        self.manager = self.state.video_runtime
        self.manager._ltx2_mlx = _Engine("ltx2-mlx")
        self.manager._mlx_video = _Engine("mlx-video")
        self.manager._sdcpp_video = _Engine("sd.cpp")
        for patch in (
            on_computer("cuda"),
            mock.patch("backend_service.routes.video._video_variant_available_locally", return_value=True),
            mock.patch("backend_service.routes.video._require_territory"),
            mock.patch("backend_service.routes.video._video_memory_gate"),
            mock.patch("backend_service.routes.video_lipsync._cuda_gate"),
            mock.patch("backend_service.media_artifacts._require_engine"),
            mock.patch.object(video_runtime, "_find_missing", return_value=[]),
            mock.patch.object(video_runtime, "_detect_device_memory_gb", return_value=MEMORY_GB),
            mock.patch.object(video_runtime.DiffusersVideoEngine, "_ensure_pipeline", return_value=mock.MagicMock()),
            mock.patch.object(video_runtime.DiffusersVideoEngine, "generate",
                              lambda _self, config: _Engine("diffusers").generate(config)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def lip_sync(self, model: str, **made):
        """The answer to a lip-sync request whose engine makes ``made`` (the fields the gallery saves), or raises ``error``."""
        fields = {"videoBytes": b"clip", "videoExtension": "mp4", "artifactId": "vid-lips", "modelId": model, **made}
        error = fields.pop("error", None)
        with mock.patch("backend_service.routes.video._checked_input_images", side_effect=lambda body, _row: body), \
                mock.patch.object(lipsync_runtime, "resolve_audio", return_value="line.wav"), \
                mock.patch.object(lipsync_runtime, "generate", side_effect=error, return_value=fields), \
                mock.patch.object(lipsync_runtime, "loaded_repo", return_value=model):
            return self.client.post("/api/video/generate", json={
                "modelId": model, "prompt": "she sings", "width": 256, "height": 256, "numFrames": 97, "fps": 24,
                "startImagePath": "still.png", "audioPath": "line.wav"})


class ClipRuntimeStatusTests(ClipRoutesCase):
    def assert_whole(self, runtime: dict, engine: str | None = None) -> None:
        self.assertEqual(set(runtime), set(self.client.get("/api/video/runtime").json()["runtime"]))
        self.assertTrue(runtime["realGenerationAvailable"])
        self.assertEqual(runtime["deviceMemoryGb"], MEMORY_GB)
        if engine:
            self.assertEqual(runtime["activeEngine"], engine)

    def post(self, path: str, body: dict | None = None) -> dict:
        response = self.client.post(path, json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_generate_preload_and_unload_of_every_engine(self) -> None:
        for model, engine in ENGINES.items():
            with self.subTest(engine=engine):
                clip = {"modelId": model, "prompt": "a lake", "width": 256, "height": 256, "numFrames": 9, "fps": 24}
                self.assert_whole(self.post("/api/video/generate", clip)["runtime"], engine)
                self.assert_whole(self.post("/api/video/preload", {"modelId": model})["runtime"])
                self.assert_whole(self.post("/api/video/unload", {"modelId": model})["runtime"])
        self.assert_whole(self.post("/api/video/unload")["runtime"])

    def test_a_lip_sync_clip_on_both_engines(self) -> None:
        for model, engine in ((LTX2_CUDA, "lipsync-cuda"), (LTX2_MLX, "lipsync-mlx")):
            with self.subTest(engine=engine):
                answer = self.lip_sync(model)
                self.assertEqual(answer.status_code, 200, answer.text)
                runtime = answer.json()["runtime"]
                self.assert_whole(runtime, engine)
                self.assertEqual(runtime["loadedModelRepo"], model)

    def test_unload_stops_the_lip_sync_worker_that_holds_the_model(self) -> None:
        repo = LTX2_CUDA
        with mock.patch.object(lipsync_runtime, "loaded_repo", return_value=repo), \
                mock.patch.object(lipsync_runtime, "release_worker") as release:
            self.post("/api/video/unload", {"modelId": DIFFUSERS})
            release.assert_not_called()
            for stopped in (False, True):  # a worker in the middle of a clip stays, and is not said to be unloaded
                release.return_value = stopped
                with mock.patch.object(self.state, "add_activity") as activity:
                    self.post("/api/video/unload", {"modelId": repo})
                self.assertEqual(activity.called, stopped)
            self.assertEqual(release.call_count, 2)

    def test_an_engine_that_loads_in_each_run_has_nothing_to_load_before(self) -> None:
        """No memory is freed for it, no "loaded" in the log or on the Dashboard, and the page is not offered it."""
        families = self.client.get("/api/video/catalog").json()["families"]
        offered = {row["id"]: row["canPreload"] for family in families for row in family["variants"]}
        for model, engine in ENGINES.items():
            with self.subTest(engine=engine), \
                    mock.patch("backend_service.routes.video._unload_idle_image_runtime_for_video") as freed, \
                    mock.patch.object(self.state, "add_activity") as activity:
                answer = self.post("/api/video/preload", {"modelId": model})
            real = engine == "diffusers"
            self.assertEqual(offered.get(model, real), real)
            self.assertEqual((freed.called, activity.called), (real, real))
            self.assertEqual(answer["loaded"], real)


class ManagerStatusTests(unittest.TestCase):
    def test_the_model_a_warm_worker_holds_is_the_loaded_one(self) -> None:
        manager = video_runtime.VideoRuntimeManager()
        manager._engine = SimpleNamespace(probe=lambda: video_runtime.VideoRuntimeStatus(
            activeEngine="diffusers", realGenerationAvailable=True, message="ready", deviceMemoryGb=MEMORY_GB))
        status = manager.runtime_status("lipsync-cuda", "a/b")
        self.assertEqual((status["activeEngine"], status["loadedModelRepo"], status["deviceMemoryGb"]),
                         ("lipsync-cuda", "a/b", MEMORY_GB))
        self.assertIsNone(manager.runtime_status()["loadedModelRepo"])


if __name__ == "__main__":
    unittest.main()
