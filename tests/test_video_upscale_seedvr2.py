"""SeedVR2 on a Mac: the catalog row, the two-file install check, the job's runner choice and request, and the worker's
engine with a fake model (no weights, no MLX)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.catalog import video_upscale_models as catalog
from backend_service.video_upscale import addon, jobs, seedvr2

ROW = catalog.find_model("seedvr2-3b-mlx")
MAC = (mock.patch("sys.platform", "darwin"), mock.patch("platform.machine", return_value="arm64"))


def _worker_module():
    spec = importlib.util.spec_from_file_location("seedvr2_worker_under_test",
                                                  Path(seedvr2.__file__).with_name("seedvr2_worker.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CatalogTests(unittest.TestCase):
    def test_the_row_is_pinned_and_lists_both_files(self):
        files = catalog.row_files(ROW)
        self.assertEqual([entry["file"] for entry in files],
                         ["seedvr2/seedvr2_ema_3b_fp16.safetensors", "seedvr2/ema_vae_fp16.safetensors"])
        self.assertTrue(all(len(entry["sha256"]) == 64 and entry["sizeBytes"] > 0 for entry in files))
        self.assertIn(ROW["revision"], ROW["url"])
        self.assertTrue(catalog.is_seedvr2(ROW))
        self.assertFalse(catalog.is_seedvr2(catalog.find_model("realesr-general-x4v3")))

    def test_it_is_offered_on_a_mac_only(self):
        with MAC[0], MAC[1]:
            self.assertTrue(catalog.offered_here(ROW))
        for system, machine in (("win32", "AMD64"), ("linux", "x86_64"), ("darwin", "x86_64")):
            with mock.patch("sys.platform", system), mock.patch("platform.machine", return_value=machine):
                self.assertFalse(catalog.offered_here(ROW), system)
                self.assertTrue(catalog.offered_here(catalog.find_model("realesr-general-x4v3")))

    def test_the_fast_rows_are_never_hidden(self):
        with mock.patch("sys.platform", "win32"):
            ids = [row["id"] for row in catalog.catalog_with_fit()]
        self.assertEqual(ids, ["realesr-general-x4v3", "realesrgan-x4plus"])


class InstallTests(unittest.TestCase):
    def test_installed_needs_both_files_at_their_size(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.object(addon.Path, "home", return_value=Path(home)):
            self.assertFalse(addon.model_installed(ROW))
            vae = catalog.row_files(ROW)[1]
            path = addon.weights_dir() / vae["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                handle.truncate(vae["sizeBytes"])
            self.assertFalse(addon.model_installed(ROW))  # the VAE alone is not enough
            main = addon.weights_dir() / ROW["file"]
            with main.open("wb") as handle:
                handle.truncate(ROW["sizeBytes"] - 1)
            self.assertFalse(addon.model_installed(ROW))  # a main file of the wrong size
            with main.open("wb") as handle:
                handle.truncate(ROW["sizeBytes"])
            self.assertTrue(addon.model_installed(ROW))
            self.assertEqual(addon.weights_folder(ROW), main.parent)

    def test_the_status_marks_it_optional_and_counts_both_files(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.object(addon.Path, "home", return_value=Path(home)), \
                MAC[0], MAC[1]:
            model = next(m for m in addon.status()["models"] if m["id"] == ROW["id"])
        self.assertTrue(model["optional"])
        self.assertAlmostEqual(model["downloadMb"], 7284.3, places=1)

    def test_install_refuses_without_the_image_tool(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.object(addon.Path, "home", return_value=Path(home)):
            (addon.site_dir() / "spandrel").mkdir(parents=True)
            (addon.site_dir() / f"spandrel-{addon.SPANDREL_VERSION}.dist-info").mkdir()
            with self.assertRaisesRegex(RuntimeError, "image tool"):
                addon.install(lambda _phase: None, [ROW["id"]], runner=mock.Mock())


class JobTests(unittest.TestCase):
    def test_check_ready_names_the_image_tool(self):
        with mock.patch.object(addon, "site_installed", return_value=True), \
                mock.patch.object(addon, "model_installed", return_value=True), \
                mock.patch.object(addon, "mflux_ready", return_value=False), MAC[0], MAC[1]:
            with self.assertRaises(jobs.UpscaleError) as raised:
                jobs.check_ready(ROW["id"])
        self.assertEqual(raised.exception.status, 409)
        self.assertIn("mflux", str(raised.exception))

    def test_it_is_refused_off_a_mac(self):
        with mock.patch("sys.platform", "win32"):
            with self.assertRaises(jobs.UpscaleError) as raised:
                jobs.check_ready(ROW["id"])
        self.assertIn("does not run on this computer", str(raised.exception))

    def test_runner_for_picks_the_seedvr2_runner_and_frees_the_others(self):
        marker = object()
        queue = jobs.UpscaleJobs(runner_factory=lambda: "fast", quality_runner_factory=lambda: "quality")
        queue.seedvr2_runner_factory = lambda: marker
        with mock.patch.object(jobs.quality, "release_worker") as quality_release:
            self.assertIs(queue.runner_for(mock.Mock(model_id=ROW["id"])), marker)
        quality_release.assert_called_once()
        with mock.patch.object(jobs.seedvr2, "release_worker") as release:
            self.assertEqual(queue.runner_for(mock.Mock(model_id="realesr-general-x4v3")), "fast")
        release.assert_called_once()


class RequestTests(unittest.TestCase):
    REQ = {"ffmpeg": "ffmpeg", "input": "in.mp4", "first_frame": 50, "frames": 25, "last": False, "fps": "25",
           "width": 1152, "height": 864, "src_width": 384, "src_height": 288, "output": "seg.mp4", "sar": "1/1"}

    def test_no_warm_up_and_no_padding(self):
        request = seedvr2.worker_request(self.REQ)
        self.assertEqual((request["warmup"], request["pad_width"], request["pad_height"]), (0, 1152, 864))
        self.assertEqual(request["frames"], 25)
        self.assertIn("-frames:v", request["decode"])
        self.assertEqual(Path(request["weights"]).parts[-2:], ("weights", "seedvr2"))

    def test_a_tiny_result_is_refused(self):
        with self.assertRaises(ValueError):
            seedvr2.worker_request({**self.REQ, "width": 32, "height": 32})

    def test_segments_stay_inside_the_pixel_budget(self):
        self.assertEqual(seedvr2.segment_frames(1152, 864, "25", 10), 250)
        self.assertLess(seedvr2.segment_frames(3840, 2160, "25", 10), 50)
        self.assertGreaterEqual(seedvr2.segment_frames(7680, 4320, "25", 10), seedvr2.MIN_SEGMENT_FRAMES)

    def test_the_runner_sends_the_request_and_forwards_progress(self):
        seen = {}

        def send(command, **kwargs):
            seen.update(command=command, frames=kwargs["frames"])
            kwargs["on_event"]({"event": "step", "step": 7})
            return {"frames": 25}

        steps = []
        result = seedvr2.runner(send)(self.REQ, steps.append, lambda: False)
        self.assertEqual((result, steps, seen["command"], seen["frames"]), ({"frames": 25}, [7], "generate", 25))


class WorkerTests(unittest.TestCase):
    def test_the_engine_loads_once_and_hands_the_model_to_the_segment_code(self):
        module = _worker_module()
        built, calls = [], []

        class FakeModel:
            def __init__(self, weights):
                built.append(weights)

            def vram_peak_gb(self):
                return 18.1

        def segment(request, model, step, check):
            calls.append((request["output"], type(model).__name__))
            step(3, 3)
            return {"frames": 3}

        hooks = mock.Mock()
        engine = module.SeedVR2Engine(model_factory=FakeModel, segment=segment)
        first = engine.generate({"weights": "/w", "output": "a.mp4"}, hooks)
        second = engine.generate({"weights": "/w", "output": "b.mp4"}, hooks)
        self.assertEqual((built, first["warm"], second["warm"]), (["/w"], False, True))
        self.assertEqual(first["vram_peak_gb"], 18.1)
        self.assertEqual(calls, [("a.mp4", "FakeModel"), ("b.mp4", "FakeModel")])
        engine.generate({"weights": "/other", "output": "c.mp4"}, hooks)
        self.assertEqual(built, ["/w", "/other"])
        engine.unload()
        self.assertEqual(engine.loaded(), {})


if __name__ == "__main__":
    unittest.main()
