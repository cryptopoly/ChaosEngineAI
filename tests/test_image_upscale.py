"""Image upscaling (Kandinsky ImageSR 2.0 on stable-diffusion.cpp): the script, the tile count, the size limits, the
run against a stand-in ``sd``, the download rules and the route. No GPU, no network, no weights."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend_service import sdcpp_upscale_runtime as runtime
from backend_service.catalog.image_upscale_models import (
    UPSCALE_MODEL_FILE, UPSCALE_MODEL_ID, UPSCALE_REPO, UPSCALE_VAE_FILE, upscale_variants,
)
from backend_service.progress import IMAGE_PROGRESS, GenerationCancelled
from backend_service.routes import image_upscale as route

# Stands in for ``sd``: reads the script, prints one sampling bar per tile, writes the upscaled picture.
_FAKE_SD = '''
import json, re, sys, time
from PIL import Image
script = open(sys.argv[sys.argv.index("--script") + 1], encoding="utf-8").read()
value = lambda name: json.loads(re.search(rf"^    {name} = (.+)$", script, re.M).group(1))
print("loading", flush=True)
for _ in range(TILES):
    print("  |====| 1/1 - 5.0it/s", flush=True)
if EXIT:
    print("ggml: out of memory", flush=True)
    sys.exit(EXIT)
time.sleep(WORKS_FOR)
with Image.open(value("input_path")) as image:
    assert image.mode == "RGB"
    image.resize((image.width * value("factor"), image.height * value("factor"))).save(value("output_path"))
'''


class ScriptTests(unittest.TestCase):
    def script(self, name: str = "in.png", scale: int = 2) -> str:
        return runtime.build_script(dit=Path("/w/dit.gguf"), vae=Path("/w/vae.safetensors"), source=Path("/t") / name,
                                    output=Path("/t/out.png"), scale=scale)

    def test_paths_are_json_strings_and_nothing_is_left_to_fill_in(self):
        script = self.script('odd "name" __VAE__ é.png')
        line = next(line for line in script.splitlines() if line.strip().startswith("input_path ="))
        self.assertEqual(json.loads(line.split("=", 1)[1]), '/t/odd "name" __VAE__ é.png')
        self.assertNotIn("__DIT__", script)
        self.assertNotIn("__SEED__", script)

    def test_each_scale_has_its_calibrated_timestep(self):
        self.assertIn("factor = 2\n    timestep = 0.15\n", self.script(scale=2))
        self.assertIn("factor = 4\n    timestep = 0.244\n", self.script(scale=4))

    def test_tile_count(self):
        self.assertEqual(runtime.tile_count(100, 100, 2), 1)
        self.assertEqual(runtime.tile_count(512, 512, 2), 1)
        self.assertEqual(runtime.tile_count(1024, 1024, 2), 9)
        self.assertEqual(runtime.tile_count(1024, 1024, 4), 25)
        self.assertEqual(runtime.tile_count(1024, 512, 2), 3)

    def test_output_limit(self):
        self.assertEqual(runtime.check_output_size(1024, 768, 4), (4096, 3072))
        with self.assertRaisesRegex(runtime.UpscaleRefused, "16384 x 16384 pixels.*Try 2x"):
            runtime.check_output_size(4096, 4096, 4)
        with self.assertRaisesRegex(runtime.UpscaleRefused, "smaller image"):
            runtime.check_output_size(8192, 8192, 2)
        # A thin strip is padded to one tile, so its canvas counts, not its own area.
        with self.assertRaises(runtime.UpscaleRefused):
            runtime.check_output_size(8193, 10, 2)  # over the side limit only
        self.assertEqual(runtime.check_output_size(2048, 2048, 4), (8192, 8192))  # exactly the largest


class _WithFakeSd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.tiles, self.exit, self.works_for = 1, 0, 0
        popen = runtime.SdCppImageEngine._run_subprocess

        def run(engine, *, args, **kwargs):
            self.args = list(args)
            code = _FAKE_SD.replace("TILES", str(self.tiles)).replace("EXIT", str(self.exit)).replace("WORKS_FOR", str(self.works_for))
            return popen(engine, args=[sys.executable, "-c", code, *args[1:]], **kwargs)

        for patcher in (
            mock.patch.object(runtime.SdCppImageEngine, "_run_subprocess", run),
            mock.patch.object(runtime, "_resolve_sd_binary", return_value=Path("/bin/sd")),
            mock.patch.object(runtime, "_fetch_file", side_effect=lambda repo, name: f"/weights/{name}"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def picture(self, name="in.png", size=(64, 48), mode="RGB", **save) -> Path:
        path = self.dir / name
        Image.new(mode, size, "red" if mode == "RGB" else (255, 0, 0, 0)).save(path, **save)
        return path


class RunTests(_WithFakeSd):
    def test_a_run_gives_the_larger_picture_and_counts_tiles(self):
        seen = []
        with mock.patch.object(IMAGE_PROGRESS, "set_step", side_effect=lambda step, total=None: seen.append((step, total))):
            self.tiles = 9
            result = runtime.SdCppUpscaler().upscale(self.picture(size=(1024, 1024)), 2, model_name="M")
        self.assertEqual((result.width, result.height), (2048, 2048))
        self.assertEqual(Image.open(io.BytesIO(result.data)).size, (2048, 2048))
        self.assertEqual(seen, [(n, 9) for n in range(1, 10)])
        self.assertEqual(self.args[1:4], ["-M", "dgl", "--script"])
        self.assertFalse(IMAGE_PROGRESS.snapshot()["active"])

    def test_camera_rotation_is_applied(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # rotate 90 degrees
        result = runtime.SdCppUpscaler().upscale(self.picture("p.jpg", exif=exif), 2, model_name="M")
        self.assertEqual((result.width, result.height), (96, 128))

    def test_transparency_is_kept(self):
        result = runtime.SdCppUpscaler().upscale(self.picture("t.png", mode="RGBA"), 2, model_name="M")
        image = Image.open(io.BytesIO(result.data))
        self.assertEqual((image.mode, image.size), ("RGBA", (128, 96)))
        self.assertEqual(image.getchannel("A").getextrema(), (0, 0))

    def test_cancel_stops_the_run(self):
        self.tiles, self.works_for = 5, 60
        with mock.patch.object(IMAGE_PROGRESS, "is_cancelled", return_value=True):
            with self.assertRaises(GenerationCancelled):
                runtime.SdCppUpscaler().upscale(self.picture(), 2, model_name="M")

    def test_a_failed_run_carries_the_last_output(self):
        self.exit = 3
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            runtime.SdCppUpscaler().upscale(self.picture(), 2, model_name="M")

    def test_a_broken_file_is_refused(self):
        bad = self.dir / "bad.png"
        bad.write_bytes(b"not a picture")
        with self.assertRaisesRegex(runtime.UpscaleRefused, "could not be read"):
            runtime.SdCppUpscaler().upscale(bad, 2, model_name="M")


class DownloadTests(unittest.TestCase):
    def test_the_download_fetches_only_the_two_files(self):
        from backend_service.helpers.huggingface import _known_repo_size_gb
        from backend_service.helpers.images import _image_download_repo_ids, _image_repo_allow_patterns

        self.assertIn(UPSCALE_REPO, _image_download_repo_ids())
        self.assertEqual(_image_repo_allow_patterns(UPSCALE_REPO), [UPSCALE_MODEL_FILE, UPSCALE_VAE_FILE, "*.md", "LICENSE*"])
        self.assertEqual(_known_repo_size_gb(UPSCALE_REPO, catalog_only=True), 4.4)

    def test_installed_means_both_files(self):
        from backend_service.helpers import image_validation as iv

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(iv, "_hf_repo_snapshot_dir", return_value=Path(tmp)):
            (Path(tmp) / UPSCALE_MODEL_FILE).write_bytes(b"x")
            self.assertFalse(iv._image_repo_runtime_ready(UPSCALE_REPO))
            self.assertIn(UPSCALE_VAE_FILE, iv._image_download_validation_error(UPSCALE_REPO) or "")
            (Path(tmp) / "vae").mkdir()
            (Path(tmp) / UPSCALE_VAE_FILE).write_bytes(b"x")
            self.assertTrue(iv._image_repo_runtime_ready(UPSCALE_REPO))

    def test_it_is_not_offered_as_a_prompt_model(self):
        from backend_service.catalog import IMAGE_MODEL_FAMILIES

        self.assertNotIn(UPSCALE_REPO, {v["repo"] for f in IMAGE_MODEL_FAMILIES for v in f["variants"]})
        self.assertEqual(upscale_variants()[0]["licence"]["commercial"], "yes")


class PreviewTests(unittest.TestCase):
    def test_a_very_large_picture_is_shown_through_a_smaller_copy(self):
        import base64

        from backend_service.helpers import image_artifacts

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "big.png"
            Image.effect_noise((2600, 1300), 80).convert("RGB").save(path)
            self.assertTrue(image_artifacts._preview_data_url_from_image_path(str(path)).startswith("data:image/png"))
            with mock.patch.object(image_artifacts, "_PREVIEW_FULL_MAX_BYTES", 1000):
                url = image_artifacts._preview_data_url_from_image_path(str(path))
            self.assertTrue(url.startswith("data:image/webp;base64,"))
            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as small:
                self.assertEqual(small.size, (2048, 1024))


class MemoryTests(unittest.TestCase):
    def test_a_shared_memory_machine_needs_room_for_the_weights_too(self):
        self.assertIsNone(route.memory_refusal(1024, 1024, 2, 8.0, "cuda"))
        self.assertIn("about 11 GB of free memory, and 8.0 GB is free. Close other apps", route.memory_refusal(1024, 1024, 2, 8.0, "mps"))
        self.assertIsNone(route.memory_refusal(1024, 1024, 4, 16.0, "mps"))


class RouteTests(_WithFakeSd):
    def setUp(self):
        super().setUp()
        self.outputs = self.dir / "outputs"
        self.state = SimpleNamespace(
            add_log=mock.Mock(), add_activity=mock.Mock(),
            video_runtime=mock.Mock(capabilities=lambda: {}),
            image_runtime=mock.Mock(capabilities=lambda: {"activeEngine": "none"}),
        )
        self.installed = True
        self.free_gb = 64.0
        for patcher in (
            mock.patch("backend_service.app._current_image_outputs_dir", return_value=self.outputs),
            mock.patch("backend_service.helpers.image_validation._image_repo_runtime_ready", side_effect=lambda repo: self.installed),
            mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", side_effect=lambda: (self.free_gb, 10.0)),
            mock.patch("backend_service.music_runtime.free_idle_worker"),
            mock.patch("backend_service.image_runtime._release_gpu_speech"),
            mock.patch.object(runtime.SdCppUpscaler, "probe", return_value={"available": True, "reason": None, "device": "cuda"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        app = FastAPI()
        app.state.chaosengine = self.state
        app.include_router(route.router)
        self.client = TestClient(app)

    def post(self, **body):
        return self.client.post("/api/images/upscale", json=body)

    def test_status(self):
        body = self.client.get("/api/images/upscale").json()
        self.assertEqual((body["model"]["id"], body["model"]["scales"]), (UPSCALE_MODEL_ID, [2, 4]))
        self.assertTrue(body["installed"] and body["engineAvailable"])

    def test_a_file_is_upscaled_saved_and_tagged(self):
        from backend_service.helpers.output_metadata import read_png_settings

        source = self.picture("holiday.png")
        before = source.read_bytes()
        response = self.post(path=str(source), scale=4)
        self.assertEqual(response.status_code, 200, response.text)
        saved = response.json()["artifacts"][0]
        self.assertEqual((saved["width"], saved["height"], saved["prompt"]), (256, 192, "holiday.png"))
        self.assertEqual(saved["upscale"]["scale"], 4)
        self.assertEqual((saved["upscale"]["sourceWidth"], saved["upscale"]["sourceHeight"]), (64, 48))
        settings = read_png_settings(Path(saved["imagePath"]).read_bytes())
        self.assertEqual(settings["upscale"]["sourceName"], "holiday.png")
        self.assertNotIn(str(self.dir), json.dumps(settings))  # the file travels; folder names must not
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(response.json()["outputs"][0]["artifactId"], saved["artifactId"])
        self.state.image_runtime.unload.assert_called_once()

    def test_a_saved_picture_keeps_its_prompt_and_project(self):
        first = self.post(path=str(self.picture()), scale=2).json()["artifacts"][0]
        meta = Path(first["metadataPath"])
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "prompt": "a fox", "projectId": "p1", "seed": 7}))
        second = self.post(artifactId=first["artifactId"], scale=2).json()["artifacts"][0]
        self.assertEqual((second["prompt"], second["projectId"], second["seed"], second["width"]), ("a fox", "p1", 7, 256))
        self.assertEqual(second["upscale"]["sourceArtifactId"], first["artifactId"])

    def test_refusals(self):
        note = self.dir / "note.txt"
        note.write_text("x")
        picture = str(self.picture())
        for body, code, needle in (
            ({"path": str(note)}, 400, "PNG, JPEG or WebP"),
            ({"path": str(self.dir / "gone.png")}, 400, "not found"),
            ({"artifactId": "img-nothing"}, 404, "not found"),
            ({}, 422, "artifactId or a path"),
            ({"path": picture, "artifactId": "x"}, 422, "not both"),
            ({"path": picture, "scale": 3}, 422, "2 or 4"),
        ):
            response = self.post(**body)
            self.assertEqual(response.status_code, code, body)
            self.assertIn(needle, response.text)

    def test_not_downloaded_and_not_enough_memory(self):
        picture = str(self.picture(size=(2000, 1500)))
        self.free_gb = 4.5
        response = self.post(path=picture, scale=4)
        self.assertEqual(response.status_code, 503)
        self.assertIn("8000 x 6000 pixels", response.json()["detail"]["message"])
        self.assertIn("Try 2x", response.json()["detail"]["message"])
        self.installed = False
        response = self.post(path=picture)
        self.assertEqual(response.status_code, 409)
        self.assertIn("not downloaded", response.json()["detail"]["message"])

    def test_cancel_answers_like_a_cancelled_generation(self):
        self.works_for = 60
        with mock.patch.object(IMAGE_PROGRESS, "is_cancelled", return_value=True):
            response = self.post(path=str(self.picture()))
        self.assertEqual((response.status_code, response.json()["detail"]["message"]), (409, "cancelled"))
        self.assertFalse(list(self.outputs.rglob("*.png")))


if __name__ == "__main__":
    unittest.main()
