"""IMG-03 and IMG-09: a picture that is finished is kept, whatever happens to the rest of its batch or to the disk it
was meant for, and the answer says what went wrong."""

from __future__ import annotations

import errno
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

from backend_service.app import create_app
from backend_service.helpers import image_artifacts
from backend_service.image_runtime import DiffusersTextToImageEngine, GeneratedImage, ImageGenerationConfig
from backend_service.image_runtime.mflux_engine import MfluxImageEngine
from backend_service.sdcpp_image_runtime import SdCppImageEngine
from backend_service.state import ChaosEngineState
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot

ROW = "stabilityai/stable-diffusion-xl-base-1.0"


def _png(colour=(30, 90, 160)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (16, 16), colour).save(out, "PNG")
    return out.getvalue()


def _full(*_args) -> OSError:
    return OSError(errno.ENOSPC, "No space left on device")


class EngineTests(unittest.TestCase):
    """The third of four pictures fails."""

    CONFIG = ImageGenerationConfig(
        modelId="m", modelName="Model", repo="black-forest-labs/FLUX.1-dev", prompt="p", negativePrompt="", width=64, height=64,
        steps=1, guidance=1.0, batchSize=4, seed=7, ggufRepo="repo", ggufFile="m.gguf",
    )

    def _sdcpp(self, fails_at: int) -> list[GeneratedImage]:
        """The real subprocess code with a stand-in program."""
        engine, runs = SdCppImageEngine(), []

        def command(**kwargs) -> list[str]:
            runs.append(kwargs["seed"])
            code = f"open({str(kwargs['output_path'])!r}, 'wb').write({_png()!r})"
            if len(runs) == fails_at:
                code = "print('[ERROR] the third one went wrong'); raise SystemExit(1)"
            return [sys.executable, "-c", code]

        with mock.patch.object(engine, "_resolve_gguf_path", return_value="m.gguf"), \
                mock.patch.object(engine, "_resolve_aux_paths", return_value={}), \
                mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=Path("sd")), \
                mock.patch("backend_service.sdcpp_image_runtime.outdated_binary_message", return_value=None), \
                mock.patch.object(engine, "_build_cli_args", side_effect=command):
            return engine.generate(self.CONFIG)

    def _mflux(self, fails_at: int) -> list[GeneratedImage]:
        engine, runs = MfluxImageEngine(), []

        def command(*_args, seed, output_path) -> list[str]:
            runs.append(seed)
            code = f"open({str(output_path)!r}, 'wb').write({_png()!r})"
            if len(runs) == fails_at:
                code = "print('[ERROR] the third one went wrong'); raise SystemExit(1)"
            return [sys.executable, "-c", code]

        with mock.patch.object(engine, "probe", return_value={"available": True, "version": "0.25.0"}), \
                mock.patch("backend_service.image_runtime.mflux_engine.warm_worker_wanted", return_value=False), \
                mock.patch.object(engine, "_build_command", side_effect=command):
            return engine.generate(self.CONFIG)

    def test_the_finished_pictures_come_back_and_say_what_failed(self):
        for run in (self._sdcpp, self._mflux):
            with self.subTest(run.__name__):
                images = run(3)
                self.assertEqual([image.seed for image in images], [7, 8])
                for image in images:
                    self.assertTrue(image.runtimeNote.startswith("Only 2 of 4 pictures were made: "), image.runtimeNote)
                    self.assertIn("the third one went wrong", image.runtimeNote)
                    self.assertNotIn("\n", image.runtimeNote)

    def test_a_failure_of_the_first_picture_is_a_failure(self):
        for run in (self._sdcpp, self._mflux):
            with self.subTest(run.__name__), self.assertRaisesRegex(RuntimeError, "exited with code 1"):
                run(1)

    def test_a_black_picture_costs_only_itself(self):
        def generate(*colours) -> list[GeneratedImage]:
            pictures = [Image.new("RGB", (8, 8), colour) for colour in colours]
            engine = DiffusersTextToImageEngine()
            engine._torch = SimpleNamespace(Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None))
            with mock.patch.object(engine, "_ensure_pipeline", return_value=mock.Mock(return_value=SimpleNamespace(images=pictures))), \
                    mock.patch.object(engine, "_build_pipeline_kwargs", return_value={}):
                return engine.generate(self.CONFIG)

        images = generate((0, 0, 0), (9, 9, 9), (8, 8, 8), (7, 7, 7))
        self.assertEqual([image.seed for image in images], [8, 9, 10])
        self.assertIn("Only 3 of 4 pictures were made: ", images[0].runtimeNote)
        with self.assertRaisesRegex(RuntimeError, "all-black"):
            generate((0, 0, 0), (0, 0, 0))


class SavingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.own, self.chosen = self.dir / "own", self.dir / "chosen"
        for path in (self.own, self.chosen):
            path.mkdir()
        self.free = {self.own: 10**12, self.chosen: 10**12}
        self.writes: list[Path] = []
        real = image_artifacts.write_atomic

        def write(path, data, **kwargs):
            """A disk that has room for ``self.free`` bytes in each folder."""
            root = next(root for root in self.free if root in path.parents)
            if len(data) > self.free[root]:
                raise _full()
            self.free[root] -= len(data)
            real(path, data, **kwargs)

        self.runtime = mock.Mock()
        self.runtime.generate.side_effect = lambda config: (
            [GeneratedImage(seed=config.seed + index, bytes=_png((index, 9, 9)), extension="png", mimeType="image/png",
                            durationSeconds=1.0, runtimeLabel="x", runtimeNote="made by x") for index in range(config.batchSize)],
            {"activeEngine": "x"})
        self.runtime.capabilities.return_value = {}
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
            settings_path=self.dir / "settings.json", benchmarks_path=self.dir / "bench.json",
            library_cache_path=self.dir / "library.json", chat_sessions_path=self.dir / "chats.json",
        )
        state.runtime, state.image_runtime = FakeRuntime(), self.runtime
        self.state = state
        for patch in (
            mock.patch("backend_service.app.IMAGE_OUTPUTS_DIR", self.own),
            mock.patch("backend_service.app._current_image_outputs_dir", side_effect=lambda: self.chosen),
            mock.patch.object(image_artifacts, "write_atomic", side_effect=write),
            mock.patch("backend_service.helpers.image_artifacts.free_bytes", side_effect=lambda path: self.free[path]),
            mock.patch("backend_service.media_artifacts._require_engine"),
            mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(256.0, 10.0)),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.client = TestClient(create_app(state=state, api_token="t"), base_url="http://127.0.0.1", headers={"Authorization": "Bearer t"})

    def generate(self, count: int = 4, size: int = 256):
        return self.client.post("/api/images/generate", json={
            "modelId": ROW, "prompt": "a pier", "width": size, "height": size, "steps": 4, "guidance": 3.5, "batchSize": count, "seed": 5})

    def _after_the_run(self, room: int) -> None:
        """The disk of the app's own folder fills up while the pictures are made."""
        original = self.runtime.generate.side_effect

        def fill(config):
            self.free[self.own] = room
            return original(config)

        self.runtime.generate.side_effect = fill

    def files(self, root: Path) -> list[str]:
        return sorted(path.suffix for path in root.rglob("*") if path.is_file())

    def log(self) -> str:
        return "\n".join(str(entry) for entry in self.state.logs)

    def test_a_full_disk_keeps_the_picture_in_the_app_folder_and_says_where(self):
        self.free[self.chosen] = 0
        answer = self.generate(2)
        self.assertEqual(answer.status_code, 200, answer.text)
        made = answer.json()["artifacts"]
        self.assertEqual(len(made), 2)
        for row in made:
            self.assertTrue(Path(row["imagePath"]).is_relative_to(self.own))
            self.assertTrue(row["runtimeNote"].startswith(f"This picture is in {self.own}: "), row["runtimeNote"])
            self.assertIn(f"{self.chosen}", row["runtimeNote"])
            # The dialog can show it, save it and delete it, although the gallery's folder does not hold it.
            for part in ("preview", "file"):
                self.assertEqual(self.client.get(f"/api/images/outputs/{row['artifactId']}/{part}").status_code, 200)
            self.assertEqual(self.client.delete(f"/api/images/outputs/{row['artifactId']}").status_code, 200)
        self.assertEqual((self.files(self.chosen), self.files(self.own)), ([], []))

    def test_no_room_anywhere_is_said_before_the_run(self):
        self.free = dict.fromkeys(self.free, 1000)
        answer = self.generate(1, 1024)
        self.assertEqual(answer.status_code, 507, answer.text)
        message = answer.json()["detail"]["message"]
        self.assertTrue(message.startswith("The disk is full"), message)
        self.assertIn(str(self.chosen), message)
        self.runtime.generate.assert_not_called()

    def test_a_disk_that_fills_up_keeps_the_saved_ones_and_leaves_no_empty_file(self):
        self.chosen = self.own
        before = self.free[self.own]
        self.generate(1)
        for path in self.own.rglob("*.*"):
            path.unlink()
        self._after_the_run(room=int((before - self.free[self.own]) * 2.5))
        answer = self.generate(4)
        self.assertEqual(answer.status_code, 200, answer.text)
        made = answer.json()["artifacts"]
        self.assertEqual(len(made), 2)
        note = made[0]["runtimeNote"]
        self.assertTrue(note.startswith(f"Only {len(made)} of 4 pictures could be saved: The disk is full"), note)
        self.assertEqual(self.files(self.own), [".json"] * len(made) + [".png"] * len(made))
        self.assertIn("Only ", self.log())

    def test_a_disk_that_is_full_after_the_run_says_so_in_one_sentence(self):
        self.chosen = self.own
        self._after_the_run(room=10)
        answer = self.generate(1)
        self.assertEqual(answer.status_code, 507, answer.text)
        self.assertTrue(answer.json()["detail"]["message"].startswith("The disk is full"), answer.text)
        self.assertEqual(self.files(self.own), [])

    def test_a_run_that_ends_for_lack_of_memory_says_so_first_and_what_to_do(self):
        from backend_service.storyboard.failure import classify

        for raw, start in (
            ("sd.cpp exited with code 1.\nLast output:\n[INFO ] loading model\n[ERROR] ggml_metal: failed to allocate buffer, "
             "size = 9216.00 MiB", "There was not enough memory to make this picture."),
            ("CUDA out of memory. Tried to allocate 2.00 GiB.", "There was not enough memory"),
            ("MPS backend out of memory (MPS allocated: 20.1 GB)", "There was not enough memory"),
            ("mflux exited with code -9.\nLast output:\n", "The system stopped the engine"),
            ("sd.cpp exited with code -11.\nLast output:\n", "The engine crashed"),
            ("sd.cpp exited with code 3221225477.\nLast output:\n", "The engine crashed"),
        ):
            with self.subTest(raw[:40]):
                self.runtime.generate.side_effect = RuntimeError(raw)
                answer = self.generate(1)
                self.assertEqual(answer.status_code, 500)
                message = answer.json()["detail"]["message"]
                self.assertTrue(message.startswith(start), message)
                self.assertIn("Choose a smaller size or a smaller model", message.split("\n\n")[0])
                self.assertTrue(message.endswith(raw), "the engine's own words stay")
                self.assertEqual(classify(message), "out-of-memory", "a film's shot is sorted by the same words")

    def test_other_failures_name_no_memory(self):
        for raw in ("sd.cpp exited with code 1.\nLast output:\nallocated 6 GB\n[ERROR] unknown tensor", "exited with code 91"):
            self.runtime.generate.side_effect = RuntimeError(raw)
            message = self.generate(1).json()["detail"]["message"]
            self.assertTrue(message.startswith("Image generation failed for "), message)

    def test_a_batch_is_listed_in_the_order_it_was_made(self):
        """All pictures of a batch carry the same second; the folder gives their files back in any order."""
        made = [row["seed"] for row in self.generate(4).json()["artifacts"]]
        self.assertEqual(made, [5, 6, 7, 8])
        for path in self.chosen.rglob("*.json"):  # older ones, a day before
            record = json.loads(path.read_text())
            other = path.with_name(f"old-{path.name}")
            other.write_text(json.dumps({**record, "artifactId": f"old-{record['artifactId']}", "createdAt": "2026-12-01T10:00:00Z"}))
        listed = [row["seed"] for row in self.client.get("/api/images/outputs").json()["outputs"]]
        self.assertEqual(listed, made + made)


if __name__ == "__main__":
    unittest.main()
