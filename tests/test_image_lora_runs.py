"""A picture model with a LoRA (few steps, made for that file) runs with it or says why not."""

import importlib.util
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

from backend_service.catalog import IMAGE_MODEL_FAMILIES
from backend_service.helpers.lora import lora_unavailable
from backend_service.image_runtime import DiffusersTextToImageEngine
from backend_service.progress import IMAGE_PROGRESS

LORA_ROWS = [row for family in IMAGE_MODEL_FAMILIES for row in family["variants"] if row.get("loraRepo")]
ROW = next(row for row in LORA_ROWS if "hyper-sd" in row["id"])


def _torch() -> ModuleType:
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    torch.bfloat16, torch.float16, torch.float32 = "bf16", "fp16", "fp32"
    return torch


class _Pipeline:
    def __init__(self, fuse_error: Exception | None = None) -> None:
        self.fuse_error, self.fused = fuse_error, None

    def load_lora_weights(self, repo, **kwargs):
        if self.fuse_error:
            raise self.fuse_error
        self.fused = (repo, kwargs["weight_name"])

    def fuse_lora(self, **_kwargs):
        pass

    def to(self, _device):
        return self


class LoraRunTests(unittest.TestCase):
    def _load(self, pipeline, *, on_disk=False, download=None, peft=True):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(IMAGE_PROGRESS.finish)
        IMAGE_PROGRESS.begin(run_label="x", total_steps=8, phase="loading", message="Preparing")
        self.loaded, self.said = [], []
        engine = DiffusersTextToImageEngine()
        diffusers = ModuleType("diffusers")
        diffusers.AutoPipelineForText2Image = SimpleNamespace(
            from_pretrained=lambda _path, **_kwargs: self.loaded.append("model") or pipeline)
        diffusers.utils = ModuleType("diffusers.utils")
        diffusers.utils.USE_PEFT_BACKEND = peft
        hub = ModuleType("huggingface_hub")
        hub.try_to_load_from_cache = lambda *_a, **_k: "/cache/lora" if on_disk else None

        def fetch(**kwargs):
            self.said.append(IMAGE_PROGRESS.snapshot()["message"])
            if download:
                raise download
            return "/cache/lora"

        hub.hf_hub_download = fetch
        with mock.patch.dict(sys.modules, {"torch": _torch(), "diffusers": diffusers, "diffusers.utils": diffusers.utils,
                                           "huggingface_hub": hub}), \
                mock.patch("backend_service.helpers.hf_local.local_snapshot_path", return_value=folder.name), \
                mock.patch("backend_service.image_runtime.validate_local_diffusers_snapshot", return_value=None), \
                mock.patch.object(engine, "_detect_device", return_value="mps"), \
                mock.patch.object(engine, "_try_load_int8wo_flux_transformer", return_value=(None, None)):
            engine._ensure_pipeline(ROW["repo"], lora_repo=ROW["loraRepo"], lora_file=ROW["loraFile"], lora_scale=ROW["loraScale"])
        return engine

    def test_every_row_with_a_lora_names_its_file(self):
        """Qwen-Image Lightning named only the repository, so its 8 steps always ran without the LoRA."""
        self.assertGreaterEqual(len(LORA_ROWS), 3)
        for row in LORA_ROWS:
            self.assertTrue(row.get("loraFile") and row.get("loraScale"), row["id"])
            self.assertIn("downloads on the first run", row["note"])

    def test_the_first_run_says_that_it_downloads_the_lora(self):
        pipeline = _Pipeline()
        engine = self._load(pipeline)
        self.assertEqual(pipeline.fused, (ROW["loraRepo"], ROW["loraFile"]))
        self.assertIn(f"Downloading {ROW['loraFile']}", self.said[0])
        self.assertTrue(any(note.startswith("LoRA: ") for note in engine._load_notes))

    def test_a_lora_that_cannot_be_downloaded_stops_the_run_before_the_model_loads(self):
        with self.assertRaisesRegex(RuntimeError, "needs one more file, .*Connect to the internet") as caught:
            self._load(_Pipeline(), download=OSError("offline"))
        self.assertIn("offline", str(caught.exception))
        self.assertEqual(self.loaded, [])

    def test_a_lora_that_does_not_fit_the_model_stops_the_run(self):
        with self.assertRaisesRegex(RuntimeError, "could not be added to the model .*Choose the model without the LoRA"):
            self._load(_Pipeline(ValueError("wrong keys")), on_disk=True)

    def test_without_the_peft_package_the_model_runs_without_the_lora_and_says_so(self):
        """The app does not install peft yet. Refusing left the three rows without a picture on every computer, after a
        download of the LoRA and a load of the whole model."""
        pipeline = _Pipeline(ValueError("PEFT backend is required for `load_lora_weights()`."))
        engine = self._load(pipeline, peft=False)
        self.assertIs(engine._pipeline, pipeline)
        self.assertEqual(self.said, [], "a LoRA that cannot be used is not downloaded")
        note, = [note for note in engine._load_notes if "LoRA" in note]
        self.assertIn(f"without the LoRA {ROW['loraFile']}", note)
        self.assertIn("peft", note)

    @unittest.skipUnless(importlib.util.find_spec("diffusers") and importlib.util.find_spec("transformers"),
                         "diffusers takes a LoRA only with transformers beside it")
    def test_the_answer_is_the_one_of_the_diffusers_that_is_installed(self):
        """The pipeline above is a stand-in: here the real one says whether it takes a LoRA."""
        from diffusers.loaders import FluxLoraLoaderMixin

        with tempfile.TemporaryDirectory() as empty, self.assertRaises(Exception) as refused:
            FluxLoraLoaderMixin().load_lora_weights(empty, weight_name="lora.safetensors", local_files_only=True)
        self.assertEqual("PEFT backend is required" in str(refused.exception), lora_unavailable("lora.safetensors") is not None,
                         refused.exception)


if __name__ == "__main__":
    unittest.main()
