"""A CPU image load that cannot fit in RAM is refused with a clear message instead of OOM-killing the backend."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
from backend_service.image_runtime import flux3_modular, moss_image
from backend_service.image_runtime.device import cpu_held_gb, cpu_load_refusal

GB = 1024 ** 3
# The parts of the two models with a loader of their own, GB in half precision (Hub file lists, in their catalogue rows).
PARTS = {
    "black-forest-labs/flux-3-image-klein": (flux3_modular, {"transformer": 11.10, "text_encoder": 8.88, "vae": 0.34}),
    "OpenMOSS-Team/MOSS-Image-SFT": (moss_image, {"transformer": 10.17, "text_encoder": 16.79, "vae": 0.25}),
}
BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


def held(precision, parts):
    """``cpu_held_gb`` of a snapshot with these part sizes, written a million times smaller."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, gb in parts.items():
            (Path(tmp) / name).mkdir()
            (Path(tmp) / name / "model.safetensors").write_bytes(b"x" * round(gb * 1000))
        return cpu_held_gb(Path(tmp), precision) * GB / 1000


class CpuLoadGuardTests(unittest.TestCase):
    def test_fits_in_ram_is_allowed(self) -> None:
        self.assertIsNone(cpu_load_refusal(needed_gb=8, available_gb=16, nvidia_present=False))
        self.assertIsNone(cpu_load_refusal(needed_gb=14.4, available_gb=16, nvidia_present=False))
        self.assertIsNotNone(cpu_load_refusal(needed_gb=14.5, available_gb=16, nvidia_present=False))  # a tenth stays free

    def test_too_big_is_refused_with_numbers(self) -> None:
        message = cpu_load_refusal(needed_gb=60, available_gb=25, nvidia_present=False)
        self.assertIsNotNone(message)
        self.assertIn("60.0 GB", message)
        self.assertIn("25.0 GB", message)
        self.assertIn("quantised", message)

    def test_nvidia_without_cuda_points_at_the_gpu_runtime(self) -> None:
        message = cpu_load_refusal(needed_gb=60, available_gb=25, nvidia_present=True)
        self.assertIn("GPU runtime", message)

    def test_a_model_counts_twice_its_weight_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.safetensors").write_bytes(b"x" * 1024)
            (root / "readme.md").write_bytes(b"x" * 4096)
            self.assertAlmostEqual(cpu_held_gb(root), 2 * 1024 / GB)


class OwnLoaderPrecisionTests(unittest.TestCase):
    """FLUX 3 Klein and MOSS-Image load in half precision on the processor too: counted twice, they asked for 45 and 60 GB
    free where they take about 25 and 32."""

    def _dtypes(self, module):
        """The precision the loader really asks for on the processor, per part."""
        torch = types.SimpleNamespace(**{name: name for name in BYTES})
        if module is flux3_modular:
            pipeline = mock.Mock(pretrained_component_names=["text_encoder", "transformer", "vae"])
            blocks = mock.Mock(sub_blocks={})
            blocks.init_pipeline.return_value = pipeline
            loader = mock.Mock(from_pretrained=mock.Mock(return_value=mock.Mock(blocks=blocks)))
            with mock.patch.dict(sys.modules, {"diffusers": types.SimpleNamespace(ModularPipeline=loader)}):
                module.load_pipeline("snap", torch, "cpu")
            asked = pipeline.load_components.call_args.kwargs["dtype"]
            return {part: asked.get(part, asked["default"]) for part in ("transformer", "text_encoder", "vae")}
        seen = {}

        def part(name):
            def load(_path, **kwargs):
                seen[name] = kwargs.get("torch_dtype") or kwargs.get("dtype")
                return mock.MagicMock()
            return mock.Mock(from_pretrained=load)

        fakes = {
            "transformers": types.SimpleNamespace(AutoModel=part("text_encoder"), AutoTokenizer=mock.MagicMock()),
            "diffusers": types.SimpleNamespace(AutoencoderKLFlux2=part("vae")),
            "backend_service.image_runtime.moss_image_pipeline": types.SimpleNamespace(
                MOSSImagePipeline=mock.MagicMock(), MOSSImageScheduler=mock.MagicMock(), MOSSImageTransformer=part("transformer")),
        }
        with mock.patch.dict(sys.modules, fakes):
            module.load_pipeline("snap", torch, "cpu")
        return seen

    def test_the_check_counts_what_the_loader_loads(self) -> None:
        for repo, (module, parts) in PARTS.items():
            with self.subTest(repo=repo):
                asked = self._dtypes(module)
                self.assertEqual(set(asked), set(parts))
                loaded = sum(gb * BYTES[asked[part]] / 2 for part, gb in parts.items())
                self.assertAlmostEqual(held(module.PRECISION, parts), loaded, places=2)

    def test_it_agrees_with_the_catalogue(self) -> None:
        """The catalogue counts the same weights and 4.5 GB for the picture's work, which the load check leaves to the
        check before the run."""
        rows = {v["repo"]: v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if not v.get("engine")}
        for repo, (module, parts) in PARTS.items():
            with self.subTest(repo=repo):
                self.assertAlmostEqual(held(module.PRECISION, parts) + 4.5, rows[repo]["runtimeFootprintCpuGb"], delta=0.06)


if __name__ == "__main__":
    unittest.main()
