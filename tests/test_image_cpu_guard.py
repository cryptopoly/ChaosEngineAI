"""A CPU image load that cannot fit in RAM is refused with a clear message instead of OOM-killing the backend."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES, LATEST_IMAGE_TRACKED_SEEDS
from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service import image_runtime
from backend_service.image_runtime import DiffusersTextToImageEngine, flux3_modular, moss_image
from backend_service.image_runtime.device import cpu_held_gb, cpu_load_refusal
from backend_service.progress import IMAGE_PROGRESS

GB = 1024 ** 3
# The parts of the two models with a loader of their own, GB in half precision (Hub file lists, in their catalogue rows).
PARTS = {
    "black-forest-labs/flux-3-image-klein": (flux3_modular, {"transformer": 11.10, "text_encoder": 8.88, "vae": 0.34}),
    "OpenMOSS-Team/MOSS-Image-SFT": (moss_image, {"transformer": 10.17, "text_encoder": 16.79, "vae": 0.25}),
}
BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
# Every weight file of the image repos on the Hub (2026-12-22): path, bytes, dtype. The dtype comes from the file's header;
# for a gated repo from its size (the parameter count is public).
SNAPSHOTS = json.loads((Path(__file__).parent / "fixtures" / "image_snapshot_weights.json").read_text())
# The other file a row loads, GB on the Hub: its GGUF transformer, or its LoRA.
EXTRA_FILES = {
    "flux1-schnell-Q4_K_S.gguf": 6.78, "flux1-schnell-Q8_0.gguf": 12.69,
    "flux1-dev-Q4_K_S.gguf": 6.81, "flux1-dev-Q6_K.gguf": 9.86, "flux1-dev-Q8_0.gguf": 12.71,
}


def write_weights(path, size, dtype=None):
    """A weight file of ``size`` bytes that takes no room: a safetensors header only, anything else a hole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if dtype is None:
        with path.open("wb") as handle:
            handle.truncate(size)
        return
    head = json.dumps({"w": {"dtype": dtype, "shape": [size // 2], "data_offsets": [0, size]}}).encode()
    path.write_bytes(len(head).to_bytes(8, "little") + head)


def write_snapshot(root, repo):
    snapshot = SNAPSHOTS[repo]
    (root / snapshot["index"]).write_text(json.dumps(
        {"_class_name": "X", **{part: ["diffusers", "Y"] for part in snapshot["parts"]}, "image_encoder": [None, None]}))
    for name, size, dtype in snapshot["files"]:
        write_weights(root / name, size, dtype)


def held(precision, parts):
    """``cpu_held_gb`` of a snapshot with these part sizes, written a million times smaller."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, gb in parts.items():
            (Path(tmp) / name).mkdir()
            write_weights(Path(tmp) / name / "model.safetensors", round(gb * 1000), "BF16")
        return cpu_held_gb(Path(tmp), precision) * GB / 1000


class CpuLoadGuardTests(unittest.TestCase):
    def test_fits_in_ram_is_allowed(self) -> None:
        self.assertIsNone(cpu_load_refusal(needed_gb=8, available_gb=16, nvidia_present=False))
        self.assertIsNone(cpu_load_refusal(needed_gb=14.4, available_gb=16, nvidia_present=False))
        self.assertIsNotNone(cpu_load_refusal(needed_gb=14.5, available_gb=16, nvidia_present=False))  # a tenth stays free

    def test_too_big_is_refused_with_numbers(self) -> None:
        message = cpu_load_refusal(needed_gb=60, available_gb=25, nvidia_present=False)
        self.assertIsNotNone(message)
        self.assertIn("66.7 GB", message)  # the free memory it asks for: the weights and the tenth that stays free
        self.assertIn("25.0 GB", message)
        self.assertIn("quantised", message)

    def test_nvidia_without_cuda_points_at_cuda_torch(self) -> None:
        message = cpu_load_refusal(needed_gb=60, available_gb=25, nvidia_present=True)
        self.assertIn("Install CUDA torch", message)

    def test_a_half_precision_file_counts_twice_and_a_full_one_once(self) -> None:
        for dtype, times in (("BF16", 2), ("F16", 2), ("F32", 1), ("F64", 0.5), ("I64", 1)):
            with tempfile.TemporaryDirectory() as tmp:
                write_weights(Path(tmp) / "unet" / "diffusion_pytorch_model.safetensors", 1024, dtype)
                (Path(tmp) / "unet" / "readme.md").write_bytes(b"x" * 4096)
                self.assertAlmostEqual(cpu_held_gb(Path(tmp)), times * 1024 / GB, msg=dtype)

    def test_a_file_that_cannot_be_read_counts_as_half_precision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "vae" / "diffusion_pytorch_model.safetensors"
            broken.parent.mkdir()
            broken.write_bytes(b"x" * 1024)
            write_weights(Path(tmp) / "text_encoder" / "pytorch_model.bin", 1024)
            self.assertAlmostEqual(cpu_held_gb(Path(tmp)), 4 * 1024 / GB)

    def test_only_the_files_the_loader_opens_count(self) -> None:
        """The SDXL download holds each part three times and the whole model twice more; the loader opens 13.9 GB of it."""
        with tempfile.TemporaryDirectory() as tmp:
            write_snapshot(Path(tmp), "stabilityai/stable-diffusion-xl-base-1.0")
            self.assertAlmostEqual(cpu_held_gb(Path(tmp)) * GB / 1e9, 0.492 + 2.779 + 10.27 + 0.335, delta=0.01)

    def test_a_part_in_one_file_and_in_shards_counts_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "transformer"
            for name, size in (("diffusion_pytorch_model.safetensors", 3000), ("diffusion_pytorch_model-00001-of-00002.safetensors", 2000),
                               ("diffusion_pytorch_model-00002-of-00002.safetensors", 1000)):
                write_weights(part / name, size, "F32")
            self.assertAlmostEqual(cpu_held_gb(Path(tmp)) * GB, 3000)

    def test_a_gguf_transformer_takes_the_place_of_the_full_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_snapshot(Path(tmp), "black-forest-labs/FLUX.1-dev")
            gguf = Path(tmp) / "flux1-dev-Q4_K_S.gguf"
            write_weights(gguf, 6_810_000_000)
            held_gb = cpu_held_gb(Path(tmp), transformer_file=gguf) * GB / 1e9
            self.assertAlmostEqual(held_gb, 6.81 + 2 * (0.246 + 4.995 + 4.53 + 0.168), delta=0.02)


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


class LoadIsCheckedTests(unittest.TestCase):
    """``_ensure_pipeline`` on the processor: what it counts is what the loader then does, and a refusal stops the load."""

    def _load(self, repo, free_gb, *, gguf=None, gguf_loads=True, ask=None):
        """Load ``repo`` with this much memory free; the pipelines are stand-ins. Returns what reached the loaders."""
        reached = {"pipeline": mock.Mock(), "own": mock.Mock(return_value=("P", []))}
        torch = types.SimpleNamespace(**{name: f"torch.{name}" for name in BYTES})
        engine = DiffusersTextToImageEngine()
        self.addCleanup(IMAGE_PROGRESS.finish)  # a load marks a picture as being made; the route that ends it is not here
        fakes = {"torch": torch, "diffusers": types.SimpleNamespace(AutoPipelineForText2Image=reached["pipeline"])}
        with tempfile.TemporaryDirectory() as tmp:
            write_snapshot(Path(tmp), repo)
            cached = None
            if gguf:
                cached = Path(tmp) / "cache" / gguf
                write_weights(cached, round(EXTRA_FILES[gguf] * 1e9))
            with mock.patch.dict(sys.modules, fakes), \
                    mock.patch("backend_service.helpers.hf_local.local_snapshot_path", return_value=tmp), \
                    mock.patch.object(image_runtime, "validate_local_diffusers_snapshot", return_value=None), \
                    mock.patch.object(engine, "_detect_device", return_value="cpu"), \
                    mock.patch.object(image_runtime, "cached_gguf_path", return_value=cached), \
                    mock.patch.object(engine, "_try_load_gguf_transformer",
                                      return_value=("G", None) if gguf_loads else (None, "GGUF load failed.")), \
                    mock.patch.object(flux3_modular, "load_pipeline", reached["own"]), \
                    mock.patch.object(moss_image, "load_pipeline", reached["own"]), \
                    mock.patch.object(image_runtime, "cpu_held_gb", side_effect=ask or cpu_held_gb), \
                    mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(free_gb, 50.0)):
                try:
                    engine._ensure_pipeline(repo, gguf_repo="city96/x" if gguf else None, gguf_file=gguf)
                    reached["error"] = ""
                except Exception as exc:  # noqa: BLE001 - the stand-in pipeline is no real one; the refusal is a RuntimeError
                    reached["error"] = str(exc)
        reached["loaded"] = bool(reached["pipeline"].from_pretrained.called or reached["own"].called)
        return reached

    def test_a_load_that_does_not_fit_is_stopped_before_anything_is_read(self) -> None:
        for repo in ("stabilityai/stable-diffusion-xl-base-1.0", *PARTS):
            with self.subTest(repo=repo):
                short = self._load(repo, 10.0)
                self.assertIn("free RAM to load on the CPU", short["error"])
                self.assertFalse(short["loaded"])
                self.assertTrue(self._load(repo, 60.0)["loaded"])

    def test_the_check_gets_each_loaders_own_precision(self) -> None:
        for repo, expected in [(repo, module.PRECISION) for repo, (module, _) in PARTS.items()] + [
            ("stabilityai/stable-diffusion-xl-base-1.0", {"default": "float32"}),
        ]:
            asked = []

            def ask(root, precision=None, **kwargs):
                asked.append(precision)
                return 1.0

            self._load(repo, 60.0, ask=ask)
            self.assertEqual(asked, [expected], repo)

    def test_a_gguf_that_does_not_load_is_counted_as_the_full_transformer(self) -> None:
        dev, name = "black-forest-labs/FLUX.1-dev", "flux1-dev-Q4_K_S.gguf"
        self.assertTrue(self._load(dev, 40.0, gguf=name)["loaded"])
        fallback = self._load(dev, 40.0, gguf=name, gguf_loads=False)
        self.assertIn("GGUF load failed. This model needs", fallback["error"])
        self.assertFalse(fallback["loaded"])


class EveryOfferedRowRunsTests(unittest.TestCase):
    """A picture or clip model that the picks or the fit label offer without a graphics card is one the app then loads: with
    the memory free that the label itself says a model can use there (``usableGb``), no check refuses it."""

    SIZES = (16, 24, 32, 48, 64, 96, 128)

    def setUp(self) -> None:
        from backend_service.helpers import hardware_class

        patcher = mock.patch("platform.system", return_value="Linux")
        patcher.start()
        self.addCleanup(patcher.stop)
        kept = mock.patch.object(hardware_class, "_is_this_machine", return_value=False)
        kept.start()
        self.addCleanup(kept.stop)

    def _computer(self, total_gb):
        from backend_service.helpers import hardware_class

        pc = hardware_class.hardware_class({"platform": "linux", "arch": "x86_64", "totalMemoryGb": total_gb})
        return pc, mock.patch.object(hardware_class, "host_hardware_class", return_value=pc)

    @staticmethod
    def _held_gb(row):
        """What the check before a processor load counts for this row's download."""
        own = PARTS.get(row["repo"])
        with tempfile.TemporaryDirectory() as tmp:
            write_snapshot(Path(tmp), row["repo"])
            gguf = None
            if row.get("ggufFile"):
                gguf = Path(tmp) / "other" / row["ggufFile"]
                write_weights(gguf, round(EXTRA_FILES[row["ggufFile"]] * 1e9))
            return cpu_held_gb(Path(tmp), own[0].PRECISION if own else None, transformer_file=gguf)

    @staticmethod
    def _diffusers_rows():
        """Every picture row PyTorch can run on the processor, the tracked new releases too."""
        from backend_service.helpers.fit import platform_gate

        rows = [v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if platform_gate(v, "image") == "any" and not v.get("engine")]
        # The tracked LoRA for FLUX.2 Dev has no pipeline of its own to load.
        return rows + [{"id": f"tracked {v['repo']}", **v} for v in LATEST_IMAGE_TRACKED_SEEDS if v["repo"] != "fal/FLUX.2-dev-Turbo"]

    def test_every_picture_and_clip_row(self) -> None:
        from backend_service.helpers import render_need
        from backend_service.helpers.fit import platform_gate, variant_fit
        from backend_service.helpers.memory_gate import gate_image_generation, gate_video_generation

        diffusers = self._diffusers_rows()
        others = [v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if v.get("engine") and platform_gate(v, "image") == "any"]
        clips = [v for f in VIDEO_MODEL_FAMILIES for v in f["variants"] if platform_gate(v, "video") == "any"]
        offered = 0
        for kind, row in [("image", v) for v in diffusers + others] + [("video", v) for v in clips]:
            held_gb = self._held_gb(row) if row in diffusers else None
            for total in self.SIZES:
                pc, patch = self._computer(total)
                fit = variant_fit(row, kind, pc)
                if fit["status"] not in ("fits", "tight"):
                    continue
                offered, free = offered + 1, fit["usableGb"]
                width, height = (int(n) for n in row["recommendedResolution"].split("x"))
                with self.subTest(row=row["id"], total=total), patch:
                    if held_gb is not None:
                        self.assertIsNone(cpu_load_refusal(held_gb, free, False))
                    if kind == "image":
                        self.assertIsNone(gate_image_generation(free, 50.0, **render_need.image_terms(row, width, height)))
                    else:
                        self.assertIsNone(gate_video_generation(free, 50.0, **render_need.video_terms(row, width, height)))
        self.assertGreater(offered, 100)

    def test_a_row_without_a_figure_is_judged_in_full_precision(self) -> None:
        """A picture model from the Hub's own list has a download size and nothing else: 10 GB of it is 20 GB in RAM here."""
        from backend_service.helpers.fit import variant_fit

        for total in self.SIZES:
            for size in (3.0, 6.0, 10.0, 14.0, 20.0, 40.0):
                pc, _ = self._computer(total)
                fit = variant_fit({"id": "someone/new", "repo": "someone/new", "sizeGb": size}, "image", pc)
                with self.subTest(total=total, size=size):
                    self.assertGreater(fit["needGb"], 2 * size)
                    if fit["status"] in ("fits", "tight"):
                        self.assertIsNone(cpu_load_refusal(2 * size, fit["usableGb"], False))

    def test_the_catalogue_counts_the_files_the_check_counts(self) -> None:
        """A row's figure without a card is its weights as they are loaded, and 1.5 to 5 GB for the picture's work."""
        for row in self._diffusers_rows():
            with self.subTest(row=row["id"]):
                work_gb = row["runtimeFootprintCpuGb"] - self._held_gb(row) * GB / 1e9
                self.assertGreaterEqual(work_gb, 1.5)
                self.assertLessEqual(work_gb, 5.0)


if __name__ == "__main__":
    unittest.main()
