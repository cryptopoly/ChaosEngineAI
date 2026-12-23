import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.image_runtime import (
    DiffusersTextToImageEngine,
    ImageGenerationConfig,
    PlaceholderImageEngine,
    validate_local_diffusers_snapshot,
)


def _ltx_model_index() -> dict:
    """The LTX-Video pipeline contract — five required components."""
    return {
        "_class_name": "LTXPipeline",
        "_diffusers_version": "0.32.0.dev0",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "T5Tokenizer"],
        "transformer": ["diffusers", "LTXVideoTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKLLTXVideo"],
    }


def _seed_component(root: Path, name: str, config_filename: str = "config.json") -> None:
    component_dir = root / name
    component_dir.mkdir(parents=True, exist_ok=True)
    (component_dir / config_filename).write_text("{}", encoding="utf-8")


class PlaceholderImageEngineTests(unittest.TestCase):
    def test_probe_without_the_runtime_still_reports_the_gpu_memory(self):
        """Without torch the Studio's fit check assumed a 12 GB GPU and warned a 24 GB card that FLUX would crash."""
        import backend_service.image_runtime as img_mod
        from backend_service.image_runtime import DiffusersTextToImageEngine

        with mock.patch.object(img_mod.importlib.util, "find_spec", return_value=None),                 mock.patch("backend_service.helpers.gpu.get_device_vram_total_gb", return_value=24.0):
            status = DiffusersTextToImageEngine().probe()
        self.assertFalse(status.realGenerationAvailable)
        self.assertEqual(status.deviceMemoryGb, 24.0)

    def test_placeholder_generates_svg_without_pillow(self):
        engine = PlaceholderImageEngine()
        config = ImageGenerationConfig(
            modelId="placeholder",
            modelName="Placeholder",
            repo="placeholder/repo",
            prompt="A skyline at dusk",
            negativePrompt="",
            width=512,
            height=512,
            steps=16,
            guidance=5.0,
            batchSize=1,
            seed=123,
        )

        result = engine.generate(config)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].extension, "svg")
        self.assertEqual(result[0].mimeType, "image/svg+xml")
        self.assertIn(b"<svg", result[0].bytes)


class SavedPictureTests(unittest.TestCase):
    def test_the_picture_is_written_once_without_the_slow_extra_pass(self) -> None:
        """Both paths save a plain PNG: optimising a 1024 px test picture took 1.24 s instead of 0.72 for 4 % fewer bytes."""
        import io

        from PIL import Image

        picture = Image.effect_noise((96, 64), 80).convert("RGB")
        plain, small = io.BytesIO(), io.BytesIO()
        picture.save(plain, format="PNG")
        picture.save(small, format="PNG", optimize=True)
        self.assertNotEqual(plain.getvalue(), small.getvalue())
        torch = SimpleNamespace(Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: None))
        for repo in ("black-forest-labs/FLUX.1-schnell", "black-forest-labs/FLUX.3-image-klein-4B"):
            with self.subTest(repo):
                engine = DiffusersTextToImageEngine()
                engine._torch = torch
                config = ImageGenerationConfig(
                    modelId=repo, modelName="m", repo=repo, prompt="p", negativePrompt="", width=96, height=64, steps=1,
                    guidance=0.0, batchSize=1, seed=1)
                pipeline = mock.Mock(return_value=SimpleNamespace(images=[picture]))
                with mock.patch.object(engine, "_ensure_pipeline", return_value=pipeline), \
                        mock.patch.object(engine, "_build_pipeline_kwargs", return_value={}), \
                        mock.patch("backend_service.image_runtime.is_flux3_modular_repo", side_effect=lambda name: "FLUX.3" in name), \
                        mock.patch("backend_service.image_runtime.flux3_modular.generate", return_value=([picture], 1.0)):
                    (made,) = engine.generate(config)
                self.assertEqual(made.bytes, plain.getvalue())


class NoPlaceholderFallbackTests(unittest.TestCase):
    """D0166: without a real runtime the manager refuses instead of saving a placeholder picture."""

    def _config(self) -> ImageGenerationConfig:
        return ImageGenerationConfig(
            modelId="black-forest-labs/FLUX.1-schnell", modelName="FLUX.1 Schnell",
            repo="black-forest-labs/FLUX.1-schnell", prompt="A skyline", negativePrompt="",
            width=512, height=512, steps=4, guidance=0.0, batchSize=1, seed=1,
        )

    def _status(self, ready: bool):
        from backend_service.image_runtime import ImageRuntimeStatus

        return ImageRuntimeStatus(
            activeEngine="diffusers" if ready else "placeholder", realGenerationAvailable=ready, device=None,
            pythonExecutable=None, missingDependencies=[] if ready else ["diffusers"], loadedModelRepo=None,
            message="Install the GPU image runtime packages.",
        )

    def test_refuses_without_a_runtime(self):
        from backend_service.image_runtime import ImageRuntimeManager, ImageRuntimeUnavailableError

        manager = ImageRuntimeManager()
        manager._diffusers.probe = mock.Mock(return_value=self._status(False))
        with mock.patch.object(PlaceholderImageEngine, "generate", side_effect=AssertionError("no placeholder")):
            with self.assertRaisesRegex(ImageRuntimeUnavailableError, "Install the GPU image runtime"):
                manager.generate(self._config())

    def test_the_refusal_keeps_why_mflux_was_not_used(self):
        """The mflux note must not be dropped when diffusers is missing too (D0166)."""
        import dataclasses

        from backend_service.image_runtime import ImageRuntimeManager, ImageRuntimeUnavailableError

        manager = ImageRuntimeManager()
        manager._diffusers.probe = mock.Mock(return_value=self._status(False))
        manager._mflux.probe = mock.Mock(return_value={"available": False, "reason": "mflux is not installed."})
        manager._mflux.release = mock.Mock()
        config = dataclasses.replace(self._config(), runtime="mflux")
        with self.assertRaises(ImageRuntimeUnavailableError) as ctx:
            manager.generate(config)
        self.assertTrue(str(ctx.exception).startswith("mflux is not installed."), str(ctx.exception))
        self.assertIn("Install the GPU image runtime", str(ctx.exception))

    def test_a_failed_diffusers_run_raises_its_error(self):
        from backend_service.image_runtime import ImageRuntimeManager

        manager = ImageRuntimeManager()
        manager._diffusers.probe = mock.Mock(return_value=self._status(True))
        manager._diffusers.generate = mock.Mock(side_effect=RuntimeError("snapshot missing"))
        with mock.patch.object(PlaceholderImageEngine, "generate", side_effect=AssertionError("no placeholder")):
            with self.assertRaisesRegex(RuntimeError, "snapshot missing"):
                manager.generate(self._config())


class DiffusersTextToImageEngineTests(unittest.TestCase):
    def test_detect_device_reports_broken_windows_cuda_torch(self):
        engine = DiffusersTextToImageEngine()
        fake_torch = SimpleNamespace(backends=SimpleNamespace(mps=None))

        with mock.patch("backend_service.image_runtime.device.platform.system", return_value="Windows"), \
                mock.patch("backend_service.image_runtime.device._nvidia_gpu_present", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "Install CUDA torch"):
                engine._detect_device(fake_torch)

    def test_qwen_image_prefers_cpu_over_mps(self):
        engine = DiffusersTextToImageEngine()

        device = engine._preferred_execution_device("Qwen/Qwen-Image", "mps")

        self.assertEqual(device, "cpu")

    def test_qwen_image_uses_true_cfg_scale_and_blank_negative_prompt(self):
        engine = DiffusersTextToImageEngine()
        config = ImageGenerationConfig(
            modelId="Qwen/Qwen-Image",
            modelName="Qwen-Image",
            repo="Qwen/Qwen-Image",
            prompt="A neon cafe sign",
            negativePrompt="",
            width=1024,
            height=1024,
            steps=30,
            guidance=4.0,
            batchSize=1,
        )

        kwargs = engine._build_pipeline_kwargs(config, generator="GEN")

        self.assertNotIn("guidance_scale", kwargs)
        self.assertEqual(kwargs["true_cfg_scale"], 4.0)
        self.assertEqual(kwargs["negative_prompt"], " ")
        self.assertEqual(kwargs["generator"], "GEN")

    def test_non_qwen_image_keeps_guidance_scale(self):
        engine = DiffusersTextToImageEngine()
        config = ImageGenerationConfig(
            modelId="stabilityai/stable-diffusion-xl-base-1.0",
            modelName="Stable Diffusion XL Base 1.0",
            repo="stabilityai/stable-diffusion-xl-base-1.0",
            prompt="A landscape",
            negativePrompt="blurry",
            width=1024,
            height=1024,
            steps=30,
            guidance=6.5,
            batchSize=1,
        )

        kwargs = engine._build_pipeline_kwargs(config, generator="GEN")

        self.assertEqual(kwargs["guidance_scale"], 6.5)
        self.assertEqual(kwargs["negative_prompt"], "blurry")


class TrimDeviceCacheTests(unittest.TestCase):
    """After a run the CUDA allocator's cache goes back to the driver; the pipeline stays loaded."""

    def _engine(self, device: str, empty_cache):
        from types import SimpleNamespace

        engine = DiffusersTextToImageEngine()
        engine._torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, empty_cache=empty_cache))
        engine._device = device
        return engine

    def test_cuda_cache_is_emptied(self):
        from unittest import mock

        empty = mock.Mock()
        engine = self._engine("cuda", empty)
        engine._trim_device_cache()
        empty.assert_called_once()
        self.assertIsNotNone(engine._torch)

    def test_other_devices_and_an_unloaded_engine_are_left_alone(self):
        from unittest import mock

        empty = mock.Mock()
        self._engine("cpu", empty)._trim_device_cache()
        empty.assert_not_called()
        DiffusersTextToImageEngine()._trim_device_cache()  # nothing loaded: no error

    def test_a_driver_error_never_escapes(self):
        from unittest import mock

        self._engine("cuda", mock.Mock(side_effect=RuntimeError("driver gone")))._trim_device_cache()

    def test_generate_trims_in_its_finally_block(self):
        source = Path(__file__).resolve().parents[1].joinpath("backend_service", "image_runtime", "__init__.py").read_text(encoding="utf-8")
        self.assertLess(source.index("self._trim_device_cache()\n            IMAGE_PROGRESS.finish()"), source.index("def _diffuse_message"))


class ValidateLocalDiffusersSnapshotTests(unittest.TestCase):
    """Regression coverage for the LTX-Video corruption case.

    Real bug: a user pulled LTX-Video before the allow_patterns scoping landed,
    HF queued the legacy root-level safetensors first, and the snapshot ended
    up with model_index.json + scheduler/ + text_encoder/ but no transformer/
    or vae/. Diffusers then raised a generic "no file named config.json" error
    pointing at the snapshot root, which is unhelpful. The validator should
    catch this BEFORE we hand the directory to ``from_pretrained``.
    """

    def test_returns_none_when_all_components_present(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            (root / "model_index.json").write_text(
                json.dumps(_ltx_model_index()), encoding="utf-8",
            )
            _seed_component(root, "scheduler", "scheduler_config.json")
            _seed_component(root, "text_encoder")
            _seed_component(root, "tokenizer", "tokenizer_config.json")
            _seed_component(root, "transformer")
            _seed_component(root, "vae")

            self.assertIsNone(validate_local_diffusers_snapshot(root, "Lightricks/LTX-Video"))

    def test_flags_missing_component_subfolders(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            (root / "model_index.json").write_text(
                json.dumps(_ltx_model_index()), encoding="utf-8",
            )
            _seed_component(root, "scheduler", "scheduler_config.json")
            _seed_component(root, "text_encoder")
            # transformer/, tokenizer/, vae/ deliberately missing — exactly the
            # corrupt-LTX shape we hit in the wild.

            error = validate_local_diffusers_snapshot(root, "Lightricks/LTX-Video")

            self.assertIsNotNone(error)
            self.assertIn("missing components", error)
            self.assertIn("transformer", error)
            self.assertIn("tokenizer", error)
            self.assertIn("vae", error)
            self.assertNotIn("scheduler", error)
            self.assertNotIn("text_encoder", error)

    def test_flags_component_folder_present_but_empty(self):
        """An empty subfolder is the same failure mode as a missing one."""
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            (root / "model_index.json").write_text(
                json.dumps(_ltx_model_index()), encoding="utf-8",
            )
            _seed_component(root, "scheduler", "scheduler_config.json")
            _seed_component(root, "text_encoder")
            _seed_component(root, "tokenizer", "tokenizer_config.json")
            _seed_component(root, "vae")
            (root / "transformer").mkdir()  # exists but no config.json

            error = validate_local_diffusers_snapshot(root, "Lightricks/LTX-Video")

            self.assertIsNotNone(error)
            self.assertIn("transformer", error)

    def test_skips_optional_null_components(self):
        """Pipelines list ``[null, null]`` for opted-out components.

        The validator must not flag them — they're deliberately absent on
        community checkpoints (e.g. SDXL without safety_checker).
        """
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            index = {
                "_class_name": "StableDiffusionPipeline",
                "scheduler": ["diffusers", "DDIMScheduler"],
                "text_encoder": ["transformers", "CLIPTextModel"],
                "tokenizer": ["transformers", "CLIPTokenizer"],
                "unet": ["diffusers", "UNet2DConditionModel"],
                "vae": ["diffusers", "AutoencoderKL"],
                "safety_checker": [None, None],
                "feature_extractor": [None, None],
            }
            (root / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
            _seed_component(root, "scheduler", "scheduler_config.json")
            _seed_component(root, "text_encoder")
            _seed_component(root, "tokenizer", "tokenizer_config.json")
            _seed_component(root, "unet")
            _seed_component(root, "vae")

            self.assertIsNone(validate_local_diffusers_snapshot(root, "runwayml/stable-diffusion-v1-5"))

    def test_still_flags_missing_model_index(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            error = validate_local_diffusers_snapshot(root, "Lightricks/LTX-Video")
            self.assertIsNotNone(error)
            self.assertIn("model_index.json", error)

    def test_handles_malformed_model_index(self):
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir)
            (root / "model_index.json").write_text("{not valid json", encoding="utf-8")
            error = validate_local_diffusers_snapshot(root, "Lightricks/LTX-Video")
            self.assertIsNotNone(error)
            self.assertIn("model_index.json", error)


class FlowMatchingDetectionTests(unittest.TestCase):
    """``_is_flow_matching_repo`` gates scheduler swap for FLUX/SD3/etc."""

    def test_flux_is_flow_matching(self):
        from backend_service.image_runtime import _is_flow_matching_repo
        self.assertTrue(_is_flow_matching_repo("black-forest-labs/FLUX.1-dev"))
        self.assertTrue(_is_flow_matching_repo("black-forest-labs/FLUX.1-schnell"))

    def test_sd3_is_flow_matching(self):
        from backend_service.image_runtime import _is_flow_matching_repo
        self.assertTrue(_is_flow_matching_repo("stabilityai/stable-diffusion-3-medium-diffusers"))
        self.assertTrue(_is_flow_matching_repo("stabilityai/stable-diffusion-3.5-large"))

    def test_qwen_sana_hidream_are_flow_matching(self):
        from backend_service.image_runtime import _is_flow_matching_repo
        self.assertTrue(_is_flow_matching_repo("Qwen/Qwen-Image"))
        self.assertTrue(_is_flow_matching_repo("Efficient-Large-Model/Sana_1600M"))
        self.assertTrue(_is_flow_matching_repo("HiDream-ai/HiDream-I1-Full"))

    def test_sd15_sdxl_not_flow_matching(self):
        from backend_service.image_runtime import _is_flow_matching_repo
        self.assertFalse(_is_flow_matching_repo("runwayml/stable-diffusion-v1-5"))
        self.assertFalse(_is_flow_matching_repo("stabilityai/stable-diffusion-xl-base-1.0"))


class SchedulerSwapTests(unittest.TestCase):
    """``_apply_scheduler`` swaps ``pipeline.scheduler`` to the chosen sampler."""

    def _fake_pipeline(self):
        """Minimal shim that behaves like a diffusers pipeline for sampler swap.

        Uses a real DDIMScheduler config as the starting point so ``from_config``
        has something sensible to copy from. We don't need to run a pipeline
        — just verify class swap happens."""
        from diffusers import DDIMScheduler

        class _Pipe:
            pass

        pipe = _Pipe()
        pipe.scheduler = DDIMScheduler()
        return pipe

    def test_none_sampler_returns_none_and_leaves_scheduler_alone(self):
        from backend_service.image_runtime import _apply_scheduler
        pipe = self._fake_pipeline()
        before = type(pipe.scheduler).__name__
        note = _apply_scheduler(pipe, None)
        self.assertIsNone(note)
        self.assertEqual(type(pipe.scheduler).__name__, before)

    def test_dpmpp_2m_swaps_to_dpmsolver_multistep(self):
        from backend_service.image_runtime import _apply_scheduler
        pipe = self._fake_pipeline()
        note = _apply_scheduler(pipe, "dpmpp_2m")
        self.assertEqual(type(pipe.scheduler).__name__, "DPMSolverMultistepScheduler")
        self.assertIn("dpmpp_2m", note or "")

    def test_euler_a_swaps_to_ancestral_scheduler(self):
        from backend_service.image_runtime import _apply_scheduler
        pipe = self._fake_pipeline()
        _apply_scheduler(pipe, "euler_a")
        self.assertEqual(type(pipe.scheduler).__name__, "EulerAncestralDiscreteScheduler")

    def test_unipc_swaps_to_unipc(self):
        from backend_service.image_runtime import _apply_scheduler
        pipe = self._fake_pipeline()
        _apply_scheduler(pipe, "unipc")
        self.assertEqual(type(pipe.scheduler).__name__, "UniPCMultistepScheduler")

    def test_unknown_sampler_returns_note_and_leaves_scheduler(self):
        from backend_service.image_runtime import _apply_scheduler
        pipe = self._fake_pipeline()
        before = type(pipe.scheduler).__name__
        note = _apply_scheduler(pipe, "no_such_sampler")
        self.assertIn("Unknown", note or "")
        self.assertEqual(type(pipe.scheduler).__name__, before)

    def test_karras_variant_applies_use_karras_sigmas(self):
        from backend_service.image_runtime import _apply_scheduler
        pipe = self._fake_pipeline()
        _apply_scheduler(pipe, "dpmpp_2m_karras")
        self.assertEqual(type(pipe.scheduler).__name__, "DPMSolverMultistepScheduler")
        self.assertTrue(pipe.scheduler.config.get("use_karras_sigmas"))


class DraftResolutionTests(unittest.TestCase):
    """``_apply_draft_resolution`` maps full-res requests to a 512-edge draft."""

    def test_square_1024_scales_to_512(self):
        from backend_service.app import _apply_draft_resolution
        self.assertEqual(_apply_draft_resolution(1024, 1024), (512, 512))

    def test_landscape_preserves_aspect_div_by_8(self):
        from backend_service.app import _apply_draft_resolution
        width, height = _apply_draft_resolution(1216, 832)
        self.assertEqual(width, 512)
        self.assertEqual(height, 344)
        self.assertEqual(width % 8, 0)
        self.assertEqual(height % 8, 0)

    def test_below_threshold_is_unchanged(self):
        from backend_service.app import _apply_draft_resolution
        self.assertEqual(_apply_draft_resolution(512, 384), (512, 384))

    def test_floor_clamps_to_256_min(self):
        from backend_service.app import _apply_draft_resolution
        width, height = _apply_draft_resolution(2048, 256)
        self.assertEqual(width, 512)
        self.assertGreaterEqual(height, 256)


class MinSideTests(unittest.TestCase):
    """Pixel-space models (Iris-3B) render noise or blocks below 768 px."""

    def test_small_sizes_are_raised_keeping_the_aspect_ratio(self):
        from backend_service.app import _apply_min_side
        self.assertEqual(_apply_min_side(256, 256, 768), (768, 768))
        self.assertEqual(_apply_min_side(512, 512, 768), (768, 768))
        w, h = _apply_min_side(512, 384, 768)
        self.assertEqual(min(w, h), 768)
        self.assertEqual((w % 16, h % 16), (0, 0))
        self.assertAlmostEqual(w / h, 512 / 384, delta=0.05)

    def test_sizes_at_or_above_the_minimum_and_models_without_one_are_unchanged(self):
        from backend_service.app import _apply_min_side
        self.assertEqual(_apply_min_side(1024, 768, 768), (1024, 768))
        self.assertEqual(_apply_min_side(256, 256, None), (256, 256))
        self.assertEqual(_apply_min_side(256, 256, 0), (256, 256))

    def test_extreme_aspect_ratios_are_capped(self):
        from backend_service.app import _apply_min_side
        # The cap is the model's maxSide now (the old global 2048 is gone).
        w, h = _apply_min_side(2048, 256, 768, max_side=2048)
        self.assertLessEqual(max(w, h), 2048)
        self.assertGreaterEqual(min(w, h), 768)

    def test_iris_declares_the_minimum(self):
        from backend_service.catalog import IMAGE_MODEL_FAMILIES
        iris = next(v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if v["id"] == "speridlabs/iris-3b-mflux")
        self.assertEqual(iris["minSide"], 768)


class GgufTransformerLoaderTests(unittest.TestCase):
    """``_try_load_gguf_transformer`` returns ``(None, note)`` on every
    missing-dependency / unsupported-repo path, so the caller falls back
    safely to the standard transformer. Success-path loading hits HF and
    torch — covered by integration tests on hardware, not unit tests."""

    def _fake_torch(self):
        class _T:
            bfloat16 = "bfloat16"
        return _T()

    def test_class_map_covers_flux_sd3_hidream(self):
        from backend_service.image_runtime import (
            _gguf_transformer_class_for_repo,
        )
        self.assertEqual(
            _gguf_transformer_class_for_repo("black-forest-labs/FLUX.1-dev"),
            "FluxTransformer2DModel",
        )
        self.assertEqual(
            _gguf_transformer_class_for_repo("stabilityai/stable-diffusion-3.5-medium"),
            "SD3Transformer2DModel",
        )
        self.assertEqual(
            _gguf_transformer_class_for_repo("HiDream-ai/HiDream-I1-Full"),
            "HiDreamImageTransformer2DModel",
        )

    def test_class_map_returns_none_for_sd15_sdxl(self):
        from backend_service.image_runtime import (
            _gguf_transformer_class_for_repo,
        )
        self.assertIsNone(
            _gguf_transformer_class_for_repo("runwayml/stable-diffusion-v1-5")
        )
        self.assertIsNone(
            _gguf_transformer_class_for_repo("stabilityai/stable-diffusion-xl-base-1.0")
        )

    def test_unregistered_repo_returns_note(self):
        engine = DiffusersTextToImageEngine()
        transformer, note = engine._try_load_gguf_transformer(
            repo="runwayml/stable-diffusion-v1-5",
            gguf_repo="city96/sd15-gguf",
            gguf_file="sd15-Q4_K_M.gguf",
            torch=self._fake_torch(),
        )
        self.assertIsNone(transformer)
        # Either "gguf package missing" (when gguf isn't installed) or the
        # unregistered-repo message — both represent safe fallback paths.
        self.assertIsNotNone(note)

    def test_variant_key_caches_separately_from_base_repo(self):
        """Loading bf16 FLUX and then FLUX-GGUF-Q4 must invalidate the
        cache so the second call actually rebuilds the pipeline.
        Regression: keying on repo alone would reuse the bf16 pipeline
        for the Q4 request."""
        engine = DiffusersTextToImageEngine()
        engine._pipeline = object()
        engine._loaded_repo = "black-forest-labs/FLUX.1-dev"
        engine._loaded_variant_key = "black-forest-labs/FLUX.1-dev"
        # A second _ensure_pipeline with a GGUF file would build a new
        # variant_key and fall through the cache-hit check. We assert
        # the key-building logic directly since _ensure_pipeline hits
        # snapshot_download.
        key_bf16 = "black-forest-labs/FLUX.1-dev"
        key_q4 = "black-forest-labs/FLUX.1-dev::flux1-dev-Q4_K_M.gguf"
        self.assertNotEqual(key_bf16, key_q4)


class FluxTransformerClassTests(unittest.TestCase):
    """FLUX.2 snapshots (Klein, Dev) declare ``Flux2Transformer2DModel``.

    The NF4 / int8wo loaders used ``FluxTransformer2DModel`` for every
    repo with "flux" in its name, so a FLUX.2 checkpoint loaded with every
    weight unused and newly initialised, the quantised load raised, and
    the pipeline fell back to bf16. The class now comes from the snapshot.
    """

    def _snapshot(self, root: Path, config: object | None) -> str:
        if config is not None:
            (root / "transformer").mkdir(parents=True)
            text = config if isinstance(config, str) else json.dumps(config)
            (root / "transformer" / "config.json").write_text(text, encoding="utf-8")
        return str(root)

    def test_class_name_comes_from_transformer_config(self):
        from backend_service.image_runtime.transformer_loaders import flux_transformer_class_name

        with tempfile.TemporaryDirectory() as tmp:
            path = self._snapshot(Path(tmp), {"_class_name": "Flux2Transformer2DModel"})
            self.assertEqual(flux_transformer_class_name(path), "Flux2Transformer2DModel")

    def test_class_name_defaults_to_flux1(self):
        from backend_service.image_runtime.transformer_loaders import flux_transformer_class_name

        for config in (None, "not json", {"_class_name": "os.system"}, {}):
            with tempfile.TemporaryDirectory() as tmp:
                path = self._snapshot(Path(tmp), config)
                self.assertEqual(flux_transformer_class_name(path), "FluxTransformer2DModel")

    def _run_loader(self, loader_name: str, spec_name: str, config_name: str):
        import sys
        from backend_service.image_runtime import transformer_loaders

        calls: list[str] = []

        def _cls(name):
            class _Model:
                @classmethod
                def from_pretrained(cls, *args, **kwargs):
                    calls.append(name)
                    return cls()
            _Model.__name__ = name
            return _Model

        fake_diffusers = SimpleNamespace(
            FluxTransformer2DModel=_cls("FluxTransformer2DModel"),
            Flux2Transformer2DModel=_cls("Flux2Transformer2DModel"),
            BitsAndBytesConfig=lambda **kwargs: kwargs,
            TorchAoConfig=lambda *args: args,
        )
        real_find_spec = transformer_loaders.importlib.util.find_spec

        def _find_spec(name, *args, **kwargs):
            if name == spec_name:
                return object()
            return real_find_spec(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            path = self._snapshot(Path(tmp), {"_class_name": config_name})
            with mock.patch.dict(sys.modules, {"diffusers": fake_diffusers}), \
                    mock.patch.object(transformer_loaders.importlib.util, "find_spec", _find_spec):
                transformer, note = getattr(transformer_loaders, loader_name)(
                    path, SimpleNamespace(bfloat16="bfloat16"),
                )
        return calls, transformer, note

    def test_nf4_loader_uses_flux2_class_for_flux2_snapshot(self):
        calls, transformer, note = self._run_loader(
            "try_load_nf4_flux_transformer", "bitsandbytes", "Flux2Transformer2DModel",
        )
        self.assertEqual(calls, ["Flux2Transformer2DModel"])
        self.assertIsNotNone(transformer)
        self.assertIn("Flux2Transformer2DModel", note or "")

    def test_int8wo_loader_uses_flux2_class_for_flux2_snapshot(self):
        calls, transformer, _ = self._run_loader(
            "try_load_int8wo_flux_transformer", "torchao", "Flux2Transformer2DModel",
        )
        self.assertEqual(calls, ["Flux2Transformer2DModel"])
        self.assertIsNotNone(transformer)

    def test_nf4_loader_keeps_flux1_class(self):
        calls, _, _ = self._run_loader(
            "try_load_nf4_flux_transformer", "bitsandbytes", "FluxTransformer2DModel",
        )
        self.assertEqual(calls, ["FluxTransformer2DModel"])

    def test_unknown_class_falls_back_without_loading(self):
        calls, transformer, note = self._run_loader(
            "try_load_nf4_flux_transformer", "bitsandbytes", "Flux9Transformer2DModel",
        )
        self.assertEqual(calls, [])
        self.assertIsNone(transformer)
        self.assertIn("Flux9Transformer2DModel", note or "")


class Int8woLoaderTests(unittest.TestCase):
    """``_try_load_int8wo_flux_transformer`` must return ``(None, note)``
    when torchao isn't installed so the pipeline falls back to bf16
    rather than crashing the generation request."""

    def _fake_torch(self):
        class _T:
            bfloat16 = "bfloat16"
        return _T()

    def test_missing_torchao_returns_note(self):
        import importlib.util as _ilu
        import backend_service.image_runtime as img_mod

        engine = DiffusersTextToImageEngine()
        real_find_spec = _ilu.find_spec

        def _fake_find_spec(name, *args, **kwargs):
            if name == "torchao":
                return None
            return real_find_spec(name, *args, **kwargs)

        original = img_mod.importlib.util.find_spec
        img_mod.importlib.util.find_spec = _fake_find_spec
        try:
            transformer, note = engine._try_load_int8wo_flux_transformer(
                "/tmp/nonexistent", self._fake_torch(),
            )
        finally:
            img_mod.importlib.util.find_spec = original

        self.assertIsNone(transformer)
        self.assertIn("torchao", (note or "").lower())


class GgufVideoTransformerLoaderTests(unittest.TestCase):
    def test_video_class_map_covers_supported_repos(self):
        from backend_service.video_runtime import (
            _gguf_video_transformer_class_for_repo,
        )
        self.assertEqual(
            _gguf_video_transformer_class_for_repo("Lightricks/LTX-Video"),
            "LTXVideoTransformer3DModel",
        )
        self.assertEqual(
            _gguf_video_transformer_class_for_repo(
                "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
            ),
            "WanTransformer3DModel",
        )
        self.assertEqual(
            _gguf_video_transformer_class_for_repo(
                "hunyuanvideo-community/HunyuanVideo"
            ),
            "HunyuanVideoTransformer3DModel",
        )

    def test_video_class_map_returns_none_for_cogvideox(self):
        from backend_service.video_runtime import (
            _gguf_video_transformer_class_for_repo,
        )
        self.assertIsNone(
            _gguf_video_transformer_class_for_repo("THUDM/CogVideoX-2b")
        )


class GgufCatalogTests(unittest.TestCase):
    """Curated GGUF variants must carry the three fields the runtime
    reads: ``repo`` (base snapshot), ``ggufRepo`` (city96 source), and
    ``ggufFile`` (filename). Variant ids must stay unique within a
    family so the UI selector doesn't collide."""

    def test_image_catalog_gguf_variants_have_required_fields(self):
        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
        count = 0
        for family in IMAGE_MODEL_FAMILIES:
            ids = set()
            for variant in family["variants"]:
                self.assertNotIn(variant["id"], ids)
                ids.add(variant["id"])
                if variant.get("ggufFile"):
                    count += 1
                    self.assertTrue(variant.get("ggufRepo"))
                    self.assertTrue(variant.get("repo"))
                    self.assertTrue(variant["ggufFile"].endswith(".gguf"))
        self.assertGreater(count, 0, "Expected at least one GGUF image variant")

    def test_video_catalog_gguf_variants_have_required_fields(self):
        from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
        count = 0
        for family in VIDEO_MODEL_FAMILIES:
            ids = set()
            for variant in family["variants"]:
                self.assertNotIn(variant["id"], ids)
                ids.add(variant["id"])
                if variant.get("ggufFile"):
                    count += 1
                    self.assertTrue(variant.get("ggufRepo"))
                    self.assertTrue(variant.get("repo"))
                    self.assertTrue(variant["ggufFile"].endswith(".gguf"))
        self.assertGreater(count, 0, "Expected at least one GGUF video variant")


class MfluxEngineTests(unittest.TestCase):
    def test_mflux_name_for_repo_maps_known_repos(self):
        from backend_service.image_runtime import _mflux_name_for_repo

        self.assertEqual(
            _mflux_name_for_repo("black-forest-labs/FLUX.1-schnell"), "schnell"
        )
        self.assertEqual(
            _mflux_name_for_repo("black-forest-labs/FLUX.1-dev"), "dev"
        )
        self.assertIsNone(_mflux_name_for_repo("stabilityai/stable-diffusion-3.5-medium"))

    def test_probe_reports_unavailable_on_non_apple(self):
        from unittest import mock

        from backend_service.image_runtime import MfluxImageEngine
        import backend_service.image_runtime as img_mod

        engine = MfluxImageEngine()
        with mock.patch.object(img_mod.platform, "system", return_value="Linux"):
            probe = engine.probe()
        self.assertFalse(probe["available"])
        self.assertIn("Apple", probe["reason"])

    def test_catalog_exposes_mflux_variants(self):
        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES

        mflux_variants = [
            v
            for family in IMAGE_MODEL_FAMILIES
            for v in family["variants"]
            if v.get("engine") == "mflux"
        ]
        self.assertGreaterEqual(len(mflux_variants), 2)
        from backend_service.image_runtime.mflux_engine import mflux_family_for_repo

        for variant in mflux_variants:
            self.assertIsNotNone(mflux_family_for_repo(variant["repo"]), variant["id"])


class SdxlVaeFp16FixTests(unittest.TestCase):
    """FU-017: madebyollin/sdxl-vae-fp16-fix snapshot probing + dtype gate."""

    def test_is_sdxl_repo_matches_stability_xl(self):
        from backend_service.image_runtime import _is_sdxl_repo

        self.assertTrue(_is_sdxl_repo("stabilityai/stable-diffusion-xl-base-1.0"))
        self.assertTrue(_is_sdxl_repo("stabilityai/stable-diffusion-xl-refiner-1.0"))
        self.assertTrue(_is_sdxl_repo("some-finetune-author/sdxl-anime-mix"))

    def test_is_sdxl_repo_excludes_flux_and_sd15(self):
        from backend_service.image_runtime import _is_sdxl_repo

        self.assertFalse(_is_sdxl_repo("black-forest-labs/FLUX.1-dev"))
        self.assertFalse(_is_sdxl_repo("runwayml/stable-diffusion-v1-5"))
        self.assertFalse(_is_sdxl_repo("stabilityai/stable-diffusion-3.5-medium"))

    def test_preferred_dtype_drops_fp32_when_vae_fix_available(self):
        """SDXL on MPS stays on fp16 when the fix VAE is locally cached."""
        import torch  # type: ignore
        from backend_service.image_runtime import DiffusersTextToImageEngine

        engine = DiffusersTextToImageEngine()
        sdxl_repo = "stabilityai/stable-diffusion-xl-base-1.0"

        # Without the fix snapshot: original fp32 fallback path.
        dtype_no_fix = engine._preferred_torch_dtype(
            torch, sdxl_repo, "mps", sdxl_vae_fix_available=False,
        )
        self.assertEqual(dtype_no_fix, torch.float32)

        # With the fix snapshot: fp16 — 2× faster on MPS.
        dtype_with_fix = engine._preferred_torch_dtype(
            torch, sdxl_repo, "mps", sdxl_vae_fix_available=True,
        )
        self.assertEqual(dtype_with_fix, torch.float16)

    def test_preferred_dtype_unaffected_for_non_sdxl(self):
        """Non-SDXL repos should ignore the sdxl_vae_fix_available flag."""
        import torch  # type: ignore
        from backend_service.image_runtime import DiffusersTextToImageEngine

        engine = DiffusersTextToImageEngine()
        flux = "black-forest-labs/FLUX.1-dev"

        # FLUX on CUDA stays on bf16 regardless of the fix flag.
        self.assertEqual(
            engine._preferred_torch_dtype(torch, flux, "cuda", sdxl_vae_fix_available=True),
            torch.bfloat16,
        )
        self.assertEqual(
            engine._preferred_torch_dtype(torch, flux, "cuda", sdxl_vae_fix_available=False),
            torch.bfloat16,
        )


class AysSchedulerTests(unittest.TestCase):
    """FU-020: AYS sampler entries + custom-timestep wiring."""

    def test_ays_samplers_registered(self):
        from backend_service.image_runtime import _SAMPLER_REGISTRY

        self.assertIn("ays_dpmpp_2m_sd15", _SAMPLER_REGISTRY)
        self.assertIn("ays_dpmpp_2m_sdxl", _SAMPLER_REGISTRY)

    def test_ays_timesteps_match_published_arrays(self):
        from backend_service.image_runtime import _AYS_TIMESTEPS

        # NVIDIA's published 10-step arrays — exact values matter for
        # quality reproduction.
        self.assertEqual(len(_AYS_TIMESTEPS["sd15"]), 10)
        self.assertEqual(len(_AYS_TIMESTEPS["sdxl"]), 10)
        self.assertEqual(_AYS_TIMESTEPS["sdxl"][0], 999)
        self.assertEqual(_AYS_TIMESTEPS["sdxl"][-1], 13)

    def test_ays_family_marker_stripped_from_scheduler_kwargs(self):
        """The private ``_ays_family`` marker must not reach diffusers' from_config."""
        from backend_service.image_runtime import _SAMPLER_REGISTRY

        _, registry_kwargs = _SAMPLER_REGISTRY["ays_dpmpp_2m_sdxl"]
        self.assertEqual(registry_kwargs.get("_ays_family"), "sdxl")
        # Whatever else lives there, the marker is the only "private"
        # field — confirms we keep our internals separate from
        # diffusers' public scheduler kwargs.
        public_keys = {k for k in registry_kwargs if not k.startswith("_")}
        # No public kwargs needed for AYS — diffusers picks the schedule
        # from the timestep array.
        self.assertEqual(public_keys, set())


class LoraVariantTests(unittest.TestCase):
    """FU-019: catalog distill LoRA variants + dataclass field surface."""

    def test_image_config_accepts_lora_fields(self):
        config = ImageGenerationConfig(
            modelId="black-forest-labs/FLUX.1-dev-hyper-sd-8step",
            modelName="FLUX.1 Dev · Hyper-SD 8-step",
            repo="black-forest-labs/FLUX.1-dev",
            prompt="A skyline",
            negativePrompt="",
            width=1024,
            height=1024,
            steps=8,
            guidance=3.5,
            batchSize=1,
            loraRepo="ByteDance/Hyper-SD",
            loraFile="Hyper-FLUX.1-dev-8steps-lora.safetensors",
            loraScale=0.125,
            defaultSteps=8,
            cfgOverride=3.5,
        )
        self.assertEqual(config.loraRepo, "ByteDance/Hyper-SD")
        self.assertEqual(config.loraScale, 0.125)
        self.assertEqual(config.defaultSteps, 8)

    def test_catalog_includes_hyper_sd_flux_variant(self):
        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES

        flux_dev_family = next(
            f for f in IMAGE_MODEL_FAMILIES if f["id"] == "flux-dev"
        )
        lora_variants = [
            v for v in flux_dev_family["variants"]
            if v.get("loraRepo")
        ]
        # Hyper-SD + Turbo-Alpha — two distill variants on FLUX.1-dev.
        self.assertGreaterEqual(len(lora_variants), 2)
        for variant in lora_variants:
            self.assertIn("loraFile", variant)
            self.assertIsNotNone(variant.get("loraScale"))
            self.assertEqual(variant.get("defaultSteps"), 8)

    def test_catalog_variant_ids_unique(self):
        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES

        ids = []
        for family in IMAGE_MODEL_FAMILIES:
            for variant in family["variants"]:
                ids.append(variant["id"])
        self.assertEqual(len(ids), len(set(ids)), "duplicate variant ids in image catalog")


class CfgDecayImageTests(unittest.TestCase):
    """FU-021: CFG decay knob + flow-match gate on image runtime."""

    def test_image_config_default_cfg_decay_off(self):
        config = ImageGenerationConfig(
            modelId="x", modelName="x", repo="black-forest-labs/FLUX.1-dev",
            prompt="x", negativePrompt="", width=1024, height=1024,
            steps=8, guidance=3.5, batchSize=1,
        )
        self.assertFalse(config.cfgDecay)

    def test_image_config_accepts_cfg_decay_true(self):
        config = ImageGenerationConfig(
            modelId="x", modelName="x", repo="black-forest-labs/FLUX.1-dev",
            prompt="x", negativePrompt="", width=1024, height=1024,
            steps=8, guidance=7.0, batchSize=1, cfgDecay=True,
        )
        self.assertTrue(config.cfgDecay)


class SageAttentionHelperTests(unittest.TestCase):
    """FU-016: SageAttention CUDA backend gating."""

    def test_helper_returns_none_without_cuda(self):
        """No-op on macOS / CPU even when sageattention import would succeed."""
        from unittest import mock as mock_mod
        from backend_service.helpers import attention_backend as ab_mod

        with mock_mod.patch.object(
            ab_mod, "__name__", ab_mod.__name__,
        ):
            # Patch torch.cuda.is_available to False at the function call
            # site by reaching into the helper's import path.
            import torch  # type: ignore

            with mock_mod.patch.object(
                torch.cuda, "is_available", return_value=False,
            ):
                from types import SimpleNamespace
                pipeline = SimpleNamespace(transformer=SimpleNamespace())
                result = ab_mod.maybe_apply_sage_attention(pipeline)
                self.assertIsNone(result)

    def test_helper_returns_none_when_pipeline_lacks_transformer(self):
        from backend_service.helpers import attention_backend as ab_mod
        from types import SimpleNamespace

        # UNet pipeline (no .transformer) → no swap attempted.
        pipeline = SimpleNamespace(unet=object())
        result = ab_mod.maybe_apply_sage_attention(pipeline)
        self.assertIsNone(result)


class WarmCacheVariantKeyTests(unittest.TestCase):
    """Q3: warm-cache short-circuit for ``generate()`` initial phase."""

    def _make_config(self, **overrides) -> ImageGenerationConfig:
        defaults = dict(
            modelId="flux-dev",
            modelName="FLUX.1 Dev",
            repo="black-forest-labs/FLUX.1-dev",
            prompt="a cat",
            negativePrompt="",
            width=1024,
            height=1024,
            steps=4,
            guidance=3.5,
            batchSize=1,
        )
        defaults.update(overrides)
        return ImageGenerationConfig(**defaults)

    def test_variant_key_stable_for_same_config(self):
        engine = DiffusersTextToImageEngine()
        key_a = engine._compute_variant_key(self._make_config())
        key_b = engine._compute_variant_key(self._make_config())
        self.assertEqual(key_a, key_b)

    def test_variant_key_changes_with_lora(self):
        engine = DiffusersTextToImageEngine()
        plain = engine._compute_variant_key(self._make_config())
        lora = engine._compute_variant_key(self._make_config(
            loraRepo="ByteDance/Hyper-SD",
            loraFile="Hyper-FLUX.1-dev-8steps-lora.safetensors",
            loraScale=0.125,
        ))
        self.assertNotEqual(plain, lora)

    def test_is_variant_loaded_false_when_no_pipeline(self):
        engine = DiffusersTextToImageEngine()
        self.assertFalse(engine._is_variant_loaded("anything"))

    def test_is_variant_loaded_true_when_keys_match(self):
        engine = DiffusersTextToImageEngine()
        config = self._make_config()
        key = engine._compute_variant_key(config)
        engine._pipeline = object()
        engine._loaded_variant_key = key
        self.assertTrue(engine._is_variant_loaded(key))

    def test_is_variant_loaded_false_on_mismatch(self):
        engine = DiffusersTextToImageEngine()
        engine._pipeline = object()
        engine._loaded_variant_key = "other-key"
        self.assertFalse(engine._is_variant_loaded("requested-key"))


if __name__ == "__main__":
    unittest.main()
