"""Tests for stable-diffusion.cpp image runtime (FU-008 image subset).

Mirrors ``test_sdcpp_video.py``. Covers:
- Probe reports availability based on staged binary.
- Repo routing helper + supported-repo set (FLUX/SD3/SDXL/Qwen-Image/Z-Image).
- Preload/unload bookkeeping.
- Generate path: missing binary, unsupported repo, missing GGUF, CLI args,
  subprocess streaming, cancellation, output-missing, happy-path bytes.
- Manager dispatch routes ``config.runtime == "sdcpp"`` to the engine
  with diffusers fallback on failure.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch


@contextlib.contextmanager
def _local_popen(module: str, **kwargs: Any):
    """Stand in ``subprocess.Popen`` for ``module`` alone (B1535). Patching ``<module>.subprocess.Popen`` replaced the
    real ``subprocess.Popen`` for every thread, so another thread's subprocess call in a full run took the fake
    process and was counted here."""
    popen = MagicMock(**kwargs)
    local = types.SimpleNamespace(**vars(subprocess))
    local.Popen = popen
    with patch(f"{module}.subprocess", local):
        yield popen


def _this_thread(mock_set_step: MagicMock) -> MagicMock:
    """``mock_set_step`` recording only the calls made on this thread (the run under test)."""
    import threading

    own = MagicMock()
    me = threading.get_ident()
    mock_set_step.side_effect = lambda *a, **k: own(*a, **k) if threading.get_ident() == me else None
    return own

# Shared fake-binary + fake-output paths. ``str(Path(...))`` round-trips
# through the platform's native separator — POSIX on macOS/Linux,
# backslashes on Windows — so the implementation's ``str(binary)`` /
# ``str(output_path)`` and the test's expected value stay in sync
# regardless of OS. Hardcoding ``"/tmp/sd"`` in assertions previously
# made Windows runs fail with ``'\\tmp\\sd' != '/tmp/sd'``.
_FAKE_SD_BIN = str(Path("/tmp/sd"))
_FAKE_OUT_PNG = str(Path("/tmp/out.png"))

from backend_service.image_runtime import (
    GeneratedImage,
    ImageGenerationConfig,
)
from backend_service.sdcpp_image_runtime import (
    SdCppImageEngine,
    _SUPPORTED_REPOS,
    _is_sdcpp_image_repo,
    _resolve_sd_binary,
    supported_repos,
)


def _make_config(
    repo: str = "black-forest-labs/FLUX.1-schnell",
    *,
    gguf_repo: str | None = "city96/FLUX.1-schnell-gguf",
    gguf_file: str | None = "flux1-schnell-Q4_K_M.gguf",
    runtime: str | None = "sdcpp",
    batch: int = 1,
) -> ImageGenerationConfig:
    return ImageGenerationConfig(
        modelId="sdcpp-img-test",
        modelName="test",
        repo=repo,
        prompt="a corgi astronaut on the moon",
        negativePrompt="",
        width=1024,
        height=1024,
        steps=4,
        guidance=3.5,
        batchSize=batch,
        seed=7,
        ggufRepo=gguf_repo,
        ggufFile=gguf_file,
        runtime=runtime,
    )


class SdCppImageSupportedReposTests(unittest.TestCase):
    def test_supported_repos_includes_flux1(self):
        repos = supported_repos()
        self.assertIn("black-forest-labs/FLUX.1-schnell", repos)
        self.assertIn("black-forest-labs/FLUX.1-dev", repos)

    def test_supported_repos_includes_sd3_sdxl(self):
        repos = supported_repos()
        self.assertIn("stabilityai/stable-diffusion-3.5-large", repos)
        self.assertIn("stabilityai/stable-diffusion-xl-base-1.0", repos)

    def test_supported_repos_includes_qwen_image(self):
        self.assertIn("Qwen/Qwen-Image", supported_repos())
        self.assertIn("Qwen/Qwen-Image-2512", supported_repos())

    def test_is_sdcpp_image_repo(self):
        self.assertTrue(_is_sdcpp_image_repo("black-forest-labs/FLUX.1-dev"))
        self.assertFalse(_is_sdcpp_image_repo("Wan-AI/Wan2.1-T2V-1.3B-Diffusers"))
        self.assertFalse(_is_sdcpp_image_repo(None))
        self.assertFalse(_is_sdcpp_image_repo(""))


class SdCppImageResolveBinaryTests(unittest.TestCase):
    def test_returns_none_when_no_env_no_managed(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CHAOSENGINE_SDCPP_BIN", None)
            os.environ.pop("HOME", None)
            os.environ.pop("USERPROFILE", None)
            self.assertIsNone(_resolve_sd_binary())

    def test_finds_sd_exe_under_userprofile_without_home(self):
        # A Windows session has no HOME, and the binary is sd.exe (RTX 4090, 2026-11-19).
        import tempfile

        from backend_service import sdcpp_video_runtime

        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / ".chaosengine" / "bin" / "sd.exe"
            binary.parent.mkdir(parents=True)
            binary.write_text("")
            with patch.dict(os.environ, {"USERPROFILE": tmp}, clear=False), \
                 patch("backend_service.sdcpp_image_runtime._sd_version", return_value=(0, None)):
                os.environ.pop("CHAOSENGINE_SDCPP_BIN", None)
                os.environ.pop("HOME", None)
                self.assertEqual(_resolve_sd_binary(), binary)
                self.assertEqual(sdcpp_video_runtime._resolve_sd_binary(), binary)

    def test_returns_env_path_when_set(self):
        with patch.dict(os.environ, {}, clear=False), \
             patch("backend_service.sdcpp_image_runtime.sd_starts", return_value=True):
            tmp = Path(__import__("tempfile").gettempdir()) / "sdcpp-img-test-binary"
            tmp.write_text("")
            try:
                os.environ["CHAOSENGINE_SDCPP_BIN"] = str(tmp)
                self.assertEqual(_resolve_sd_binary(), tmp)
            finally:
                tmp.unlink(missing_ok=True)


class SdCppImageEngineProbeTests(unittest.TestCase):
    def test_probe_missing_binary(self):
        engine = SdCppImageEngine()
        with patch(
            "backend_service.sdcpp_image_runtime._resolve_sd_binary",
            return_value=None,
        ):
            probe = engine.probe()
        self.assertFalse(probe["available"])
        self.assertIn("not installed", probe["reason"])

    def test_probe_with_binary_reports_ready(self):
        engine = SdCppImageEngine()
        with patch(
            "backend_service.sdcpp_image_runtime._resolve_sd_binary",
            return_value=Path("/tmp/sd"),
        ):
            probe = engine.probe()
        self.assertTrue(probe["available"])
        self.assertEqual(probe["binary"], _FAKE_SD_BIN)

    def _probe_fake_binary(self, payload: bytes, system: str = "Windows", sibling: str | None = None):
        import tempfile

        from backend_service import sdcpp_video_runtime

        sdcpp_video_runtime._SD_DEVICE_CACHE.clear()
        sdcpp_video_runtime._SD_DEVICE_NAME_CACHE.clear()
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "sd.exe"
            binary.write_bytes(b"MZ" + b"\0" * 64 + payload + b"\0" * 64)
            if sibling:
                (Path(tmp) / sibling).write_bytes(b"x")
            with patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=binary), \
                 patch("backend_service.sdcpp_video_runtime.platform.system", return_value=system), \
                 patch("backend_service.helpers.gpu.get_gpu_metrics",
                       return_value={"gpu_name": "NVIDIA GeForce RTX 4090"}):
                return SdCppImageEngine().probe()

    def test_cuda_build_reports_cuda_and_the_nvidia_gpu(self):
        """A CUDA build carries ggml's CUDA back end; the probe names the card (RTX 4090, 2026-11-20)."""
        probe = self._probe_fake_binary(b"ggml_backend_cuda_buffer_clear")
        self.assertEqual(probe["device"], "cuda")
        self.assertEqual(probe["deviceName"], "NVIDIA GeForce RTX 4090")

    def test_cpu_only_build_is_not_labelled_cuda(self):
        """Every non-Mac host used to read "cuda", including a CPU-only Windows build."""
        probe = self._probe_fake_binary(b"ggml_backend_cpu_init")
        self.assertEqual(probe["device"], "cpu")
        self.assertIsNone(probe["deviceName"])

    def test_shared_cuda_build_is_found_by_its_sibling_library(self):
        probe = self._probe_fake_binary(b"nothing here", sibling="ggml-cuda.dll")
        self.assertEqual(probe["device"], "cuda")

    def test_vulkan_build_is_not_labelled_cpu(self):
        """D0297: the published Linux build and most Windows ones run on Vulkan; they used to read "cpu"."""
        for payload, sibling in (
            (b"nothing here", "ggml-vulkan.dll"),
            (b"nothing here", "libggml-vulkan.so"),
            (b"ggml_vulkan: device lost on %s", None),  # a static build of one's own
        ):
            with self.subTest(sibling=sibling):
                probe = self._probe_fake_binary(payload, sibling=sibling)
                self.assertEqual(probe["device"], "vulkan")
                self.assertIsNone(probe["deviceName"])

    def test_a_build_with_cuda_and_vulkan_reports_cuda(self):
        probe = self._probe_fake_binary(b"ggml_backend_cuda_init", sibling="ggml-vulkan.dll")
        self.assertEqual(probe["device"], "cuda")

    def test_the_installed_build_reports_the_kind_it_was_installed_as(self):
        """D0297: install.json names the back end, for the picture engine's probe and the clip engine's."""
        import tempfile

        from backend_service import sdcpp_release, sdcpp_video_runtime

        for kind in ("vulkan", "cuda"):
            sdcpp_video_runtime._SD_DEVICE_CACHE.clear()
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as home, \
                 patch.dict("os.environ", {"HOME": home, "USERPROFILE": home, "CHAOSENGINE_SDCPP_BIN": ""}), \
                 patch("backend_service.sdcpp_image_runtime.sd_starts", return_value=True), \
                 patch("backend_service.sdcpp_video_runtime.platform.system", return_value="Linux"), \
                 patch("backend_service.sdcpp_video_runtime.sd_device_name", return_value=None):
                folder = sdcpp_release.install_root() / "some-build"
                folder.mkdir(parents=True)
                (folder / sdcpp_release.program_name()).write_bytes(b"nothing here")
                sdcpp_release.write_record(folder, kind)
                self.assertEqual(SdCppImageEngine().probe()["device"], kind)
                status = sdcpp_video_runtime.SdCppVideoEngine().probe()
                self.assertEqual((status.device, status.expectedDevice), (kind, kind))

    def test_a_record_with_a_kind_that_is_no_text_is_ignored(self):
        from backend_service import sdcpp_release, sdcpp_video_runtime

        for kind in (["vulkan"], {"vulkan": 1}, 3, None):
            sdcpp_video_runtime._SD_DEVICE_CACHE.clear()
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as home, \
                 patch.dict("os.environ", {"HOME": home, "USERPROFILE": home}), \
                 patch("backend_service.sdcpp_video_runtime.platform.system", return_value="Linux"):
                folder = sdcpp_release.install_root() / "some-build"
                folder.mkdir(parents=True)
                program = folder / sdcpp_release.program_name()
                program.write_bytes(b"nothing here")
                (folder / "libggml-vulkan.so").write_bytes(b"x")
                sdcpp_release.write_record(folder, kind)
                self.assertEqual(sdcpp_video_runtime.sd_binary_device(program), "vulkan")

    @unittest.skipIf(os.name == "nt", "a link needs a right of its own on Windows")
    def test_a_link_to_a_shared_build_is_followed(self):
        """~/.chaosengine/bin/sd may be a link into the build folder, where the libraries are."""
        from backend_service import sdcpp_video_runtime

        sdcpp_video_runtime._SD_DEVICE_CACHE.clear()
        with tempfile.TemporaryDirectory() as tmp, \
             patch("backend_service.sdcpp_video_runtime.platform.system", return_value="Linux"):
            build = Path(tmp) / "build"
            build.mkdir()
            (build / "sd-cli").write_bytes(b"nothing here")
            (build / "libggml-cuda.so").write_bytes(b"x")
            link = Path(tmp) / "sd"
            link.symlink_to(build / "sd-cli")
            self.assertEqual(sdcpp_video_runtime.sd_binary_device(link), "cuda")

    def test_mac_build_reports_mps(self):
        probe = self._probe_fake_binary(b"ggml_backend_cpu_init", system="Darwin")
        self.assertEqual(probe["device"], "mps")


class SdCppImageEnginePreloadTests(unittest.TestCase):
    def test_preload_supported_repo(self):
        engine = SdCppImageEngine()
        with patch(
            "backend_service.sdcpp_image_runtime._resolve_sd_binary",
            return_value=Path("/tmp/sd"),
        ):
            engine.preload("black-forest-labs/FLUX.1-dev")
        self.assertEqual(engine._loaded_repo, "black-forest-labs/FLUX.1-dev")

    def test_preload_unsupported_repo_raises(self):
        engine = SdCppImageEngine()
        with self.assertRaises(RuntimeError) as ctx:
            engine.preload("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
        self.assertIn("does not support", str(ctx.exception))

    def test_unload_clears_loaded(self):
        engine = SdCppImageEngine()
        engine._loaded_repo = "black-forest-labs/FLUX.1-dev"
        engine.unload()
        self.assertIsNone(engine._loaded_repo)


class SdCppImageEngineGenerateTests(unittest.TestCase):
    """Phase 4 / FU-008 image subset: generate() mirrors the video lane
    but emits a PNG via sd.cpp subprocess."""

    def test_generate_raises_when_binary_missing(self):
        engine = SdCppImageEngine()
        config = _make_config()
        with patch(
            "backend_service.sdcpp_image_runtime._resolve_sd_binary",
            return_value=None,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                engine.generate(config)
        self.assertIn("not installed", str(ctx.exception).lower())

    def test_generate_raises_for_unsupported_repo(self):
        engine = SdCppImageEngine()
        config = _make_config(repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
        with patch(
            "backend_service.sdcpp_image_runtime._resolve_sd_binary",
            return_value=Path("/tmp/sd"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                engine.generate(config)
        self.assertIn("does not support", str(ctx.exception))

    def test_generate_raises_when_gguf_file_missing(self):
        engine = SdCppImageEngine()
        config = _make_config(gguf_repo=None, gguf_file=None)
        with patch(
            "backend_service.sdcpp_image_runtime._resolve_sd_binary",
            return_value=Path("/tmp/sd"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                engine.generate(config)
        self.assertIn("GGUF variant", str(ctx.exception))

    def test_build_cli_args_carries_image_flags_and_no_video_flags(self):
        engine = SdCppImageEngine()
        config = _make_config()
        args = engine._build_cli_args(
            binary=Path("/tmp/sd"),
            config=config,
            model_path="/tmp/flux.gguf",
            output_path=Path("/tmp/out.png"),
            seed=42,
        )
        self.assertEqual(args[0], _FAKE_SD_BIN)
        self.assertIn("--diffusion-model", args)
        self.assertIn("/tmp/flux.gguf", args)
        self.assertIn("-p", args)
        self.assertIn("a corgi astronaut on the moon", args)
        self.assertIn("-W", args)
        self.assertIn("1024", args)
        self.assertIn("--steps", args)
        self.assertIn("4", args)
        self.assertIn("--cfg-scale", args)
        self.assertIn("3.5", args)
        self.assertIn("--seed", args)
        self.assertIn("42", args)
        self.assertIn("-o", args)
        self.assertIn(_FAKE_OUT_PNG, args)
        # Video-only flags must NOT leak into the image path.
        self.assertNotIn("--video-frames", args)
        self.assertNotIn("--fps", args)

    def test_build_cli_args_keeps_local_paths_out_of_the_png(self):
        # sd.cpp 0d71f96+ writes its DGL script, with absolute model paths, into the PNG unless told not to.
        args = SdCppImageEngine()._build_cli_args(
            binary=Path("/tmp/sd"),
            config=_make_config(),
            model_path="/tmp/flux.gguf",
            output_path=Path("/tmp/out.png"),
            seed=42,
        )
        self.assertEqual(args.count("--disable-image-metadata"), 1)

    def test_build_cli_args_includes_negative_prompt_when_set(self):
        engine = SdCppImageEngine()
        config = ImageGenerationConfig(
            modelId="x", modelName="x",
            repo="black-forest-labs/FLUX.1-schnell",
            prompt="cat", negativePrompt="blurry, low quality",
            width=512, height=512, steps=4, guidance=4.0, batchSize=1, seed=1,
        )
        args = engine._build_cli_args(
            binary=Path("/tmp/sd"),
            config=config,
            model_path="/tmp/m.gguf",
            output_path=Path("/tmp/x.png"),
            seed=1,
        )
        self.assertIn("--negative-prompt", args)
        self.assertIn("blurry, low quality", args)

    def test_companion_files_and_extra_args_reach_the_command_line(self):
        engine = SdCppImageEngine()
        config = dataclasses.replace(
            _make_config(
                "leejet/Qwen-Image-2.1-GGUF",
                gguf_repo="leejet/Qwen-Image-2.1-GGUF",
                gguf_file="qwen_image_2.1-Q4_K.gguf",
            ),
            sdcppAux={
                "--vae": {"repo": "Comfy-Org/Qwen-Image-2.1", "file": "vae/v.safetensors"},
                "--llm": {"repo": "Qwen/Qwen3-VL-8B-Instruct-GGUF", "file": "t.gguf"},
            },
            sdcppArgs=["--sampling-method", "euler", "--fa"],
        )
        with patch("huggingface_hub.hf_hub_download", side_effect=lambda repo_id, filename: f"/cache/{filename}"):
            aux = engine._resolve_aux_paths(config)
        self.assertEqual(aux, {"--vae": "/cache/vae/v.safetensors", "--llm": "/cache/t.gguf"})
        args = engine._build_cli_args(
            binary=Path("/tmp/sd"), config=config, model_path="/tmp/m.gguf",
            output_path=Path("/tmp/x.png"), seed=1, aux_paths=aux,
        )
        self.assertEqual(args[args.index("--vae") + 1], "/cache/vae/v.safetensors")
        self.assertEqual(args[args.index("--llm") + 1], "/cache/t.gguf")
        self.assertEqual(args[-3:], ["--sampling-method", "euler", "--fa"])

    def test_a_companion_file_without_a_repo_is_refused(self):
        config = dataclasses.replace(_make_config(), sdcppAux={"--vae": {"file": "v.safetensors"}})
        with self.assertRaises(RuntimeError):
            SdCppImageEngine()._resolve_aux_paths(config)

    def test_run_subprocess_streams_progress_and_returns_bytes(self):
        import tempfile
        engine = SdCppImageEngine()
        config = _make_config()
        tmpdir = tempfile.mkdtemp(prefix="sdcpp-img-test-")
        out_path = Path(tmpdir) / "fake.png"
        out_path.write_bytes(b"fake-png-bytes")

        class _FakeStdout:
            def __iter__(self):
                return iter([
                    "[INFO] step 1/4\n",
                    "[INFO] step 2/4\n",
                    "[INFO] done\n",
                ])

        mock_proc = MagicMock()
        mock_proc.stdout = _FakeStdout()
        mock_proc.wait.return_value = 0

        with _local_popen("backend_service.sdcpp_image_runtime",
            return_value=mock_proc,
        ), patch("backend_service.progress.IMAGE_PROGRESS.set_step") as patched_set_step, \
             patch("backend_service.progress.IMAGE_PROGRESS.is_cancelled", return_value=False):
            mock_set_step = _this_thread(patched_set_step)
            data = engine._run_subprocess(
                args=["/tmp/sd", "--steps", "4"],
                config=config,
                output_path=out_path,
            )
        self.assertEqual(data, b"fake-png-bytes")
        self.assertEqual(mock_set_step.call_count, 2)

    def test_run_subprocess_raises_when_exit_code_nonzero(self):
        engine = SdCppImageEngine()
        config = _make_config()

        class _FakeStdout:
            def __iter__(self):
                return iter(["[ERROR] CUDA out of memory\n"])

        mock_proc = MagicMock()
        mock_proc.stdout = _FakeStdout()
        mock_proc.wait.return_value = 137

        with _local_popen("backend_service.sdcpp_image_runtime",
            return_value=mock_proc,
        ), patch("backend_service.progress.IMAGE_PROGRESS.set_step"), \
             patch("backend_service.progress.IMAGE_PROGRESS.is_cancelled", return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                engine._run_subprocess(
                    args=["/tmp/sd"],
                    config=config,
                    output_path=Path("/tmp/missing.png"),
                )
        msg = str(ctx.exception)
        self.assertIn("exited with code 137", msg)
        self.assertIn("CUDA out of memory", msg)

    def test_run_subprocess_raises_when_output_missing(self):
        engine = SdCppImageEngine()
        config = _make_config()

        class _FakeStdout:
            def __iter__(self):
                return iter(["[INFO] step 1/1 done\n"])

        mock_proc = MagicMock()
        mock_proc.stdout = _FakeStdout()
        mock_proc.wait.return_value = 0
        with _local_popen("backend_service.sdcpp_image_runtime",
            return_value=mock_proc,
        ), patch("backend_service.progress.IMAGE_PROGRESS.set_step"), \
             patch("backend_service.progress.IMAGE_PROGRESS.is_cancelled", return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                engine._run_subprocess(
                    args=["/tmp/sd"],
                    config=config,
                    output_path=Path("/tmp/never-written.png"),
                )
        self.assertIn("output file", str(ctx.exception).lower())

    def test_run_subprocess_decodes_utf8_with_replacement(self):
        engine = SdCppImageEngine()
        mock_proc = MagicMock()
        mock_proc.stdout = iter([])
        mock_proc.wait.return_value = 1
        with _local_popen("backend_service.sdcpp_image_runtime",
            return_value=mock_proc,
        ) as mock_popen, patch(
            "backend_service.progress.IMAGE_PROGRESS.is_cancelled", return_value=False
        ):
            with self.assertRaises(RuntimeError):
                engine._run_subprocess(
                    args=["/tmp/sd"],
                    config=_make_config(),
                    output_path=Path("/tmp/never.png"),
                )
        kwargs = mock_popen.call_args.kwargs
        self.assertEqual(kwargs.get("encoding"), "utf-8")
        self.assertEqual(kwargs.get("errors"), "replace")

    def test_run_subprocess_kills_child_on_unexpected_error(self):
        engine = SdCppImageEngine()
        mock_proc = MagicMock()
        mock_proc.stdout = iter(["[INFO] step 1/4\n"])
        mock_proc.poll.return_value = None
        with _local_popen("backend_service.sdcpp_image_runtime",
            return_value=mock_proc,
        ), patch(
            "backend_service.progress.IMAGE_PROGRESS.set_step", side_effect=ValueError("boom")
        ), patch(
            "backend_service.progress.IMAGE_PROGRESS.is_cancelled", return_value=False
        ):
            with self.assertRaises(ValueError):
                engine._run_subprocess(
                    args=["/tmp/sd"],
                    config=_make_config(),
                    output_path=Path("/tmp/never.png"),
                )
        mock_proc.kill.assert_called_once()

    def test_run_subprocess_terminates_on_cancel(self):
        engine = SdCppImageEngine()
        config = _make_config()

        class _FakeStdout:
            def __iter__(self):
                return iter(["[INFO] step 1/4\n"])

        mock_proc = MagicMock(pid=2**31 - 1)  # no such program, so it has no children
        mock_proc.poll.return_value = None  # still running when Cancel comes
        mock_proc.stdout = _FakeStdout()
        mock_proc.wait.return_value = 0
        with _local_popen("backend_service.sdcpp_image_runtime",
            return_value=mock_proc,
        ), patch("backend_service.progress.IMAGE_PROGRESS.set_step"), \
             patch(
                 "backend_service.progress.IMAGE_PROGRESS.is_cancelled",
                 return_value=True,
             ):
            with self.assertRaises(RuntimeError) as ctx:
                engine._run_subprocess(
                    args=["/tmp/sd"],
                    config=config,
                    output_path=Path("/tmp/cancelled.png"),
                )
        self.assertIn("cancelled", str(ctx.exception).lower())
        mock_proc.terminate.assert_called()

    def test_generate_happy_path_returns_generated_image(self):
        engine = SdCppImageEngine()
        config = _make_config()

        class _FakeStdout:
            def __iter__(self):
                return iter(["[INFO] step 1/4\n", "[INFO] step 4/4\n"])

        captured: dict[str, Any] = {}

        def _popen_factory(args, **kwargs):
            captured["args"] = args
            output = Path(args[args.index("-o") + 1])
            output.write_bytes(b"deadbeef-png-bytes")
            mock_proc = MagicMock()
            mock_proc.stdout = _FakeStdout()
            mock_proc.wait.return_value = 0
            return mock_proc

        with patch(
            "backend_service.sdcpp_image_runtime._resolve_sd_binary",
            return_value=Path("/tmp/sd"),
        ), patch(
            "backend_service.sdcpp_image_runtime.SdCppImageEngine._resolve_gguf_path",
            return_value="/tmp/flux.gguf",
        ), _local_popen("backend_service.sdcpp_image_runtime",
            side_effect=_popen_factory,
        ), patch("backend_service.progress.IMAGE_PROGRESS.set_step"), \
             patch("backend_service.progress.IMAGE_PROGRESS.is_cancelled", return_value=False):
            results = engine.generate(config)

        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertIsInstance(result, GeneratedImage)
        self.assertEqual(result.bytes, b"deadbeef-png-bytes")
        self.assertEqual(result.extension, "png")
        self.assertEqual(result.mimeType, "image/png")
        self.assertEqual(result.runtimeLabel, "stable-diffusion.cpp")
        self.assertIsNotNone(result.runtimeNote)
        self.assertIn("/tmp/flux.gguf", captured["args"])
        self.assertIn("a corgi astronaut on the moon", captured["args"])

    def test_generate_batch_produces_one_image_per_seed(self):
        engine = SdCppImageEngine()
        config = _make_config(batch=3)

        seen_seeds: list[int] = []

        class _FakeStdout:
            def __iter__(self):
                return iter(["[INFO] step 1/4\n"])

        def _popen_factory(args, **kwargs):
            seen_seeds.append(int(args[args.index("--seed") + 1]))
            output = Path(args[args.index("-o") + 1])
            output.write_bytes(b"img")
            mock_proc = MagicMock()
            mock_proc.stdout = _FakeStdout()
            mock_proc.wait.return_value = 0
            return mock_proc

        with patch(
            "backend_service.sdcpp_image_runtime._resolve_sd_binary",
            return_value=Path("/tmp/sd"),
        ), patch(
            "backend_service.sdcpp_image_runtime.SdCppImageEngine._resolve_gguf_path",
            return_value="/tmp/flux.gguf",
        ), _local_popen("backend_service.sdcpp_image_runtime",
            side_effect=_popen_factory,
        ), patch("backend_service.progress.IMAGE_PROGRESS.set_step"), \
             patch("backend_service.progress.IMAGE_PROGRESS.is_cancelled", return_value=False):
            results = engine.generate(config)

        self.assertEqual(len(results), 3)
        # Each batch index should advance the seed by 1.
        self.assertEqual(seen_seeds, [7, 8, 9])
        # Outputs carry the matching seeds.
        self.assertEqual([r.seed for r in results], [7, 8, 9])


class ImageRuntimeManagerSdCppDispatchTests(unittest.TestCase):
    """Manager routes ``runtime="sdcpp"`` to the engine and falls back
    to diffusers on probe failure or runtime error."""

    def test_manager_has_sdcpp_engine_field(self):
        from backend_service.image_runtime import ImageRuntimeManager
        manager = ImageRuntimeManager()
        self.assertIsNotNone(manager._sdcpp)
        self.assertEqual(manager._sdcpp.runtime_label, "stable-diffusion.cpp")

    def test_manager_falls_back_to_diffusers_when_sdcpp_unavailable(self):
        from backend_service.image_runtime import ImageRuntimeManager
        manager = ImageRuntimeManager()
        config = _make_config()

        # sd.cpp binary missing → probe returns available=False → manager
        # should fall through to diffusers (which we stub to also fail
        # cleanly so we can assert the dispatch path).
        sdcpp_probe = MagicMock(return_value={
            "available": False,
            "reason": "stable-diffusion.cpp binary not staged.",
        })
        manager._sdcpp.probe = sdcpp_probe  # type: ignore[method-assign]
        sdcpp_generate = MagicMock(side_effect=AssertionError("must not be called"))
        manager._sdcpp.generate = sdcpp_generate  # type: ignore[method-assign]

        # Stub diffusers.probe to look ready, then have generate raise:
        # the diffusers error reaches the caller (no placeholder picture,
        # D0166), which shows the sd.cpp branch handed off to diffusers
        # without invoking its own ``generate``.
        from backend_service.image_runtime import ImageRuntimeStatus
        diffusers_status = ImageRuntimeStatus(
            activeEngine="diffusers",
            realGenerationAvailable=True,
            device="mps",
            pythonExecutable=None,
            missingDependencies=[],
            loadedModelRepo=None,
            message="diffusers ready",
        )
        manager._diffusers.probe = MagicMock(return_value=diffusers_status)  # type: ignore[method-assign]
        manager._diffusers.generate = MagicMock(side_effect=RuntimeError("stubbed"))  # type: ignore[method-assign]

        with self.assertRaisesRegex(RuntimeError, "stubbed"):
            manager.generate(config)
        sdcpp_probe.assert_called()
        sdcpp_generate.assert_not_called()
        manager._diffusers.generate.assert_called_once()

    def test_manager_uses_sdcpp_when_probe_ready(self):
        from backend_service.image_runtime import ImageRuntimeManager
        manager = ImageRuntimeManager()
        config = _make_config()

        manager._sdcpp.probe = MagicMock(return_value={  # type: ignore[method-assign]
            "available": True,
            "reason": None,
            "binary": "/tmp/sd",
            "device": "mps",
        })
        sample_image = GeneratedImage(
            seed=42, bytes=b"sd-png-bytes", extension="png",
            mimeType="image/png", durationSeconds=4.5,
            runtimeLabel="stable-diffusion.cpp",
        )
        manager._sdcpp.generate = MagicMock(return_value=[sample_image])  # type: ignore[method-assign]

        # Stub diffusers probe so the manager can build the status dict.
        from backend_service.image_runtime import ImageRuntimeStatus
        manager._diffusers.probe = MagicMock(return_value=ImageRuntimeStatus(  # type: ignore[method-assign]
            activeEngine="diffusers",
            realGenerationAvailable=True,
            device="mps",
            pythonExecutable=None,
            missingDependencies=[],
            loadedModelRepo=None,
            message="diffusers ready",
        ))

        images, status = manager.generate(config)
        self.assertEqual(images, [sample_image])
        self.assertEqual(status["activeEngine"], "sd.cpp")


class SdCppImageCatalogTests(unittest.TestCase):
    """Catalog must carry ``engine="sdcpp"`` + ``ggufRepo`` + ``ggufFile``
    on the variants that route to this engine."""

    def test_catalog_has_sdcpp_variants(self):
        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
        sdcpp_variants = [
            v for f in IMAGE_MODEL_FAMILIES for v in f.get("variants", [])
            if v.get("engine") == "sdcpp"
        ]
        self.assertGreaterEqual(len(sdcpp_variants), 2)
        for variant in sdcpp_variants:
            self.assertIn(variant.get("repo"), supported_repos())
            self.assertTrue(variant.get("ggufRepo"))
            self.assertTrue(variant.get("ggufFile"))


if __name__ == "__main__":
    unittest.main()


class QwenImage21CatalogTests(unittest.TestCase):
    """The Qwen-Image-2.1 variant is a GGUF repo, not a diffusers snapshot."""

    def _variant(self):
        from backend_service.catalog import IMAGE_MODEL_FAMILIES

        return next(
            v for f in IMAGE_MODEL_FAMILIES for v in f["variants"]
            if v["id"] == "leejet/Qwen-Image-2.1-GGUF-q4k"
        )

    def test_variant_routes_to_sdcpp_with_its_companion_files(self):
        variant = self._variant()
        self.assertEqual(variant["engine"], "sdcpp")
        self.assertIn(variant["repo"], _SUPPORTED_REPOS)
        self.assertEqual(set(variant["sdcppAux"]), {"--vae", "--llm"})

    def test_download_fetches_only_the_gguf_file(self):
        from backend_service.helpers.images import _image_repo_allow_patterns

        patterns = _image_repo_allow_patterns("leejet/Qwen-Image-2.1-GGUF")
        self.assertIn("qwen_image_2.1-Q4_K.gguf", patterns)
        self.assertNotIn("transformer/**", patterns)

    def test_installed_means_the_gguf_file_is_on_disk(self):
        import tempfile

        from backend_service.helpers import image_validation as iv

        variant = self._variant()
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(iv, "_hf_repo_snapshot_dir", return_value=Path(tmp)):
                self.assertFalse(iv._image_variant_available_locally(variant, []))
                self.assertIsNotNone(iv._image_download_validation_error(variant["repo"]))
                (Path(tmp) / variant["ggufFile"]).write_bytes(b"gguf")
                self.assertTrue(iv._image_variant_available_locally(variant, []))
                self.assertIsNone(iv._image_download_validation_error(variant["repo"]))


class Flux1GuidanceTests(unittest.TestCase):
    """FLUX.1 gets its guidance through ``--guidance``; CFG stays off."""

    def _args(self, repo: str) -> list[str]:
        return SdCppImageEngine()._build_cli_args(
            binary=Path("/tmp/sd"),
            config=_make_config(repo, gguf_repo=repo, gguf_file="flux1-dev-q4_k.gguf"),
            model_path="/tmp/flux.gguf",
            output_path=Path("/tmp/out.png"),
            seed=1,
        )

    def test_flux_guidance_is_the_distilled_guidance_not_cfg(self):
        args = self._args("leejet/FLUX.1-dev-gguf")
        self.assertEqual(args[args.index("--cfg-scale") + 1], "1")
        self.assertEqual(args[args.index("--guidance") + 1], "3.5")

    def test_other_models_keep_their_cfg_scale(self):
        args = self._args("leejet/Qwen-Image-2.1-GGUF")
        self.assertEqual(args[args.index("--cfg-scale") + 1], "3.5")
        self.assertNotIn("--guidance", args)


class Flux1SdcppCatalogTests(unittest.TestCase):
    """The FLUX.1 sd.cpp variants are GGUF repos with their companion files."""

    IDS = ("leejet/FLUX.1-schnell-gguf-q4k", "leejet/FLUX.1-dev-gguf-q4k")

    def _variants(self):
        from backend_service.catalog import IMAGE_MODEL_FAMILIES

        found = {
            v["id"]: v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if v["id"] in self.IDS
        }
        self.assertEqual(set(found), set(self.IDS))
        return found

    def test_variants_are_gguf_repos_that_the_engine_accepts(self):
        for variant in self._variants().values():
            self.assertEqual(variant["engine"], "sdcpp")
            self.assertEqual(variant["repo"], variant["ggufRepo"])
            self.assertIn(variant["repo"], _SUPPORTED_REPOS)
            self.assertTrue(variant["ggufFile"].endswith(".gguf"))

    def test_variants_carry_the_three_companion_files(self):
        for variant in self._variants().values():
            self.assertEqual(set(variant["sdcppAux"]), {"--vae", "--clip_l", "--t5xxl"})

    def test_a_failed_run_is_an_error_not_a_diffusers_fallback(self):
        from backend_service.image_runtime import _NO_DIFFUSERS_PIPELINE

        for variant in self._variants().values():
            self.assertIn(variant["repo"], _NO_DIFFUSERS_PIPELINE)

    def test_download_fetches_only_the_gguf_file(self):
        from backend_service.helpers.images import _image_repo_allow_patterns

        for variant in self._variants().values():
            patterns = _image_repo_allow_patterns(variant["repo"])
            self.assertIn(variant["ggufFile"], patterns)
            self.assertNotIn("transformer/**", patterns)

    def test_no_catalog_row_still_names_a_quant_the_hub_does_not_have(self):
        # city96 publishes Q4_K_S (not Q4_K_M) for FLUX.1 and lower-case "14b"
        # Wan file names; these rows 404ed on download before.
        from backend_service.catalog import IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES

        names = {
            v["ggufFile"]
            for families in (IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES)
            for f in families
            for v in f["variants"]
            if v.get("ggufFile")
        }
        for dead in (
            "flux1-schnell-Q4_K_M.gguf",
            "flux1-dev-Q4_K_M.gguf",
            "wan2.1-t2v-14B-Q4_K_M.gguf",
            "wan2.1-t2v-14B-Q6_K.gguf",
            "wan2.1-t2v-14B-Q8_0.gguf",
        ):
            self.assertNotIn(dead, names)


class Flux1GuidanceDefaultsTests(unittest.TestCase):
    """The FLUX.1 guidance default is the distilled guidance, not a CFG scale."""

    def _variant(self, variant_id: str):
        from backend_service.catalog import IMAGE_MODEL_FAMILIES

        return next(v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if v["id"] == variant_id)

    def test_dev_defaults_to_the_recommended_guidance_and_steps(self):
        variant = self._variant("leejet/FLUX.1-dev-gguf-q4k")
        self.assertEqual(variant["cfgOverride"], 3.5)
        self.assertEqual(variant["defaultSteps"], 50)

    def test_schnell_takes_no_guidance_and_four_steps(self):
        variant = self._variant("leejet/FLUX.1-schnell-gguf-q4k")
        self.assertEqual(variant["cfgOverride"], 1.0)  # no guidance: 1 is what runs (sd.cpp's cfg-scale 1)
        self.assertEqual(variant["defaultSteps"], 4)


def tearDownModule():
    # Some tests drive the sd.cpp output parser directly; its ``set_phase``
    # calls start a progress run that only ``generate`` would finish, which
    # left IMAGE_PROGRESS "active" and made later video-route tests refuse
    # with "An image generation is still running".
    from backend_service.progress import IMAGE_PROGRESS

    IMAGE_PROGRESS.finish()


class MissingBinaryMessageTests(unittest.TestCase):
    """What to do about it on this computer, in words that survive the Storyboard scrubber (FU-612, D0297)."""

    def test_says_to_press_install_or_why_not_and_names_the_script(self) -> None:
        from backend_service import sdcpp_release as release
        from backend_service.sdcpp_image_runtime import missing_binary_message
        from backend_service.storyboard.media import scrub

        script = "build-sdcpp.ps1" if os.name == "nt" else "build-sdcpp.sh"
        for host in (release.Host("darwin", "arm64", macos=(26, 0)), release.Host("win32", "amd64", vulkan=True)):
            with self.subTest(host=host), patch.object(release, "read_host", return_value=host):
                text = missing_binary_message()
                self.assertIn("Press Install", text)
                self.assertNotIn(script, text)
                self.assertEqual(scrub(text), text)
        for host in (release.Host("darwin", "arm64", macos=(15, 7)), release.Host("win32", "amd64"), release.Host("linux", "x86_64", glibc=(2, 35)),
                     release.Host("linux", "aarch64"), release.Host("darwin", "x86_64"), release.Host("win32", "arm64")):
            with self.subTest(host=host), patch.object(release, "read_host", return_value=host):
                text = missing_binary_message()
                self.assertNotIn("Press Install", text)
                self.assertIn(release.REASONS[release.choose(host)[1]], text)
                self.assertIn(script, text)
                self.assertIn("CHAOSENGINE_SDCPP_BIN", text)
                self.assertEqual(scrub(text), text)


class SdCppReferenceImageTests(unittest.TestCase):
    """B1309: reference pictures reach FLUX 3 Klein on stable-diffusion.cpp as ``-r`` arguments."""

    _REPO = "leejet/flux-3-image-klein-GGUF"

    def setUp(self) -> None:
        import tempfile

        from PIL import Image

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pngs = []
        for index in range(5):
            path = Path(self.tmp.name) / f"ref{index}.png"
            Image.new("RGB", (32, 32), "red").save(path)
            self.pngs.append(str(path))

    def _config(self, refs, repo=_REPO):
        return dataclasses.replace(
            _make_config(repo, gguf_repo=repo, gguf_file="flux3-image-klein-Q8_0.gguf"),
            referenceImagePaths=refs,
            sdcppArgs=["--sampling-method", "euler", "--fa"],
        )

    def _args(self, config):
        return SdCppImageEngine()._build_cli_args(
            binary=Path("/tmp/sd"), config=config, model_path="/tmp/m.gguf",
            output_path=Path("/tmp/x.png"), seed=1, aux_paths={"--vae": "/cache/ae.safetensors"},
        )

    def test_limit_table(self):
        from backend_service.sdcpp_image_runtime import reference_image_limit

        self.assertEqual(reference_image_limit(self._REPO), 4)
        self.assertEqual(reference_image_limit("leejet/Qwen-Image-2.1-GGUF"), 0)
        self.assertEqual(reference_image_limit("leejet/FLUX.1-dev-gguf"), 0)

    def test_each_reference_becomes_one_r_argument_in_order(self):
        args = self._args(self._config(self.pngs[:4]))
        pairs = [args[i + 1] for i, a in enumerate(args) if a == "-r"]
        self.assertEqual(pairs, [str(Path(p).resolve()) for p in self.pngs[:4]])
        # The existing flags stay: metadata off, companions, and the catalogue's extra arguments last.
        self.assertEqual(args.count("--disable-image-metadata"), 1)
        self.assertEqual(args[args.index("--vae") + 1], "/cache/ae.safetensors")
        self.assertEqual(args[-3:], ["--sampling-method", "euler", "--fa"])
        # Flags the pinned build removed must never come back.
        self.assertNotIn("--ref-image-args", args)
        self.assertNotIn("--increase-ref-index", args)

    def test_no_reference_no_r(self):
        self.assertNotIn("-r", self._args(self._config(None)))
        self.assertNotIn("-r", self._args(self._config([])))

    def test_refuses_more_than_four(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._args(self._config(self.pngs))
        self.assertIn("takes 4 reference images", str(ctx.exception))

    def test_refuses_on_a_model_without_reference_support(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._args(self._config(self.pngs[:1], repo="leejet/FLUX.1-dev-gguf"))
        self.assertIn("cannot take a reference image", str(ctx.exception))

    def test_a_missing_or_non_image_file_is_refused_before_sd_runs(self):
        from backend_service.helpers.media_input import InputImageError

        note = Path(self.tmp.name) / "note.txt"
        note.write_text("x")
        for raw in (str(Path(self.tmp.name) / "missing.png"), str(note)):
            with self.assertRaises(InputImageError, msg=raw):
                self._args(self._config([raw]))

    def test_manager_does_not_fall_back_to_another_engine_with_references(self):
        from backend_service.image_runtime import ImageRuntimeManager

        manager = ImageRuntimeManager()
        manager._sdcpp.probe = MagicMock(return_value={"available": False, "reason": "no sd"})  # type: ignore[method-assign]
        manager._diffusers.generate = MagicMock(side_effect=AssertionError("must not be called"))  # type: ignore[method-assign]
        # A repo with a diffusers pipeline, so only the reference pictures stop the fallback.
        config = dataclasses.replace(_make_config(), referenceImagePaths=self.pngs[:1])
        with self.assertRaises(RuntimeError):
            manager.generate(config)
        manager._diffusers.generate.assert_not_called()

    def test_catalogue_row_advertises_four_references(self):
        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
        from backend_service.helpers.images import _image_variant_inputs

        row = next(v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if v["id"] == "leejet/flux-3-image-klein-GGUF-q8")
        self.assertEqual(_image_variant_inputs(row)["maxReferenceImages"], 4)
        other = next(v for f in IMAGE_MODEL_FAMILIES for v in f["variants"]
                     if v.get("engine") == "sdcpp" and v["repo"] != self._REPO)
        self.assertEqual(_image_variant_inputs(other)["maxReferenceImages"], 0)
