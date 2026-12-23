"""Tests for FU-025: mlx-video Wan2.1/2.2 convert wrapper.

Covers the helper plumbing — ``slug_for`` / ``output_dir_for`` /
``is_supported_raw_repo`` / ``status_for`` / ``list_converted`` — and the
command the installer starts. The process itself is a stand-in, so the
suite runs without mlx-video installed and without raw Wan weights on disk
(Wan2.1 1.3B is ~3 GB; A14B is ~67 GB — not test fixtures).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from backend_service import mlx_video_wan_convert as wan_convert
from backend_service import mlx_video_wan_installer
from backend_service.mlx_video_wan_convert import (
    SUPPORTED_RAW_REPOS,
    WanConvertStatus,
    is_mlx_video_available,
    is_supported_raw_repo,
    list_converted,
    output_dir_for,
    slug_for,
    status_for,
)


class SlugTests(unittest.TestCase):
    def test_slug_replaces_slash_with_double_underscore(self):
        self.assertEqual(slug_for("Wan-AI/Wan2.1-T2V-1.3B"), "Wan-AI__Wan2.1-T2V-1.3B")

    def test_slug_round_trips_via_name_to_repo(self):
        for repo in SUPPORTED_RAW_REPOS:
            slug = slug_for(repo)
            self.assertNotIn("/", slug)
            # Reverse: split on first __ recovers the repo.
            self.assertEqual(slug.replace("__", "/", 1), repo)

    def test_output_dir_under_convert_root(self):
        path = output_dir_for("Wan-AI/Wan2.2-TI2V-5B")
        self.assertEqual(path.name, "Wan-AI__Wan2.2-TI2V-5B")
        self.assertEqual(path.parent.name, "mlx-video-wan")


class IsSupportedRawRepoTests(unittest.TestCase):
    def test_recognises_known_wan_repos(self):
        self.assertTrue(is_supported_raw_repo("Wan-AI/Wan2.1-T2V-1.3B"))
        self.assertTrue(is_supported_raw_repo("Wan-AI/Wan2.2-T2V-A14B"))
        self.assertTrue(is_supported_raw_repo("Wan-AI/Wan2.2-I2V-A14B"))

    def test_rejects_diffusers_mirrors(self):
        # The -Diffusers mirrors go through the diffusers path; the
        # upstream convert script cannot handle their layout.
        self.assertFalse(is_supported_raw_repo("Wan-AI/Wan2.1-T2V-1.3B-Diffusers"))
        self.assertFalse(is_supported_raw_repo("Wan-AI/Wan2.2-TI2V-5B-Diffusers"))

    def test_rejects_other_video_models(self):
        self.assertFalse(is_supported_raw_repo("Lightricks/LTX-Video"))
        self.assertFalse(is_supported_raw_repo("genmo/mochi-1-preview"))
        self.assertFalse(is_supported_raw_repo("THUDM/CogVideoX-2b"))
        self.assertFalse(is_supported_raw_repo(None))
        self.assertFalse(is_supported_raw_repo(""))


class StatusForTests(unittest.TestCase):
    def setUp(self):
        # Redirect CONVERT_ROOT to a tempdir for each test.
        import tempfile
        self.tmpdir = tempfile.mkdtemp(prefix="chaosengine-wan-test-")
        self._orig_root = wan_convert.CONVERT_ROOT
        wan_convert.CONVERT_ROOT = Path(self.tmpdir)

    def tearDown(self):
        wan_convert.CONVERT_ROOT = self._orig_root
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_status_when_output_dir_missing(self):
        status = status_for("Wan-AI/Wan2.1-T2V-1.3B")
        self.assertFalse(status.converted)
        self.assertFalse(status.hasTransformer)
        self.assertFalse(status.hasVae)
        self.assertIn("does not exist", status.note)

    def test_status_when_only_dir_exists(self):
        out = output_dir_for("Wan-AI/Wan2.1-T2V-1.3B")
        out.mkdir(parents=True)
        status = status_for("Wan-AI/Wan2.1-T2V-1.3B")
        self.assertFalse(status.converted)
        self.assertIn("conversion incomplete", status.note)

    def test_status_when_wan21_single_transformer_present(self):
        out = output_dir_for("Wan-AI/Wan2.1-T2V-1.3B")
        out.mkdir(parents=True)
        (out / "transformer-00001-of-00001.safetensors").write_bytes(b"fake")
        (out / "Wan2.1_VAE.safetensors").write_bytes(b"fake")
        (out / "models_t5_umt5-xxl-enc-bf16.safetensors").write_bytes(b"fake")
        status = status_for("Wan-AI/Wan2.1-T2V-1.3B")
        self.assertTrue(status.converted)
        self.assertTrue(status.hasTransformer)
        self.assertFalse(status.hasMoeExperts)
        self.assertTrue(status.hasVae)
        self.assertTrue(status.hasTextEncoder)

    def test_status_recognises_mlx_video_upstream_layout(self):
        """Live mlx-video upstream layout (verified 2026-05-04 against
        Wan-AI/Wan2.1-T2V-1.3B): root-level ``model.safetensors`` for the
        transformer, ``t5_encoder.safetensors`` for the text encoder,
        ``vae.safetensors`` for the VAE, plus ``config.json``."""
        out = output_dir_for("Wan-AI/Wan2.1-T2V-1.3B")
        out.mkdir(parents=True)
        (out / "model.safetensors").write_bytes(b"fake")
        (out / "vae.safetensors").write_bytes(b"fake")
        (out / "t5_encoder.safetensors").write_bytes(b"fake")
        (out / "config.json").write_text("{}")
        status = status_for("Wan-AI/Wan2.1-T2V-1.3B")
        self.assertTrue(status.converted)
        self.assertTrue(status.hasTransformer)
        self.assertTrue(status.hasVae)
        self.assertTrue(status.hasTextEncoder)

    def test_status_when_wan22_moe_experts_present(self):
        out = output_dir_for("Wan-AI/Wan2.2-T2V-A14B")
        out.mkdir(parents=True)
        (out / "high_noise_model").mkdir()
        (out / "low_noise_model").mkdir()
        (out / "vae.safetensors").write_bytes(b"fake")
        status = status_for("Wan-AI/Wan2.2-T2V-A14B")
        self.assertTrue(status.converted)
        self.assertTrue(status.hasMoeExperts)
        self.assertTrue(status.hasTransformer)  # MoE counts as transformer present
        self.assertTrue(status.hasVae)

    def test_status_returns_dict_via_to_dict(self):
        status = status_for("Wan-AI/Wan2.1-T2V-1.3B")
        d = status.to_dict()
        self.assertEqual(d["repo"], "Wan-AI/Wan2.1-T2V-1.3B")
        self.assertIn("converted", d)
        self.assertIn("outputDir", d)


class ListConvertedTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.mkdtemp(prefix="chaosengine-wan-list-test-")
        self._orig_root = wan_convert.CONVERT_ROOT
        wan_convert.CONVERT_ROOT = Path(self.tmpdir)

    def tearDown(self):
        wan_convert.CONVERT_ROOT = self._orig_root
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_returns_empty_when_root_missing(self):
        wan_convert.CONVERT_ROOT = Path(self.tmpdir) / "nonexistent"
        self.assertEqual(list_converted(), [])

    def test_returns_only_converted_supported_repos(self):
        # Set up two slugs: one fully converted (Wan2.1), one partial.
        full = output_dir_for("Wan-AI/Wan2.1-T2V-1.3B")
        full.mkdir(parents=True)
        (full / "transformer.safetensors").write_bytes(b"x")
        (full / "Wan2.1_VAE.safetensors").write_bytes(b"x")

        partial = output_dir_for("Wan-AI/Wan2.2-TI2V-5B")
        partial.mkdir(parents=True)
        # Missing VAE → not converted

        # Also a stray dir that isn't a known repo slug.
        (Path(wan_convert.CONVERT_ROOT) / "Some-Other__Repo").mkdir()

        results = list_converted()
        repos = [s.repo for s in results]
        self.assertIn("Wan-AI/Wan2.1-T2V-1.3B", repos)
        self.assertNotIn("Wan-AI/Wan2.2-TI2V-5B", repos)
        # Stray dir filtered out (not in SUPPORTED_RAW_REPOS).
        self.assertEqual(len(results), 1)


class ConvertCommandTests(unittest.TestCase):
    """What the installer asks of the upstream convert module."""

    def _args(self, **options) -> list[str]:
        repo = "Wan-AI/Wan2.1-T2V-1.3B"
        given = {"dtype": "bfloat16", "quantize": False, "bits": 4, "group_size": 64, **options}
        process = MagicMock(stdout=iter(["ok\n"]))
        process.wait.return_value = 0
        with tempfile.TemporaryDirectory(prefix="chaosengine-wan-run-test-") as tmp, \
                patch.object(wan_convert, "CONVERT_ROOT", Path(tmp)), \
                patch("backend_service.mlx_video_wan_installer.subprocess.Popen", return_value=process) as popen:
            mlx_video_wan_installer._run_convert(
                Path(tmp) / "raw-wan-21", repo, timeout_seconds=10, python_executable="python", logger=lambda line: None,
                **given,
            )
            self.assertIn(str(output_dir_for(repo)), popen.call_args.args[0])
        return popen.call_args.args[0]

    def test_the_convert_module_gets_the_folders_and_the_precision(self):
        args = self._args()
        self.assertEqual(args[1:3], ["-m", "mlx_video.models.wan_2.convert"])
        self.assertIn("--checkpoint-dir", args)
        self.assertIn("--output-dir", args)
        self.assertEqual(args[args.index("--dtype") + 1], "bfloat16")
        self.assertNotIn("--quantize", args)

    def test_quantize_flags_threaded_through(self):
        args = self._args(quantize=True, bits=4, group_size=64)
        self.assertIn("--quantize", args)
        self.assertEqual(args[args.index("--bits") + 1], "4")
        self.assertEqual(args[args.index("--group-size") + 1], "64")


class ConvertRootEnvOverrideTests(unittest.TestCase):
    def test_env_var_overrides_default_root(self):
        # Force a re-import so the module-level CONVERT_ROOT picks up the
        # env override at module-load time (per the implementation).
        import importlib
        import os as _os

        original = _os.environ.get("CHAOSENGINE_MLX_VIDEO_WAN_DIR")
        # Build a tempdir-style path so Windows sees ``C:\Users\...\Temp\...``
        # and POSIX sees ``/tmp/...`` — the implementation does
        # ``Path(env)`` then ``str(...)`` for the snapshot, which would
        # otherwise diverge on Windows (backslash) vs the hardcoded
        # forward-slash literal.
        override = str(Path(tempfile.gettempdir()) / "chaosengine-wan-override-test")
        _os.environ["CHAOSENGINE_MLX_VIDEO_WAN_DIR"] = override
        try:
            from backend_service import mlx_video_wan_convert as mod
            importlib.reload(mod)
            self.assertEqual(
                str(mod.CONVERT_ROOT),
                override,
            )
        finally:
            if original is None:
                _os.environ.pop("CHAOSENGINE_MLX_VIDEO_WAN_DIR", None)
            else:
                _os.environ["CHAOSENGINE_MLX_VIDEO_WAN_DIR"] = original
            from backend_service import mlx_video_wan_convert as mod_reset
            importlib.reload(mod_reset)


if __name__ == "__main__":
    unittest.main()
