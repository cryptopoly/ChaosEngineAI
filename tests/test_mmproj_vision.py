"""Tests for the mmproj sibling resolver and visionEnabled flag flip.

The hotfix that closed the silent-image-drop bug stays in force when
no mmproj is present (vision flag stays False). When llama-server
starts with `--mmproj`, the runtime sets `visionEnabled=True` and the
capability resolver promotes `supportsVision` so the composer's image
attach button shows up again.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from backend_service.inference import _resolve_mmproj_path
from backend_service.catalog.capabilities import resolve_capabilities


class ResolveMmprojPathTests(unittest.TestCase):
    def test_returns_none_when_path_is_none(self):
        self.assertIsNone(_resolve_mmproj_path(None))

    def test_returns_none_when_path_does_not_exist(self):
        self.assertIsNone(_resolve_mmproj_path("/nonexistent/model.gguf"))

    def test_returns_none_when_no_mmproj_sibling(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            main = tmp_path / "model.gguf"
            main.write_bytes(b"\x00")
            self.assertIsNone(_resolve_mmproj_path(str(main)))

    def test_finds_mmproj_in_same_directory(self):
        # The standard HF cache layout puts the projector next to the
        # main weights — most common case.
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            main = tmp_path / "model.gguf"
            main.write_bytes(b"\x00")
            mmproj = tmp_path / "mmproj.gguf"
            mmproj.write_bytes(b"\x00")
            self.assertEqual(_resolve_mmproj_path(str(main)), str(mmproj))

    def test_finds_mmproj_with_descriptive_filename(self):
        # Some repos publish projectors with descriptive prefixes
        # (e.g. `gemma-3-27b-mmproj-Q4_K_M.gguf`). Substring match
        # picks them up regardless of the exact name.
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            main = tmp_path / "gemma-3-27b-it-qat-4bit.gguf"
            main.write_bytes(b"\x00")
            mmproj = tmp_path / "gemma-3-27b-mmproj-Q4_K_M.gguf"
            mmproj.write_bytes(b"\x00")
            self.assertEqual(_resolve_mmproj_path(str(main)), str(mmproj))

    def test_picks_largest_when_multiple_projectors_present(self):
        # Some downloads contain both a quantised and a full-precision
        # projector. The full-precision one (larger file) is the
        # better quality choice.
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            main = tmp_path / "model.gguf"
            main.write_bytes(b"\x00" * 100)
            small = tmp_path / "mmproj-Q4.gguf"
            small.write_bytes(b"\x00" * 10)
            big = tmp_path / "mmproj-f16.gguf"
            big.write_bytes(b"\x00" * 50)
            self.assertEqual(_resolve_mmproj_path(str(main)), str(big))

    def test_snapshot_subfolder_model_finds_the_root_projector(self):
        # FU-540: Inkling 2 Mini's model sits in Mainline_Support/, its mmproj at the snapshot root.
        with TemporaryDirectory() as tmp:
            snap = Path(tmp) / "models--unsloth--Inkling-2-Mini-GGUF" / "snapshots" / "rev"
            (snap / "Mainline_Support").mkdir(parents=True)
            main = snap / "Mainline_Support" / "Inkling-2-Mini-UD-Q4_K_M.gguf"
            main.write_bytes(b"\x00")
            mmproj = snap / "mmproj-F16.gguf"
            mmproj.write_bytes(b"\x00")
            self.assertEqual(_resolve_mmproj_path(str(main)), str(mmproj))
            # A subfolder outside a Hugging Face snapshot still does not look up.
            other = Path(tmp) / "org" / "repo" / "sub"
            other.mkdir(parents=True)
            (other.parent / "mmproj.gguf").write_bytes(b"\x00")
            (other / "m.gguf").write_bytes(b"\x00")
            self.assertIsNone(_resolve_mmproj_path(str(other / "m.gguf")))

    def test_does_not_cross_into_neighbouring_model_directory(self):
        # Regression: a flat layout like
        # `~/AI_Models/<org>/<repo>/file.gguf` puts unrelated models
        # as sibling directories. The resolver MUST NOT walk up and
        # pick up another model's mmproj — that crashed llama-server
        # with an n_embd mismatch (gemma-4-31B + Qwen3.6-27B mmproj).
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            gemma_dir = tmp_path / "gemma-4-31B-it-GGUF"
            gemma_dir.mkdir()
            main = gemma_dir / "gemma-4-31B-it-Q4_K_M.gguf"
            main.write_bytes(b"\x00")
            qwen_dir = tmp_path / "Qwen3.6-27B-GGUF"
            qwen_dir.mkdir()
            stray = qwen_dir / "mmproj-Qwen3.6-27B-BF16.gguf"
            stray.write_bytes(b"\x00")
            self.assertIsNone(_resolve_mmproj_path(str(main)))

    def test_does_not_descend_into_subdirectory(self):
        # Subdirs of the model's own folder are also out of scope —
        # only files directly alongside the weights count as siblings.
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            main = tmp_path / "model.gguf"
            main.write_bytes(b"\x00")
            sub = tmp_path / "projectors"
            sub.mkdir()
            (sub / "mmproj.gguf").write_bytes(b"\x00")
            self.assertIsNone(_resolve_mmproj_path(str(main)))


class VisionCapabilityFlipTests(unittest.TestCase):
    def test_supports_vision_false_when_runtime_disabled(self):
        caps = resolve_capabilities(
            "google/gemma-3-27b-it-qat-4bit",
            None,
            engine="llama.cpp",
            vision_enabled=False,
        )
        self.assertFalse(caps.supportsVision)

    def test_supports_vision_true_when_runtime_loads_mmproj(self):
        # Once the loader confirms `--mmproj` was passed,
        # `LoadedModelInfo.visionEnabled` becomes True and the
        # capability resolver promotes the typed flag — composer
        # image-attach button comes back. Use a catalog entry whose
        # capabilities list includes "vision" so the typed flag has
        # something to promote.
        caps = resolve_capabilities(
            "google/gemma-4-E4B-it",
            None,
            engine="llama.cpp",
            vision_enabled=True,
        )
        self.assertTrue(caps.supportsVision)

    def test_mlx_engine_keeps_vision_when_the_worker_loaded_mlx_vlm(self):
        # The MLX worker now reports vision_enabled for an mlx-vlm load,
        # whose generate paths carry images through to the model.
        caps = resolve_capabilities(
            "mlx-community/llava-v1.6-mistral-7b",
            None,
            engine="mlx",
            vision_enabled=True,
        )
        self.assertTrue(caps.supportsVision)



class VisionLaunchSettingTests(unittest.TestCase):
    """The Vision launch setting: llama-server gets --mmproj only when it is on (off by default)."""

    def _build(self, model: Path, vision: bool):
        from unittest import mock

        from backend_service.inference import BackendCapabilities, LlamaCppEngine

        engine = LlamaCppEngine(BackendCapabilities(
            pythonExecutable="/usr/bin/python3", mlxAvailable=False, mlxLmAvailable=False, mlxUsable=False,
            ggufAvailable=True, llamaServerPath="/usr/local/bin/llama-server",
        ))
        with (
            mock.patch("backend_service.inference._find_open_port", return_value=9999),
            mock.patch("backend_service.inference.llama_cpp_engine._llama_server_supports", return_value=True),
        ):
            command, _note, _fell_back, mmproj = engine._build_command(
                path=str(model), runtime_target=None, cache_strategy="native", cache_bits=0,
                context_tokens=32768, fit_enabled=True, is_fallback=False, vision=vision,
            )
        return engine, command, mmproj

    def test_off_passes_no_projector_but_says_one_is_there(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "Model-Q4_K_M.gguf"
            model.write_bytes(b"GGUF" + bytes(64))
            (Path(tmp) / "mmproj-Model-F16.gguf").write_bytes(b"\x00")
            engine, command, mmproj = self._build(model, vision=False)
            self.assertNotIn("--mmproj", command)
            self.assertIsNone(mmproj)
            self.assertTrue(engine.projector_available)
            engine, command, mmproj = self._build(model, vision=True)
            self.assertEqual(command[command.index("--mmproj") + 1], mmproj)
            self.assertTrue(mmproj.endswith("mmproj-Model-F16.gguf"))

    def test_on_without_a_projector_is_a_text_load(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "Model-Q4_K_M.gguf"
            model.write_bytes(b"GGUF" + bytes(64))
            engine, command, mmproj = self._build(model, vision=True)
            self.assertNotIn("--mmproj", command)
            self.assertFalse(engine.projector_available)


if __name__ == "__main__":
    unittest.main()
