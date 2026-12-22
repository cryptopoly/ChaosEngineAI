"""Tests for ``backend_service.helpers.model_classifier``.

Pin the keyword lists against the tracked-latest seeds in
``backend_service/catalog/image_models.py`` so newly-tracked image families
don't silently leak into the chat-oriented My Models list.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend_service.helpers.model_classifier import (
    _gguf_architecture,
    _looks_like_image_model,
    _looks_like_non_chat_model,
    _looks_like_video_model,
)


class ImageClassifierTests(unittest.TestCase):
    def test_flux_variants_are_image(self):
        for name in (
            "black-forest-labs/FLUX.1-dev",
            "black-forest-labs/FLUX.1-schnell",
            "black-forest-labs/FLUX.2-dev",
            "black-forest-labs/FLUX.2-klein-9B",
        ):
            self.assertTrue(
                _looks_like_image_model(Path("/tmp/none"), name),
                msg=f"{name} should be classified as image",
            )

    def test_tracked_latest_seeds_are_image(self):
        for name in (
            "baidu/ERNIE-Image",
            "baidu/ERNIE-Image-Turbo",
            "NucleusAI/Nucleus-Image",
            "Tongyi-MAI/Z-Image",
            "Tongyi-MAI/Z-Image-Turbo",
            "HiDream-ai/HiDream-I1-Full",
            "zai-org/GLM-Image",
            "krea/Krea-2-Turbo",
        ):
            self.assertTrue(
                _looks_like_image_model(Path("/tmp/none"), name),
                msg=f"{name} should be classified as image (tracked-latest seed)",
            )

    def test_text_llms_not_classified_as_image(self):
        for name in (
            "Qwen/Qwen3-Coder-Next",
            "mlx-community/Qwen3-0.6B-4bit",
            "google/gemma-4-9b-it",
            "MiniMaxAI/MiniMax-M2.5",
        ):
            self.assertFalse(
                _looks_like_image_model(Path("/tmp/none"), name),
                msg=f"{name} should NOT be classified as image",
            )


class MediaCatalogTests(unittest.TestCase):
    """Every repo of a media catalogue must be told from a chat model by its name (B1460).

    Iris-3B was missing here, so it was listed as a chat model and became a new chat's default.
    """

    # Chat models that also serve as a text encoder, and T5, which its config.json tells apart.
    COMPANIONS = {
        "Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        "mlx-community/gemma-3-12b-it-4bit", "google-t5/t5-base",
    }

    def _catalog_repos(self) -> set[str]:
        import importlib
        import pkgutil

        import backend_service.catalog as catalog

        repos: set[str] = set()

        def collect(value: object) -> None:
            if isinstance(value, dict):
                repo = value.get("repo")
                if isinstance(repo, str) and "/" in repo:
                    repos.add(repo)
                for item in value.values():
                    collect(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    collect(item)

        for module in pkgutil.iter_modules(catalog.__path__):
            if module.name.startswith(("image", "video", "music", "voice")):
                for value in vars(importlib.import_module(f"backend_service.catalog.{module.name}")).values():
                    collect(value)
        return repos

    def test_no_catalogue_media_repo_passes_for_a_chat_model(self):
        repos = self._catalog_repos()
        self.assertIn("speridlabs/iris-3b", repos)
        nowhere = Path("/tmp/none")
        chat = {
            repo for repo in repos - self.COMPANIONS
            if not _looks_like_video_model(repo) and not _looks_like_image_model(nowhere, repo)
            and not _looks_like_non_chat_model(
                nowhere, repo, "Transformers", "HF cache", {"architectures": ["LlamaForCausalLM"]}, True)
        }
        self.assertEqual(chat, set())

    def test_the_image_model_of_a_video_family_is_an_image_model(self):
        self.assertTrue(_looks_like_video_model("Comfy-Org/MiniMax-H3"))
        self.assertFalse(_looks_like_video_model("Comfy-Org/MiniMax-H3-Image"))
        self.assertTrue(_looks_like_image_model(Path("/tmp/none"), "Comfy-Org/MiniMax-H3-Image"))


class VideoClassifierTests(unittest.TestCase):
    def test_known_video_families(self):
        for name in (
            "Lightricks/LTX-Video",
            "prince-canuma/LTX-2-distilled",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "tencent/HunyuanVideo",
            "genmoai/Mochi-1-preview",
            "optimum-intel-internal-testing/tiny-random-ltx2.3",
        ):
            self.assertTrue(
                _looks_like_video_model(name),
                msg=f"{name} should be classified as video",
            )

    def test_qwen_image_not_video(self):
        self.assertFalse(_looks_like_video_model("Qwen/Qwen-Image"))


if __name__ == "__main__":
    unittest.main()


class SpeechModelsAreNotChatTests(unittest.TestCase):
    """B-3: speech-output checkpoints were listed as text models and picked as the smallest MLX chat model."""

    def test_speech_config_types_are_not_chat(self):
        from backend_service.helpers.model_classifier import _looks_like_non_chat_model

        configs = {
            "chatterbox-8bit": {"model_type": "chatterbox"},
            "chatterbox-turbo-8bit": {"model_type": "chatterbox_turbo"},
            "S3TokenizerV2": {"model_type": "s3_tokenizer_v2"},
            "Qwen3-TTS-12Hz-0.6B-Base-bf16": {"model_type": "qwen3_tts",
                                              "architectures": ["Qwen3TTSForConditionalGeneration"]},
        }
        for name, config in configs.items():
            with self.subTest(name=name):
                self.assertTrue(_looks_like_non_chat_model(
                    Path("/nonexistent") / name, f"mlx-community/{name}", "MLX", "Directory", config, False))

    def test_audio_repos_without_a_config_are_not_chat(self):
        from backend_service.helpers.model_classifier import _looks_like_non_chat_model

        for name in ("stabilityai/stable-audio-open-small", "facebook/audioseal"):
            with self.subTest(name=name):
                self.assertTrue(_looks_like_non_chat_model(Path("/nonexistent") / name, name, "Transformers", "HF cache", None, False))

    def test_a_damaged_gguf_does_not_stop_the_library_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            damaged = Path(tmp) / "damaged.gguf"
            damaged.write_bytes(b"GGUF" + b"\xff" * 200)
            self.assertIsNone(_gguf_architecture(damaged))

    def test_a_chat_model_stays_chat(self):
        from backend_service.helpers.model_classifier import _looks_like_non_chat_model

        config = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}
        self.assertFalse(_looks_like_non_chat_model(
            Path("/nonexistent/Qwen3-8B-4bit"), "mlx-community/Qwen3-8B-4bit", "MLX", "Directory", config, True))
