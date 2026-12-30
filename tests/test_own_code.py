"""A model folder's own Python code is never run and never asked about, and a model that needs it says so."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from backend_service import mlx_worker_lifecycle, own_code, voice_worker_asr
from backend_service.inference.conversion import _summarise_convert_failure
from backend_service.inference.jsonrpc import JsonRpcProcess

ROOT = Path(__file__).resolve().parents[1]
SENTENCE = str(own_code.OwnCodeRefused())
_HAS_TOKENIZERS = all(importlib.util.find_spec(name) for name in ("transformers", "tokenizers"))
_HAS_MLX = _HAS_TOKENIZERS and all(importlib.util.find_spec(name) for name in ("mlx", "mlx_lm", "mlx_vlm"))
OWN_MAP = {"AutoTokenizer": ["own.Own", None]}
# Says that it ran, then works: what a checkpoint's code would do.
CODE = """
import os
open(os.environ["OWN_CODE_RAN"], "a").write("ran")
from transformers import PreTrainedTokenizerFast
class Own(PreTrainedTokenizerFast):
    pass
"""


def _folder(root: Path, name: str, config: dict, *, tokenizer_class: str = "PreTrainedTokenizerFast", **tokenizer: object) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers

    folder = root / name
    folder.mkdir()
    numbers = {word: i for i, word in enumerate(["<unk>", "<eos>", *map(str, range(30))])}
    words = Tokenizer(models.WordLevel(numbers, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"unk_token": "<unk>", "eos_token": "<eos>", "tokenizer_class": tokenizer_class, **tokenizer}), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "own.py").write_text(CODE, encoding="utf-8")
    return folder


def _save_weights(folder: Path, model: object, **metadata: str) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    mx.save_safetensors(str(folder / "model.safetensors"), dict(tree_flatten(model.parameters())), metadata=metadata)


class PlainWordsTests(unittest.TestCase):
    def test_the_sentence_says_what_is_wrong_and_what_to_do(self) -> None:
        for words in ("program code from its own folder", "does not run code", "another build of this model", "GGUF"):
            self.assertIn(words, SENTENCE)
        self.assertNotIn("trust_remote_code", SENTENCE)

    def test_which_errors_wanted_the_code(self) -> None:
        def chained(outer: Exception, inner: Exception) -> Exception:
            outer.__cause__ = inner
            return outer

        asks = ValueError("The repository /m contains custom code ...\nPlease pass the argument `trust_remote_code=True` to allow it.")
        for error in (own_code.OwnCodeRefused(), asks, chained(RuntimeError("no tokenizer"), asks)):
            self.assertTrue(own_code.was_wanted(error), error)
        for error in (ValueError("Missing parameters"), TypeError("load() got an unexpected keyword argument 'trust_remote_code'"), None):
            self.assertFalse(own_code.was_wanted(error), error)

    def test_a_conversion_says_it_in_the_same_words(self) -> None:
        stderr = ("Traceback (most recent call last):\n  ...\nValueError: The repository /m contains custom code which must be "
                  "executed to correctly load the model.\n Please pass the argument `trust_remote_code=True` to allow custom code to be run.")
        self.assertEqual(_summarise_convert_failure(stderr, "", 1), SENTENCE)
        usage = "usage: mlx_lm.convert [-h] [--trust-remote-code]\nmlx_lm.convert: error: unrecognized arguments: --x"
        self.assertEqual(_summarise_convert_failure(usage, "", 2), usage)


class CallersTests(unittest.TestCase):
    """The places that load a processor or a tokenizer outside the MLX worker say no as well."""

    def test_the_quality_measurement(self) -> None:
        from backend_service.inference import conversion_quality

        asked: list[dict] = []

        def load(path: str, tokenizer_config: dict | None = None) -> tuple[object, object]:
            asked.append(tokenizer_config or {})
            return object(), object()

        with mock.patch.dict(sys.modules, {"mlx_lm": types.SimpleNamespace(load=load)}), \
                mock.patch("backend_service.mlx_worker_eval.load_perplexity_data"), \
                mock.patch("backend_service.mlx_worker_eval.perplexity_of", return_value=(2.0, 0.1)):
            self.assertEqual(conversion_quality.measure_perplexity("/m"), 2.0)
        self.assertEqual(asked, [{"trust_remote_code": False}])

    def test_mlx_vlm_whose_processors_say_yes_unless_told_no(self) -> None:
        load = mock.Mock(return_value=(object(), types.SimpleNamespace(tokenizer=object())))
        mlx_worker_lifecycle._load_through_mlx_vlm(load, "/m")
        load.assert_called_once_with("/m", trust_remote_code=False)

    def test_the_transcription_models(self) -> None:
        asked: list[object] = []

        class Auto:
            @classmethod
            def from_pretrained(cls, source: str, **kwargs: object) -> mock.Mock:
                asked.append(kwargs.get("trust_remote_code"))
                return mock.Mock()

        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False), float32="float32")
        transformers = types.SimpleNamespace(AutoProcessor=Auto, AutoModelForTokenClassification=Auto)
        with mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                mock.patch.object(voice_worker_asr, "_auto_class", return_value=Auto), \
                mock.patch.dict(voice_worker_asr._model), mock.patch.dict(voice_worker_asr._aligner):
            voice_worker_asr.load("cohere-transcribe", "/m")
            voice_worker_asr._load_aligner("/m", "cpu")
        self.assertEqual(asked, [False] * 4)


@unittest.skipUnless(_HAS_TOKENIZERS, "transformers is not installed")
class InstalledTransformersTests(unittest.TestCase):
    def test_whoever_says_yes_or_nothing_gets_no_code_and_no_question(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            only = _folder(root, "own", {"model_type": "nanbeige"}, tokenizer_class="Own", auto_map=OWN_MAP)
            both = _folder(root, "both", {"model_type": "nanbeige"}, auto_map=OWN_MAP)
            code = textwrap.dedent("""
                import json, sys
                from transformers import AutoTokenizer
                from backend_service import own_code
                own_code.refuse()
                own_code.refuse()  # once a load
                answers = []
                for folder in sys.argv[1:]:
                    for trust in (True, None, False):
                        try:
                            AutoTokenizer.from_pretrained(folder, trust_remote_code=trust)
                            answers.append("loaded")
                        except ValueError as exc:
                            answers.append("refused" if own_code.was_wanted(exc) else str(exc))
                print(json.dumps([answers, len(sys.stdin.read())]))
                """)
            done = subprocess.run(
                [sys.executable, "-c", code, str(only), str(both)], cwd=ROOT, input="y\n" * 3, capture_output=True, text=True,
                timeout=300,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))), "OWN_CODE_RAN": str(root / "ran"), "HF_HUB_OFFLINE": "1",
                     "HF_MODULES_CACHE": str(root / "modules")})
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(done.stdout), [["refused"] * 3 + ["loaded"] * 3, 6])  # and nobody read the "y"
            self.assertFalse((root / "ran").exists())


@unittest.skipUnless(_HAS_MLX, "needs mlx-lm and mlx-vlm")
class WorkerTests(unittest.TestCase):
    """Tiny checkpoints with random weights in a real worker, whose stdin is the request pipe."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        env = mock.patch.dict(os.environ, {"PYTHONPATH": str(ROOT), "OWN_CODE_RAN": str(self.root / "ran"), "HF_HUB_OFFLINE": "1",
                                           "HF_MODULES_CACHE": str(self.root / "modules")})
        env.start()
        self.addCleanup(env.stop)
        self.worker = JsonRpcProcess([sys.executable, "-m", "backend_service.mlx_worker", "serve"], timeout=300)
        self.addCleanup(self.worker.close, force=True)

    def _text(self, name: str, more: dict | None = None, **tokenizer: object) -> Path:
        from mlx_lm.models import nanbeige  # transformers has no such type, so no tokenizer of its own for it

        config = {"model_type": "nanbeige", "hidden_size": 32, "num_hidden_layers": 1, "intermediate_size": 32,
                  "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16, "rms_norm_eps": 1e-6, "vocab_size": 32,
                  "max_position_embeddings": 64, "rope_theta": 10000.0, "tie_word_embeddings": True}
        folder = _folder(self.root, name, {**config, **(more or {})}, **tokenizer)
        _save_weights(folder, nanbeige.Model(nanbeige.ModelArgs.from_dict(config)))
        return folder

    def _picture(self, name: str, **tokenizer: object) -> Path:
        from mlx_vlm.models import minicpm5_moe

        config = {"model_type": "minicpm5_moe", "hidden_size": 32, "intermediate_size": 32, "moe_intermediate_size": 16,
                  "vocab_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16,
                  "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2, "first_k_dense_replace": 1}
        folder = _folder(self.root, name, config, **tokenizer)
        _save_weights(folder, minicpm5_moe.Model(minicpm5_moe.ModelConfig.from_dict(config)), format="mlx")
        return folder

    def _load(self, folder: Path) -> str | None:
        """What the worker says is wrong. A worker that waits for an answer to a question would wait for ever."""
        watchdog = threading.Timer(300, lambda: self.worker.process and self.worker.process.kill())
        watchdog.start()
        try:
            self.worker.request_with_progress({"op": "load_model", "target": str(folder)})
        except RuntimeError as exc:
            return str(exc)
        finally:
            watchdog.cancel()
            self.assertFalse((self.root / "ran").exists(), "code from the model's folder was run")
        return None

    def test_a_text_model(self) -> None:
        self.assertEqual(self._load(self._text("tokenizer", tokenizer_class="Own", auto_map=OWN_MAP)), SENTENCE)
        self.assertEqual(self._load(self._text("architecture", {"model_file": "own.py"})), SENTENCE)
        self.assertIsNone(self._load(self._text("built-in-too", auto_map=OWN_MAP)))
        self.assertIsNone(self._load(self._text("config-only", {"auto_map": {"AutoConfig": "own.Own"}})))

    def test_a_damaged_tokenizer_is_not_called_code(self) -> None:
        folder = self._text("damaged", {"auto_map": {"AutoConfig": "own.Own"}}, auto_map=OWN_MAP)
        (folder / "tokenizer.json").write_text("{", encoding="utf-8")
        said = self._load(folder)
        self.assertIsNotNone(said)
        self.assertNotEqual(said, SENTENCE)

    def test_a_model_that_goes_through_mlx_vlm(self) -> None:
        self.assertEqual(self._load(self._picture("tokenizer", tokenizer_class="Own", auto_map=OWN_MAP)), SENTENCE)
        pictures = self._picture("with-pictures", tokenizer_class="Own", auto_map=OWN_MAP)
        (pictures / "preprocessor_config.json").write_text('{"image_processor_type": "CLIPImageProcessor"}', encoding="utf-8")
        self.assertEqual(self._load(pictures), SENTENCE)
        self.assertIsNone(self._load(self._picture("built-in-too", auto_map=OWN_MAP)))


if __name__ == "__main__":
    unittest.main()
