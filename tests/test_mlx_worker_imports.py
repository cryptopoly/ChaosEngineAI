"""An MLX worker leaves PyTorch and scikit-learn out of ``import transformers``, and starts again when a load wanted it."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import mlx_worker_imports as imports
from backend_service.inference.jsonrpc import JsonRpcProcess

ROOT = Path(__file__).resolve().parents[1]
_HAS_ALL = all(importlib.util.find_spec(name) for name in ("mlx_lm", "transformers", "torch", "sklearn"))

# Stand-ins: transformers looks for PyTorch as the real one does, and both loaders write down what they found.
_PACKAGES = {
    "torch/__init__.py": "",
    "sklearn/__init__.py": "",
    "transformers/__init__.py": """
        from .utils.import_utils import is_sklearn_available, is_torch_available
        if is_torch_available():
            import torch
            if is_sklearn_available():
                import sklearn
        class AutoTokenizer:
            @staticmethod
            def from_pretrained(folder, trust_remote_code=None):
                import json, pathlib
                config = json.loads((pathlib.Path(folder) / "tokenizer_config.json").read_text(encoding="utf-8"))
                if config.get("tokenizer_class") is None:
                    raise ValueError("Please pass the argument `trust_remote_code=True`")
        """,
    "transformers/utils/__init__.py": "",
    "transformers/utils/import_utils.py": """
        import importlib.util
        from functools import lru_cache
        @lru_cache
        def is_torch_available():
            return importlib.util.find_spec("torch") is not None
        @lru_cache
        def is_sklearn_available():
            return importlib.util.find_spec("sklearn") is not None
        """,
    "transformers/tokenizer.py": """
        from .utils.import_utils import is_torch_available
        def make(folder):
            if (folder / "wants-torch").exists() and not is_torch_available():
                raise ImportError("This tokenizer cannot be made")
            if (folder / "broken").exists():
                raise OSError("The tokenizer file is damaged")
        """,
    "mlx/__init__.py": "",
    "mlx/core.py": """
        import sys
        __version__ = "1.2"
        def device_info():
            return {"loaded": [name for name in ("torch", "sklearn") if name in sys.modules]}
        """,
    "mlx_lm/__init__.py": """
        import os, sys
        from pathlib import Path
        import transformers.tokenizer
        from transformers.utils.import_utils import is_torch_available
        if os.environ.get("BROKEN"):
            raise ImportError("mlx_lm wants a newer mlx")
        __version__ = "3.4"
        def note(kind, folder):
            loaded = [name for name in ("torch", "sklearn") if name in sys.modules]
            with open(os.environ["LOG"], "a", encoding="utf-8") as log:
                log.write(f"{kind} {Path(folder).name}: {' '.join(loaded) or 'neither'}\\n")
        def load(folder, return_config=False):
            note("text", folder)
            if (Path(folder) / "no-weights").exists():
                raise ValueError("Missing parameters")
            transformers.tokenizer.make(Path(folder))
            if (Path(folder) / "code").exists():
                import torch
            return object(), object(), {}
        """,
    "mlx_vlm/__init__.py": """
        from types import SimpleNamespace
        from mlx_lm import note
        def load(folder, trust_remote_code=None):
            note("picture", folder)
            return object(), SimpleNamespace(tokenizer=object())
        """,
    "mlx_vlm/models/__init__.py": "",
    "mlx_vlm/models/lfm3_vl.py": "",
}


@unittest.skipUnless(sys.platform == "darwin", "PyTorch is left out on a Mac only")
class WorkerProcessTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.log = self.folder / "log"
        for name, code in _PACKAGES.items():
            path = self.folder / "packages" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(code), encoding="utf-8")
        env = mock.patch.dict(os.environ, {
            "PYTHONPATH": os.pathsep.join([str(self.folder / "packages"), str(ROOT)]), "LOG": str(self.log)})
        env.start()
        self.addCleanup(env.stop)

    def _check(self) -> tuple[int, dict]:
        done = subprocess.run([sys.executable, "-m", "backend_service.mlx_worker", "probe"], cwd=ROOT,
                              capture_output=True, text=True, timeout=120)
        return done.returncode, json.loads(done.stdout)

    def _worker(self) -> JsonRpcProcess:
        worker = JsonRpcProcess([sys.executable, "-m", "backend_service.mlx_worker", "serve"], timeout=120)
        self.addCleanup(worker.close, force=True)
        return worker

    def _load(self, worker: JsonRpcProcess, name: str, *files: str, model_type: str = "llama", **tokenizer: object) -> dict:
        model = self.folder / name
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
        (model / "tokenizer_config.json").write_text(json.dumps(tokenizer), encoding="utf-8")
        for file in files:
            (model / file).touch()
        return worker.request_with_progress({"op": "load_model", "target": str(model)})

    def _loads(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines()

    def test_the_engine_check_loads_no_pytorch_and_reports_the_same(self) -> None:
        self.assertEqual(self._check(), (0, {
            "mlxAvailable": True, "mlxLmAvailable": True, "mlxUsable": True, "mlxVersion": "1.2", "mlxLmVersion": "3.4",
            "message": None, "deviceInfo": {"loaded": []}}))

    def test_the_engine_check_still_says_why_an_import_fails(self) -> None:
        with mock.patch.dict(os.environ, {"BROKEN": "1"}):
            code, answer = self._check()
        self.assertEqual((code, answer["mlxUsable"], answer["message"]), (1, False, "mlx_lm wants a newer mlx"))

    def test_a_text_model_loads_without_pytorch(self) -> None:
        self._load(self._worker(), "plain")
        self.assertEqual(self._loads(), ["text plain: neither"])

    def test_code_that_imports_pytorch_by_itself_still_can(self) -> None:
        self._load(self._worker(), "own", "code")
        self.assertEqual(self._loads(), ["text own: neither"])  # and it did not have to start again

    def test_code_of_its_own_beside_a_built_in_tokenizer_needs_no_pytorch(self) -> None:
        self._load(self._worker(), "remote", auto_map={"AutoTokenizer": ["own.X", None]}, tokenizer_class="Qwen2Tokenizer")
        self.assertEqual(self._loads(), ["text remote: neither"])

    def test_a_refused_model_is_not_loaded_again_with_pytorch(self) -> None:
        worker = self._worker()
        self._load(worker, "plain")
        process = worker.process
        with self.assertRaisesRegex(RuntimeError, "only loads with program code from its own folder"):
            self._load(worker, "own", auto_map={"AutoTokenizer": ["own.X", None]})
        self._load(worker, "next")
        self.assertEqual(self._loads(), ["text plain: neither", "text next: neither"])
        self.assertIs(worker.process, process)

    def test_a_picture_model_keeps_pytorch_and_does_without_scikit_learn(self) -> None:
        self._load(self._worker(), "eyes", model_type="lfm3_vl")
        self.assertEqual(self._loads(), ["picture eyes: torch"])

    def test_a_picture_model_after_a_text_model_in_one_worker(self) -> None:
        worker = self._worker()
        self._load(worker, "plain")
        process = worker.process
        self._load(worker, "eyes", model_type="lfm3_vl")
        self._load(worker, "plain-again")
        self.assertEqual(self._loads(), ["text plain: neither", "picture eyes: torch", "text plain-again: torch"])
        self.assertIs(worker.process, process)
        self.assertIsNone(process.poll())

    def test_a_model_that_cannot_do_without_pytorch_is_loaded_again_with_it(self) -> None:
        worker = self._worker()
        self._load(worker, "needy", "wants-torch")
        self.assertEqual(self._loads(), ["text needy: neither", "text needy: torch"])
        self._load(worker, "next")
        self.assertEqual(self._loads()[2:], ["text next: torch"])

    def test_a_load_that_fails_with_pytorch_too_says_why_and_the_worker_goes_on(self) -> None:
        worker = self._worker()
        with self.assertRaisesRegex(RuntimeError, "The tokenizer file is damaged"):
            self._load(worker, "damaged", "broken")
        self.assertEqual(self._loads(), ["text damaged: neither", "text damaged: torch"])
        self._load(worker, "next")

    def test_a_load_that_fails_for_another_reason_is_not_repeated(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Missing parameters"):
            self._load(self._worker(), "empty", "no-weights")
        self.assertEqual(self._loads(), ["text empty: neither"])


class LeftAloneTests(unittest.TestCase):
    def test_nothing_happens_on_windows_and_linux_or_in_the_backend_itself(self) -> None:
        for platform, own_process in (("win32", True), ("linux", True), ("darwin", False)):
            with self.subTest(platform), mock.patch.object(imports, "own_process", own_process), \
                    mock.patch.object(imports, "sys", SimpleNamespace(platform=platform, modules={})) as fake:
                imports.import_transformers(torch=False)
                self.assertEqual((fake.modules, imports._torch_left_out), ({}, False))


@unittest.skipUnless(sys.platform == "darwin" and _HAS_ALL, "needs mlx-lm, transformers, PyTorch and scikit-learn")
class InstalledPackagesTests(unittest.TestCase):
    """What the installed transformers does: it must look for PyTorch once and keep the answer."""

    def _loaded(self, torch: bool) -> dict:
        code = textwrap.dedent(f"""
            import importlib.util, json, sys
            from backend_service import mlx_worker_imports as imports
            imports.own_process = True
            imports.import_transformers(torch={torch})
            import mlx_lm
            from transformers.utils import is_sklearn_available, is_torch_available
            print(json.dumps({{
                "loaded": [name for name in ("torch", "sklearn", "pandas") if name in sys.modules],
                "transformers finds": [is_torch_available(), is_sklearn_available()],
                "others find": [importlib.util.find_spec(name) is not None for name in ("torch", "sklearn")],
            }}))
            """)
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("PyTorch was not found", done.stderr)  # it would be shown as the reason when a worker is killed
        return json.loads(done.stdout)

    def test_a_text_model_gets_neither(self) -> None:
        self.assertEqual(self._loaded(torch=False), {
            "loaded": [], "transformers finds": [False, False], "others find": [True, True]})

    def test_a_picture_model_gets_pytorch_alone(self) -> None:
        self.assertEqual(self._loaded(torch=True), {
            "loaded": ["torch"], "transformers finds": [True, False], "others find": [True, True]})


if __name__ == "__main__":
    unittest.main()
