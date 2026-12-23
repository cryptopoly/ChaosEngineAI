"""Whether a module is installed, read from the files: the same answer as Python's own search, and nothing is imported."""
from __future__ import annotations

import importlib.util
import json
import os
import pkgutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from backend_service import mlx_models
from backend_service.helpers.module_files import module_spec
from backend_service.inference import _tensorfold, conversion

ROOT = Path(__file__).resolve().parents[1]
# A model type is what a downloaded config.json says.
HOSTILE = ("", ".", "..", "...", "../alpha", "alpha/../alpha", "alpha/", "/etc/passwd", "alpha\\..\\alpha", "C:\\alpha",
           "alpha.py", "alpha.", ".alpha", "..alpha", "alpha.Model", "os", "sys", "a b", "\0", "alpha\0", "\ud800", "ALPHA",
           "x" * 5000, "~", "$HOME", "__init__", "__pycache__")


class StandInPackageTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        for name, code in {
            "standin_lm/__init__.py": "raise RuntimeError('imported')",
            "standin_lm/models/__init__.py": "raise RuntimeError('imported')",
            "standin_lm/models/alpha.py": "raise RuntimeError('imported')",
            "standin_lm/models/lfm2-vl.py": "",
            "standin_lm/models/beta/__init__.py": "raise RuntimeError('imported')",
            "standin_lm/models/beta/language.py": "",
            "standin_lm/models/no_init/part.py": "",
            "standin_lm/secret.py": "",
        }.items():
            path = self.folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(code, encoding="utf-8")
        path = mock.patch.object(sys, "path", [str(self.folder), *sys.path])
        path.start()
        self.addCleanup(path.stop)

    def _found(self, name: str) -> bool:
        return module_spec(f"standin_lm.models.{name}") is not None

    def test_single_files_packages_and_what_is_inside_them(self) -> None:
        for name in ("alpha", "lfm2-vl", "beta", "beta.language", "no_init", "no_init.part"):
            self.assertTrue(self._found(name), name)
        for name in ("gamma", "beta.gamma", "alpha.beta"):
            self.assertFalse(self._found(name), name)
        self.assertEqual([name for name in sys.modules if name.startswith("standin_lm")], [])

    def test_a_hostile_name_finds_nothing_outside_the_folder(self) -> None:
        for name in (*HOSTILE, "../secret", "..secret", "." * 2000, "beta." * 2000):
            if name != "__init__":  # a file of the folder, as Python sees it
                self.assertFalse(self._found(name), repr(name)[:60])

    def test_a_missing_package_and_one_that_is_no_file(self) -> None:
        self.assertIsNone(module_spec("no_such_package.models.alpha"))
        with mock.patch.dict(sys.modules, {"standin_lm": mock.Mock(__spec__=None)}):
            self.assertIsNone(module_spec("standin_lm.models.alpha"))

    def test_the_three_that_ask(self) -> None:
        (self.folder / "standin_lm").rename(self.folder / "mlx_lm")
        with mock.patch.dict(sys.modules):
            for name in [name for name in sys.modules if name.split(".")[0] == "mlx_lm"]:
                del sys.modules[name]  # another test of this run may have imported the real one
            for asks in (_tensorfold._stock_mlx_loads, mlx_models._mlx_lm_ships):
                self.assertEqual([asks(name) for name in ("alpha", "beta", "gamma", "../alpha")], [True, True, False, False])
        with mock.patch.object(conversion, "_MLX_LM_SUPPORTED_CACHE", (None, None)), \
                mock.patch.dict(os.environ, {"PYTHONPATH": str(self.folder)}):
            self.assertEqual(conversion._mlx_lm_supported_model_types(sys.executable), {"alpha", "lfm2-vl"})


@unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "mlx-lm is not installed")
class InstalledPackagesTests(unittest.TestCase):
    def test_the_same_answers_as_pythons_own_search_and_no_import(self) -> None:
        packages = [name for name in ("mlx_lm", "mlx_vlm") if importlib.util.find_spec(name)]
        names = [*HOSTILE, "gemma4.language", "qwen3.Model", "no_such_model"]
        for package in packages:
            folder = Path(importlib.util.find_spec(package).origin).parent / "models"
            names += [module.name for module in pkgutil.iter_modules([str(folder)])]
        self.assertGreater(len(names), 100)
        code = textwrap.dedent("""
            import importlib.util, json, sys
            from backend_service.helpers.module_files import module_spec
            packages, names = json.load(sys.stdin)
            def answers(find):
                found = {}
                for name in (f"{package}.models.{name}" for package in packages for name in names):
                    try:
                        found[name] = find(name) is not None
                    except (ImportError, ValueError):
                        found[name] = False
                return found
            mine = answers(module_spec)
            loaded = [name for name in ("mlx_lm", "mlx_vlm", "transformers", "torch") if name in sys.modules]
            pythons = answers(importlib.util.find_spec)
            print(json.dumps([loaded, sum(mine.values()), [name for name in mine if mine[name] != pythons[name]]]))
            """)
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
                              input=json.dumps([packages, names]), capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        loaded, found, different = json.loads(done.stdout.splitlines()[-1])
        self.assertEqual((loaded, different), ([], []))
        self.assertGreater(found, 100)


if __name__ == "__main__":
    unittest.main()
