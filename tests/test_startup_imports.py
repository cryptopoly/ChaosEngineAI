"""A release bundle holds only the small desktop package list: no numpy, Pillow or torch. The backend must start there."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOT_BUNDLED = ("numpy", "PIL", "torch", "diffusers", "transformers", "mlx")


class StartupImportTests(unittest.TestCase):
    def test_app_imports_without_unbundled_packages(self) -> None:
        # ``sys.modules[name] = None`` makes ``import name`` raise ModuleNotFoundError, as on a fresh install.
        script = f"import sys; sys.modules.update(dict.fromkeys({NOT_BUNDLED!r})); import backend_service.app"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
            run = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True,
                                 env={**os.environ, "HOME": home, "USERPROFILE": home}, timeout=180)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
