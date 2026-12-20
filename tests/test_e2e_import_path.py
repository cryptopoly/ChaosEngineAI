"""B1526: the E2E suite's in-process checks import ``backend_service`` from the checkout it runs from, even when the
environment also holds an installed copy in site-packages."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class SuiteImportPathTests(unittest.TestCase):
    def test_backend_service_comes_from_the_checkout(self):
        # A fresh interpreter, as the suite is run: scripts/ first on the path, no PYTHONPATH, another working folder.
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import e2e_test_suite; import backend_service; "
            "print(backend_service.__file__)"
        )
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts")], capture_output=True, text=True,
                                  cwd=folder, env=env, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        loaded = Path(done.stdout.strip().splitlines()[-1]).resolve()
        self.assertEqual(loaded, (ROOT / "backend_service" / "__init__.py").resolve())


if __name__ == "__main__":
    unittest.main()
