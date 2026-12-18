"""Every storyboard module can be the first one a fresh process imports (the op modules and ops.py form a cycle)."""

import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class FreshImportTests(unittest.TestCase):
    def test_each_module_imports_first(self):
        names = sorted(p.stem for p in (ROOT / "backend_service" / "storyboard").glob("*.py") if p.stem != "__init__")
        script = ("import importlib, sys\n"
                  "for name in sys.argv[1:]:\n"
                  "    for loaded in [m for m in sys.modules if m.startswith('backend_service')]:\n"
                  "        del sys.modules[loaded]\n"
                  "    importlib.import_module('backend_service.storyboard.' + name)\n")
        done = subprocess.run([sys.executable, "-c", script, *names], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
