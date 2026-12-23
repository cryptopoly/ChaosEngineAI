"""scripts/pre-build-check.sh: runs the checks of pre-build-check.mjs, then its own, with stand-ins for every program."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pre-build-check.sh"


@unittest.skipIf(sys.platform == "win32", "bash on a Windows runner is the WSL stub")
class PreBuildCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "calls.log"
        (self.root / "scripts").mkdir()
        shutil.copy(SCRIPT, self.root / "scripts" / SCRIPT.name)
        self._program(".venv/bin/python", "python")
        self._program("bin/node", "node", exit_with="${NODE_EXIT:-0}")
        self._program("bin/curl", "curl", exit_with="${CURL_EXIT:-0}")
        self._program("bin/llama-server", "llama-server")

    def _program(self, rel: str, name: str, exit_with: str = "0") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'#!/bin/sh\necho "{name} $* port=${{CHAOSENGINE_PORT:-unset}}" >> "{self.log}"\nexit {exit_with}\n')
        path.chmod(0o755)

    def _run(self, **env: str) -> tuple[int, str, list[str]]:
        base = {k: v for k, v in os.environ.items() if k != "CHAOSENGINE_PORT"}
        result = subprocess.run(
            ["bash", str(self.root / "scripts" / SCRIPT.name)], capture_output=True, text=True, timeout=60,
            env={**base, "PATH": f"{self.root / 'bin'}{os.pathsep}{base['PATH']}", **env},
        )
        return result.returncode, result.stdout, self.log.read_text().splitlines()

    def test_smoke_runs_against_the_port_in_the_environment(self) -> None:
        code, out, calls = self._run(CHAOSENGINE_PORT="9000")
        self.assertEqual(code, 0, out)
        self.assertIn("node scripts/pre-build-check.mjs port=unset", calls)  # its unit tests expect the default port
        self.assertTrue(any("http://127.0.0.1:9000/api/health" in c for c in calls), calls)
        self.assertIn("python scripts/e2e_test_suite.py --smoke port=9000", calls)

    def test_default_port_and_no_backend(self) -> None:
        code, out, calls = self._run(CURL_EXIT="7")
        self.assertEqual(code, 0, out)
        self.assertTrue(any("http://127.0.0.1:8876/api/health" in c for c in calls), calls)
        self.assertFalse(any("e2e_test_suite" in c for c in calls), calls)
        self.assertIn("backend not running on :8876", out)

    def test_a_failed_check_in_the_mjs_blocks_but_the_rest_still_runs(self) -> None:
        code, out, calls = self._run(NODE_EXIT="1")
        self.assertEqual(code, 1)
        self.assertIn("BUILD BLOCKED", out)
        self.assertIn("python scripts/e2e_test_suite.py --smoke port=unset", calls)

    def test_the_browser_tests_are_type_checked_once_their_packages_are_there(self) -> None:
        check = "node node_modules/typescript/bin/tsc --noEmit -p e2e port=unset"
        code, out, calls = self._run()
        self.assertEqual(code, 0, out)
        self.assertNotIn(check, calls)
        self.assertIn("WARN  browser test types skipped", out)

        (self.root / "e2e" / "node_modules").mkdir(parents=True)
        code, out, calls = self._run()
        self.assertEqual(code, 0, out)
        self.assertIn(check, calls)
        self.assertIn("PASS  browser test types", out)

        self._program("bin/node", "node", exit_with='$([ "$1" = node_modules/typescript/bin/tsc ] && echo 2 || echo 0)')
        code, out, _ = self._run()
        self.assertEqual(code, 1, out)
        self.assertIn("PASS  pre-build-check.mjs", out)
        self.assertIn("FAIL  browser test types", out)


if __name__ == "__main__":
    unittest.main()
