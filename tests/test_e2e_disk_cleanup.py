"""Run E2E phase 28 (Settings > Disk clean-up) in process: the real ``/api/cleanup`` routes on a throwaway home, so the
phase itself is checked without a running backend, a model or a GPU."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while the file runs
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


class DiskCleanupPhaseTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(sys.path.remove, str(SCRIPTS))
        self.suite_mod = _load("e2e_suite_for_test_disk_cleanup", SCRIPTS / "e2e_test_suite.py")
        self.phase_mod = _load("e2e_phase_disk_cleanup_for_test", SCRIPTS / "e2e_phases" / "disk_cleanup.py")
        self.suite = SimpleNamespace(PhaseResult=self.suite_mod.PhaseResult, CheckResult=self.suite_mod.CheckResult,
                                     _check=self.suite_mod._check, _voice_http=mock.Mock())

    def test_the_suite_registers_the_phase(self):
        self.assertIn(28, self.suite_mod.PHASES)

    def test_phase_passes_in_process_and_skips_the_live_check_without_a_backend(self):
        phase = self.phase_mod.run(SimpleNamespace(backend_reachable=False), self.suite)
        report = [(c.name, c.status, c.reason) for c in phase.checks]
        self.assertEqual(phase.status, "pass", report)
        self.assertEqual([c.status for c in phase.checks], ["pass", "skip"], report)
        self.suite._voice_http.assert_not_called()

    def test_the_live_check_only_lists(self):
        self.suite._voice_http.return_value = (200, json.dumps({"projects": [], "threads": [], "outputs": []}).encode())
        phase = self.phase_mod.run(SimpleNamespace(backend_reachable=True), self.suite)
        self.assertEqual(phase.checks[-1].status, "pass", phase.checks[-1].reason)
        for call in self.suite._voice_http.call_args_list:
            self.assertEqual(call.args[:2], ("GET", "/api/cleanup/items"))
        self.suite._voice_http.return_value = (404, b"{}")
        phase = self.phase_mod.run(SimpleNamespace(backend_reachable=True), self.suite)
        self.assertEqual((phase.checks[-1].status, phase.status), ("fail", "fail"))


if __name__ == "__main__":
    unittest.main()
