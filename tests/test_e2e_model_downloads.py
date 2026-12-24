"""Run E2E phase 31 (model downloads) in process: the app's own routes and download process against a stand-in Hub."""

import importlib.util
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


class ModelDownloadsPhaseTests(unittest.TestCase):
    def setUp(self) -> None:
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(sys.path.remove, str(SCRIPTS))
        self.suite_mod = _load("e2e_suite_for_test_model_downloads", SCRIPTS / "e2e_test_suite.py")
        self.phase_mod = _load("e2e_phase_model_downloads_for_test", SCRIPTS / "e2e_phases" / "model_downloads.py")

    def test_the_suite_has_the_phase_and_it_passes(self) -> None:
        self.assertIn(self.phase_mod.PHASE_KEY, self.suite_mod.PHASES)
        phase = self.phase_mod.run(SimpleNamespace(), self.suite_mod)
        self.assertEqual(phase.status, "pass", [(check.name, check.status, check.reason) for check in phase.checks])

    def test_it_fails_when_the_space_is_not_checked(self) -> None:
        with mock.patch("backend_service.helpers.download_space.check_download"):
            status, reason, _detail = self.phase_mod._full_disk()
        self.assertEqual(status, "fail")
        self.assertIn("was not refused for want of space", reason)

    def test_it_fails_when_the_end_of_the_app_forgets_the_downloads(self) -> None:
        with mock.patch("backend_service.app.stop_downloads"):
            status, reason, _detail = self.phase_mod._app_ends()
        self.assertEqual(status, "fail")
        self.assertIn("went on after the end of the app", reason)


if __name__ == "__main__":
    unittest.main()
