"""Run the phase 7 check "Studio flow: shots extend, cast and lengths" against an in-process app, so the check itself is
tested without a running backend. Its project goes to a temporary storyboards folder and is deleted."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class StudioFlowShotsCheckTests(unittest.TestCase):
    def test_the_check_passes_and_deletes_its_project(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "storyboards"
        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(root)}), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            client = TestClient(create_app(api_token="t"))

            def http(method, path, *, body=None, content_type=None, timeout=0):
                headers = {"Authorization": "Bearer t", **({"Content-Type": content_type} if content_type else {})}
                response = client.request(method, path, content=body, headers=headers)
                return response.status_code, response.content

            spec = importlib.util.spec_from_file_location("e2e_studio_flow_shots_for_test", SCRIPTS / "e2e_phases" / "studio_flow_shots.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            status, reason, detail = module.check(SimpleNamespace(_voice_http=http))
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(detail["shotCap"], {"seconds": 10.0, "reason": "model"})
        left = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
        self.assertEqual(left, [])

    def test_the_suite_lists_the_check_in_phase_7(self):
        text = (SCRIPTS / "e2e_test_suite.py").read_text(encoding="utf-8")
        self.assertIn('("Studio flow: shots extend, cast and lengths", _studio_flow_shots)', text)


if __name__ == "__main__":
    unittest.main()
