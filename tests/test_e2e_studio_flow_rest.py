"""Run the phase 7 check "Studio flow: do the rest" against an in-process app with no chat model, so the check itself
is tested without a running backend: the style and cast picks are made by the app, the run stops at Shots. Its
projects go to a temporary storyboards folder and are deleted."""

import importlib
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


class StudioFlowRestCheckTests(unittest.TestCase):
    def test_the_check_passes_and_deletes_its_projects(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "storyboards"
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
            self.addCleanup(sys.path.remove, str(SCRIPTS))
        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(root)}), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            client = TestClient(create_app(api_token="t"))

            def http(method, path, *, body=None, content_type=None, timeout=0):
                headers = {"Authorization": "Bearer t", **({"Content-Type": content_type} if content_type else {})}
                response = client.request(method, path, content=body, headers=headers)
                return response.status_code, response.content

            module = importlib.import_module("e2e_phases.studio_flow_rest")
            status, reason, detail = module.check(SimpleNamespace(_voice_http=http))
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(detail, {"chatModelLoaded": False, "refusedBeforePicks": True, "castWithNoCharacters": "skipped"})
        left = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
        self.assertEqual(left, [])

    def test_the_suite_lists_the_check_in_phase_7(self):
        text = (SCRIPTS / "e2e_test_suite.py").read_text(encoding="utf-8")
        self.assertIn('("Studio flow: do the rest (refused before any pick with no chat model, no cast written without one)", _flow_rest)', text)


if __name__ == "__main__":
    unittest.main()
