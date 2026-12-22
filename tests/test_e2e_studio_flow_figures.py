"""Run the phase 7 checks "Studio flow: Overview models and length" and "Studio flow: export check" against an
in-process app, so the checks themselves are tested without a running backend. Their projects go to a temporary
storyboards folder and are deleted."""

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


class StudioFlowFiguresCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "storyboards"
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
            self.addCleanup(sys.path.remove, str(SCRIPTS))

    def run_check(self, name):
        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.root)}):
            client = TestClient(create_app(api_token="t"))

            def http(method, path, *, body=None, content_type=None, timeout=0):
                headers = {"Authorization": "Bearer t", **({"Content-Type": content_type} if content_type else {})}
                response = client.request(method, path, content=body, headers=headers)
                return response.status_code, response.content

            status, reason, detail = importlib.import_module(f"e2e_phases.{name}").check(SimpleNamespace(_voice_http=http))
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual([p for p in self.root.iterdir() if p.is_dir()] if self.root.exists() else [], [])
        return detail

    def test_the_export_check_passes(self):
        self.assertGreater(self.run_check("studio_flow_export")["cards"], 0)

    def test_the_overview_check_passes(self):
        self.assertEqual(len(self.run_check("studio_flow_overview")["clipSeconds"]), 3)


if __name__ == "__main__":
    unittest.main()
