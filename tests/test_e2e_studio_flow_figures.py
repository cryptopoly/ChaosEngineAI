"""Run phase 7's Studio checks for Overview, Export, the project lead, the style and cast picks and the Timeline's
music against an in-process app, so the checks themselves are tested without a running backend. Their projects go to a
temporary storyboards folder and are deleted. Nothing renders: where a check would start a model when one is
installed, the answer says there is none."""

import importlib
import json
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

    def run_check(self, name, check="check", answer=None):
        """``answer(method, path, body, reply)`` may stand in for a request; ``reply()`` asks the app."""
        # The estimates look for model programs on this computer; what runs on it is not part of these checks.
        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.root)}), \
                mock.patch("backend_service.helpers.system_processes.psutil.process_iter", return_value=[]):
            client = TestClient(create_app(api_token="t"))

            def http(method, path, *, body=None, content_type=None, timeout=0):
                headers = {"Authorization": "Bearer t", **({"Content-Type": content_type} if content_type else {})}

                def reply():
                    response = client.request(method, path, content=body, headers=headers)
                    return response.status_code, response.content

                return answer(method, path, body, reply) if answer else reply()

            module = importlib.import_module(f"e2e_phases.{name}")
            status, reason, detail = getattr(module, check)(SimpleNamespace(_voice_http=http))
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual([p for p in self.root.iterdir() if p.is_dir()] if self.root.exists() else [], [])
        return detail

    def test_the_export_check_passes(self):
        self.assertGreater(self.run_check("studio_flow_export")["cards"], 0)

    def test_the_overview_check_passes(self):
        self.assertEqual(len(self.run_check("studio_flow_overview")["clipSeconds"]), 3)

    def test_the_project_lead_check_passes(self):
        self.assertTrue(self.run_check("keep_going")["sessionId"].startswith("lead-"))

    def test_the_style_and_cast_picks_check_passes(self):
        self.assertEqual(self.run_check("studio_flow", "picks")["characters"], 2)

    def test_the_candidate_pictures_check_passes(self):
        asked = []

        def no_model(method, path, body, reply):
            if method == "POST" and path.endswith("/candidates"):
                asked.append(body)
                if len(asked) == 2:  # the first ask has no words and never reaches a model
                    return 400, b"{}"
            return reply()

        self.assertEqual(self.run_check("studio_flow", "candidates", no_model), {"queued": False, "candidates": 2})

    def test_the_timeline_music_check_passes(self):
        def no_model(method, path, body, reply):
            code, raw = reply()
            if method == "GET" and path.endswith("/score") and code == 200:
                raw = json.dumps({**json.loads(raw), "model": None}).encode("utf-8")
            return code, raw

        self.assertIn("skipped", self.run_check("timeline_music", answer=no_model)["realTake"])


if __name__ == "__main__":
    unittest.main()
