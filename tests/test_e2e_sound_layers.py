"""Run the phase 7 check "Studio flow: sound layers" against an in-process app with no sound model, so the check
itself is tested without a running backend. Its project goes to a temporary storyboards folder and is deleted."""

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


class SoundLayersCheckTests(unittest.TestCase):
    def run_check(self, model):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "storyboards"
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
            self.addCleanup(sys.path.remove, str(SCRIPTS))
        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(root)}), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None), \
                mock.patch("backend_service.storyboard.ambience.sound_model", return_value=model), \
                mock.patch("backend_service.keep_going.rest._cached_sound_model", return_value=model):
            client = TestClient(create_app(api_token="t"))

            def http(method, path, *, body=None, content_type=None, timeout=0):
                headers = {"Authorization": "Bearer t", **({"Content-Type": content_type} if content_type else {})}
                response = client.request(method, path, content=body, headers=headers)
                return response.status_code, response.content

            module = importlib.import_module("e2e_phases.sound_layers")
            result = module.check(SimpleNamespace(_voice_http=http))
        left = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
        self.assertEqual(left, [])
        return result

    def test_no_sound_model_refuses_make(self):
        status, reason, detail = self.run_check((None, "No sound model is installed."))
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(detail["make"], "refused")

    def test_with_a_sound_model_the_rest_counts_the_beds(self):
        status, reason, detail = self.run_check(({"id": "sa3", "name": "Sound", "maxSeconds": 120}, None))
        self.assertEqual((status, reason), ("pass", ""), detail)
        self.assertEqual(detail["how"], "model")

    def test_the_suite_lists_the_check_in_phase_7(self):
        text = (SCRIPTS / "e2e_test_suite.py").read_text(encoding="utf-8")
        self.assertIn('"Studio flow: sound layers', text)


if __name__ == "__main__":
    unittest.main()
