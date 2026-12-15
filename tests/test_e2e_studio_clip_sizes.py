"""Run the phase 7 check "Studio flow: clip sizes" (WP5) against an in-process app, so the check itself is tested
without a running backend. Projects go to a temporary storyboards folder."""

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


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


class StudioClipSizesCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "storyboards"
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        client = TestClient(create_app(api_token="t"))

        def http(method, path, *, body=None, content_type=None, timeout=0):
            headers = {"Authorization": "Bearer t", **({"Content-Type": content_type} if content_type else {})}
            response = client.request(method, path, content=body, headers=headers)
            return response.status_code, response.content

        self.suite = SimpleNamespace(_voice_http=http)
        self.check = _load("e2e_phase_clip_sizes_for_test", SCRIPTS / "e2e_phases" / "studio_clip_sizes.py").check

    def test_the_suite_lists_the_check(self):
        text = (SCRIPTS / "e2e_test_suite.py").read_text(encoding="utf-8")
        self.assertIn('("Studio flow: clip sizes", _studio_clip_sizes)', text)

    def test_the_check_passes_and_deletes_its_project(self):
        status, reason, detail = self.check(self.suite)
        self.assertEqual(status, "pass", reason)
        self.assertLess(detail["draftClipSize"]["width"], detail["target"]["width"])
        left = [p for p in self.root.iterdir() if p.is_dir()] if self.root.exists() else []
        self.assertEqual(left, [])


if __name__ == "__main__":
    unittest.main()
