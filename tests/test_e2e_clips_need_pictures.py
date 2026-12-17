"""Run the phase 7 check "Studio flow: clips wait for their pictures" (B1525 fix D) against an in-process app, so the
check itself is tested without a running backend. Its project goes to a temporary storyboards folder and is deleted,
and the agent bridge switch is read from a temporary file."""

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
from backend_service.mcp_bridge import access

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class ClipsNeedPicturesCheckTests(unittest.TestCase):
    def test_the_check_passes_and_deletes_its_project(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "storyboards"
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
            self.addCleanup(sys.path.remove, str(SCRIPTS))
        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(root)}), \
                mock.patch.object(access, "_path", lambda: Path(tmp.name) / "agent_access.json"), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            client = TestClient(create_app(api_token="t"))

            def http(method, path, *, body=None, content_type=None, timeout=0):
                token = access.get_token() if path == "/mcp" else "t"
                headers = {"Authorization": f"Bearer {token}", **({"Content-Type": content_type} if content_type else {})}
                response = client.request(method, path, content=body, headers=headers)
                return response.status_code, response.content

            module = importlib.import_module("e2e_phases.clips_need_pictures")
            status, reason, detail = module.check(SimpleNamespace(_voice_http=http))
            self.assertFalse(access.is_enabled())  # put back as it was
        self.assertEqual((status, reason), ("pass", ""), detail)
        self.assertIn("no picture yet", detail["refusal"])
        self.assertIn("generate_image", detail["offPlan"])
        left = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
        self.assertEqual(left, [])

    def test_the_suite_lists_the_check_in_phase_7(self):
        text = (SCRIPTS / "e2e_test_suite.py").read_text(encoding="utf-8")
        self.assertIn('"Studio flow: clips wait for their pictures', text)


if __name__ == "__main__":
    unittest.main()
