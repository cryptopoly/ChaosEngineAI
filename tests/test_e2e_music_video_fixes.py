"""Run the phase 7 check "Studio flow: music video fixes" (B1567 to B1577) against an in-process app. The check's
project is deleted."""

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


class MusicVideoFixesCheckTests(unittest.TestCase):
    def test_the_check_passes(self):
        try:
            from backend_service.storyboard.ffmpeg_bin import ffmpeg_exe
            ffmpeg_exe()
        except (ImportError, RuntimeError) as exc:
            self.skipTest(str(exc))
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
                headers = {"Authorization": "Bearer t", **({"Content-Type": content_type} if content_type else {})}
                response = client.request(method, path, content=body, headers=headers)
                return response.status_code, response.content

            module = importlib.import_module("e2e_phases.music_video_fixes")
            status, reason, detail = module.check(SimpleNamespace(_voice_http=http))
        self.assertEqual((status, reason), ("pass", ""), detail)
        self.assertIn("in the song", detail["first"])
        left = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
        self.assertEqual(left, [])
