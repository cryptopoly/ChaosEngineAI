"""Run the phase 7 check "Studio flow: voices that fit" (bug N) against an in-process app, with the voice list stood
in: Kokoro voices only (none fits an old woman, so she is named under noFit and Do the rest leaves her line out), then
with "Describe a voice" ready (she fits, nothing is named). The check's project is deleted."""

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service import voice_speak
from backend_service.app import create_app
from backend_service.keep_going import rest
from backend_service.mcp_bridge import access
from tests.test_storyboard_voices import KOKORO_ONLY, VOICES

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class VoiceFitCheckTests(unittest.TestCase):
    def run_check(self, voices):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "storyboards"
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
            self.addCleanup(sys.path.remove, str(SCRIPTS))
        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(root)}), \
                mock.patch.object(access, "_path", lambda: Path(tmp.name) / "agent_access.json"), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None), \
                mock.patch.object(voice_speak, "list_voices", lambda **_kw: voices), \
                mock.patch.object(rest, "_SPEECH_CHECK", [-1e9, None, []]):
            client = TestClient(create_app(api_token="t"))

            def http(method, path, *, body=None, content_type=None, timeout=0):
                token = access.get_token() if path == "/mcp" else "t"
                headers = {"Authorization": f"Bearer {token}", **({"Content-Type": content_type} if content_type else {})}
                response = client.request(method, path, content=body, headers=headers)
                return response.status_code, response.content

            module = importlib.import_module("e2e_phases.voice_fit")
            result = module.check(SimpleNamespace(_voice_http=http))
        left = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
        self.assertEqual(left, [])
        return result

    def test_no_voice_fits_her_so_she_is_named(self):
        status, reason, detail = self.run_check(KOKORO_ONLY)
        self.assertEqual((status, reason), ("pass", ""), detail)
        self.assertEqual(len(detail["noFit"]), 1)
        self.assertIsNone(detail["suggested"])  # never a young voice for her

    def test_a_voice_from_her_words_fits(self):
        status, reason, detail = self.run_check(VOICES)
        self.assertEqual((status, reason), ("pass", ""), detail)
        self.assertEqual((detail["noFit"], detail["suggested"]), ([], "design"))

    def test_the_suite_lists_the_check_in_phase_7(self):
        text = (SCRIPTS / "e2e_test_suite.py").read_text(encoding="utf-8")
        self.assertIn('"Studio flow: voices that fit', text)


if __name__ == "__main__":
    unittest.main()
