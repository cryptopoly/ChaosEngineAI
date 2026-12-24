"""Run the phase 22 check "a sung film on Automatic" (SF-01) against an in-process app whose disk holds the clips models
named here. No model runs; the check's film is deleted."""

import importlib
import json
import sys
from pathlib import Path
from unittest import mock

from backend_service.storyboard import automatic
from tests.test_lip_sync_model import MAC_LTX_23, MAC_LTX_25, SungFilmCase, row
from tests.test_storyboard_routes import H

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class SungFilmCheckTests(SungFilmCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch("backend_service.helpers.video.is_apple_silicon", return_value=True)  # the list shows a Mac's models
        patch.start()
        self.addCleanup(patch.stop)

    def run_check(self):
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
            self.addCleanup(sys.path.remove, str(SCRIPTS))

        def api(method, path, body=None, timeout=0):
            response = self.client.request(method, path, json=body, headers=H)
            return response.status_code, json.loads(response.content) if response.content else None

        return importlib.import_module("e2e_phases.lipsync").sung_film(api)

    def test_the_model_to_get_is_named_before_anything_is_made(self):
        status, reason, detail = self.run_check()
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual((detail["ordinary"], detail["toGet"]), (row(MAC_LTX_25)["name"], row(MAC_LTX_23)["name"]))

    def test_an_installed_model_that_can_is_taken(self):
        self.installed = {MAC_LTX_25, MAC_LTX_23}
        status, reason, detail = self.run_check()
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual((detail["ordinary"], detail["sung"]), (row(MAC_LTX_25)["name"], row(MAC_LTX_23)["name"]))

    def test_it_fails_when_automatic_takes_a_model_that_cannot(self):
        with mock.patch.object(automatic, "has_vocal", return_value=False), mock.patch.object(automatic, "can_lip_sync", return_value=True):
            status, reason, _ = self.run_check()
        self.assertEqual(status, "fail")
        self.assertIn("cannot lip-sync", reason)
