"""Run the phase 7 checks "Studio flow: Start on a made film" (ST-1) and "Studio flow: Stop and Carry on" (ST-3, ST-4,
ST-7) against an in-process app with no chat model. Their projects go to a temporary storyboards folder and are
deleted."""

import importlib
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.storyboard.batch import Batch
from tests.storyboard_fixtures import on_a_mac

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
MODELS = {"image": {"id": "org/stills", "name": "Stills"}, "video": {"id": "org/clips", "name": "Clips"}}


class StudioRunCheckTests(unittest.TestCase):
    def run_check(self, which, *patches, late=0.0):
        """``late``: seconds each request takes on its way, so that what the app does in the background goes on."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "storyboards"
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))
            self.addCleanup(sys.path.remove, str(SCRIPTS))
        with mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(root)}), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            for patch in patches:
                patch.start()
                self.addCleanup(patch.stop)
            client = TestClient(create_app(api_token="t"))

            def http(method, path, *, body=None, content_type=None, timeout=0):
                time.sleep(late)
                headers = {"Authorization": "Bearer t", **({"Content-Type": content_type} if content_type else {})}
                response = client.request(method, path, content=body, headers=headers)
                return response.status_code, response.content

            module = importlib.import_module("e2e_phases.studio_run")
            result = getattr(module, which)(SimpleNamespace(_voice_http=http))
        left = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
        self.assertEqual(left, [])
        return result

    def models(self):
        """A computer with a picture and a clip model for Automatic to name."""
        return (mock.patch("backend_service.storyboard.automatic.film_model_id", lambda request, project, kind: None),
                mock.patch("backend_service.routes.storyboard._project_variant", lambda request, kind, model: (MODELS[kind], None)))

    def stale_naming(self):
        """The models named as Start wrote them before ST-1: every shot turns stale, so a run starts."""
        def plain(project, named, names=None):
            project.defaults = project.defaults.model_copy(update=named)

        return mock.patch("backend_service.storyboard.deps.name_models", plain)

    def test_start_names_the_models_and_keeps_the_film(self):
        status, reason, detail = self.run_check("start", *self.models())
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(detail["named"], {"imageModel": "org/stills", "videoModel": "org/clips"})

    def test_start_passes_with_no_model_installed(self):
        status, reason, detail = self.run_check("start", mock.patch("backend_service.mcp_bridge.models._families", return_value=[]))
        self.assertEqual((status, reason, detail["named"]), ("pass", "", {}))

    def test_start_fails_when_naming_the_models_makes_the_film_stale(self):
        status, reason, _ = self.run_check("start", *self.models(), self.stale_naming())
        self.assertEqual(status, "fail", reason)

    def test_start_deletes_its_film_after_the_clips_it_should_not_have_started(self):
        on_a_mac(self)  # a graphics card that is slow to answer would hold the film back past the deletion
        making, run = threading.Event(), Batch.run

        def slow(batch):  # still at its first clip when the check comes to delete the film
            making.set()
            time.sleep(1.5)
            run(batch)

        status, reason, _ = self.run_check("start", *self.models(), self.stale_naming(), mock.patch.object(Batch, "run", slow),
                                           late=0.2)
        self.assertEqual(status, "fail", reason)
        self.assertTrue(making.is_set())

    def test_stop_and_carry_on(self):
        status, reason, detail = self.run_check("stop")
        self.assertEqual((status, reason), ("pass", ""), detail)
        self.assertIn("The footage of shot 1 cannot be found.", detail["lostFootage"])

    def test_the_suite_lists_the_checks_in_phase_7(self):
        text = (SCRIPTS / "e2e_test_suite.py").read_text(encoding="utf-8")
        for which in ("start", "stop"):
            self.assertIn(f'__import__("e2e_phases.studio_run", fromlist=["{which}"]).{which}(sys.modules[__name__])', text)


if __name__ == "__main__":
    unittest.main()
