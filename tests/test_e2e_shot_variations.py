"""Run the E2E check "Storyboard: shot variations" (phase 10) against an in-process app, so the check itself is
tested without a running backend. Projects go to a temporary storyboards folder."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from e2e_phases import shot_variations  # noqa: E402


class ShotVariationsCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "storyboards"
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(create_app(api_token="t"))
        self.calls = []

    def call(self, method, path, payload=None, raw=None):
        self.calls.append((method, path, payload))
        response = self.client.request(method, f"/api/storyboard{path}", json=payload, headers={"Authorization": "Bearer t"})
        try:
            return response.status_code, response.json()
        except ValueError:
            return response.status_code, response.content

    def projects_left(self):
        return [p for p in self.root.iterdir() if p.is_dir()] if self.root.exists() else []

    def test_the_check_passes_and_deletes_its_project(self):
        status, reason, detail = shot_variations.check(self.call, self.tmp)
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(set(detail), {"more-clips", "more-stills"})
        self.assertEqual(self.projects_left(), [])

    def test_a_request_that_starts_instead_of_being_refused_fails_the_check_and_is_cancelled(self):
        def lenient(method, path, payload=None, raw=None):
            if path.endswith("/batches") and (payload or {}).get("count") == 3:
                self.calls.append((method, path, payload))
                return 200, {"batchId": "b_12345678"}
            return self.call(method, path, payload, raw)

        status, reason, _ = shot_variations.check(lenient, self.tmp)
        self.assertEqual(status, "fail")
        self.assertIn("started a batch instead of being refused", reason)
        self.assertTrue(any(path.endswith("/batches/b_12345678/cancel") for _, path, _ in self.calls))
        self.assertEqual(self.projects_left(), [])

    def test_an_estimate_that_does_not_multiply_fails_the_check(self):
        def flat(method, path, payload=None, raw=None):
            code, body = self.call(method, path, payload, raw)
            if path.endswith("/estimate") and code == 200 and (payload or {}).get("count") == 4:
                body = {**body, "clips": 1, "stills": 1}
            return code, body

        status, reason, _ = shot_variations.check(flat, self.tmp)
        self.assertEqual(status, "fail")
        self.assertIn("more-clips: steps 1 and 1", reason)

    def test_phase_10_runs_the_check(self):
        source = (SCRIPTS / "e2e_phases" / "phase_10.py").read_text(encoding="utf-8")
        self.assertIn("from e2e_phases.shot_variations import check", source)
        self.assertIn('("Storyboard: shot variations", _variations)', source)
        self.assertIn("shot_variations.py", (SCRIPTS.parent / "docs" / "E2E_TESTING.md").read_text(encoding="utf-8"))
        json.dumps(self.calls)  # the calls the check makes are plain JSON


if __name__ == "__main__":
    unittest.main()
