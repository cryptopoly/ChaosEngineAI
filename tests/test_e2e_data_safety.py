"""Run the E2E check for unreadable chat files and model moves, and prove that it fails when a file is lost and that it
never writes when the backend it started names a folder outside its temporary one."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class DataSafetyCheckTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(sys.path.remove, str(SCRIPTS))
        from e2e_phases import data_safety

        self.check = data_safety

    def test_it_passes_and_leaves_the_users_home_alone(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {
            "HOME": home, "USERPROFILE": home, "HF_HOME": str(Path(home) / "models"), "CHAOSENGINE_PORT": "8876",
        }):
            status, reason, detail = self.check.kept_and_moved()
            self.assertEqual(status, "pass", reason)
            self.assertEqual(os.listdir(home), [])
        self.assertEqual(detail["filesMoved"], 6)
        self.assertGreaterEqual(detail["refused"], 3)

    def test_the_backend_it_starts_gets_no_folder_of_the_users(self):
        users = {"HF_HUB_CACHE": "/users/hub", "HUGGINGFACE_HUB_CACHE": "/users/hub", "XDG_CACHE_HOME": "/users/cache",
                 "CHAOSENGINE_DATA_DIR": "/users/data", "HF_TOKEN": "secret"}
        with mock.patch.dict(os.environ, users):
            env = self.check._env(Path("/tmp-home"), 1234, "t")
        self.assertFalse(users.keys() & env.keys())
        self.assertFalse([value for value in env.values() if "/users/" in value])

    def _run_with(self, answers: dict, steps: str = "_scenario"):
        """The scenario against made-up answers; returns its result and the calls that would have changed something."""
        writes = []

        def call(method, route, body=None):
            if method != "GET":
                writes.append(route)
            return answers[route]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            answers = {route: make(base) for route, make in answers.items()}
            return getattr(self.check, steps)(call, mock.Mock(), base, base / "data", base / "hub", base / "log"), writes

    def test_it_changes_nothing_when_the_backend_uses_another_folder(self):
        for hub, data in ((lambda base: base / "hub", lambda base: Path.home() / ".chaosengine"),
                          (lambda base: Path.home() / "models", lambda base: base / "data")):
            for steps in ("_scenario", "_after_restart"):
                (status, reason, _), writes = self._run_with({
                    "/api/settings/storage": lambda base, hub=hub: {"effectiveHubPath": str(hub(base))},
                    "/api/settings/storage/notices": lambda base, data=data: {"dataFolder": {"path": str(data(base))}, "notices": []},
                }, steps)
                self.assertEqual((status, writes), ("fail", []))
                self.assertIn("stopped before changing anything", reason)

    def test_a_damaged_copy_or_a_lost_link_shows_as_a_difference(self):
        with tempfile.TemporaryDirectory() as tmp:
            hubs = [Path(tmp) / name for name in ("a", "b")]
            for hub in hubs:
                self.check._model(hub, "one", b"bytes")
            before = self.check._files(hubs[0])
            self.assertEqual(before, self.check._files(hubs[1]))
            blob = hubs[1] / "models--e2e--one" / "blobs" / "e2eblob"
            blob.write_bytes(b"bytez")
            self.assertNotEqual(before, self.check._files(hubs[1]))


if __name__ == "__main__":
    unittest.main()
