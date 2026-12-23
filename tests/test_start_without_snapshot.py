"""PF-13: the app starts without waiting for its system snapshot, which runs several helper programs."""

import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from backend_service.app import ChaosEngineState
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot


class StartTests(unittest.TestCase):
    def test_the_app_is_made_before_the_system_snapshot_is_there(self) -> None:
        asked, go_on, logged = threading.Event(), threading.Event(), threading.Event()

        def slow_snapshot(**_kwargs) -> dict:
            asked.set()
            go_on.wait(60)
            return fake_system_snapshot()

        self.addCleanup(go_on.set)
        with tempfile.TemporaryDirectory() as folder, mock.patch("backend_service.state.RuntimeController", lambda **_: FakeRuntime()):
            root = Path(folder)
            state = ChaosEngineState(  # would hang here for a minute
                system_snapshot_provider=slow_snapshot, library_provider=fake_library, settings_path=root / "settings.json",
                benchmarks_path=root / "benchmarks.json", chat_sessions_path=root / "chats.json", background_capability_probe=True,
            )
            self.assertFalse(go_on.is_set())
            self.assertTrue(asked.wait(60))
            self.assertNotIn("Backend readiness", [row["title"] for row in state.activity])
            real = state.add_activity
            state.add_activity = lambda title, *a, **k: (real(title, *a, **k), title == "Backend readiness" and logged.set())
            go_on.set()
            self.assertTrue(logged.wait(60))
            self.assertTrue(any("Workspace booted in" in row["message"] for row in state.logs))


if __name__ == "__main__":
    unittest.main()
