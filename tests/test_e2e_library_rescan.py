"""The E2E rescan check (phase 0) passes against the app's own routes, puts the folders back and names a failure."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.state import ChaosEngineState
from tests.test_state_async_library import _fake_system_snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases.library_rescan import check  # noqa: E402


class LibraryRescanCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self.tmp.name)
        self.state = ChaosEngineState(
            system_snapshot_provider=_fake_system_snapshot, settings_path=root / "settings.json",
            benchmarks_path=root / "benchmarks.json", chat_sessions_path=root / "chat-sessions.json",
            library_cache_path=root / "library_cache.json",
        )
        client = TestClient(create_app(state=self.state, api_token="app-token"))

        def http(method, path, body=None, content_type=None, timeout=None):
            headers = {"Authorization": "Bearer app-token", **({"Content-Type": content_type} if content_type else {})}
            response = client.request(method, path, content=body, headers=headers)
            return response.status_code, response.content

        self.suite = SimpleNamespace(_voice_http=http)

    def tearDown(self) -> None:
        self.state.shutdown()
        self.tmp.cleanup()

    def test_it_passes_and_puts_the_folders_back(self) -> None:
        before = [dict(item) for item in self.state.settings["modelDirectories"]]
        status, reason, _detail = check(self.suite, pause=0.02)
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(self.state.settings["modelDirectories"], before)

    def test_it_fails_when_a_missing_folder_is_not_counted(self) -> None:
        with mock.patch.object(ChaosEngineState, "_entries_of_away_folders", return_value=[]):
            status, reason, _detail = check(self.suite, pause=0.02)
        self.assertEqual(status, "fail")
        self.assertIn("awayModelCount 0", reason)


if __name__ == "__main__":
    unittest.main()
