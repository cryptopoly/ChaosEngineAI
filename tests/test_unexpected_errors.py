"""An error no route expected reaches the page as a sentence and tells nobody a path or a stack (MS-11)."""

import errno
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.state import ChaosEngineState
from backend_service.unexpected_errors import disk_is_full
from tests.test_backend_service import FakeRuntime, fake_system_snapshot
from tests.test_setup_routes import TEST_API_TOKEN

PAGE = {"Authorization": f"Bearer {TEST_API_TOKEN}", "Origin": "tauri://localhost"}


class UnexpectedErrorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=lambda: [],
            settings_path=root / "settings.json", benchmarks_path=root / "benchmark-history.json",
            chat_sessions_path=root / "chat-sessions.json",
        )
        state.runtime = FakeRuntime()
        self.app = create_app(state=state, api_token=TEST_API_TOKEN)
        self.client = TestClient(self.app)

    def _fail(self, error: Exception):
        with mock.patch("backend_service.app._save_settings", side_effect=error), \
                self.assertLogs("uvicorn.error", logging.ERROR) as log:
            response = self.client.patch("/api/settings", json={"huggingFaceToken": "hf_x"}, headers=PAGE)
        self.assertEqual(response.status_code, 500)
        # Without this header the page reads "Failed to fetch".
        self.assertEqual(response.headers["access-control-allow-origin"], PAGE["Origin"])
        self.assertIn("Traceback", log.output[0])
        self.assertNotIn("/Users/someone", response.text)
        self.assertNotIn("Traceback", response.text)
        self.assertNotIn(type(error).__name__, response.text)
        return response.json()["detail"]

    def test_a_full_disk_is_named(self):
        for number in (errno.ENOSPC, errno.EDQUOT):
            detail = self._fail(OSError(number, "No space left on device", "/Users/someone/settings.json"))
            self.assertEqual(detail["say"], {"key": "diskFull"})
            self.assertIn("The disk is full", detail["localized"])

    def test_anything_else_is_a_sentence_without_details(self):
        detail = self._fail(RuntimeError("/Users/someone/secret broke"))
        self.assertEqual(detail["say"], {"key": "unexpected"})
        self.assertNotIn("secret", detail["message"])

    def test_answers_that_were_meant_and_broken_streams_stay_as_they_are(self):
        self.assertEqual(self.client.get("/api/nothing-here", headers=PAGE).status_code, 404)

        def broken():
            yield b"first"
            raise RuntimeError("mid-stream")

        self.app.get("/broken-stream")(lambda: StreamingResponse(broken()))
        with self.assertRaises(RuntimeError):
            self.client.get("/broken-stream", headers=PAGE)

    def test_a_full_disk_behind_another_error_is_found(self):
        full = OSError(errno.ENOSPC, "full")
        for name in ("__cause__", "__context__"):
            outer = RuntimeError("could not save")
            setattr(outer, name, full)
            self.assertTrue(disk_is_full(outer))
        windows = OSError("full")
        windows.winerror = 112
        self.assertTrue(disk_is_full(windows))
        self.assertFalse(disk_is_full(PermissionError(errno.EACCES, "no")))


if __name__ == "__main__":
    unittest.main()
