"""The E2E run removes the chats it made and keeps every earlier one (B-9: a run pushed 42 real chats out)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases import chat_guard  # noqa: E402


class _Backend:
    """Holds a chat list like the app: listed by /api/workspace, deleted by id."""

    def __init__(self, ids):
        self.sessions = [{"id": i, "title": i} for i in ids]
        self.deleted = []

    def http(self, method, path, body=None, content_type=None, timeout=0.0):
        if method == "GET" and path == "/api/workspace":
            return 200, json.dumps({"chatSessions": self.sessions}).encode()
        if method == "DELETE" and path.startswith("/api/chat/sessions/"):
            sid = path.rsplit("/", 1)[1]
            self.deleted.append(sid)
            self.sessions = [s for s in self.sessions if s["id"] != sid]
            return 200, b"{}"
        return 404, b"{}"


class ChatGuardTests(unittest.TestCase):
    def setUp(self):
        self.report = Path(tempfile.mkdtemp())

    def test_the_runs_chats_go_and_the_earlier_ones_stay(self):
        backend = _Backend([f"real-{n}" for n in range(200)])
        guard = chat_guard.start(backend.http, self.report, "t")
        backup = json.loads(Path(guard["backup"]).read_text())
        self.assertEqual(len(backup), 200)
        backend.sessions = [{"id": "e2e-samplers", "title": "x"}, {"id": "session-1", "title": "y"}, *backend.sessions]
        status, reason, detail = chat_guard.finish(backend.http, guard)
        self.assertEqual(status, "pass", reason)
        self.assertEqual(sorted(backend.deleted), ["e2e-samplers", "session-1"])
        self.assertEqual(len(backend.sessions), 200)
        saved = json.loads(Path(detail["removedSaved"]).read_text())
        self.assertEqual({s["id"] for s in saved}, {"e2e-samplers", "session-1"})

    def test_a_lost_earlier_chat_fails_and_names_the_backup(self):
        backend = _Backend(["a", "b"])
        guard = chat_guard.start(backend.http, self.report, "t")
        backend.sessions = backend.sessions[:1]
        status, reason, _ = chat_guard.finish(backend.http, guard)
        self.assertEqual(status, "fail")
        self.assertIn(guard["backup"], reason)

    def test_an_unreadable_list_stops_the_run_before_it_starts(self):
        self.assertIsNone(chat_guard.start(lambda *a, **k: (500, b""), self.report, "t"))


if __name__ == "__main__":
    unittest.main()
