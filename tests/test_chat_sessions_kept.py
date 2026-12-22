"""Chats on disk: a deleted chat takes its documents along (BC-11), a chat that is gone is not made anew by a change to it
(BC-20), and a disk that takes no more is not ignored (BC-23)."""

from __future__ import annotations

import errno
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.test_chat_turn_ends import _Base


class DeletedChatTests(_Base):
    def setUp(self):
        super().setUp()
        documents = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(documents.cleanup)
        self.documents = Path(documents.name)
        folder = mock.patch("backend_service.app.DOCUMENTS_DIR", self.documents)
        folder.start()
        self.addCleanup(folder.stop)

    def attach(self, session_id: str):
        response = self.client.post(f"/api/chat/sessions/{session_id}/documents",
                                    files={"file": ("tides.txt", b"High water is at noon.", "text/plain")})
        self.assertEqual(response.status_code, 200, response.text)

    def test_its_documents_go_with_it_and_those_of_other_chats_stay(self):
        other = self.client.post("/api/chat/sessions", json={}).json()["session"]["id"]
        self.attach(self.session_id)
        self.attach(other)
        self.assertEqual(len(list((self.documents / self.session_id).iterdir())), 2)  # the file and its text
        self.assertEqual(self.client.delete(f"/api/chat/sessions/{self.session_id}").status_code, 200)
        self.assertEqual([folder.name for folder in self.documents.iterdir()], [other])
        self.assertEqual(len(list((self.documents / other).iterdir())), 2)

    def test_a_change_to_it_is_refused_and_does_not_bring_it_back(self):
        self.client.delete(f"/api/chat/sessions/{self.session_id}")
        before = [s["id"] for s in self.state.chat_sessions]
        for change in ({"title": "Tides"}, {"pinned": True}, {"messages": []}):
            response = self.client.patch(f"/api/chat/sessions/{self.session_id}", json=change)
            self.assertEqual((response.status_code, response.json()["detail"]), (404, "Session not found."))
        self.assertEqual([s["id"] for s in self.state.chat_sessions], before)


class FullDiskTests(_Base):
    def logged(self, words: str) -> int:
        return sum(words in str(entry.get("message")) for entry in self.state.logs)

    def test_the_user_hears_of_it_once_and_again_only_after_a_save_worked(self):
        full = OSError(errno.ENOSPC, "No space left on device")
        self.runtime.words = 1
        with mock.patch("backend_service.app._save_chat_sessions", side_effect=full):
            first, second = self.stream()[-1], self.stream()[-1]
            self.assertTrue(first["done"])
            self.assertEqual((first.get("notSaved"), second.get("notSaved")), (True, None))
            self.assertEqual(self.logged("Chats cannot be saved"), 1)
        self.assertIsNone(self.stream()[-1].get("notSaved"))
        self.assertEqual(self.logged("Chats are saved again"), 1)
        self.assertEqual(len(self.saved()), 6)  # everything said meanwhile is there
        with mock.patch("backend_service.app._save_chat_sessions", side_effect=full):
            self.runtime.fail_at = 0
            self.assertIsNone(self.stream()[-1].get("notSaved"))  # a failed reply has its own message to show
            self.runtime.fail_at = None
            self.assertTrue(self.stream()[-1].get("notSaved"))


if __name__ == "__main__":
    unittest.main()
