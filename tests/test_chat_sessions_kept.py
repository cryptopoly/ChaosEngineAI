"""Chats on disk: a deleted chat takes its documents along (BC-11), a chat that is gone is not made anew by a change to it
(BC-20), a disk that takes no more is not ignored (BC-23), a fork has its own copy of the documents (SC-17), and a deleted
message comes back at its place (SC-18)."""

from __future__ import annotations

import errno
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.inference import StreamChunk
from backend_service.models import UpdateSessionRequest
from tests.test_chat_turn_ends import WAIT, _Base


class _Documents(_Base):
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
        return response.json()["document"]


class DeletedChatTests(_Documents):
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


class ForkedDocumentsTests(_Documents):
    def setUp(self):
        super().setUp()
        self.runtime.words = 1
        self.stream()

    def fork(self):
        response = self.client.post(f"/api/chat/sessions/{self.session_id}/fork", json={"forkAtMessageIndex": 1})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["session"]

    def read(self, session_id: str) -> str:
        return self.state._retrieve_session_context(session_id, "When is high water?")[0]

    def test_each_chat_has_its_own_copy(self):
        attached = self.attach(self.session_id)
        fork, second = self.fork(), self.fork()
        self.assertEqual([d["originalName"] for d in fork["documents"]], ["tides.txt"])
        gone = self.client.delete(f"/api/chat/sessions/{second['id']}/documents/{attached['id']}")
        self.assertEqual(gone.status_code, 200, gone.text)
        self.assertEqual(self.read(second["id"]), "")
        self.assertIn("noon", self.read(self.session_id))
        self.client.delete(f"/api/chat/sessions/{self.session_id}")
        self.assertIn("noon", self.read(fork["id"]))
        self.assertEqual(sorted(f.name for f in (self.documents / fork["id"]).iterdir()),
                         [f"{attached['id']}.chunks.json", f"{attached['id']}.txt"])

    def test_a_document_that_cannot_be_copied_is_not_listed(self):
        lost = self.attach(self.session_id)
        kept = self.attach(self.session_id)
        for file in (self.documents / self.session_id).glob(f"{lost['id']}*"):
            file.unlink()
        self.assertEqual([d["id"] for d in self.fork()["documents"]], [kept["id"]])
        self.assertTrue(any("does not have the document tides.txt" in str(entry["message"]) for entry in self.state.logs))

    def test_a_chat_without_documents_leaves_no_folder(self):
        self.assertFalse((self.documents / self.fork()["id"]).exists())


class UndoneDeletionTests(_Base):
    """SC-18: Undo puts a deleted message back at its place, whatever came after it."""

    def setUp(self):
        super().setUp()
        self.runtime.words = 1
        for n in range(3):
            self.stream(f"question {n}", messageId=f"q{n}")
        self.before = self.saved()

    def ids(self):
        self.assertEqual(self.messages(), self.saved())
        return [m["id"] for m in self.saved()]

    def delete(self, n):
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"deleteMessage": self.before[n]["id"]})

    def undo(self, n):
        restore = SimpleNamespace(message=self.before[n], before=[m["id"] for m in self.before[:n]])
        request = UpdateSessionRequest()
        object.__setattr__(request, "restoreMessage", restore)
        return self.state.update_session(self.session_id, request)

    def test_first_middle_and_last(self):
        for n in (0, 3, 5):
            with self.subTest(n=n):
                self.delete(n)
                self.assertEqual(len(self.ids()), 5)
                self.assertEqual(self.undo(n)["messages"], self.before)
                self.assertEqual(self.saved(), self.before)

    def test_after_new_messages(self):
        self.delete(5)
        self.stream("question 3", messageId="q3")
        self.undo(5)
        self.assertEqual(self.ids(), [*(m["id"] for m in self.before), "q3", "q3-reply"])

    def test_two_of_them_in_either_order(self):
        for first, second in ((2, 3), (3, 2)):
            with self.subTest(first=first):
                self.delete(2)
                self.delete(3)
                self.undo(first)
                self.undo(second)
                self.assertEqual(self.saved(), self.before)

    def test_twice_is_once(self):
        self.delete(1)
        self.undo(1)
        self.undo(1)
        self.assertEqual(self.saved(), self.before)

    def test_the_question_of_a_reply_that_is_being_written(self):
        """A Retry saves its question with its reply: one deleted meanwhile is left out, unless Undo took that back."""
        go, first = threading.Event(), threading.Event()
        self.addCleanup(go.set)

        def reply(**kwargs):
            yield StreamChunk(text="At ")
            first.set()
            go.wait(WAIT)
            yield StreamChunk(text="ten.")
            yield StreamChunk(done=True, finish_reason="stop")

        with mock.patch.object(self.runtime, "stream_generate", reply):
            turn = threading.Thread(target=self.stream, args=("question 2",), daemon=True,
                                    kwargs={"messageId": "again", "replaces": ["q2", "q2-reply"]})
            turn.start()
            self.assertTrue(first.wait(WAIT))
            question = {"id": "again", "role": "user", "text": "question 2", "metrics": None}
            self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"deleteMessage": "again"})
            request = UpdateSessionRequest()
            object.__setattr__(request, "restoreMessage", SimpleNamespace(message=question, before=["q1", "q1-reply"]))
            self.state.update_session(self.session_id, request)
            go.set()
            turn.join(WAIT)
        self.settled()
        self.assertEqual(self.ids()[-2:], ["again", "again-reply"])
        self.assertEqual(self.ids().count("again"), 1)

    @unittest.skipUnless("restoreMessage" in UpdateSessionRequest.model_fields, "the route does not take it yet")
    def test_through_the_route(self):
        self.delete(1)
        response = self.client.patch(f"/api/chat/sessions/{self.session_id}", json={
            "restoreMessage": {"message": self.before[1], "before": ["q0"]}})
        self.assertEqual(response.json()["session"]["messages"], self.before)
        for wrong in ({"message": {"text": "no id"}, "before": []}, {"before": []}):
            response = self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"restoreMessage": wrong})
            self.assertEqual(response.status_code, 422, response.text)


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

    def not_saved(self, page: bool) -> bool:
        headers = {"Accept": "application/json;page=0"} if page else {}
        return self.client.get("/api/workspace", headers=headers).json()["chatsNotSaved"]

    def test_the_workspace_says_so_for_as_long_as_it_lasts(self):
        """CHAT-02: told once with a reply, the user forgot it, wrote on, and lost all of it when the app closed."""
        full = OSError(errno.ENOSPC, "No space left on device")
        self.runtime.words = 1
        self.assertFalse(self.not_saved(page=True))
        with mock.patch("backend_service.app._save_chat_sessions", side_effect=full):
            self.stream()
            self.stream()
            self.assertEqual([self.not_saved(page) for page in (True, True, False)], [True] * 3)
        self.stream()
        self.assertEqual([self.not_saved(page) for page in (True, False)], [False] * 2)

    def test_the_save_is_tried_again_without_a_new_message(self):
        """Who frees space and then closes the app, as the notice asks, must not lose what was not saved."""
        full = OSError(errno.ENOSPC, "No space left on device")
        self.runtime.words = 1
        with mock.patch("backend_service.app._save_chat_sessions", side_effect=full) as save:
            self.stream()
            tried = save.call_count
            self.assertTrue(self.not_saved(page=True))
            self.assertEqual(save.call_count, tried)  # not at every poll
            with mock.patch("backend_service.state.sessions.SAVE_AGAIN_SECONDS", 0):
                self.assertTrue(self.not_saved(page=True))
            self.assertEqual(save.call_count, tried + 1)
        with mock.patch("backend_service.state.sessions.SAVE_AGAIN_SECONDS", 0):
            self.assertFalse(self.not_saved(page=True))
        self.assertEqual(len(self.saved()), 2)


if __name__ == "__main__":
    unittest.main()
