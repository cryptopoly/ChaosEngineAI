"""Retry sends a message of the chat once more. Nothing saved goes before the new reply has words (chat-end QA 1), it
waits for no reply that is still being written (QA 2), and every turn finds its place by its message's id (QA 5)."""

from __future__ import annotations

import json
import threading
import unittest
from unittest import mock

from tests.test_chat_state_lock import GatedRuntime, _Lock
from tests.test_chat_turn_ends import WAIT, _Base


class _Thread(_Base):
    """A saved chat of four questions, each with its reply."""

    def setUp(self):
        super().setUp()
        self.runtime = GatedRuntime()
        self.state.runtime = self.runtime
        self.client.post("/api/models/load", json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma",
                                                   "source": "catalog", "backend": "mock"})
        self.runtime.words, self.runtime.pause = 2, 0
        for n in range(4):
            self.stream(f"question {n}", messageId=f"q{n}")
        self.before = self.saved()
        self.assertEqual([m["id"] for m in self.before],
                         ["q0", "q0-reply", "q1", "q1-reply", "q2", "q2-reply", "q3", "q3-reply"])

    def texts(self):
        return [m["text"] for m in self.saved()]

    def in_background(self, prompt="question 0", **fields):
        events: list = []
        thread = threading.Thread(target=lambda: events.extend(self.stream(prompt, **fields)), daemon=True)
        thread.start()

        def wait():
            thread.join(WAIT)
            self.assertFalse(thread.is_alive())
            return events

        return wait

    def cancel(self):
        self.assertEqual(self.client.post(f"/api/chat/generate/{self.session_id}/cancel").status_code, 200)


class RetryTests(_Thread):
    def test_the_new_question_and_reply_take_the_place_of_the_old_ones_in_one_save(self):
        saves: list = []
        real = self.state._persist_sessions

        def save():
            real()
            saves.append(self.saved())

        with mock.patch.object(self.state, "_persist_sessions", save):
            last = self.stream("question 1, put better", replaceFrom="q1", messageId="new")[-1]
        self.assertEqual([m["id"] for m in self.saved()], ["q0", "q0-reply", "new", "new-reply"])
        self.assertEqual(self.texts()[2:], ["question 1, put better", "word0 word1 "])
        self.assertEqual((last["session"]["messages"], last["assistant"]), (self.saved(), self.saved()[-1]))
        self.assertEqual([len(s) for s in saves if s != self.before], [4])  # never the shorter thread on its own
        # The model reads what comes before the question, not the reply it writes anew.
        self.assertEqual([m["text"] for m in self.runtime.last_generate_kwargs["history"]], ["question 0", "word0 word1 "])
        self.assertEqual(self.runtime.last_generate_kwargs["prompt"], "question 1, put better")

    def test_the_first_reply_of_a_long_thread(self):
        self.runtime.hold = hold = threading.Event()
        self.addCleanup(hold.set)
        answer = self.in_background(replaceFrom="q0", messageId="new")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        self.assertEqual((self.saved(), self.messages()), (self.before, self.before))  # the app may quit here
        hold.set()
        self.assertTrue(answer()[-1]["done"])
        self.assertEqual([m["id"] for m in self.saved()], ["new", "new-reply"])

    def test_stopped_failed_or_refused_before_the_first_word_leaves_the_thread_as_it_was(self):
        def stopped():
            self.runtime.hold = threading.Event()
            answer = self.in_background(replaceFrom="q0")
            self.wait_until(lambda: self.runtime.streams == 5, "the engine")
            self.cancel()
            self.runtime.hold.set()
            last = answer()[-1]
            self.assertTrue(last["cancelled"])
            return last

        def failed():
            self.runtime.hold, self.runtime.fail_at = None, 0
            last = self.stream("question 0", replaceFrom="q0")[-1]
            self.assertEqual(last["error"], "the engine broke")
            return last

        def blank():
            self.runtime.fail_at = None
            with mock.patch.object(self.runtime, "stream_generate", lambda **kwargs: iter([
                    mock.Mock(text="\n", reasoning="Hm.", reasoning_done=False, token_logprobs=None, done=False)])):
                last = self.stream("question 0", replaceFrom="q0")[-1]
            self.assertIn("as it was", last["error"])
            return last

        def out_of_memory():
            with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(0.1, 99.0)):
                last = self.stream("question 0", replaceFrom="q0")[-1]
            self.assertIn("error", last)

        for ends in (stopped, failed, blank, out_of_memory):
            with self.subTest(ends.__name__):
                last = ends()
                self.assertEqual(self.saved(), self.before)
                if last is not None:
                    self.assertEqual(last["session"]["messages"], self.before)
                self.assertEqual(self.state.active_requests, 0)

        with self.subTest("no model"):
            self.runtime.loaded_model = None
            with mock.patch.object(self.state, "load_model", side_effect=RuntimeError("no room")):
                response = self.client.post("/api/chat/generate/stream", json={
                    "sessionId": self.session_id, "prompt": "question 0", "replaceFrom": "q0", "modelRef": "acme/x"})
            self.assertEqual(response.status_code, 500)
            self.assertEqual((self.saved(), self.messages()), (self.before, self.before))

    def test_cut_after_its_first_words_takes_the_place(self):
        self.runtime.words, self.runtime.fail_at = 5, 1
        last = self.stream("question 3", replaceFrom="q3", messageId="new")[-1]
        self.assertEqual(last["error"], "the engine broke")
        self.assertEqual([m["id"] for m in self.saved()][-3:], ["q2-reply", "new", "new-reply"])
        self.assertEqual((self.saved()[-1]["text"], self.saved()[-1]["cut"]["reason"]), ("word0 ", "failed"))

    def test_a_message_that_is_gone_is_not_sent_again(self):
        for fields, status in (({"replaceFrom": "q9"}, 409), ({"replaceFrom": "q0", "sessionId": "session-gone"}, 404)):
            for path in ("/api/chat/generate/stream", "/api/chat/generate"):
                with self.subTest(path=path, **fields):
                    response = self.client.post(path, json={"sessionId": self.session_id, "prompt": "question 0", **fields})
                    self.assertEqual(response.status_code, status)
        self.assertEqual([s["id"] for s in self.state.chat_sessions if s["id"] == "session-gone"], [])
        self.assertEqual((self.saved(), self.state.active_requests), (self.before, 0))

    def test_what_changes_meanwhile_is_respected(self):
        """The question is deleted: its new reply has no place. A message that came later stays."""
        self.runtime.hold = threading.Event()
        answer = self.in_background("question 3", replaceFrom="q3", messageId="new")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        later = {"id": "later", "role": "user", "text": "one more", "metrics": None}
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": [*self.before[2:], later]})
        self.runtime.hold.set()
        answer()
        self.assertEqual([m["id"] for m in self.saved()], ["q1", "q1-reply", "q2", "q2-reply", "new", "new-reply", "later"])
        self.runtime.hold = threading.Event()
        answer = self.in_background("question 1", replaceFrom="q1")
        self.wait_until(lambda: self.runtime.streams == 6, "the engine")
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": [{**later, "id": "newer"}]})
        self.runtime.hold.set()
        answer()
        self.assertEqual([m["id"] for m in self.saved()], ["newer"])

    def test_the_call_without_a_stream(self):
        self.runtime.fail_at = 0
        body = {"sessionId": self.session_id, "prompt": "question 2", "replaceFrom": "q2", "messageId": "new"}
        self.assertEqual(self.client.post("/api/chat/generate", json=body).status_code, 500)
        self.assertEqual(self.saved(), self.before)
        self.runtime.fail_at = None
        self.assertEqual(self.client.post("/api/chat/generate", json=body).status_code, 200)
        self.assertEqual([m["id"] for m in self.saved()], ["q0", "q0-reply", "q1", "q1-reply", "new", "new-reply"])
        self.assertEqual(len(self.runtime.last_generate_kwargs["history"]), 4)


    def test_the_first_words_are_shown_at_once(self):
        """A word on its own waited for the next one, so the page could stop a reply the thread already had words of."""
        self.runtime.words, self.runtime.pause = 3, 0
        events = self.stream("question 3", replaceFrom="q3")
        self.assertEqual([e["token"] for e in events if "token" in e], ["word0 ", "word1 word2 "])


class OneReplyAtATimeTests(_Thread):
    def test_no_retry_while_another_reply_is_written_in_the_chat(self):
        self.runtime.hold = hold = threading.Event()
        self.addCleanup(hold.set)
        answer = self.in_background("question 4", messageId="q4")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        for path in ("/api/chat/generate/stream", "/api/chat/generate"):
            response = self.client.post(path, json={"sessionId": self.session_id, "prompt": "question 0", "replaceFrom": "q0"})
            self.assertEqual((response.status_code, "still being written" in response.json()["detail"]), (409, True))
        self.assertEqual(self.state.active_requests, 1)
        hold.set()
        self.assertTrue(answer()[-1]["done"])  # the refusal did not end it
        self.assertEqual([m["id"] for m in self.saved()][-2:], ["q4", "q4-reply"])
        self.assertTrue(self.stream("question 0", replaceFrom="q0", messageId="new")[-1]["done"])

    def test_a_stopped_reply_does_not_stand_in_the_way(self):
        """Stop, then Retry of the same words at once: the engine still has the first turn."""
        self.runtime.hold = first = threading.Event()
        self.addCleanup(first.set)
        stopped = self.in_background("question 4", messageId="q4")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        self.cancel()
        self.runtime.hold = None
        self.assertTrue(self.stream("question 4", replaceFrom="q4", messageId="q5")[-1]["done"])
        first.set()
        stopped()
        self.settled()
        self.assertEqual([m["id"] for m in self.saved()][-3:], ["q3-reply", "q5", "q5-reply"])


class OwnPlaceTests(_Lock):
    """A turn's reply goes after its own message, whatever other message has the same words."""

    def test_two_messages_of_the_same_words(self):
        self.runtime.hold = first = threading.Event()
        self.addCleanup(first.set)
        stopped = threading.Thread(target=self.stream, args=("again",), kwargs={"messageId": "a"}, daemon=True)
        stopped.start()
        self.wait_until(lambda: self.runtime.streams == 2, "the engine")
        thread = json.loads(json.dumps(self.messages()))
        for sent_back, ids in (
            (thread, ["a", "a-reply"]),  # as the app sends it: every message with its id
            ([{**thread[-1], "id": "b"}], ["b"]),  # its message deleted, another one of the same words there
        ):
            with self.subTest(ids=ids):
                if not stopped.is_alive():
                    self.runtime.hold = first = threading.Event()
                    stopped = threading.Thread(target=self.stream, args=("again",), kwargs={"messageId": "c"}, daemon=True)
                    stopped.start()
                    self.wait_until(lambda: self.runtime.streams == 3, "the engine")
                self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": sent_back})
                first.set()
                stopped.join(WAIT)
                self.settled()
                self.assertEqual([m["id"] for m in self.saved()][-len(ids):], ids)
        self.assertEqual(len(self.saved()), 1)

    def test_the_words_so_far_sent_back_by_the_app_are_not_kept_twice(self):
        self.runtime.words, self.runtime.pause = 40, 0.02
        turn = threading.Thread(target=self.stream, args=("long",), kwargs={"messageId": "a"}, daemon=True)
        turn.start()
        self.wait_until(lambda: self.runtime.streams == 2, "the engine")
        so_far = [*self.messages(), {"id": "a-reply", "role": "assistant", "text": "word0 ", "metrics": None}]
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": so_far})
        turn.join(WAIT)
        self.settled()
        self.assertEqual([m["id"] for m in self.saved()][-2:], ["a", "a-reply"])
        self.assertEqual(len(self.saved()[-1]["text"].split()), 40)

    def test_every_message_has_an_id_of_its_own(self):
        """Chats of an earlier version have none; they get the same ones at every start."""
        from backend_service.state import ChaosEngineState
        from tests.test_backend_service import fake_library, fake_system_snapshot

        old = [{"role": role, "text": "hi", "metrics": None} for role in ("user", "assistant", "user")]
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": old})
        self.assertEqual(len({m["id"] for m in self.saved()}), 3)
        sessions = json.loads(self.sessions_path.read_text(encoding="utf-8"))
        sessions[0]["messages"] = [{**old[0]}, {**old[1], "id": "m2"}, {**old[2]}]
        self.sessions_path.write_text(json.dumps(sessions), encoding="utf-8")
        ids = []
        for _ in range(2):
            state = ChaosEngineState(
                system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
                settings_path=self.sessions_path.with_name("s.json"), benchmarks_path=self.sessions_path.with_name("b.json"),
                chat_sessions_path=self.sessions_path)
            ids.append([m["id"] for m in state.chat_sessions[0]["messages"]])
        self.assertEqual(ids[0], ids[1])
        self.assertEqual((len(set(ids[0])), ids[0][1]), (3, "m2"))
        self.stream("same id twice", messageId=self.messages()[0]["id"])
        self.assertEqual(len({m["id"] for m in self.saved()}), 5)


if __name__ == "__main__":
    unittest.main()
