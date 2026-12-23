"""Retry sends a message of the chat once more. Nothing saved goes before the new reply has words (chat-end QA 1), it
waits for no reply that is still being written (QA 2), and every turn finds its place by its message's id (QA 5)."""

from __future__ import annotations

import json
import threading
import time
import unittest
from unittest import mock

from backend_service.inference import StreamChunk
from backend_service.state import generation
from backend_service.state.replies import on_own_thread, reply_running
from backend_service.tools import studio_live
from tests.test_chat_state_lock import VARIANT, GatedRuntime, _Lock
from tests.test_chat_studio_tools import call, result
from tests.test_chat_turn_ends import WAIT, Served, _Base
from tests.test_keep_going_integration import Harness as LeadHarness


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

    def shown_from(self, n):
        """What a window that shows the whole chat sends for a retry of question ``n``."""
        return [m["id"] for m in self.before[2 * n:]]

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
            last = self.stream("question 1, put better", replaces=self.shown_from(1), messageId="new")[-1]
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
        answer = self.in_background(replaces=self.shown_from(0), messageId="new")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        self.assertEqual((self.saved(), self.messages()), (self.before, self.before))  # the app may quit here
        hold.set()
        self.assertTrue(answer()[-1]["done"])
        self.assertEqual([m["id"] for m in self.saved()], ["new", "new-reply"])

    def test_stopped_failed_or_refused_before_the_first_word_leaves_the_thread_as_it_was(self):
        def stopped():
            self.runtime.hold = threading.Event()
            answer = self.in_background(replaces=self.shown_from(0))
            self.wait_until(lambda: self.runtime.streams == 5, "the engine")
            self.cancel()
            self.runtime.hold.set()
            last = answer()[-1]
            self.assertTrue(last["cancelled"])
            return last

        def failed():
            self.runtime.hold, self.runtime.fail_at = None, 0
            last = self.stream("question 0", replaces=self.shown_from(0))[-1]
            self.assertEqual(last["error"], "the engine broke")
            return last

        def blank():
            self.runtime.fail_at = None
            with mock.patch.object(self.runtime, "stream_generate", lambda **kwargs: iter([
                    mock.Mock(text="\n", reasoning="Hm.", reasoning_done=False, token_logprobs=None, done=False)])):
                last = self.stream("question 0", replaces=self.shown_from(0))[-1]
            self.assertIn("as it was", last["error"])
            return last

        def out_of_memory():
            with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(0.1, 99.0)):
                last = self.stream("question 0", replaces=self.shown_from(0))[-1]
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
                    "sessionId": self.session_id, "prompt": "question 0", "replaces": self.shown_from(0), "modelRef": "acme/x"})
            self.assertEqual(response.status_code, 500)
            self.assertEqual((self.saved(), self.messages()), (self.before, self.before))

    def test_cut_after_its_first_words_takes_the_place(self):
        self.runtime.words, self.runtime.fail_at = 5, 1
        last = self.stream("question 3", replaces=self.shown_from(3), messageId="new")[-1]
        self.assertEqual(last["error"], "the engine broke")
        self.assertEqual([m["id"] for m in self.saved()][-3:], ["q2-reply", "new", "new-reply"])
        self.assertEqual((self.saved()[-1]["text"], self.saved()[-1]["cut"]["reason"]), ("word0 ", "failed"))

    def test_a_message_that_is_gone_is_not_sent_again(self):
        for fields, status in (({"replaces": ["q9", "q0"]}, 409), ({"replaces": ["q0"], "sessionId": "session-gone"}, 404)):
            for path in ("/api/chat/generate/stream", "/api/chat/generate"):
                with self.subTest(path=path, **fields):
                    response = self.client.post(path, json={"sessionId": self.session_id, "prompt": "question 0", **fields})
                    self.assertEqual(response.status_code, status)
        self.assertEqual([s["id"] for s in self.state.chat_sessions if s["id"] == "session-gone"], [])
        self.assertEqual((self.saved(), self.state.active_requests), (self.before, 0))

    def test_what_changes_meanwhile_is_respected(self):
        """A message that came later stays. When all that the new reply should replace is gone, it goes to the end."""
        self.runtime.hold = threading.Event()
        answer = self.in_background("question 3", replaces=self.shown_from(3), messageId="new")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        later = {"id": "later", "role": "user", "text": "one more", "metrics": None}
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": [*self.before[2:], later]})
        self.runtime.hold.set()
        answer()
        self.assertEqual([m["id"] for m in self.saved()], ["q1", "q1-reply", "q2", "q2-reply", "new", "new-reply", "later"])
        self.runtime.hold = threading.Event()
        answer = self.in_background("question 1", replaces=self.shown_from(1), messageId="new1")
        self.wait_until(lambda: self.runtime.streams == 6, "the engine")
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": [{**later, "id": "newer"}]})
        self.runtime.hold.set()
        answer()
        self.assertEqual([m["id"] for m in self.saved()], ["newer", "new1", "new1-reply"])

    def test_a_message_the_window_did_not_show_stays(self):
        last = self.stream("question 1", replaces=["q1", "q1-reply", "q2"], messageId="new")[-1]
        self.assertEqual([m["id"] for m in self.saved()], ["q0", "q0-reply", "new", "new-reply", "q2-reply", "q3", "q3-reply"])
        self.assertEqual(last["session"]["messages"], self.saved())

    def test_the_call_without_a_stream(self):
        self.runtime.fail_at = 0
        body = {"sessionId": self.session_id, "prompt": "question 2", "replaces": self.shown_from(2), "messageId": "new"}
        self.assertEqual(self.client.post("/api/chat/generate", json=body).status_code, 500)
        self.assertEqual(self.saved(), self.before)
        self.runtime.fail_at = None
        self.assertEqual(self.client.post("/api/chat/generate", json=body).status_code, 200)
        self.assertEqual([m["id"] for m in self.saved()], ["q0", "q0-reply", "q1", "q1-reply", "new", "new-reply"])
        self.assertEqual(len(self.runtime.last_generate_kwargs["history"]), 4)


    def test_the_first_words_are_shown_at_once(self):
        """A word on its own waited for the next one, so the page could stop a reply the thread already had words of."""
        self.runtime.words, self.runtime.pause = 3, 0
        events = self.stream("question 3", replaces=self.shown_from(3))
        self.assertEqual([e["token"] for e in events if "token" in e], ["word0 ", "word1 word2 "])


class LeavingWindowTests(Served, _Thread):
    """The window that asked for a Retry is reloaded or closed, or loses its connection."""

    def leave(self, *, wait_for, first_words=None):
        """Ask for a Retry of the first question, leave, and let the engine write."""
        self.runtime.hold = hold = threading.Event()
        self.runtime.words, self.runtime.pause = 60, 0.02
        self.addCleanup(hold.set)
        if first_words:
            hold.set()
        self.start_and_drop("/api/chat/generate/stream", {
            "sessionId": self.session_id, "prompt": "question 0", "replaces": self.shown_from(0), "messageId": "new"},
            wait_for=wait_for)
        left = time.monotonic()
        while reply_running(self.state, self.session_id) and time.monotonic() < left + 1:
            time.sleep(0.01)
        took = time.monotonic() - left
        hold.set()
        self.settled()
        return took

    def test_before_the_first_word_nothing_saved_changes(self):
        took = self.leave(wait_for="prompt_eval")
        self.assertEqual((self.saved(), self.messages()), (self.before, self.before))
        self.assertLess(took, 1)  # known at once, not with the next sign of life

    def test_after_the_first_word_the_new_reply_takes_the_place(self):
        self.leave(wait_for='"token"', first_words=True)
        self.assertEqual([m["id"] for m in self.saved()], ["new", "new-reply"])
        self.assertEqual(self.saved()[-1]["cut"], {"reason": "stopped"})

    def test_words_that_no_window_was_given_change_nothing(self):
        """The window leaves while the first word is on its way to it."""
        captured = {}
        with mock.patch.object(generation, "StreamingResponse", lambda body, **kw: captured.update(body=body, **kw)):
            self.runtime.words, self.runtime.pause = 60, 0.02
            self.state.generate_stream(generation.GenerateRequest(
                sessionId=self.session_id, prompt="question 0", replaces=self.shown_from(0)))
        self.wait_until(lambda: "word0" in (studio_live.partial(self.session_id) or {}).get("text", ""), "the first word")
        captured["gone"].set()
        self.settled()
        self.assertEqual(self.saved(), self.before)


    def test_a_frame_whose_reader_left_was_not_given(self):
        gone, given = threading.Event(), []
        frames = on_own_thread(iter("abc"), name="frames", gone=gone, stopped=gone.is_set, given=given.append)
        self.assertEqual((next(frames), next(frames)), ("a", "b"))
        gone.set()
        list(frames)
        self.assertEqual(given, ["a"])


class LeavingLeadWindowTests(LeadHarness):
    """A turn with the studio tools goes on without its window, but not a Retry whose words that window never got."""

    def test_before_the_first_word_it_stops_and_nothing_saved_changes(self):
        self.send("Make it rain", messageId="q0")
        before = json.loads(json.dumps(self.messages()))
        asked, go = threading.Event(), threading.Event()
        self.addCleanup(go.set)
        look = result("", [call("storyboard_project", {"action": "get", "project_id": self.pid}, "c1")])
        self.use(lambda model, history: (asked.set(), go.wait(WAIT), look if model.steps == 1 else result("New."))[-1])
        captured = {}
        with mock.patch.object(generation, "StreamingResponse", lambda body, **kw: captured.update(body=body, **kw)):
            self.state.generate_stream(generation.GenerateRequest(
                sessionId=self.sid, prompt="Make it rain", replaces=[m["id"] for m in before]), self.app_request())
        self.assertTrue(asked.wait(WAIT))
        captured["gone"].set()  # the window is reloaded
        go.set()
        for frame in captured["body"]:
            pass
        deadline = time.monotonic() + WAIT
        while reply_running(self.state, self.sid) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual((self.messages(), self.state.runtime.steps), (before, 1))


class OneReplyAtATimeTests(_Thread):
    def test_no_retry_while_another_reply_is_written_in_the_chat(self):
        self.runtime.hold = hold = threading.Event()
        self.addCleanup(hold.set)
        answer = self.in_background("question 4", messageId="q4")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        for path in ("/api/chat/generate/stream", "/api/chat/generate"):
            response = self.client.post(path, json={"sessionId": self.session_id, "prompt": "question 0", "replaces": self.shown_from(0)})
            self.assertEqual((response.status_code, "still being written" in response.json()["detail"]), (409, True))
        self.assertEqual(self.state.active_requests, 1)
        hold.set()
        self.assertTrue(answer()[-1]["done"])  # the refusal did not end it
        self.assertEqual([m["id"] for m in self.saved()][-2:], ["q4", "q4-reply"])
        self.assertTrue(self.stream("question 0", replaces=self.shown_from(0), messageId="new")[-1]["done"])

    def test_a_stopped_reply_does_not_stand_in_the_way(self):
        """Stop, then Retry of the same words at once: the engine still has the first turn."""
        self.runtime.hold = first = threading.Event()
        self.addCleanup(first.set)
        stopped = self.in_background("question 4", messageId="q4")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        self.cancel()
        self.runtime.hold = None
        self.assertTrue(self.stream("question 4", replaces=["q4"], messageId="q5")[-1]["done"])
        first.set()
        stopped()
        self.settled()
        self.assertEqual([m["id"] for m in self.saved()][-3:], ["q3-reply", "q5", "q5-reply"])


class RestartTests(_Thread):
    def test_a_restart_would_end_each_of_them(self):
        """A reply being written, one that was stopped and is not finished yet, and a Retry before its first word."""
        def replies():
            return self.client.get("/api/running-work").json()["replies"]

        self.assertEqual(replies(), 0)
        for stop, fields in ((False, {}), (True, {}), (False, {"replaces": self.shown_from(3)})):
            with self.subTest(stop=stop, **fields):
                self.runtime.hold = hold = threading.Event()
                self.addCleanup(hold.set)
                streams = self.runtime.streams
                answer = self.in_background("question 3", **fields)
                self.wait_until(lambda: self.runtime.streams > streams, "the engine")
                if stop:
                    self.cancel()
                self.assertEqual(replies(), 1)
                hold.set()
                answer()
                self.settled()
                self.assertEqual(replies(), 0)


class StoppedReplyThatEndsLateTests(_Thread):
    """Stop after the first words, and the engine is slow to let go. Meanwhile the window may show the saved chat again
    or what it was given of the reply, and the user asks once more. The newest reply takes the place, whichever of them
    ends first, and no other reply is lost."""

    def retry(self, message_id, replaces, prompt="question 3"):
        """Give the first word of a reply, then no more until the event returned is set."""
        go, written = threading.Event(), threading.Event()
        self.addCleanup(go.set)

        def stream_generate(**kwargs):
            yield StreamChunk(text=f"{message_id} ")
            written.set()
            go.wait(WAIT)
            yield StreamChunk(text="more")
            yield StreamChunk(done=True, finish_reason="stop")

        with mock.patch.object(self.runtime, "stream_generate", stream_generate):
            answer = self.in_background(prompt, replaces=replaces, messageId=message_id)
            self.assertTrue(written.wait(WAIT))
        return go, answer

    def finish(self, turn):
        go, answer = turn
        go.set()
        return answer()

    def test_both_orders(self):
        for shows, replaces in (("the saved chat", ["q3", "q3-reply"]), ("the stopped reply", ["one", "one-reply"])):
            for order in ((0, 1), (1, 0)):
                with self.subTest(shows=shows, order=order):
                    self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": self.before})
                    turns = [self.retry("one", ["q3", "q3-reply"])]
                    self.cancel()
                    turns.append(self.retry("two", replaces))
                    for n in order:
                        self.finish(turns[n])
                    self.settled()
                    self.assertEqual(self.saved()[:6], self.before[:6])
                    self.assertEqual([(m["id"], m["text"]) for m in self.saved()[6:]],
                                     [("two", "question 3"), ("two-reply", "two more")])

    def test_a_third_one(self):
        for names, order in (("q3", (0, 2, 1)), ("one", (0, 2, 1)), ("two", (0, 2, 1)), ("two", (2, 1, 0)), ("q3", (2, 0, 1))):
            with self.subTest(names=names, order=order):
                self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": self.before})
                turns = []
                for message_id in ("one", "two"):
                    turns.append(self.retry(message_id, ["q3", "q3-reply"]))
                    self.cancel()
                if names == "one":  # shown once it is saved
                    self.finish(turns[0])
                turns.append(self.retry("three", [names, f"{names}-reply"]))
                for n in order:
                    self.finish(turns[n])
                self.settled()
                self.assertEqual([m["id"] for m in self.saved()[6:]], ["three", "three-reply"])

    def test_the_newer_one_has_no_words(self):
        """It replaces nothing, so what there was of the first one stays."""
        first = self.retry("one", ["q3", "q3-reply"])
        self.cancel()
        self.runtime.fail_at = 0
        self.assertIn("error", self.stream("question 3", replaces=["q3", "q3-reply"], messageId="two")[-1])
        self.finish(first)
        self.settled()
        self.assertEqual([m["id"] for m in self.saved()[6:]], ["one", "one-reply"])

    def test_the_retry_of_another_question_loses_neither(self):
        for order in ((0, 1), (1, 0)):
            with self.subTest(order=order):
                self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": self.before})
                turns = [self.retry("one", self.shown_from(1), "question 1")]
                self.cancel()
                turns.append(self.retry("two", self.shown_from(3)))
                for n in order:
                    self.finish(turns[n])
                self.settled()
                self.assertEqual([m["id"] for m in self.saved()], ["q0", "q0-reply", "one", "one-reply", "two", "two-reply"])

    def test_a_later_reply_that_goes_with_an_earlier_one_does_not_come_back(self):
        """The person agreed that everything after the first question goes. A stopped reply to a later message, or a
        stopped Retry of one, may be saved before or after the new reply is."""
        saved_ids = [m["id"] for m in self.before]
        for later, replaces, shows in (
            ("q4", None, [*saved_ids, "q4", "q4-reply"]),
            ("q4", None, [*saved_ids, "q4"]),  # the reply is not in the window
            ("one", ["q3", "q3-reply"], saved_ids),
            ("one", ["q3", "q3-reply"], [*saved_ids[:-2], "one", "one-reply"]),
        ):
            for order in ((0, 1), (1, 0)):
                with self.subTest(later=later, shows=shows, order=order):
                    self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": self.before})
                    turns = [self.retry(later, replaces)]
                    self.cancel()
                    turns.append(self.retry("two", shows, "question 0"))
                    for n in order:
                        self.finish(turns[n])
                    self.settled()
                    self.assertEqual([m["id"] for m in self.saved()], ["two", "two-reply"])

    def test_the_later_one_stays_when_the_earlier_one_has_no_words(self):
        later = self.retry("q4", None)
        self.cancel()
        self.runtime.fail_at = 0
        shows = [*(m["id"] for m in self.before), "q4", "q4-reply"]
        self.assertIn("error", self.stream("question 0", replaces=shows, messageId="two")[-1])
        self.finish(later)
        self.settled()
        self.assertEqual([m["id"] for m in self.saved()], shows)

    def test_what_is_deleted_before_it_is_saved_does_not_come_back(self):
        for deleted, left in ((["one-reply"], ["one"]), (["one"], ["one-reply"]), (["one-reply", "one"], [])):
            with self.subTest(deleted=deleted):
                self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": self.before})
                turn = self.retry("one", ["q3", "q3-reply"])
                self.cancel()
                for message_id in deleted:
                    self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"deleteMessage": message_id})
                self.finish(turn)
                self.settled()
                self.assertEqual([m["id"] for m in self.saved()[6:]], left)

    def test_the_same_for_a_new_message(self):
        for deleted, left in ((["one-reply"], ["one"]), (["one"], ["one-reply"]), (["one", "one-reply"], [])):
            with self.subTest(deleted=deleted):
                self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": self.before})
                turn = self.retry("one", None)
                self.cancel()
                for message_id in deleted:
                    self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"deleteMessage": message_id})
                self.finish(turn)
                self.settled()
                self.assertEqual([m["id"] for m in self.saved()[8:]], left)

    def test_a_reply_that_was_not_listed(self):
        """The window did not show it: it goes with its question all the same."""
        self.stream("question 3", replaces=["q3"], messageId="new")
        self.assertEqual([m["id"] for m in self.saved()[5:]], ["q2-reply", "new", "new-reply"])


class DeleteTests(_Thread):
    """One message is deleted by its id: a window may show fewer than are saved, and the others are not its to remove."""

    def delete(self, message_id):
        response = self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"deleteMessage": message_id})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["session"]["messages"], self.saved())
        return [m["id"] for m in self.saved()]

    def test_only_that_one_goes(self):
        left = [m["id"] for m in self.before]
        for gone in ("q1-reply", "q0", "q3-reply"):
            left.remove(gone)
            self.assertEqual(self.delete(gone), left)
        self.assertEqual(self.saved(), [m for m in self.before if m["id"] in left])
        self.assertEqual(self.delete("q0"), left)  # another window was first

    def test_while_a_reply_is_written_in_another_chat(self):
        other = self.client.post("/api/chat/sessions", json={}).json()["session"]["id"]
        self.runtime.hold = threading.Event()
        self.addCleanup(self.runtime.hold.set)
        answer = self.in_background("meanwhile", sessionId=other, messageId="o")
        self.wait_until(lambda: self.runtime.streams == 5, "the engine")
        left = [m["id"] for m in self.before if m["id"] != "q2"]
        self.assertEqual(self.delete("q2"), left)
        self.runtime.hold.set()
        self.assertEqual([m["id"] for m in answer()[-1]["session"]["messages"]], ["o", "o-reply"])
        self.assertEqual([m["id"] for m in self.saved()], left)

    def test_messages_that_were_joined_to_the_chat_by_a_save_can_be_deleted_too(self):
        """A chats file that was locked at the start is read at a later save, which puts its messages before those the
        window shows. They may have no id yet."""
        import backend_service.app as app

        real = app._save_chat_sessions
        for disk_full in (False, True):
            with self.subTest(disk_full=disk_full):
                joined = []

                def save(sessions, path):
                    if not joined:
                        joined.append({"role": "user", "text": f"earlier, {disk_full}", "metrics": None})
                        next(s for s in sessions if s["id"] == self.session_id)["messages"][:0] = joined
                        if disk_full:
                            raise OSError("no space left")
                    real(sessions, path)

                with mock.patch.object(app, "_save_chat_sessions", save):
                    self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"title": "Tides"})
                    shown = next(s for s in self.client.get("/api/workspace").json()["chatSessions"]
                                 if s["id"] == self.session_id)["messages"]
                    self.assertEqual(shown[0]["text"], joined[0]["text"])
                    if not disk_full:
                        self.assertEqual(shown, self.saved())
                    self.assertEqual(self.delete(shown[0]["id"]), [m["id"] for m in self.before])

    def test_ids_a_client_sent_twice_or_as_numbers(self):
        sent = [{"id": n, "role": "user", "text": f"{place}", "metrics": None} for place, n in enumerate((7, "a", "a", ""))]
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": sent})
        ids = [m["id"] for m in self.saved()]
        self.assertEqual((len(set(ids)), ids[1]), (4, "a"))
        for gone in ids[:-1]:
            ids.remove(gone)
            self.assertEqual(self.delete(gone), ids)


class NamedMessageTests(_Thread):
    """Another answer, a review and a fork are for the message with the id the window sends, wherever it is in the chat
    by now. The position counts only when no id is sent."""

    def setUp(self):
        super().setUp()
        # Two messages the window does not show: it has q0-reply at 1 and q1-reply at 3.
        older = [{"id": "o", "role": "user", "text": "older question", "metrics": None},
                 {"id": "o-reply", "role": "assistant", "text": "older answer", "metrics": None}]
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": [*older, *self.before]})
        self.before = self.saved()

    def post(self, path, **body):
        return self.client.post(f"/api/chat/sessions/{self.session_id}/{path}", json=body)

    def with_variants(self):
        return [m["id"] for m in self.saved() if m.get("variants")]

    def test_another_answer_and_a_review_go_to_the_message_that_was_shown(self):
        for path, body in (("variants", {**VARIANT, "messageIndex": 3}), ("delve/3", {})):
            with self.subTest(path):
                self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": self.before})
                self.assertEqual(self.post(path, **body, messageId="q1-reply").status_code, 200)
                self.assertEqual(self.with_variants(), ["q1-reply"])
                asked = self.runtime.last_generate_kwargs
                read = [m["text"] for m in asked["history"]] + [asked["prompt"]]
                self.assertIn("question 1", read)
                self.assertNotIn("question 2", read)

    def test_a_fork_ends_at_the_message_that_was_shown(self):
        fork = self.post("fork", forkAtMessageIndex=1, messageId="q0-reply").json()["session"]
        self.assertEqual([m["id"] for m in fork["messages"]], ["o", "o-reply", "q0", "q0-reply"])
        self.assertEqual(fork["forkedAtMessageIndex"], 3)

    def test_a_position_past_the_end_does_not_matter_with_an_id(self):
        self.assertEqual(self.post("fork", forkAtMessageIndex=99, messageId="o-reply").status_code, 200)

    def test_the_position_alone_still_works(self):
        self.assertEqual(self.post("variants", **{**VARIANT, "messageIndex": 3}).status_code, 200)
        self.assertEqual(self.client.post(f"/api/chat/sessions/{self.session_id}/delve/5").status_code, 200)  # no body
        self.assertEqual(self.with_variants(), ["q0-reply", "q1-reply"])
        self.assertEqual(len(self.post("fork", forkAtMessageIndex=1).json()["session"]["messages"]), 2)

    def test_a_message_that_is_gone_is_said_as_for_a_retry(self):
        retry = self.client.post("/api/chat/generate", json={
            "sessionId": self.session_id, "prompt": "question 0", "replaces": ["gone"]})
        chats = len(self.state.chat_sessions)
        for gone in ("gone", ""):  # empty: the window shows one that was never saved
            for path, body in (("variants", VARIANT), ("delve/1", {}), ("fork", {"forkAtMessageIndex": 1})):
                with self.subTest(path, gone=gone):
                    response = self.post(path, **body, messageId=gone)
                    self.assertEqual((response.status_code, response.json()), (409, retry.json()))
        self.assertEqual((self.saved(), len(self.state.chat_sessions), self.state.active_requests), (self.before, chats, 0))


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
            # Its message is gone, and another one of the same words is there: the reply is not that one's.
            ([{**thread[-1], "id": "b"}, {"id": "b-reply", "role": "assistant", "text": "yes", "metrics": None}],
             ["b", "b-reply", "c-reply"]),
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
        self.assertEqual(len(self.saved()), 3)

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
        given = {m["id"] for m in self.saved()}
        self.assertEqual(len(given), 3)
        self.client.patch(f"/api/chat/sessions/{self.session_id}", json={"messages": old})
        # A saved chat may be joined with the one a window has of it, so no id is given to two messages.
        self.assertFalse(given & {m["id"] for m in self.saved()})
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
