"""What the chat keeps of a reply: its answer without a stray closing tag (CHAT-09), how many
messages the model did not get (CHAT-06), and that it ended at the limit (CHAT-08). The engine is a stand-in."""

from __future__ import annotations

from backend_service.inference import StreamChunk
from backend_service.inference.base import GenerationResult
from tests.test_chat_both_ways import WAYS, _BothWays
from tests.test_chat_overflow import KNOWN, UNKNOWN, _FullContext


class StrayTagTests(_BothWays):
    def says(self, text):
        self.runtime.generate = lambda **_ask: GenerationResult(
            text=text, finishReason="stop", promptTokens=1, completionTokens=1, totalTokens=2, tokS=1.0,
            responseSeconds=0.1, runtimeNote=None)

        def stream(**_ask):
            for piece in (text[:12], text[12:]):
                yield StreamChunk(text=piece)
            yield StreamChunk(done=True, finish_reason="stop")

        self.runtime.stream_generate = stream

    def test_the_answer_is_kept_without_the_tag_and_what_stood_before_it(self):
        self.says("5 + 7 = 12</think>5 + 7 = 12.")
        for way in WAYS:
            for thinking in ("off", "auto"):
                with self.subTest(way, thinking=thinking):
                    chat = self.new_chat()
                    reply, _why = self.ask(way, "5 + 7?", chat, thinkingMode=thinking)
                    self.assertEqual(reply["text"], "5 + 7 = 12.")
                    kept = next(s for s in self.state.chat_sessions if s["id"] == chat)["messages"][1]
                    self.assertEqual(kept["text"], "5 + 7 = 12.")
                    if way == "streamed":  # the other way keeps no thoughts
                        self.assertEqual(kept.get("reasoning"), "5 + 7 = 12" if thinking == "auto" else None)

    def test_the_answer_of_a_second_model_too(self):
        self.says("5 + 7 = 12</think>5 + 7 = 12.")
        chat = self.new_chat()
        self.ask("streamed", "5 + 7?", chat)
        answer = self.client.post(f"/api/chat/sessions/{chat}/variants", json={
            "messageIndex": 1, "modelRef": self.runtime.loaded_model.ref, "modelName": "Second", "source": "catalog",
            "backend": "mock"})
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(answer.json()["session"]["messages"][1]["variants"][0]["text"], "5 + 7 = 12.")


class LeftOutTests(_FullContext):
    def test_the_reply_says_how_many_messages_the_model_did_not_get(self):
        long = KNOWN * 40
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat("My code is ZEBRA-42.", "Noted.", *[long] * 10)
                reply, why = self.ask(way, "What is my code?", chat)
                self.assertTrue(reply, why)
                given = len(self.asked[-1]["history"])
                self.assertGreater(given, 0)
                self.assertEqual(reply["metrics"]["leftOutMessages"], 12 - given)
                self.assertEqual(self.thread(chat)[-1]["metrics"]["leftOutMessages"], 12 - given)

    def test_it_counts_what_goes_after_the_engine_refused_the_first_request(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat("My code is ZEBRA-42.", "Noted.", *[UNKNOWN * 40] * 4)
                reply, why = self.ask(way, "What is my code?", chat)
                self.assertTrue(reply, why)
                self.assertGreater(len(self.asked), 1)
                self.assertEqual(reply["metrics"]["leftOutMessages"], 6 - len(self.asked[-1]["history"]))

    def test_a_message_without_an_answer_that_does_not_fit_counts_too(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat("My name is Ada.", "Hello Ada!", KNOWN * 600)
                reply, why = self.ask(way, "Summarise the text I just sent.", chat)
                self.assertTrue(reply, why)
                self.assertEqual((len(self.asked[-1]["history"]), self.asked[-1]["prompt"]),
                                 (2, "Summarise the text I just sent."))
                self.assertEqual(reply["metrics"]["leftOutMessages"], 1)

    def test_nothing_is_said_when_all_went_along(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat("My name is Ada.", "Hello Ada!", "Where am I?", "", "Again?", "Again.")
                self.assertNotIn("leftOutMessages", self.ask(way, "What is my name?", chat)[0]["metrics"])
                chat = self.chat("My name is Ada.", "Hello Ada!")
                self.thread(chat).extend({"id": f"again{n}", "role": "user", "text": "Same words"} for n in range(2))
                self.assertNotIn("leftOutMessages", self.ask(way, "Same words", chat)[0]["metrics"])
                self.thread(chat).append({"id": "again2", "role": "assistant", "text": "Yes."})
                self.assertNotIn("leftOutMessages", self.ask(way, "Other words", chat)[0]["metrics"])


class LimitTests(_BothWays):
    def test_a_reply_with_tools_that_ended_at_the_limit_says_so(self):
        self.runtime.generate = lambda **_ask: GenerationResult(
            text="Once upon a", finishReason="length", promptTokens=9, completionTokens=60, totalTokens=69, tokS=1.0,
            responseSeconds=0.1, runtimeNote=None)
        reply, why = self.ask("streamed", "Tell me a story", enableTools=True, availableTools=["calculator"])
        self.assertTrue(reply, why)
        self.assertEqual((reply["metrics"]["finishReason"], reply["metrics"]["completionTokens"]), ("length", 60))
