"""What the chat keeps of a reply: its answer without a stray closing tag (CHAT-09). The engine is a stand-in."""

from __future__ import annotations

from backend_service.inference import StreamChunk
from backend_service.inference.base import GenerationResult
from tests.test_chat_both_ways import WAYS, _BothWays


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
