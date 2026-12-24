"""SB-07: a chat message is answered in two ways, streamed or in one piece, and both take the same steps. The model gets
the same, the chat keeps the same, and what is refused or left out in one way is so in the other."""

from __future__ import annotations

import time
from unittest import mock

from backend_service.inference import LlamaCppEngine, LoadedModelInfo, RuntimeController, StreamChunk
from backend_service.inference.base import GenerationResult
from backend_service.state._helpers import _estimate_tokens
from tests.test_chat_turn_ends import _Base

WAYS = ("streamed", "in one piece")
PICTURE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"  # one red pixel


class _BothWays(_Base):
    def ask(self, way, prompt="hi", session_id=None, **fields):
        """The reply, or None and why there is none."""
        body = {"sessionId": session_id or self.session_id, "prompt": prompt, **fields}
        if way == "streamed":
            last = self.stream(**body)[-1]
            return last.get("assistant"), last.get("error")
        answer = self.client.post("/api/chat/generate", json=body).json()
        return answer.get("assistant"), answer.get("detail")

    def new_chat(self):
        return self.client.post("/api/chat/sessions", json={}).json()["session"]["id"]


class SharedStepsTests(_BothWays):
    def test_the_model_gets_the_same_and_the_chat_keeps_the_same(self):
        self.runtime.words, self.runtime.pause = 3, 0
        given, kept = [], []
        for way in WAYS:
            chat = self.new_chat()
            for prompt in ("Where to?", "And then?"):
                reply, _why = self.ask(way, prompt, chat, systemPrompt="Be brief.", thinkingMode="auto", topP=0.5,
                                       contextTokens=8192, maxTokens=64, title="A trip")
                self.assertTrue(reply["text"])
            session = next(s for s in self.state.chat_sessions if s["id"] == chat)
            words = session["messages"][1]["text"]
            model_got = {key: value for key, value in self.runtime.last_generate_kwargs.items() if value is not None}
            model_got["history"] = [m["text"].replace(words, "(reply)") for m in model_got["history"]]
            given.append(model_got)
            kept.append({key: value for key, value in session.items() if key not in ("id", "messages", "updatedAt")}
                        | {"roles": [m["role"] for m in session["messages"]]})
        self.assertEqual(given[0], given[1])
        self.assertEqual(given[0]["history"], ["Where to?", "(reply)"])
        self.assertEqual(kept[0], kept[1])
        self.assertEqual((kept[0]["thinkingMode"], kept[0]["contextTokens"]), ("auto", 8192))


class UnseenPicturesTests(_BothWays):
    """SB-18: with the real controller, which leaves the pictures out and says so. The streamed way took them out before
    it, so its reply said nothing; the log said that no engine takes pictures."""

    def setUp(self):
        super().setUp()
        controller = RuntimeController()
        self.info = LoadedModelInfo(
            ref="acme/tide-8b", name="Tide 8B", backend="gguf", source="library", engine="llama.cpp",
            cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False, fitModelInMemory=True,
            contextTokens=8192, loadedAt="10:00")
        engine = LlamaCppEngine(controller.capabilities)
        self.given = []

        def generate(**kwargs):
            self.given.append(kwargs["images"])
            return GenerationResult("A cat.", "stop", 1, 2, 3, 1.0, 1.0)

        def stream_generate(**kwargs):
            self.given.append(kwargs["images"])
            yield StreamChunk(text="A cat.")
            yield StreamChunk(done=True, finish_reason="stop")

        engine.generate, engine.stream_generate = generate, stream_generate
        engine.loaded_model = controller.loaded_model = self.info
        controller.engine = engine
        self.state.runtime = controller
        same_settings = mock.patch.object(self.state, "_should_reload_for_profile", return_value=False)
        same_settings.start()
        self.addCleanup(same_settings.stop)

    def logged(self):
        return [entry["message"] for entry in self.state.logs if "image" in entry["message"]]

    def test_the_reply_and_the_log_say_that_the_model_cannot_see_them(self):
        for way in WAYS:
            with self.subTest(way):
                self.state.logs.clear()
                reply, _why = self.ask(way, "What is this?", images=[PICTURE])
                self.assertIn("cannot read images, so 1 attached image was not sent", reply["metrics"]["runtimeNote"] or "")
                self.assertEqual(self.logged(), ["[Tide 8B] Left out 1 attached image(s): this model cannot see images, "
                                                 "as the llama.cpp engine runs it."])
        self.assertEqual(self.given, [None, None])

    def test_a_model_that_sees_gets_them(self):
        self.info.visionEnabled = True
        for way in WAYS:
            with self.subTest(way):
                reply, _why = self.ask(way, "What is this?", images=[PICTURE])
                self.assertIsNone(reply["metrics"]["runtimeNote"])
        self.assertEqual((self.given, self.logged()), ([[PICTURE], [PICTURE]], []))


class NoMemoryTests(_BothWays):
    SIGNALS = "backend_service.helpers.memory_gate.snapshot_memory_signals"

    def test_no_reply_starts_when_the_computer_has_no_memory_left(self):
        for way, kept in zip(WAYS, (["user"], [])):  # a window shows the message that got no reply; a script has the error
            with self.subTest(way):
                chat = self.new_chat()
                with mock.patch(self.SIGNALS, return_value=(0.1, 99.0)):
                    reply, why = self.ask(way, session_id=chat)
                self.assertIsNone(reply)
                self.assertIn("Only 0.1 GB of RAM available", why)
                self.assertIsNone(self.runtime.last_generate_kwargs)
                self.assertEqual(self.state.active_requests, 0)
                session = next(s for s in self.state.chat_sessions if s["id"] == chat)
                self.assertEqual([m["role"] for m in session["messages"]], kept)
                self.assertTrue(any("Memory gate refused generation: memory_gate_low_available" in entry["message"]
                                    for entry in self.state.logs))
                self.state.logs.clear()

    def test_the_refusal_is_told_apart_from_a_broken_engine(self):
        with mock.patch(self.SIGNALS, return_value=(0.1, 99.0)):
            response = self.client.post("/api/chat/generate", json={"sessionId": self.session_id, "prompt": "hi"})
        self.assertEqual(response.status_code, 503)  # as for a picture, a clip or a song

    def test_a_check_that_fails_stops_nothing(self):
        self.runtime.words = 1
        for way in WAYS:
            with self.subTest(way), mock.patch(self.SIGNALS, side_effect=OSError("no such sensor")):
                reply, _why = self.ask(way)
                self.assertTrue(reply["text"])
                self.assertTrue(any("Memory gate skipped due to error: no such sensor" in entry["message"]
                                    for entry in self.state.logs))
                self.state.logs.clear()


class DocumentsTests(_BothWays):
    def test_the_earlier_messages_leave_room_for_what_the_documents_say(self):
        """Only a streamed reply with tools counted the documents' text, so in a long chat the rest went over the context."""
        self.runtime.words = 1
        found = ("fact " * 1200, [{"docId": "d1", "docName": "Facts"}])
        for way in WAYS:
            with self.subTest(way):
                chat = self.new_chat()
                session = next(s for s in self.state.chat_sessions if s["id"] == chat)
                session["messages"] = [{"id": f"m{n}", "role": ("user", "assistant")[n % 2], "text": "word " * 600}
                                       for n in range(12)]
                with mock.patch.object(self.state, "_retrieve_session_context", return_value=found):
                    reply, _why = self.ask(way, session_id=chat, contextTokens=8192, maxTokens=512)
                self.assertEqual(reply["citations"], found[1])
                got = self.runtime.last_generate_kwargs
                self.assertIn("fact fact", got["system_prompt"])
                texts = [got["system_prompt"], got["prompt"], *(m["text"] for m in got["history"])]
                self.assertLessEqual(sum(map(_estimate_tokens, texts)) + 512, 8192)
                self.assertGreaterEqual(len(got["history"]), 4)  # and no more is dropped than that takes


class ToolReplyTests(_BothWays):
    def test_a_reply_with_tools_says_how_long_it_took(self):
        """In one piece it said 0 seconds."""
        from backend_service.agent import AgentResult

        def loop(**_kwargs):
            self.clock += 7
            return AgentResult(text="Four.", iterations=1, total_prompt_tokens=40, total_completion_tokens=2)

        def streamed_loop(**_kwargs):
            self.clock += 7
            yield {"token": "Four."}
            yield {"done": True, "prompt_tokens": 40, "completion_tokens": 2}

        self.clock = 100.0
        clock = mock.Mock(wraps=time, perf_counter=lambda: self.clock)
        with mock.patch("backend_service.agent.run_agent_loop", loop), \
                mock.patch("backend_service.agent.run_agent_loop_streaming", streamed_loop), \
                mock.patch("backend_service.state.generation.time", clock), \
                mock.patch("backend_service.state.chat_stream.time", clock):
            for way in WAYS:
                with self.subTest(way):
                    reply, _why = self.ask(way, enableTools=True)
                    self.assertEqual((reply["text"], reply["metrics"]["responseSeconds"]), ("Four.", 7.0))
