"""SB-07: a chat message is answered in two ways, streamed or in one piece, and both take the same steps. The model gets
the same, the chat keeps the same, and what is refused or left out in one way is so in the other."""

from __future__ import annotations

from unittest import mock

from backend_service.inference import LlamaCppEngine, LoadedModelInfo, RuntimeController, StreamChunk
from backend_service.inference.base import GenerationResult
from tests.test_chat_turn_ends import _Base

WAYS = ("streamed", "in one piece")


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
                reply, _why = self.ask(way, "What is this?", images=["aGk="])
                self.assertIn("cannot read images, so 1 attached image was not sent", reply["metrics"]["runtimeNote"] or "")
                self.assertEqual(self.logged(), ["[Tide 8B] Left out 1 attached image(s): this model cannot see images, "
                                                 "as the llama.cpp engine runs it."])
        self.assertEqual(self.given, [None, None])

    def test_a_model_that_sees_gets_them(self):
        self.info.visionEnabled = True
        for way in WAYS:
            with self.subTest(way):
                reply, _why = self.ask(way, "What is this?", images=["aGk="])
                self.assertIsNone(reply["metrics"]["runtimeNote"])
        self.assertEqual((self.given, self.logged()), ([["aGk="], ["aGk="]], []))
