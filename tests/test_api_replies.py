"""Replies over the OpenAI and the native model-server API: a failed stream says so (BC-16), and the native one passes on
tool calls and pictures (BC-15)."""

from __future__ import annotations

import json
import unittest
from unittest import mock

from backend_service.helpers.request_guards import RequestNotUsable
from backend_service.inference import StreamChunk
from tests.test_chat_turn_ends import _Base

CALL = {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Oslo"}'}}
NATIVE_CALL = {"function": {"name": "weather", "arguments": {"city": "Oslo"}}}
TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {}}}}]
ASK = {"messages": [{"role": "user", "content": "Weather in Oslo?"}]}


class FailedStreamTests(_Base):
    def v1(self):
        response = self.client.post("/v1/chat/completions", json={"stream": True, **ASK})
        return [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]

    def native(self, path="/api/chat", **body):
        return [json.loads(line) for line in self.client.post(path, json=body or ASK).text.splitlines()]

    def test_the_openai_stream_ends_with_an_error_event(self):
        self.runtime.fail_at = 2
        for error, kind in ((OSError("connection reset"), "server_error"),
                            (RequestNotUsable("too long"), "invalid_request_error")):
            with self.subTest(kind):
                self.runtime.error = error
                events = self.v1()
                self.assertEqual(json.loads(events[-1]), {"error": {
                    "message": str(error), "type": kind, "param": None, "code": None}})
                self.assertIn("word1", events[-2])
                self.assertNotIn("[DONE]", events)

    def test_the_native_stream_ends_with_an_error_line_instead_of_a_normal_stop(self):
        self.runtime.fail_at = 2
        self.runtime.error = OSError("connection reset")
        for path, body in (("/api/chat", ASK), ("/api/generate", {"prompt": "hi"})):
            with self.subTest(path):
                lines = self.native(path, **body)
                self.assertEqual(lines[-1], {"error": "connection reset"})
                self.assertFalse(any(line.get("done") for line in lines))
                self.assertEqual(len(lines), 3)

    def test_a_whole_native_stream_ends_with_done(self):
        self.runtime.words = 2
        lines = self.native()
        self.assertEqual([line["done"] for line in lines], [False, False, True])
        self.assertEqual((lines[-1]["done_reason"], lines[-1]["message"]["content"]), ("stop", ""))
        lines = self.native("/api/generate", prompt="hi")
        self.assertEqual("".join(line["response"] for line in lines), "word0 word1 ")
        self.assertEqual(lines[-1]["context"], [])


class NativeToolAndPictureTests(_Base):
    def test_tool_calls_are_in_the_answer(self):
        from backend_service.inference import GenerationResult

        result = GenerationResult(text="", finishReason="tool_calls", promptTokens=1, completionTokens=1, totalTokens=2,
                                  tokS=1.0, responseSeconds=1.0, tool_calls=[CALL])
        with mock.patch.object(self.runtime, "generate", return_value=result):
            body = self.client.post("/api/chat", json={"stream": False, "tools": TOOLS, **ASK}).json()
        self.assertEqual(body["message"], {"role": "assistant", "content": "", "tool_calls": [NATIVE_CALL]})
        self.assertEqual((body["done"], body["done_reason"]), (True, "stop"))

        chunks = [StreamChunk(text="One moment. "), StreamChunk(done=True, finish_reason="tool_calls", tool_calls=[CALL])]
        with mock.patch.object(self.runtime, "stream_generate", return_value=iter(chunks)):
            lines = [json.loads(line) for line in
                     self.client.post("/api/chat", json={"tools": TOOLS, **ASK}).text.splitlines()]
        self.assertEqual([line["message"].get("tool_calls") for line in lines if "tool_calls" in line["message"]],
                         [[NATIVE_CALL]])
        self.assertIn("One moment.", "".join(line["message"]["content"] for line in lines))
        self.assertEqual((lines[-1]["done"], lines[-1]["done_reason"]), (True, "stop"))

    def test_the_results_of_two_calls_go_back_to_their_calls(self):
        other = {"function": {"name": "time", "arguments": {}}}
        self.client.post("/api/chat", json={"stream": False, "messages": [
            *ASK["messages"],
            {"role": "assistant", "content": "", "tool_calls": [NATIVE_CALL, other]},
            {"role": "tool", "content": "noon", "tool_name": "time"},
            {"role": "tool", "content": "4 degrees"},
        ]})
        sent = self.runtime.last_generate_kwargs
        self.assertEqual(sent["prompt"], "")
        calls, noon, degrees = sent["history"][1:]
        self.assertEqual([call["function"] for call in calls["tool_calls"]],
                         [CALL["function"], {"name": "time", "arguments": "{}"}])
        self.assertEqual([noon["tool_call_id"], degrees["tool_call_id"]],
                         [calls["tool_calls"][1]["id"], calls["tool_calls"][0]["id"]])

    def test_pictures_reach_the_model(self):
        self.runtime.loaded_model.visionEnabled = True
        for path, body in (
            ("/api/chat", {"messages": [{"role": "user", "content": "What is this?", "images": ["aGk="]}]}),
            ("/api/generate", {"prompt": "What is this?", "images": ["aGk="]}),
        ):
            with self.subTest(path):
                self.client.post(path, json={"stream": False, **body})
                sent = self.runtime.last_generate_kwargs
                self.assertEqual((sent["prompt"], sent["images"]), ("What is this?", ["aGk="]))


if __name__ == "__main__":
    unittest.main()
