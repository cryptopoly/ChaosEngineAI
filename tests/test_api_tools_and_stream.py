"""tool_choice, JSON mode and tools beside a schema on /v1 (AA-13), and what a stream says while it runs (AA-14)."""

from __future__ import annotations

import json
import threading
import unittest
from unittest import mock

from backend_service.inference import LlamaCppEngine, RuntimeController, StreamChunk
from backend_service.state.replies import STILL_WORKING_FRAME
from tests.test_chat_turn_ends import WAIT, Served, _Base


def tool(name):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


def named(name):
    return {"type": "function", "function": {"name": name}}


TIME, WEATHER = tool("time"), tool("weather")
CALL = {"id": "c1", "type": "function", "function": {"name": "time", "arguments": "{}"}}
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}
AS_SCHEMA = {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}


class _Runtime(_Base):
    engine = "llama.cpp"

    def setUp(self):
        super().setUp()
        self.runtime.loaded_model.engine = self.engine
        self.chunks = [StreamChunk(text="ok"), StreamChunk(done=True, finish_reason="stop", prompt_tokens=5,
                                                           completion_tokens=2)]
        plain = self.runtime.generate

        def generate(tool_choice=None, **kwargs):
            result = plain(**kwargs)
            self.asked = {**kwargs, "tool_choice": tool_choice}
            return result

        def stream_generate(**kwargs):
            self.asked = {"tool_choice": None, **kwargs}
            yield from self.chunks

        self.runtime.generate, self.runtime.stream_generate = generate, stream_generate

    def ask(self, **fields):
        self.asked = None
        return self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], **fields})

    def given(self, *keys, **fields):
        """What the engine is asked for, the same with and without a stream."""
        seen = []
        for stream in (False, True):
            response = self.ask(stream=stream, **fields)
            self.assertEqual(response.status_code, 200, response.text)
            seen.append(tuple(self.asked[key] for key in keys))
        self.assertEqual(*seen)
        return seen[0]

    def refused(self, **fields):
        for stream in (False, True):
            response = self.ask(stream=stream, **fields)
            self.assertEqual((response.status_code, self.asked, self.state.active_requests), (400, None, 0), response.text)
        return response.json()["detail"]

    def events(self, **fields):
        text = self.ask(stream=True, **fields).text
        lines = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        return [json.loads(line) for line in lines[:-1]]

    def deltas(self, **fields):
        return [event["choices"][0]["delta"] for event in self.events(**fields) if event["choices"]]


class ToolChoiceTests(_Runtime):
    def test_llama_cpp_is_told(self):
        both = [TIME, WEATHER]
        for choice, tools, passed in ((None, both, None), ("auto", both, None), ("none", both, "none"),
                                      ("required", both, "required"), (named("weather"), [WEATHER], "required")):
            with self.subTest(choice):
                self.assertEqual(self.given("tools", "tool_choice", tools=both, tool_choice=choice), (tools, passed))
        self.assertEqual(self.given("tools", "tool_choice", tool_choice="none"), (None, None))
        self.assertEqual(self.given("tools", "tool_choice", tools=both, tool_choice={"type": "auto"}), (both, None))

    def test_a_choice_that_means_nothing_is_refused(self):
        self.assertIn("'dance'", self.refused(tools=[TIME], tool_choice=named("dance")))
        for choice in ("any", 7, {"type": "allowed_tools"}, {"type": "function"}):
            with self.subTest(choice):
                self.assertIn("tool_choice", self.refused(tools=[TIME], tool_choice=choice))

    def test_parts_of_a_wrong_shape_are_refused(self):
        """They were a bare 500."""
        for fields in ({"tools": [{"type": "function", "function": "x"}]},
                       {"response_format": {"type": "json_schema", "json_schema": "x"}}):
            for stream in (False, True):
                with self.subTest(fields=fields, stream=stream):
                    response = self.client.post("/v1/chat/completions", json={
                        "messages": [{"role": "user", "content": "hi"}], "stream": stream, **fields})
                    self.assertEqual(response.status_code, 422, response.text)
                    self.assertIn("must be an object", response.text)
        response = self.client.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}],
                                                       "tools": [{"type": "function", "function": "x"}]})
        self.assertIn(response.status_code, (400, 422), response.text)

    def test_none_means_that_text_is_text(self):
        self.chunks[0] = StreamChunk(text='<tool_call>{"name": "time", "arguments": {}}</tool_call>')
        self.assertIn("tool_calls", json.dumps(self.deltas(tools=[TIME])))
        self.assertNotIn("tool_calls", json.dumps(self.deltas(tools=[TIME], tool_choice="none")))

    def test_the_engine_sends_it_to_its_server(self):
        engine = LlamaCppEngine(mock.Mock())
        engine.loaded_model = mock.Mock(ref="m", canonicalRepo=None, runtimeNote=None)
        engine.process, engine.port = mock.Mock(poll=lambda: None), 9
        controller = RuntimeController()
        controller.engine, controller.loaded_model = engine, mock.Mock(engine="llama.cpp", visionEnabled=False)
        wanted = dict(prompt="x", history=[], system_prompt=None, max_tokens=5, temperature=0.0)
        reply = {"choices": [{"message": {"content": "x"}}]}
        with mock.patch("backend_service.inference.llama_cpp_engine._http_json", return_value=reply) as sent, \
                mock.patch("urllib.request.urlopen", side_effect=RuntimeError("asked")) as streamed:
            for fields, passed in (({"tools": [TIME], "tool_choice": "required"}, "required"), ({"tools": [TIME]}, None),
                                   ({"tool_choice": "required"}, None)):
                controller.generate(**wanted, **fields)
                with self.assertRaisesRegex(RuntimeError, "asked"):
                    list(controller.stream_generate(**wanted, **fields))
                for payload in (sent.call_args.kwargs["payload"], json.loads(streamed.call_args.args[0].data)):
                    self.assertEqual(payload.get("tool_choice"), passed)


class OtherEnginesToolChoiceTests(_Runtime):
    """They cannot be made to call a tool, so it is offered as before; none is kept by leaving the tools out."""

    engine = "mlx"

    def test_what_they_can_do(self):
        both = [TIME, WEATHER]
        for choice, tools in (("auto", both), ("none", None), ("required", both), (named("weather"), [WEATHER])):
            with self.subTest(choice):
                self.assertEqual(self.given("tools", "tool_choice", tools=both, tool_choice=choice), (tools, None))

    def test_tools_beside_a_schema_are_still_offered(self):
        self.assertEqual(self.given("tools", "json_schema", tools=[TIME], response_format=AS_SCHEMA), ([TIME], SCHEMA))


class JsonTests(_Runtime):
    def test_json_object_is_a_schema(self):
        self.assertEqual(self.given("json_schema", response_format={"type": "json_object"}), ({"type": "object"},))
        self.assertEqual(self.given("json_schema", response_format={"type": "text"}), (None,))
        self.assertEqual(self.given("json_schema", response_format=AS_SCHEMA), (SCHEMA,))

    def test_tools_beside_a_schema_are_refused_with_the_reason(self):
        self.assertIn("tools together with a JSON schema", self.refused(tools=[TIME], response_format=AS_SCHEMA))
        self.assertEqual(self.given("tools", "json_schema", tools=[TIME], tool_choice="none", response_format=AS_SCHEMA),
                         (None, SCHEMA))
        self.assertEqual(self.given("tools", "json_schema", tools=[TIME], tool_choice="none",
                                    response_format={"type": "json_object"}), (None, {"type": "object"}))
        # JSON mode says no more than "answer in JSON": the tools count, as before.
        self.assertEqual(self.given("tools", "json_schema", tools=[TIME], response_format={"type": "json_object"}), ([TIME], None))


class OnePieceTests(_Runtime):
    def test_a_thinking_tag_that_was_never_opened_stays_out(self):
        plain = self.runtime.generate

        def generate(**kwargs):
            result = plain(**kwargs)
            result.text = "Let me see. </think>It is four."
            return result

        self.runtime.generate = generate
        for tools in (None, [TIME]):
            self.assertEqual(self.ask(tools=tools).json()["choices"][0]["message"]["content"], "It is four.")


class StreamTests(_Runtime):
    def test_the_counts_come_when_asked_for(self):
        events = self.events(stream_options={"include_usage": True})
        self.assertEqual((events[-1]["choices"], events[-1]["usage"]),
                         ([], {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}))
        self.assertEqual(events[-2]["choices"][0]["finish_reason"], "stop")
        for options in (None, {}, {"include_usage": False}, "yes"):
            self.assertNotIn("usage", json.dumps(self.events(stream_options=options)))

    def test_thinking_is_passed_on_beside_the_text(self):
        self.chunks[:0] = [StreamChunk(reasoning="Let me"), StreamChunk(reasoning=" think."), StreamChunk(reasoning_done=True)]
        for fields in ({}, {"tools": [TIME]}):
            self.assertEqual(self.deltas(**fields), [{"reasoning_content": "Let me"}, {"reasoning_content": " think."},
                                                     {"content": "ok", "role": "assistant"}, {}])
        lines = [json.loads(line) for line in self.client.post(
            "/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}).text.splitlines()]
        self.assertEqual([line["message"]["content"] for line in lines], ["ok", ""])  # the native form as before


class TextBesideToolsTests(_Runtime):
    """FU-258 held all text of a stream with tools to its end. llama.cpp gives the calls apart, so there it flows."""

    def said(self, *texts, tool_calls=None, finish="stop"):
        self.chunks = [*(StreamChunk(text=text) for text in texts), StreamChunk(done=True, finish_reason=finish, tool_calls=tool_calls)]
        deltas = self.deltas(tools=[TIME])
        calls = [call["function"]["name"] for delta in deltas for call in delta.get("tool_calls", ())]
        return [delta["content"] for delta in deltas if "content" in delta], calls, deltas

    def test_the_text_flows_and_the_calls_follow(self):
        texts, calls, deltas = self.said("I will", " look.", tool_calls=[CALL], finish="tool_calls")
        self.assertEqual((texts, calls), (["I will", " look."], ["time"]))
        self.assertEqual([delta.get("role") for delta in deltas], ["assistant", None, None, None])
        self.assertEqual(deltas[2], {"tool_calls": [{"index": 0, **CALL}]})

    def test_a_call_written_in_the_text_is_still_read_and_not_shown(self):
        written = '{"name": "time", "arguments": {}}'
        for call in (f"<tool_call>{written}</tool_call>", f"<TOOL_CALL>\n{written}", f"{written}</tool_call>",
                     f"{{ {written[1:]}</tool_call>", "<tool_call><function=time></function></tool_call>",
                     "<|tool_call_start|>[time()]<|tool_call_end|>"):
            for size in (1, 3, 100):
                with self.subTest(call=call, size=size):
                    whole = "I will look. " + call
                    texts, calls, _ = self.said(*(whole[n:n + size] for n in range(0, len(whole), size)))
                    self.assertEqual(("".join(texts).strip(), calls), ("I will look.", ["time"]))

    def test_a_call_in_a_shape_seen_only_at_its_end_is_not_lost(self):
        _texts, calls, _ = self.said('{"arguments": {}, ', '"name": "time"}</tool_call>')
        self.assertEqual(calls, ["time"])

    def test_code_with_tags_and_braces_arrives_whole(self):
        code = "if (a < b) {\n  return <div className=\"x\">{ \"name\" }</div>;\n}\n{\"names\": 1} <"
        for size in (1, 4, 100):
            texts, calls, _ = self.said(*(code[n:n + size] for n in range(0, len(code), size)))
            self.assertEqual(("".join(texts), calls), (code, []))
        self.assertGreater(len(self.said(*code)[0]), 20)


class LiveStreamTests(Served, _Runtime):
    """Over a real connection: what the client reads before the reply is finished."""

    def read(self, first, *, then, **fields):
        """Send a request whose engine says ``first`` and then waits for the client to have read a line that holds
        ``then``; returns the lines after it."""
        go_on = threading.Event()
        self.addCleanup(go_on.set)

        def slow(**_kwargs):
            yield from first
            self.assertTrue(go_on.wait(WAIT))
            yield from self.chunks

        self.runtime.stream_generate = slow
        connection = self.connect()
        self.addCleanup(connection.close)
        response = self.send(connection, "/v1/chat/completions", {
            "stream": True, "messages": [{"role": "user", "content": "hi"}], **fields})
        while then not in response.fp.readline().decode():
            pass
        self.assertFalse(go_on.is_set())
        go_on.set()
        rest = [""]
        while "[DONE]" not in rest[-1]:
            rest.append(response.fp.readline().decode())
        return "".join(rest)

    def test_silence_has_signs_of_life(self):
        with mock.patch("backend_service.state.openai_compat.STILL_WORKING_SECONDS", 0.05):
            rest = self.read([], then=STILL_WORKING_FRAME.strip())
        self.assertIn('"content": "ok"', rest)

    def test_the_first_words_do_not_wait_for_the_rest(self):
        self.assertIn('"content": "ok"', self.read([StreamChunk(text="Hello")], then="Hello", tools=[TIME]))


class OtherEnginesHoldTextTests(_Runtime):
    engine = "mlx"

    def test_it_comes_in_one_piece_as_before(self):
        self.chunks = [StreamChunk(text="I will"), StreamChunk(text=" look."), StreamChunk(done=True, finish_reason="stop")]
        self.assertEqual(self.deltas(tools=[TIME]), [{"role": "assistant", "content": "I will look."}, {}])


if __name__ == "__main__":
    unittest.main()
