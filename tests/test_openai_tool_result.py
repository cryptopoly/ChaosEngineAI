"""A /v1 request that ends with a tool result must reach the model with that result (B1337)."""

from __future__ import annotations

import threading
import types
import unittest

from backend_service.inference._tensorfold_wire import build_messages
from backend_service.inference.llama_cpp_engine import _chat_messages
from backend_service.models import OpenAIChatCompletionRequest
from backend_service.state import openai_compat
from backend_service.vllm_engine import VLLMEngine

CALL = {"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Oslo\"}"}}
TOOL_ROUND = [
    {"role": "user", "content": "Weather in Oslo?"},
    {"role": "assistant", "content": None, "tool_calls": [CALL]},
    {"role": "tool", "content": "4 degrees", "tool_call_id": "c1"},
]


class _Captured(BaseException):  # not an Exception: those are answered as an engine that failed
    pass


def _sent(messages):
    """What the route hands the runtime for ``messages``."""
    seen: dict = {}

    def generate(**kwargs):
        seen.update(kwargs)
        raise _Captured

    info = types.SimpleNamespace(ref="m", name="m")
    runtime = types.SimpleNamespace(loaded_model=info, generate=generate,
                                    get_engine_for_request=lambda model: (None, info))
    state = types.SimpleNamespace(runtime=runtime, active_requests=0, add_log=lambda *a: None,
                                  _launch_preferences=dict, _lock=threading.RLock())
    try:
        openai_compat.openai_chat_completion(state, OpenAIChatCompletionRequest(model="m", messages=messages))
    except _Captured:
        pass
    return seen


class ToolResultTests(unittest.TestCase):
    def test_trailing_tool_result_stays_the_last_turn(self):
        seen = _sent(TOOL_ROUND)
        self.assertEqual(seen["prompt"], "")
        self.assertEqual([m["role"] for m in seen["history"]], ["user", "assistant", "tool"])
        for build in (_chat_messages, build_messages):
            messages = build(None, seen["history"], seen["prompt"], None)
            self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool"])
            self.assertEqual(messages[-1]["content"], "4 degrees")

    def test_last_user_turn_is_still_the_prompt(self):
        seen = _sent([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                      {"role": "user", "content": "Again"}])
        self.assertEqual(seen["prompt"], "Again")
        self.assertEqual([m["text"] for m in seen["history"]], ["Hi", "Hello"])

    def test_vllm_keeps_the_result_and_adds_no_empty_turn(self):
        seen = _sent(TOOL_ROUND)
        messages = VLLMEngine._build_messages(seen["prompt"], seen["history"], None)
        self.assertIn("4 degrees", messages[-1]["content"])

    def test_pictures_stay_on_their_turn_after_a_tool_result(self):
        history = _sent(TOOL_ROUND)["history"]
        for build in (_chat_messages, build_messages):
            messages = build(None, history, "", ["aGk="])
            self.assertEqual([m["role"] for m in messages], ["user", "assistant", "tool"])
            self.assertEqual(messages[0]["content"][0], {"type": "text", "text": "Weather in Oslo?"})
            self.assertEqual(messages[0]["content"][1]["type"], "image_url")


class StructuredCallContentTests(unittest.TestCase):
    """B-2: Splash and TensorFold put the calls' text form beside the structured calls; ``content`` drops it."""

    def test_text_form_of_structured_calls_left_out_of_content(self):
        from backend_service.inference._tensorfold_wire import tool_calls_to_text

        text = "Checking.\n" + tool_calls_to_text([CALL])
        result = types.SimpleNamespace(text=text, tool_calls=[CALL], finishReason="tool_calls")
        tools = [{"type": "function", "function": {"name": "weather"}}]
        calls, content = openai_compat._reply_tool_calls(result, tools)
        self.assertEqual(calls, [CALL])
        self.assertNotIn("<tool_call>", content)
        self.assertEqual(content, "Checking.")


if __name__ == "__main__":
    unittest.main()
