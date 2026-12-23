"""Models that run through mlx-vlm obey the Thinking switch, and their reasoning is not shown as the answer.

The templates are the lines of the published ones that open the system turn and the reply (Qwen4-35B-A3B, Gemma 4,
Qwen3.8-27B); the full files gave the same endings when this was written.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service import mlx_worker_multimodal as multimodal
from backend_service.mlx_worker_prompt import chat_template_switches

QWEN4 = """\
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- if enable_thinking is none or enable_thinking -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with an effort.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}
{%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
{%- endfor -%}
{{- '<|im_start|>assistant\\n<think>' -}}
{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
"""
GEMMA4 = """\
{%- if enable_thinking is defined and enable_thinking -%}{{- '<|turn>system\\n<|think|>\\n<turn|>\\n' -}}{%- endif -%}
{%- for message in messages -%}
    {{- '<|turn>' + message.role + '\\n' + message.content + '<turn|>\\n' -}}
{%- endfor -%}
{{- '<|turn>model\\n' -}}
{%- if not enable_thinking | default(false) -%}{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}
"""
QWEN38 = """\
{%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
{%- endfor -%}
{{- '<|im_start|>assistant\\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}
    {{- '<think>\\n\\n</think>\\n\\n' -}}
{%- else -%}
    {{- '<think>\\n' -}}
{%- endif -%}
"""


def _render(processor, _config, messages, *, add_generation_prompt, num_images, **switches):
    """What ``mlx_vlm.prompt_utils.apply_chat_template`` does with a template and its extra arguments."""
    import jinja2

    def refuse(message):
        raise jinja2.TemplateError(message)

    template = getattr(processor, "chat_template", None) or processor.tokenizer.chat_template
    return jinja2.Environment().from_string(template).render(messages=messages, raise_exception=refuse, **switches)


@unittest.skipUnless(importlib.util.find_spec("jinja2"), "jinja2 is not installed")
class ThinkingThroughMlxVlmTests(unittest.TestCase):
    def _run(self, template: str, reply: str, *, stream: bool, on_processor: bool = True, ref: str = "org/model", **request):
        """One reply, a few letters at a time: (prompt, text, reasoning)."""
        prompts: list[str] = []

        def tokens(_model, _processor, prompt, **_kwargs):
            prompts.append(prompt)
            for start in range(0, len(reply), 3):
                yield SimpleNamespace(text=reply[start:start + 3], finish_reason="stop")

        tokenizer = SimpleNamespace(chat_template=None if on_processor else template)
        processor = SimpleNamespace(chat_template=template if on_processor else None, tokenizer=tokenizer)
        call = {"model": object(), "processor": processor, "tokenizer": tokenizer, "config": {"model_type": "x"},
                "loaded_model_ref": ref, "request": {"prompt": "Why is the sky blue?", **request}}
        sent: list[dict] = []
        modules = {"mlx_vlm": SimpleNamespace(stream_generate=tokens),
                   "mlx_vlm.prompt_utils": SimpleNamespace(apply_chat_template=_render)}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(multimodal, "_emit", sent.append):
            if not stream:
                result = multimodal.generate_multimodal(**call)
                return prompts[0], result["text"], result["reasoning"]
            multimodal.stream_generate_multimodal(**call)
        chunks = [event["chunk"] for event in sent if "chunk" in event]
        if any("reasoning" in chunk for chunk in chunks):  # the whole reasoning, its end once, then the answer
            kinds = [next(iter(chunk)) for chunk in chunks]
            self.assertEqual(sorted(kinds, key=("reasoning", "reasoningDone", "text").index), kinds)
            self.assertEqual(kinds.count("reasoningDone"), 1)
        return prompts[0], *("".join(chunk.get(part, "") for chunk in chunks) for part in ("text", "reasoning"))

    def _both(self, template: str, reply: str, **request):
        streamed = self._run(template, reply, stream=True, **request)
        whole = self._run(template, reply, stream=False, **request)
        self.assertEqual([part.strip() for part in streamed[1:]], [part.strip() for part in whole[1:]])
        self.assertEqual(streamed[0], whole[0])
        return whole

    def test_thinking_off_closes_the_reasoning_in_the_prompt(self) -> None:
        for template, ending in ((QWEN4, "<think></think>"), (QWEN38, "<think>\n\n</think>\n\n"),
                                 (GEMMA4, "<|turn>model\n<|channel>thought\n<channel|>")):
            for request in ({"thinkingMode": "off"}, {}):
                for on_processor in (True, False):
                    prompt, text, reasoning = self._both(template, "Because of the air.", on_processor=on_processor, **request)
                    self.assertTrue(prompt.endswith(ending), prompt)
                    self.assertEqual((text, reasoning), ("Because of the air.", ""))

    def test_thinking_on_sends_the_reasoning_apart_from_the_answer(self) -> None:
        for template, ending, open_tag, close_tag, ref in (
            (QWEN4, "<think>", "", "</think>", "org/qwen4"),
            (QWEN38, "<think>\n", "", "</think>", "org/qwen3.8"),
            (GEMMA4, "<|turn>model\n", "<|channel>thought\n", "<channel|>", "google/gemma-4-E4B-it"),
        ):
            reply = f"{open_tag}Light scatters.{close_tag}Because of the air."
            prompt, text, reasoning = self._both(template, reply, thinkingMode="auto", ref=ref)
            self.assertTrue(prompt.endswith(ending), prompt)
            self.assertEqual((text, reasoning), ("Because of the air.", "Light scatters."))
        self.assertIn("<|think|>", prompt)  # Gemma 4 reasons only when it is asked to

    def test_a_closing_tag_without_an_opening_one_ends_the_reasoning(self) -> None:
        """A model that reasons although Thinking is off (LFM3). A stream has shown the words before the tag comes."""
        _, text, reasoning = self._run(QWEN38, "I read the result.</think>It is 4.", stream=False, thinkingMode="off")
        self.assertEqual((text, reasoning), ("It is 4.", "I read the result."))

    def test_a_reply_that_is_only_a_list_stays_the_answer(self) -> None:
        _, text, _ = self._run(GEMMA4, "- one\n- two\n", stream=False, thinkingMode="auto")
        self.assertEqual(text, "- one\n- two")

    def test_an_effort_reaches_the_model_only_while_thinking_is_on(self) -> None:
        """Qwen4's template refuses an effort with Thinking off, and the reply then came from a plain transcript."""
        for mode, effort in (({"thinkingMode": "off"}, "off"), ({}, "off"), ({"thinkingMode": "auto"}, "low")):
            reply = "Yes." if effort == "off" else "</think>Yes."
            prompt, _, _ = self._both(QWEN4, reply, reasoningEffort="low", **mode)
            self.assertIn(f"Reasoning effort is set to {effort}.", prompt)


class EffortWithoutThinkingTests(unittest.TestCase):
    def test_a_template_with_its_own_off_switch_gets_no_effort_while_thinking_is_off(self) -> None:
        request = {"thinkingMode": "off", "reasoningEffort": "high"}
        self.assertEqual(chat_template_switches(SimpleNamespace(chat_template=QWEN4), request), {"enable_thinking": False})
        # gpt-oss has no off switch: its effort is the only thing that shortens the reasoning.
        levels = "{{ 'Reasoning: ' + reasoning_effort }}"
        self.assertEqual(chat_template_switches(SimpleNamespace(chat_template=levels), request), {"reasoning_effort": "high"})


if __name__ == "__main__":
    unittest.main()
