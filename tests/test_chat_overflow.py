"""A chat goes on when it has outgrown the model's context.

The engine here counts as a tokenizer that knows no script but the Latin one: a token for every four ASCII characters,
one for each byte of any other character, which is the most there can be. It refuses a request that is longer than its
context as llama-server does (the same error, through the same reader), and never shortens one. No real model."""

from __future__ import annotations

import copy
import json
import re
import unittest
from unittest import mock

from backend_service.helpers.request_guards import ContextFull, RequestNotUsable, llama_error
from backend_service.inference.base import GenerationResult, StreamChunk
from backend_service.state._helpers import _estimate_tokens, tool_block_tokens
from backend_service.state.replies import SentThread
from tests.test_chat_both_ways import WAYS, _BothWays

CONTEXT = 4096
KNOWN = "The boats left at dawn and nobody saw them go. "  # the estimate is above what the engine counts
UNKNOWN = "ნავსადგური წყნარი იყო. "  # it is about a third of what the engine counts


PADDED = "The harbour" + " " * 40 + "was quiet\n"  # a row of a table: it is three times what the engine counts


def tokens(text):  # a run of spaces is one token, as in the real ones
    return sum(1 if ord(c) < 128 else 4 * len(c.encode()) for c in re.sub("  +", "    ", text or "")) // 4


def texts(ask):
    return [ask["system_prompt"], *(str(m.get("text")) for m in ask["history"]), ask["prompt"]]


class _FullContext(_BothWays):
    def setUp(self):
        super().setUp()
        self.runtime.words, self.runtime.pause = 2, 0
        self.context = self.runtime.loaded_model.contextTokens = CONTEXT
        self.asked = []  # what each request to the engine held
        answer, stream = self.runtime.generate, self.runtime.stream_generate

        def fits(ask):
            self.asked.append({"history": [dict(m) for m in ask["history"]], "prompt": ask["prompt"],
                               "system_prompt": ask["system_prompt"]})
            sent = sum(map(tokens, texts(ask)))
            if sent >= self.context:
                raise llama_error(json.dumps({"error": {
                    "type": "exceed_context_size_error", "n_prompt_tokens": sent, "n_ctx": self.context}}), "")

        def generate(**ask):
            fits(ask)
            return answer(**ask)

        def stream_generate(**ask):
            fits(ask)
            yield from stream(**ask)

        self.runtime.generate, self.runtime.stream_generate = generate, stream_generate

    def chat(self, *messages):
        """A new chat with these messages, the user's first."""
        session_id = self.new_chat()
        self.thread(session_id)[:] = [
            {"id": f"m{n}", "role": ("user", "assistant")[n % 2], "text": text} for n, text in enumerate(messages)]
        return session_id

    def thread(self, session_id):
        return next(s for s in self.state.chat_sessions if s["id"] == session_id)["messages"]

    def ask(self, way, prompt="hi", session_id=None, **fields):
        self.asked.clear()
        return super().ask(way, prompt, session_id, **{"contextTokens": self.context, "maxTokens": 200, **fields})


class TooLongTests(_FullContext):
    def test_a_message_that_is_too_long_does_not_block_the_next_one(self):
        long = KNOWN * 400
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat("My name is Ada.", "Hello Ada!")
                reply, why = self.ask(way, long, chat)
                self.assertIsNone(reply)
                self.assertIn("The conversation is about", why)
                self.assertIn("shorten the message", why)
                if way == "streamed":  # the window shows it
                    self.assertEqual(self.thread(chat)[-1]["text"], long)
                before = copy.deepcopy(self.thread(chat))
                reply, why = self.ask(way, "Say ready.", chat)
                self.assertTrue(reply, why)
                self.assertEqual(texts(self.asked[-1])[1:], ["My name is Ada.", "Hello Ada!", "Say ready."])
                self.assertEqual(len(self.asked), 1)
                self.assertEqual(self.thread(chat)[:len(before)], before)  # nothing changes in the thread

    def test_a_message_that_is_too_long_can_be_sent_again_and_shortened(self):
        chat = self.chat("My name is Ada.", "Hello Ada!")
        self.ask("streamed", KNOWN * 400, chat)
        failed = self.thread(chat)[-1]["id"]
        reply, why = self.ask("streamed", KNOWN * 400, chat, replaces=[failed])
        self.assertIsNone(reply)
        self.assertIn("The conversation is about", why)
        reply, why = self.ask("streamed", KNOWN, chat, replaces=[failed])
        self.assertTrue(reply, why)
        self.assertEqual(self.asked[-1]["prompt"], KNOWN)

    def test_a_message_that_got_no_answer_and_fits_is_still_joined(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat("My name is Ada.", "Hello Ada!", "I live in Porto.")
                self.ask(way, "Where do I live?", chat)
                self.assertEqual(self.asked[-1]["prompt"], "I live in Porto.\n\nWhere do I live?")

    def test_a_long_message_that_got_no_answer_takes_the_room_of_the_reply(self):
        """Stop on a long message, then a question about it: the model must not say that there is no such text."""
        for way in WAYS:
            for context in (8192, 32768):
                with self.subTest(way, context=context):
                    self.context = self.runtime.loaded_model.contextTokens = context
                    long = "It begins here. " + KNOWN * (context // 18) + "It ends here."
                    chat = self.chat("My name is Ada.", "Hello Ada!", long)
                    reply, why = self.ask(way, "Who saw them?", chat, maxTokens=4096)
                    self.assertTrue(reply, why)
                    self.assertEqual(texts(self.asked[-1])[1:],
                                     ["My name is Ada.", "Hello Ada!", f"{long}\n\nWho saw them?"])
                    self.assertEqual(len(self.asked), 1)
                    # With the next question it is part of an answered message, which is shortened when it must be.
                    self.ask(way, "And who else?", chat, maxTokens=4096)
                    kept = self.asked[-1]["history"][-2]["text"]
                    self.assertTrue(kept.startswith("It begins here."), kept[:50])
                    self.assertTrue(kept.endswith("It ends here.\n\nWho saw them?"), kept[-50:])

    def test_a_long_message_that_got_no_answer_takes_the_place_of_older_ones(self):
        """MLX refuses nothing, so what is sent must fit."""
        sent = SentThread([*({"role": ("user", "assistant")[n % 2], "text": KNOWN * 20} for n in range(60)),
                           {"role": "user", "text": KNOWN * 150}], "And then?",
                          context_tokens=CONTEXT, max_tokens=200, system_prompt=None)
        self.assertEqual(sent.prompt, KNOWN * 150 + "\n\nAnd then?")
        self.assertGreater(len(sent.history), 1)
        self.assertLess(sum(_estimate_tokens(m["text"]) for m in [*sent.history, {"text": sent.prompt}]), CONTEXT)

    def test_an_answered_message_or_a_reply_that_is_too_long_does_not_block_the_next_one(self):
        for way in WAYS:
            for messages in (["Tell me a story.", "Once. " + KNOWN * 400 + "The end."], [KNOWN * 400, "Boats at dawn."]):
                with self.subTest(way, long=max(messages, key=len)[:5]):
                    reply, why = self.ask(way, "Shorter, please.", self.chat(*messages))
                    self.assertTrue(reply, why)
                    question, answer = self.asked[-1]["history"]
                    self.assertEqual((question["role"], answer["role"], len(self.asked)), ("user", "assistant", 1))
                    self.assertIn("[…]", question["text"] + answer["text"])
                    self.assertEqual(self.asked[-1]["prompt"], "Shorter, please.")


class FullChatTests(_FullContext):
    def test_a_full_chat_goes_on_in_any_script(self):
        for way in WAYS:
            for text in (KNOWN * 20, UNKNOWN * 20, "ok"):
                with self.subTest(way, text=text[:10]):
                    chat = self.chat(*[text] * 60)
                    for _ in range(3):
                        reply, why = self.ask(way, "And then?", chat)
                        self.assertTrue(reply, why)
                    self.assertLessEqual(len(self.asked), 2)
                    self.assertGreater(len(self.asked[-1]["history"]), 1)

    def test_a_refused_request_is_sent_once_more_with_less_of_the_thread(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat(*[UNKNOWN * 20] * 60)
                reply, _why = self.ask(way, "And then?", chat)
                self.assertTrue(reply)
                first, second = self.asked
                self.assertLess(len(second["history"]), len(first["history"]))
                self.assertEqual(second["history"][-1], first["history"][-1])
                self.assertEqual((first["prompt"], second["prompt"]), ("And then?", "And then?"))
                self.assertGreater(sum(map(tokens, texts(second))), CONTEXT // 3)  # and no more than that is left out
                if way == "streamed":
                    self.assertNotIn("cut", reply)

    def test_a_chat_goes_on_when_its_newest_messages_hold_more_tokens_than_the_older_ones(self):
        """What the engine counted is the whole request: what stays of it can be the denser part."""
        for context, reply_tokens in ((4096, 200), (8192, 200), (32768, 200), (32768, 4096)):
            self.context = self.runtime.loaded_model.contextTokens = context
            for share in range(1, 10):  # tenths of the context, as estimated, in the script it does not know
                newest = [UNKNOWN * 20] * (context * share // 10 // _estimate_tokens(UNKNOWN * 20) // 2 * 2)
                older = [KNOWN * 20] * (context // 150 * 2)
                with self.subTest(context=context, reply_tokens=reply_tokens, share=share):
                    reply, why = self.ask("in one piece", "Say ready.", self.chat(*older, *newest),
                                          maxTokens=reply_tokens)
                    self.assertTrue(reply, why)
                    self.assertLessEqual(len(self.asked), 2)

    def test_a_chat_goes_on_when_the_messages_that_go_hold_fewer_tokens_than_estimated(self):
        self.context = self.runtime.loaded_model.contextTokens = 65536
        for way in WAYS:
            for older in (80, 100, 120):
                with self.subTest(way, older=older):
                    chat = self.chat(*[PADDED * 20] * older, *[UNKNOWN * 10] * 120)
                    reply, why = self.ask(way, "Say ready.", chat, maxTokens=4096)
                    self.assertTrue(reply, why)
                    self.assertLessEqual(len(self.asked), 2)

    def test_when_the_new_message_alone_is_too_long_the_reason_is_told(self):
        for way in WAYS:
            with self.subTest(way):
                reply, why = self.ask(way, UNKNOWN * 120, self.chat("Hi.", "Hello."))
                self.assertIsNone(reply)
                self.assertLessEqual(len(self.asked), 2)
                self.assertIn(f"about {sum(map(tokens, texts(self.asked[-1])))} tokens", why)

    def test_the_smaller_context_counts(self):
        """The chat was made for a larger context than the model is loaded with, and the client names none."""
        for way in WAYS:
            for asked, loaded in ((None, CONTEXT), (32768, CONTEXT), (CONTEXT, 32768)):
                with self.subTest(way, asked=asked, loaded=loaded):
                    chat = self.chat(*[KNOWN * 20] * 60)
                    session = next(s for s in self.state.chat_sessions if s["id"] == chat)
                    session.update(contextTokens=32768, modelRef=None, model=None)
                    self.runtime.loaded_model.contextTokens = loaded
                    reply, why = self.ask(way, "And then?", chat, contextTokens=asked)
                    self.assertTrue(reply, why)
                    self.assertEqual(len(self.asked), 1)
                    self.assertLess(sum(map(_estimate_tokens, texts(self.asked[-1]))), CONTEXT)

    def test_an_engine_without_a_limit_gets_no_more_than_the_context_either(self):
        """MLX refuses nothing, so what is sent is all there is to go by."""
        sent = SentThread([{"role": ("user", "assistant")[n % 2], "text": KNOWN * 20} for n in range(60)], "And then?",
                          context_tokens=CONTEXT, max_tokens=200, system_prompt="Be brief.")
        self.assertLess(sum(_estimate_tokens(m["text"]) for m in sent.history), CONTEXT - 200)
        self.assertGreater(sum(_estimate_tokens(m["text"]) for m in sent.history), CONTEXT * 0.7)


class ToolsAndDocumentsTests(_FullContext):
    def tool_calls(self, replies):
        """The model answers with these, one for each time it is asked with tools."""
        answer, waiting = self.runtime.generate, iter(replies)

        def generate(**ask):
            answer(**ask)  # refuses as before
            text, calls = next(waiting)
            return GenerationResult(text, "stop", 1, 1, 2, 1.0, 1.0, tool_calls=calls)

        self.runtime.generate = generate

    def test_a_reply_with_tools_goes_on_too(self):
        call = [{"id": "c1", "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'}}]
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat(*[UNKNOWN * 20] * 60)
                with mock.patch.object(self.runtime, "generate", self.runtime.generate):
                    self.tool_calls([("", call), ("Four.", None)])
                    reply, why = self.ask(way, "What is 2+2?", chat, enableTools=True, availableTools=["calculator"])
                self.assertTrue(reply, why)
                self.assertEqual((reply["text"], len(reply["toolCalls"])), ("Four.", 1))
                refused, first, second = self.asked  # the step after the tool begins from what was sent, not from all
                self.assertEqual(first["history"], second["history"][:len(first["history"])])
                self.assertEqual([m["role"] for m in second["history"][len(first["history"]):]],
                                 ["user", "assistant", "tool"])
                self.assertEqual(second["history"][-3]["text"], "What is 2+2?")

    def test_a_long_answer_of_a_tool_takes_the_place_of_older_messages(self):
        call = [{"id": "c1", "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'}}]
        long = KNOWN * 160
        for way in WAYS:
            with self.subTest(way), mock.patch("backend_service.tools.calculator.CalculatorTool.execute",
                                               return_value=long) as run, \
                    mock.patch.object(self.runtime, "generate", self.runtime.generate):
                self.tool_calls([("", call), ("Four.", None)])
                reply, why = self.ask(way, "What is 2+2?", self.chat(*[KNOWN * 10] * 60), enableTools=True,
                                      availableTools=["calculator"])
                self.assertTrue(reply, why)
                self.assertEqual((run.call_count, len(self.asked)), (1, 3))
                self.assertEqual([m["role"] for m in self.asked[-1]["history"][-3:]], ["user", "assistant", "tool"])
                self.assertGreater(len(self.asked[-1]["history"]), 7)  # the newest of them stay
                self.assertEqual(self.asked[-1]["history"][-1]["text"], long)

    def test_what_the_tools_added_counts_when_the_thread_is_cut(self):
        """The tool's answer nearly fills the context alone: nothing of the thread fits beside it."""
        call = [{"id": "c1", "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'}}]
        long = UNKNOWN * 62
        self.assertGreater(tokens(long), CONTEXT * 0.85)
        for way in WAYS:
            with self.subTest(way), mock.patch("backend_service.tools.calculator.CalculatorTool.execute",
                                               return_value=long), \
                    mock.patch.object(self.runtime, "generate", self.runtime.generate):
                self.tool_calls([("", call), ("Four.", None)])
                reply, why = self.ask(way, "What is 2+2?", self.chat(*[KNOWN * 10] * 60), enableTools=True,
                                      availableTools=["calculator"])
                self.assertTrue(reply, why)
                self.assertEqual([m["role"] for m in self.asked[-1]["history"]], ["user", "assistant", "tool"])

    def test_the_tools_take_their_room_from_the_thread(self):
        """B0231: their descriptions are part of the request."""
        block = tool_block_tokens(None, None)
        self.assertGreater(block, 300)
        for way in WAYS:
            with self.subTest(way):
                kept = []
                for tools in (False, True):
                    chat = self.chat(*[KNOWN] * 900)
                    reply, why = self.ask(way, "And then?", chat, enableTools=tools)
                    self.assertTrue(reply, why)
                    kept.append(sum(_estimate_tokens(m["text"]) + 5 for m in self.asked[0]["history"]))
                self.assertAlmostEqual(kept[0] - kept[1], block, delta=60)

    def test_all_passages_of_the_documents_are_sent_when_they_fit(self):
        """Five passages of 1,800 tokens in all, which the estimate takes for 2,500."""
        def search(_session, _prompt, passages=5):
            return "\n\n".join([KNOWN * 32] * passages), [{"docId": "d1", "chunkIndex": n} for n in range(passages)]

        for way in WAYS:
            with self.subTest(way), mock.patch.object(self.state, "_retrieve_session_context", search):
                self.ask(way, "What does it say?", self.chat("Hi.", "Hello."))
                self.assertEqual(self.asked[0]["system_prompt"].count(KNOWN * 32), 5)

    def test_fewer_passages_of_the_documents_are_sent_when_they_would_fill_the_context(self):
        def search(_session, _prompt, passages=5):
            return "\n\n".join([UNKNOWN * 60] * passages), [{"docId": "d1", "chunkIndex": n} for n in range(passages)]

        for way in WAYS:
            with self.subTest(way), mock.patch.object(self.state, "_retrieve_session_context", search):
                self.runtime.loaded_model.contextTokens = 2048
                self.asked.clear()
                reply, _why = self.ask(way, "What does it say?", self.chat("Hi.", "Hello."), contextTokens=2048)
                self.assertEqual(self.asked[0]["system_prompt"].count(UNKNOWN * 60), 1)


class RefusalInTheStreamTests(unittest.TestCase):
    def test_a_server_that_refuses_inside_the_stream_is_asked_once_more_too(self):
        """The llama.cpp reader closes the thoughts before it tells what the server said."""
        asked = []

        def stream_generate(**ask):
            asked.append(ask)
            yield StreamChunk(reasoning_done=True)
            if len(asked) == 1:
                raise ContextFull("too long", 100)
            yield StreamChunk(text="Ready.")
            yield StreamChunk(done=True)

        sent = SentThread([{"role": "user", "text": "Hi."}, {"role": "assistant", "text": "Hello."}] * 300, "And?",
                          context_tokens=CONTEXT, max_tokens=200, system_prompt=None)
        chunks = list(sent.asking_streamed(stream_generate)(prompt=sent.prompt, history=sent.history))
        self.assertEqual([(c.reasoning_done, c.text, c.done) for c in chunks],
                         [(True, None, False), (False, "Ready.", False), (False, None, True)])
        self.assertLess(len(asked[1]["history"]), len(asked[0]["history"]))


class CompareTests(_FullContext):
    """A second answer to a message (another model's, or a critique of the first) goes by the same rules."""

    def test_a_full_chat_can_be_compared_and_delved_into(self):
        for text in (KNOWN * 20, UNKNOWN * 20):
            loaded = self.runtime.loaded_model
            for call in (
                lambda chat: self.state.add_message_variant(
                    chat, 59, loaded.ref, loaded.name, None, loaded.source, None, loaded.backend, 200, 0.2),
                lambda chat: self.state.delve_message(chat, 59, 200, 0.2),
            ):
                self.asked.clear()
                chat = self.chat(*[text] * 60)
                call(chat)
                self.assertTrue(self.thread(chat)[59]["variants"][0]["text"])
                self.assertLessEqual(len(self.asked), 2)
                self.assertGreater(len(self.asked[-1]["history"]), 1)


class OtherRefusalTests(unittest.TestCase):
    def test_a_refusal_for_another_reason_is_not_sent_again(self):
        asked = []

        def generate(**ask):
            asked.append(ask)
            raise RequestNotUsable("bad schema")
            yield  # a stream refuses when it is read

        sent = SentThread([{"role": "user", "text": "Hi."}, {"role": "assistant", "text": "Hello."}], "And?",
                          context_tokens=CONTEXT, max_tokens=200, system_prompt=None)
        with self.assertRaises(RequestNotUsable):
            list(sent.asking_streamed(generate)(prompt=sent.prompt, history=sent.history))
        with self.assertRaises(RequestNotUsable):
            sent.asking(lambda **ask: list(generate(**ask)))(prompt=sent.prompt, history=sent.history)
        self.assertEqual(len(asked), 2)
