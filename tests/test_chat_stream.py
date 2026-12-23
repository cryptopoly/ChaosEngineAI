"""The frames of a streamed reply while the model writes it (``state/chat_stream.py``), without a chat around them."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.inference import StreamChunk
from backend_service.models import GenerateRequest
from backend_service.state import chat_stream

ENOUGH, SCARCE = (64.0, 10.0), (0.2, 99.0)


class ReplyFramesTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0  # the clock stands still unless a test moves it, so no word waits for a slow computer
        self.memory, self.heat, self.log, self.stopped = ENOUGH, "nominal", [], False
        for patch in (
            mock.patch.object(chat_stream, "time", SimpleNamespace(perf_counter=lambda: self.now)),
            mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", lambda: self.memory),
            mock.patch("backend_service.helpers.thermal.read_thermal_state", lambda: self.heat),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def reply(self, **fields):
        state = SimpleNamespace(add_log=lambda _source, _level, message: self.log.append(message))
        return chat_stream.ReplyFrames(state, GenerateRequest(prompt="hi", **fields), "Gemma", gen_start=98.5,
                                       cancel_requested=lambda: self.stopped)

    def events(self, frames):
        return [json.loads(frame[6:]) for frame in frames]

    def words(self, *texts, **more):
        return [StreamChunk(text=text, **more) for text in texts]

    def test_the_first_word_goes_out_at_once_and_the_next_ones_together(self):
        reply = self.reply()
        events = self.events(reply.from_engine([*self.words("One ", "two ", "three "), StreamChunk(done=True)]))
        self.assertEqual(events, [{"phase": "generating", "ttftSeconds": 1.5}, {"token": "One "}])
        self.assertEqual(json.loads(reply.flush_tokens()[6:]), {"token": "two three "})
        self.assertEqual((reply.full_text, reply.flush_tokens(), reply.final_chunk.done), ("One two three ", "", True))

    def test_words_wait_no_longer_than_a_moment(self):
        def slowly():
            for text in ("One ", "two ", "three "):
                yield StreamChunk(text=text)
                self.now += 1

        tokens = [event["token"] for event in self.events(self.reply().from_engine(slowly())) if "token" in event]
        self.assertEqual(tokens, ["One ", "two three "])

    def test_words_with_their_odds_go_out_one_by_one(self):
        events = self.events(self.reply(logprobs=2).from_engine(self.words("a", "b", token_logprobs=[{"token": "x"}])))
        self.assertEqual(events[1:], [{"token": "a"}, {"tokenLogprobs": [{"token": "x"}]},
                                      {"token": "b"}, {"tokenLogprobs": [{"token": "x"}]}])

    def test_low_memory_and_heat_are_said_once_after_the_words_before_them(self):
        def words():
            yield from self.words("One ", "two ")
            self.memory, self.heat = SCARCE, "critical"
            yield from self.words("three ")  # looked at a moment ago
            for text in ("four ", "five "):
                self.now += chat_stream.PANIC_SAMPLE_INTERVAL_S
                yield StreamChunk(text=text)

        reply = self.reply()
        with mock.patch.object(chat_stream, "_COALESCE_SECS", 1000):
            events = self.events(reply.from_engine(words()))
        self.assertEqual([next(iter(event)) for event in events],
                         ["phase", "token", "token", "panic", "thermalWarning"])
        self.assertEqual(events[2]["token"], "two three four ")
        self.assertEqual((events[3]["availableGb"], events[4]["state"]), (0.2, "critical"))
        self.assertEqual((reply.full_text, reply.cancelled), ("One two three four five ", False))
        self.assertEqual(self.log, ["[Gemma] Panic: avail=0.2 GB, pressure=99%.", "[Gemma] Thermal warning: critical."])

    def test_a_sensor_that_fails_never_ends_the_reply(self):
        def broken():
            raise OSError("no such sensor")

        with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", broken):
            reply = self.reply()
            list(reply.from_engine(self.words("One ", "two ")))
        self.assertEqual((reply.full_text, self.log), ("One two ", ["[Gemma] Panic sample skipped: no such sensor"]))

    def test_a_reply_that_repeats_itself_or_grows_too_long_is_ended(self):
        for name, texts, reason in (("the same line", ["I will write the whole answer now, at once.\n"] * 200, True),
                                    ("too long", [f"{n} " * 40 for n in range(200)], False)):
            with self.subTest(name):
                reply = self.reply(maxTokens=8192 if reason else 16)
                written = iter(self.words(*texts))
                list(reply.from_engine(written))
                self.assertTrue(reply.runaway_triggered and reply.cancelled)
                self.assertEqual(reply.runaway_loop_reason is not None, reason)
                self.assertIsNotNone(next(written, None))  # nothing more was asked of the model

    def test_a_stop_ends_both_kinds_of_reply_before_the_next_piece(self):
        def then_stop(pieces):
            yield pieces[0]
            self.stopped = True
            yield pieces[1]

        for make, pieces in (("from_engine", self.words("One ", "two ")),
                             ("from_agent", [{"token": "One "}, {"token": "two "}])):
            with self.subTest(make):
                self.stopped, reply = False, self.reply()
                list(getattr(reply, make)(then_stop(pieces)))
                self.assertEqual((reply.full_text, reply.cancelled, reply.runaway_triggered), ("One ", True, False))

    def test_a_tool_is_told_of_before_the_page_hears_its_answer(self):
        told = []
        reply = self.reply()
        frames = reply.from_agent(iter([
            {"token": "Let me see. "}, {"token": "Now "}, {"tool_call_start": {"id": "c1"}},
            {"tool_call_result": {"id": "c1", "result": "4"}}, {"keepalive": True},
            {"done": True, "prompt_tokens": 40, "completion_tokens": 12, "max_iterations_reached": True},
        ]), told.append)
        seen = []
        for frame in frames:
            seen.append((frame, len(told)))
        self.assertEqual([told_by for frame, told_by in seen if "toolCallResult" in frame], [1])
        self.assertEqual([frame for frame, _ in seen if "phase" not in frame],
                         ['data: {"token": "Let me see. "}\n\n', 'data: {"token": "Now "}\n\n',
                          'data: {"toolCallStart": {"id": "c1"}}\n\n',
                          'data: {"toolCallResult": {"id": "c1", "result": "4"}}\n\n', ": keepalive\n\n"])
        self.assertEqual((reply.agent_tool_calls, reply.max_iterations), ([{"id": "c1", "result": "4"}], True))
        self.assertEqual((reply.agent_prompt_tokens, reply.agent_completion_tokens), (40, 12))


if __name__ == "__main__":
    unittest.main()
