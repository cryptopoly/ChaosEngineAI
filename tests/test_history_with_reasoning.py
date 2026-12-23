"""Tests for `_build_history_with_reasoning`.

The history builder projects stored chat messages into the list passed to
the inference layer. When the active thread is in "auto" thinking mode,
prior assistant reasoning traces are re-emitted inside `<think>...</think>`
tags so reasoning-capable models can pick up the chain across turns.
"""

import unittest

from backend_service.state import _build_history_with_reasoning
from backend_service.state._helpers import _estimate_tokens, _history_token_budget


class BuildHistoryWithReasoningTests(unittest.TestCase):
    def test_omits_reasoning_when_preserve_is_false(self):
        messages = [
            {"role": "user", "text": "What is 2+2?"},
            {"role": "assistant", "text": "Four.", "reasoning": "2 plus 2 equals 4."},
        ]
        history = _build_history_with_reasoning(messages, preserve_reasoning=False)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0], {"role": "user", "text": "What is 2+2?"})
        self.assertEqual(history[1], {"role": "assistant", "text": "Four."})
        self.assertNotIn("<think>", history[1]["text"])

    def test_prepends_think_tags_when_preserve_is_true(self):
        messages = [
            {"role": "user", "text": "Solve this."},
            {"role": "assistant", "text": "Done.", "reasoning": "Step one. Step two."},
        ]
        history = _build_history_with_reasoning(messages, preserve_reasoning=True)
        self.assertIn("<think>", history[1]["text"])
        self.assertIn("</think>", history[1]["text"])
        self.assertIn("Step one. Step two.", history[1]["text"])
        self.assertTrue(history[1]["text"].endswith("Done."))

    def test_skips_assistant_messages_without_reasoning(self):
        messages = [
            {"role": "assistant", "text": "Plain answer."},
            {"role": "assistant", "text": "Another.", "reasoning": ""},
        ]
        history = _build_history_with_reasoning(messages, preserve_reasoning=True)
        self.assertEqual(history[0]["text"], "Plain answer.")
        self.assertEqual(history[1]["text"], "Another.")
        self.assertNotIn("<think>", history[0]["text"])
        self.assertNotIn("<think>", history[1]["text"])

    def test_does_not_inject_reasoning_into_user_messages(self):
        messages = [
            {"role": "user", "text": "Hi.", "reasoning": "This shouldnt happen but be safe."},
        ]
        history = _build_history_with_reasoning(messages, preserve_reasoning=True)
        self.assertEqual(history[0]["text"], "Hi.")

    def test_preserves_message_order(self):
        messages = [
            {"role": "user", "text": "Q1"},
            {"role": "assistant", "text": "A1", "reasoning": "R1"},
            {"role": "user", "text": "Q2"},
            {"role": "assistant", "text": "A2", "reasoning": "R2"},
        ]
        history = _build_history_with_reasoning(messages, preserve_reasoning=True)
        self.assertEqual([h["role"] for h in history], ["user", "assistant", "user", "assistant"])
        self.assertIn("R1", history[1]["text"])
        self.assertIn("R2", history[3]["text"])


SAMPLES = [
    ("The harbour was quiet when Marta came down the steps. Two boats had left before dawn, and the third lay on its side in ", 28),
    ("Der Hafen lag still, als Marta die Stufen hinunterkam. Zwei Boote waren vor Sonnenaufgang ausgelaufen, das dritte lag schief im Sch", 41),
    ("玛尔塔走下台阶的时候，港口很安静。两条船在天亮前就出海了，第三条斜躺在淤泥里，等着中午才会来的潮水。她坐在墙上，又把", 56),
    ("マルタが階段を下りてきたとき、港は静かだった。二艘の船は夜明け前に出ていき、三艘目は泥の中に傾いたまま、昼まで来ない潮を", 52),
    ("ท่าเรือเงียบสงบเมื่อมาร์ตาเดินลงบันไดมา เรือสองลำออกไปก่อนรุ่งสาง ส่วนลำที่สา", 41),
    ("كان الميناء هادئًا عندما نزلت مارتا الدرج. غادر قاربان قبل الفجر، أما الثالث فكا", 32),
    ("В гавани было тихо, когда Марта спустилась по ступеням. Две лодки ушли ещё до рассвета, а третья лежа", 43),
    ("Let's do it 🚀 I'll bring the snacks 🍕 and you bring the music 🎶", 23),
    ("def total(rows):\n    return sum(row[\"price\"] * row[\"count\"] for row in rows if row.get(\"ok\"))\n", 31),
    ("{\"id\": 482913, \"price\": 61.07, \"ok\": true, \"at\": \"2026-12-23T17:15:00Z\", \"tags\": [\"a17\", \"red\"]}", 62),
    ("3141592 65358 979323846 2643383 27950288 4197169 39937510", 57),
    ("2026-12-23 17:04:51,208 INFO [worker-3] GET /api/v1/items/48210 200 37ms", 51),
]


class HistoryTokenWindowTests(unittest.TestCase):
    def test_token_budget_none_keeps_all(self):
        messages = [{"role": "user", "text": "x" * 300} for _ in range(6)]
        history = _build_history_with_reasoning(messages, preserve_reasoning=False, token_budget=None)
        self.assertEqual(len(history), 6)

    def window(self, messages, budget, reply_tokens=0):
        return [(m["role"], m["text"]) for m in _build_history_with_reasoning(
            messages, preserve_reasoning=False, token_budget=budget, reply_tokens=reply_tokens)]

    def test_windows_oldest_turns_out(self):
        # Each 30-char text ~= 11 estimated tokens, and 5 for its place in the template: 32 keeps the 2 newest.
        messages = [
            {"role": "user", "text": "a" * 30},
            {"role": "assistant", "text": "b" * 30},
            {"role": "user", "text": "c" * 30},
            {"role": "assistant", "text": "d" * 30},
        ]
        for budget in (32, 40):  # a part of the older reply would say little
            self.assertEqual(self.window(messages, budget), [("user", "c" * 30), ("assistant", "d" * 30)])

    def test_a_message_without_an_answer_that_does_not_fit_is_left_out_and_the_turns_before_it_stay(self):
        earlier = [{"role": "user", "text": "My name is Ada."}, {"role": "assistant", "text": "Hello Ada!"}]
        kept = [("user", "My name is Ada."), ("assistant", "Hello Ada!")]
        long, short = {"role": "user", "text": "z" * 3000}, {"role": "user", "text": "And today is Monday."}
        self.assertEqual(self.window([long], 100), [])
        self.assertEqual(self.window([*earlier, long], 100), kept)
        self.assertEqual(self.window([*earlier, short, long, long], 100), [*kept, ("user", "And today is Monday.")])
        answered = [*earlier, long, short, {"role": "assistant", "text": "Noted."}]
        self.assertEqual(self.window(answered, 100), [*kept, ("user", "And today is Monday."), ("assistant", "Noted.")])

    def test_the_same_message_sent_again_counts_once(self):
        messages = [{"role": "user", "text": "Who are you?"}, {"role": "assistant", "text": "A model."},
                    *[{"role": "user", "text": "q" * 300}] * 5]
        self.assertEqual([len(text) for _role, text in self.window(messages, 150)], [12, 8, 300])
        answered = [*messages, {"role": "assistant", "text": "Noted."}]
        self.assertEqual([len(text) for _role, text in self.window(answered, 260)], [12, 8, 300, 6])  # it fits twice

    def test_a_message_without_an_answer_that_would_fit_in_the_room_of_the_reply_is_shortened(self):
        """The model has read it, with the question after it."""
        messages = [{"role": "user", "text": "My name is Ada."}, {"role": "assistant", "text": "Hello Ada!"},
                    {"role": "user", "text": "z" * 600}, {"role": "user", "text": "How many?"},
                    {"role": "assistant", "text": "600."}]
        for reply_tokens in (0, 100):
            self.assertEqual([len(text) for _role, text in self.window(messages, 80, reply_tokens)], [15, 10, 9, 4])
        first, *rest = self.window(messages, 80, 150)
        self.assertEqual(rest, [("user", "How many?"), ("assistant", "600.")])
        self.assertRegex(first[1], r"^z{40,}\n\[…\]\nz{40,}$")
        # With little room left a few words of it would say nothing: the turns before it stay instead.
        self.assertEqual([len(text) for _role, text in self.window(messages, 40, 500)], [15, 10, 9, 4])

    def test_the_newest_reply_is_shortened_when_it_does_not_fit(self):
        messages = [{"role": "user", "text": "Tell me a story."},
                    {"role": "assistant", "text": "Once upon a time" + " and then" * 900 + " they slept."}]
        (question, _), (role, text) = self.window(messages, 300)
        self.assertEqual((question, role), ("user", "assistant"))
        self.assertTrue(text.startswith("Once upon a time") and text.endswith("they slept.") and "[…]" in text, text)
        self.assertGreater(_estimate_tokens(text), 200)
        self.assertLessEqual(_estimate_tokens(text), 300)
        self.assertEqual(self.window(messages, 20), [])  # nothing useful of it fits

    def test_the_window_begins_with_the_user(self):
        """Many chat templates refuse a thread that begins with the model."""
        messages = [{"role": ("user", "assistant")[n % 2], "text": f"{n} " + "word " * 60} for n in range(10)]
        for budget in range(60, 900, 7):
            window = self.window(messages, budget)
            self.assertEqual([role for role, _ in window], ["user", "assistant"] * (len(window) // 2), budget)
            self.assertLessEqual(sum(_estimate_tokens(text) for _, text in window), budget)

    def test_system_messages_always_kept(self):
        messages = [
            {"role": "system", "text": "s" * 30},
            {"role": "user", "text": "u" * 300},
            {"role": "assistant", "text": "a" * 300},
            {"role": "user", "text": "n" * 9},
        ]
        self.assertEqual(self.window(messages, 40), [("system", "s" * 30), ("user", "n" * 9)])

    def test_many_short_messages_count_what_the_template_adds(self):
        messages = [{"role": ("user", "assistant")[n % 2], "text": "ok"} for n in range(900)]
        self.assertLessEqual(len(self.window(messages, 3000)) * (1 + 5), 3000)

    def test_estimate_tokens_is_conservative(self):
        # ~3 chars/token (over-estimates English so the window stays safe).
        self.assertEqual(_estimate_tokens(""), 1)
        self.assertEqual(_estimate_tokens("abc"), 2)
        self.assertEqual(_estimate_tokens("a" * 30), 11)

    def test_the_estimate_is_not_below_what_real_tokenizers_make_of_it(self):
        """The most tokens that one of six tokenizers makes of each (Qwen3, Qwen3.5, LFM3, LFM2.5, Llama 3, Nemotron
        3.5; counted 2026-12-23)."""
        for text, tokens in SAMPLES:
            with self.subTest(text[:20]):
                self.assertGreaterEqual(_estimate_tokens(text), tokens * 0.95)
                self.assertLess(_estimate_tokens(text), tokens * 2)

    def test_the_estimate_takes_half_of_an_emoji(self):
        self.assertEqual(_estimate_tokens("\ud83d"), 2)  # as some clients cut a text

    def test_history_token_budget_reserves(self):
        budget = _history_token_budget(
            context_tokens=4096, max_tokens=256, system_prompt="x" * 30, prompt="y" * 30
        )
        # 4096 - (11 + 11 + 256 + 512) = 3306
        self.assertEqual(budget, 3306)

    def test_the_reply_takes_at_most_half_of_the_room_and_the_history_never_more_than_there_is(self):
        budget = _history_token_budget(context_tokens=4096, max_tokens=4096, system_prompt=None, prompt=None)
        self.assertEqual(budget, (4096 - 512 - 2) // 2)
        self.assertEqual(_history_token_budget(
            context_tokens=4096, max_tokens=4096, system_prompt=None, prompt="y" * 12000), 1)
        self.assertGreater(_history_token_budget(
            context_tokens=256, max_tokens=256, system_prompt=None, prompt="hi"), 50)

    def test_tool_block_is_reserved(self):
        # B0231: the tool block was covered by the flat 512 only; the Studio tools alone are ~5,000 tokens.
        from backend_service.state._helpers import tool_block_tokens
        from backend_service.tools import registry

        plain = _history_token_budget(context_tokens=32768, max_tokens=4096, system_prompt=None, prompt=None)
        with_tools = _history_token_budget(context_tokens=32768, max_tokens=4096, system_prompt=None, prompt=None,
                                           tool_tokens=3000)
        self.assertEqual(plain - with_tools, 3000)
        everything = tool_block_tokens(None, None)
        self.assertGreater(everything, 100)
        one = registry.list_tools()[0].name
        self.assertLess(tool_block_tokens(None, [one]), everything)
        self.assertEqual(tool_block_tokens(None, []), 0)


if __name__ == "__main__":
    unittest.main()
