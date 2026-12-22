"""A film's name that only says what is being made is not a title (ST-15): the shared cases, the cards a plan turns on
and the title Export asks for."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from backend_service.storyboard import guide
from backend_service.storyboard.brief_name import given_title, is_description
from tests.storyboard_fixtures import StoreCase

CASES = json.loads((Path(__file__).parent / "fixtures" / "brief_name_cases.json").read_text(encoding="utf-8"))
ENDING = "A 20 second trailer about a fox. The title at the end."
SHOT = {"title": "Lake", "stillPrompt": "a frozen lake", "motionPrompt": "", "seconds": 5}


class DescriptionTests(unittest.TestCase):
    def test_the_shared_cases(self):
        self.assertGreaterEqual(len(CASES["briefs"]), 25)
        self.assertGreaterEqual(len({case["lang"] for case in CASES["briefs"]}), 9)
        for case in CASES["briefs"]:
            with self.subTest(brief=case["brief"]):
                self.assertEqual(is_description(case["name"]), case["description"])

    def test_descriptions_and_titles(self):
        self.assertEqual([name for name in CASES["descriptions"] if not is_description(name)], [])
        self.assertEqual([name for name in CASES["titles"] if is_description(name)], [])


    def test_the_title_a_brief_gives(self):
        for case in CASES["given"]:
            with self.subTest(brief=case["brief"]):
                self.assertEqual(given_title(case["brief"]), case["title"])


class CardTests(StoreCase):
    def plan(self, name: str, brief: str = ENDING):
        project = self.op(self.new(), "edit_project", name=name)
        return self.op(self.op(project, "set_plan", brief=brief), "apply_plan", mode="append", shots=[SHOT])

    def test_a_description_never_goes_on_a_card(self):
        project = self.plan("A 20 second trailer")
        self.assertFalse(project.export.endCard)
        self.assertEqual(guide.title_ask(project), {"cards": ["endCard"], "on": False})
        self.assertEqual(guide.build(project)["titleAsk"], {"cards": ["endCard"], "on": False})

    def test_a_title_goes_on_the_card_the_brief_asks_for(self):
        project = self.plan("The Moon Thief")
        self.assertTrue(project.export.endCard)
        self.assertEqual(project.export.endText, "")
        self.assertIsNone(guide.title_ask(project))

    def test_a_title_the_brief_gives_goes_on_the_card_even_when_it_reads_like_a_description(self):
        for name, brief in (("The Short", "A film called The Short. The title at the end."),
                            ("Thirty Seconds", "'Thirty Seconds', a film about a fox. The title at the end.")):
            with self.subTest(name=name):
                project = self.plan(name, brief)
                self.assertTrue(project.export.endCard)
                self.assertIsNone(guide.title_ask(project))
                self.assertEqual(guide.title_ask(self.plan(name)), {"cards": ["endCard"], "on": False})

    def test_the_briefs_own_title_is_used_whatever_the_project_is_called(self):
        project = self.plan("A 20 second trailer", 'A 20 second trailer. The title "The Moon Thief" at the end.')
        self.assertTrue(project.export.endCard)
        self.assertEqual(project.export.endText, "The Moon Thief")
        self.assertIsNone(guide.title_ask(project))

    def test_a_card_turned_on_by_hand_asks_for_a_title(self):
        project = self.op(self.plan("A 20 second trailer", "A fox."), "edit_project", export={"titleCard": True})
        self.assertEqual(guide.title_ask(project), {"cards": ["titleCard"], "on": True})
        named = self.op(project, "edit_project", export={"titleText": "The Moon Thief"})
        self.assertIsNone(guide.title_ask(named))

    def test_both_cards_are_asked_for_at_once(self):
        project = self.plan("A 20 second trailer", "A trailer. It opens with the title card and ends on the title.")
        self.assertEqual(guide.title_ask(project), {"cards": ["titleCard", "endCard"], "on": False})

    def test_no_card_asked_for_asks_nothing(self):
        self.assertIsNone(guide.title_ask(self.plan("A 20 second trailer", "A 20 second trailer about a fox.")))
