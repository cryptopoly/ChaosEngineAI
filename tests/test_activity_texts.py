"""The activity lines of the Dashboard: every title and detail written by the backend has a text of the page beside it."""
from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

from backend_service.state.logs import ACTIVITY_TITLES, LogManager

ROOT = Path(__file__).resolve().parent.parent
TEXTS = json.loads((ROOT / "src/locales/en/dashboard.json").read_text(encoding="utf-8"))


def _text(path: str):
    node = TEXTS
    for part in path.split("."):
        node = node[part]
    return node


def _calls():
    """Every ``add_activity(...)`` of the backend: where it is, its literal title and its keyword arguments."""
    for path in sorted((ROOT / "backend_service").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if "add_activity(" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_activity":
                if isinstance(node.args[0], ast.Constant):  # the facade passes its own arguments on
                    yield f"{path.name}:{node.lineno}", node.args[0].value, {k.arg: k.value for k in node.keywords}


class ActivityTextTests(unittest.TestCase):
    def test_every_title_has_the_same_words_on_the_page(self) -> None:
        calls = list(_calls())
        self.assertGreater(len(calls), 25)
        for where, title, keywords in calls:
            key = ast.literal_eval(keywords["title_key"]) if "title_key" in keywords else f"activityText.{ACTIVITY_TITLES.get(title)}"
            with self.subTest(where=where, title=title):
                self.assertEqual(_text(key), title)
        self.assertEqual(set(ACTIVITY_TITLES) - {title for _where, title, _keywords in calls}, set(), "a title nobody writes")

    def test_every_detail_key_is_a_text_of_the_page(self) -> None:
        for where, _title, keywords in _calls():
            if isinstance(keywords.get("detail_key"), ast.Constant):
                with self.subTest(where=where):
                    self.assertIsInstance(_text(keywords["detail_key"].value), str)

    def test_what_the_memory_was_freed_for_has_a_text(self) -> None:
        actions = set()
        for path in (ROOT / "backend_service/routes").glob("*.py"):
            actions |= set(re.findall(r'_unload_idle_\w+\(request, "([^"]+)"\)', path.read_text(encoding="utf-8")))
        self.assertEqual({key: f"Freed memory for {key.replace('-', ' ')}" for key in (a.replace(" ", "-") for a in actions)},
                         TEXTS["activityText"]["freedFor"])

    def test_an_entry_carries_the_key_and_an_unknown_title_none(self) -> None:
        manager = LogManager()
        manager.add_activity("Model loaded", "Small Test Model")
        manager.add_activity("Something new", "")
        manager.add_activity("Model loaded", "", title_key="activity.libraryScan.title")
        self.assertEqual([entry.get("titleKey") for entry in manager.activity],
                         ["activity.libraryScan.title", None, "activityText.modelLoaded"])
        self.assertEqual(manager.activity[-1]["title"], "Model loaded")


if __name__ == "__main__":
    unittest.main()
