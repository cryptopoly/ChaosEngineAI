"""The sentences the backend sends in English with a key and figures beside them (``helpers.said``): what is sent, and
that the page's catalogue holds every one of them in the same words."""

from __future__ import annotations

import copy
import json
import re
import unittest
from pathlib import Path

from backend_service.helpers.said import Said, beside, said, say_of

LOCALES = Path(__file__).parents[1] / "src/locales"
_FIELD = re.compile(r"\{(\w+):[^{}]*\}")


def page_texts(namespace: str, group: str) -> dict[str, str]:
    """The English texts of one group of the page's catalogue, by key."""
    node = json.loads((LOCALES / "en" / f"{namespace}.json").read_text(encoding="utf-8"))
    for name in group.split("."):
        node = node[name]

    def flat(part, path=""):
        for name, value in part.items():
            yield from flat(value, f"{path}{name}.") if isinstance(value, dict) else [(path + name, value)]

    return dict(flat(node))


def as_page(table: dict[str, str]) -> dict[str, str]:
    """A table of ``said`` in the page's syntax: ``{gb:.1f}`` is ``{gb}`` there, and the page forms the number."""
    return {key: _FIELD.sub(r"{\1}", text) for key, text in table.items()}


class SaidTests(unittest.TestCase):
    TABLE = {
        "peak": "Peak memory about {gb:.1f} GB (catalog estimate)",
        "slow": "{reason}. Works without a graphics card, but slowly",
        "wait": "{name} waits",
    }

    def test_it_is_the_english_sentence_and_carries_its_key_and_the_figures_shown(self):
        text = said(self.TABLE, "peak", gb=46.08)
        self.assertEqual(text, "Peak memory about 46.1 GB (catalog estimate)")
        self.assertEqual(text.say, {"key": "peak", "gb": 46.1})
        self.assertEqual(json.loads(json.dumps({"reason": text, **beside(text)})),
                         {"reason": "Peak memory about 46.1 GB (catalog estimate)", "say": {"key": "peak", "gb": 46.1}})

    def test_a_sentence_in_a_sentence_brings_its_own_key(self):
        text = said(self.TABLE, "slow", reason=said(self.TABLE, "peak", gb=9))
        self.assertEqual(text, "Peak memory about 9.0 GB (catalog estimate). Works without a graphics card, but slowly")
        self.assertEqual(text.say, {"key": "slow", "reason": {"key": "peak", "gb": 9.0}})
        self.assertEqual(say_of(said(self.TABLE, "wait", name="FLUX {x}")), {"key": "wait", "name": "FLUX {x}"})

    def test_a_plain_sentence_has_nothing_beside_it(self):
        self.assertEqual(beside("Peak memory"), {})
        self.assertEqual(beside(None), {})
        self.assertEqual(beside(said(self.TABLE, "peak", gb=1) + "."), {})

    def test_a_copy_keeps_it(self):
        self.assertEqual(copy.deepcopy(Said("a", {"key": "a"})).say, {"key": "a"})


class PageTextTests(unittest.TestCase):
    """Without these a sentence that is changed here alone would be said in its old words on the page."""

    maxDiff = None

    def test_the_model_advice(self):
        from backend_service.catalog import advice

        lines = [advice.UNRANKED, advice.UNRANKED_NEWEST, advice.UNRANKED_ABLE]
        for spec in advice.ADVICE_JOBS.values():
            lines += [rank["reason"] for rank in spec["ranks"]]
            lines += [spec["fallback"]["reason"]] if spec.get("fallback") else []
        self.assertEqual(page_texts("studio", "adviceText"), {line.say["key"]: str(line) for line in lines})
        self.assertEqual(len({line.say["key"] for line in lines}), len(lines), "two sentences share a key")

    def test_the_fit_lines(self):
        from backend_service.helpers.fit import SENTENCES

        page = page_texts("library", "fitText")
        page.pop("musicSetting")  # it has "a" or "an" before the size: the catalogue's own function writes it
        self.assertEqual(page, as_page(SENTENCES))

    def test_the_reasons_of_the_recommended_settings(self):
        from backend_service.catalog import recommended_settings as table
        from backend_service.helpers.recommendations import SENTENCES

        entries = [*table._ENTRIES, *(one for several in table._MEASURED.values() for one in several)]
        lines = {text.say["key"]: str(text) for entry in entries for text in entry.reasons.values() if say_of(text)}
        self.assertEqual(page_texts("studio", "settingsReason"), {**as_page(SENTENCES), **lines})

    def test_the_notes_of_the_cut_plan_and_of_the_cast(self):
        from backend_service.storyboard import candidates, cutplan

        self.assertEqual(page_texts("studio", "cutNote"), as_page(cutplan.SENTENCES))
        self.assertEqual(page_texts("studio", "castNote"), candidates.SENTENCES)

    def test_the_busy_computer(self):
        from backend_service.helpers.busy_advice import SENTENCES

        self.assertEqual(page_texts("chat", "busyText"), as_page(SENTENCES))

    def test_every_point_of_the_export_check_has_a_text(self):
        """The page words these from the code and the figures (``exportPoint.ts``), so only the codes are compared."""
        from backend_service.storyboard import coverage, readiness

        codes = set(re.findall(r'_item\(\s*"([\w-]+)"', Path(readiness.__file__).read_text(encoding="utf-8")))
        own = {"drafts", "font-letters", "font-order"}  # lines of the step itself (``exportCheckLogic.ts``)
        page = json.loads((LOCALES / "en/studio.json").read_text(encoding="utf-8"))["exportPoint"]
        self.assertEqual(codes - own - {"failed-shots"} | {"failed-pictures", "failed-clips", "song-beds"}, set(page))
        # A shot is named only for a reason that has a button and is no missing vocal (``_coverage_items``).
        self.assertEqual(set(page["lipsync-gap"]), {code for code, fix in coverage.SKIP_CODES.items() if fix} - {"not-assigned"})


if __name__ == "__main__":
    unittest.main()
