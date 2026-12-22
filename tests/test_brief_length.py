"""The film length a brief states, in the app's languages: the backend's reader against the shared table (FE-3)."""

import json
import unittest
from pathlib import Path

from backend_service.storyboard.brief_length import film_seconds

TABLE = json.loads((Path(__file__).parent / "fixtures" / "brief_length_cases.json").read_text(encoding="utf-8"))


class BriefLengthTests(unittest.TestCase):
    def test_reads_each_brief_as_the_app_does(self):
        for case in TABLE["cases"] + TABLE["languages"] + TABLE["compound"]:
            with self.subTest(brief=case["brief"]):
                self.assertEqual(film_seconds(case["brief"]), case["seconds"])

    def test_no_brief_names_no_length(self):
        self.assertIsNone(film_seconds(None))


if __name__ == "__main__":
    unittest.main()
