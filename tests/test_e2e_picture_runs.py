"""The phase 4 checks for picture runs (``scripts/e2e_phases/picture_runs.py``)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases import picture_runs  # noqa: E402


class PictureRunCheckTests(unittest.TestCase):
    def test_a_batch_whose_last_picture_fails(self):
        status, reason, detail = picture_runs.batch_with_a_failure(None)
        self.assertEqual((status, reason, detail.get("kept")), ("pass", "", 3))

    def test_cancel_with_a_run_id_here_and_on_the_running_backend(self):
        for answer, expected in (({"cancelled": False}, "pass"), ({"cancelled": True}, "fail")):
            with self.subTest(expected), mock.patch.object(picture_runs, "_call", return_value=(200, answer)):
                status, reason, _ = picture_runs.cancel_by_run_id(None)
                self.assertEqual(status, expected, reason)


if __name__ == "__main__":
    unittest.main()
