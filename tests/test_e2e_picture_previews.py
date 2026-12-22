"""The phase 4 check for saved pictures by address (``scripts/e2e_phases/picture_previews.py``)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases import picture_previews  # noqa: E402


def _suite(listed: dict, picture: tuple[int, bytes] = (200, b"x")):
    suite = mock.Mock()
    suite._voice_http = lambda method, path, **_: (200, json.dumps(listed).encode()) if path.endswith("/outputs") else picture
    return suite


class PicturePreviewCheckTests(unittest.TestCase):
    def test_passes_in_process_and_reads_the_running_backend(self):
        row = {"artifactId": "a", "previewUrl": "/api/images/outputs/a/preview"}
        status, reason, detail = picture_previews.check(_suite({"outputs": [row]}))
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(detail["pictures"], 40)
        self.assertEqual(detail["running"]["pictures"], 1)

    def test_a_running_backend_without_pictures_does_not_fail_the_check(self):
        status, _, detail = picture_previews.check(_suite({"outputs": []}))
        self.assertEqual(status, "pass")
        self.assertIn("no saved pictures", detail["running"])

    def test_a_picture_inside_the_list_fails(self):
        row = {"artifactId": "a", "previewUrl": "data:image/png;base64,AA=="}
        self.assertEqual(picture_previews.live(_suite({"outputs": [row]}))[0], "fail")

    def test_an_address_that_does_not_answer_fails(self):
        row = {"artifactId": "a", "previewUrl": "/api/images/outputs/a/preview"}
        self.assertEqual(picture_previews.live(_suite({"outputs": [row]}, (404, b"")))[0], "fail")


if __name__ == "__main__":
    unittest.main()
