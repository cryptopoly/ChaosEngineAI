"""The phase 4 checks on the times of the image rows (``scripts/e2e_phases/time_estimate.py``, ``new_media_rows.py``)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from backend_service.helpers import hardware_class as hc  # noqa: E402
from backend_service.helpers.images import _image_model_payloads  # noqa: E402
from e2e_phases import new_media_rows, time_estimate  # noqa: E402

COMPUTERS = {
    "apple": {"platform": "darwin", "arch": "arm64", "totalMemoryGb": 64},
    "cuda": {"platform": "linux", "arch": "x86_64", "totalMemoryGb": 64, "gpuVramTotalGb": 24},
    "cpu": {"platform": "linux", "arch": "x86_64", "totalMemoryGb": 64},
}


class PictureTimeCheckTests(unittest.TestCase):
    """The backend's own list for each kind of computer; nothing is downloaded, so no check goes on to a picture."""

    def _check(self, kind: str, change=lambda rows: None) -> list[tuple[str, str]]:
        here = hc.hardware_class(COMPUTERS[kind])
        with mock.patch.object(hc, "host_hardware_class", return_value=here), \
                mock.patch("backend_service.helpers.images.is_apple_silicon", return_value=kind == "apple"), \
                mock.patch("backend_service.helpers.engine_presence.sdcpp_device", return_value={"apple": "mps"}.get(kind, kind)):
            families = _image_model_payloads([], here, live=False)
        rows = {row["id"]: row for family in families for row in family["variants"]}
        for row in rows.values():
            row["availableLocally"] = False
        change(rows)
        catalog = {"families": families}

        def http(_method, path, **_kwargs):
            answer = catalog if path == "/api/images/catalog" else {"memoryKind": "gpu" if kind == "cuda" else "system"}
            return 200, json.dumps(answer).encode()

        suite = SimpleNamespace(_cli_json=lambda *_a, **_k: (0, catalog, ""), _voice_http=http)
        with mock.patch.object(new_media_rows, "_on_apple_silicon", return_value=kind == "apple"):
            return [check(suite)[:2] for check in (lambda h: time_estimate.catalog_refs(h, "image"), new_media_rows.image_rows)]

    def test_a_row_without_a_time_from_this_kind_of_computer_is_right(self):
        for kind in COMPUTERS:
            with self.subTest(kind):
                refs, rows = self._check(kind)
                self.assertEqual(refs, ("pass", ""))
                self.assertEqual(rows[0], "skip", rows[1])  # no weights here

    def test_a_time_that_got_lost_and_one_from_another_computer_are_found(self):
        klein_q8, klein_q4 = "leejet/flux-3-image-klein-GGUF-q8", "leejet/flux-3-image-klein-GGUF-q4k"
        for kind, row, seconds in (("apple", klein_q4, None), ("cuda", klein_q8, None), ("apple", klein_q8, 5.5)):
            with self.subTest(kind=kind, row=row, seconds=seconds):
                for status, reason in self._check(kind, lambda rows: rows[row].update(estimatedGenerationSeconds=seconds)):
                    self.assertEqual(status, "fail")
                    self.assertIn(row, reason)

    def test_no_time_at_all_fails(self):
        def no_times(rows):
            for row in rows.values():
                row["estimatedGenerationSeconds"] = None

        for kind in ("apple", "cuda"):
            with self.subTest(kind):
                self.assertEqual([status for status, _ in self._check(kind, no_times)], ["fail", "fail"])
            # Also when the rule itself knows none any more, so that list and catalogue agree.
            with self.subTest(kind, rule="broken"), \
                    mock.patch("backend_service.helpers.time_estimate.catalog_seconds_for_host", return_value=None):
                self.assertEqual(self._check(kind)[0], ("fail", "no image row shows a time"))


if __name__ == "__main__":
    unittest.main()
