"""The E2E check of the screens' answer before and after an install of stable-diffusion.cpp (phase 6, D0297) passes on
this app, and names what is wrong when a screen would be told something else."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases import sdcpp_screens as screens  # noqa: E402

BUILD = SimpleNamespace(download_bytes=48_000_000, disk_bytes=240_000_000)
GAP = {"installable": True, "reasonCode": None, "downloadGb": 0.048, "diskGb": 0.24, "message": "Press Install in Image Studio."}


def seen(**upscaler):
    return {"gaps": {"klein": GAP}, "noted": [GAP], "upscaler": {"engineMissing": GAP, "engineAvailable": False, **upscaler}}


class SdcppScreensCheckTests(unittest.TestCase):
    def test_the_app_passes_from_nothing_to_installed_to_removed_without_a_restart(self) -> None:
        status, reason, detail = screens.before_and_after()
        self.assertEqual((status, reason), ("pass", ""))
        self.assertGreater(detail["models"], 0)

    def test_it_names_what_a_screen_would_get_wrong(self) -> None:
        self.assertIsNone(screens._offered(seen(), BUILD))
        for wrong, told in [
            ({**GAP, "installable": False}, "does not offer the install"),
            (None, "does not offer the install"),
            ({**GAP, "diskGb": None}, "GB of space, not the build's"),
            ({**GAP, "message": "Reinstall the app."}, "what to press"),
        ]:
            with self.subTest(told=told):
                self.assertIn(told, screens._offered({**seen(), "gaps": {"klein": wrong}}, BUILD))
                self.assertIn(told, screens._offered({**seen(), "noted": [wrong]}, BUILD))
                self.assertIn(told, screens._offered(seen(engineMissing=wrong), BUILD))
        self.assertIn("ready without its program", screens._offered(seen(engineAvailable=True), BUILD))
        self.assertIn("no model", screens._offered({**seen(), "gaps": {}}, BUILD))


if __name__ == "__main__":
    unittest.main()
