"""Text people read never names the computers the figures were taken on, nor says "measured on <machine>".
It also carries no internal ids ("FU-015") and no notes to ourselves about what was run ("Not yet run here").

Scanned: every string in the catalogues (notes, summaries, reasons, sources, recommended settings), the model advice
reasons, the fit reasons of every row on three kinds of computer, the TensorFold family notes, the agent guide and the
English locale files. Left out: the ``measuredOn`` and ``chip`` provenance fields, which no screen shows (a test in the frontend holds
the last one that did), and, for the ids and notes, the advice ranks' ``source``, which leaves the backend nowhere.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import pkgutil
import re
import unittest
from pathlib import Path

import backend_service.catalog as catalog
from backend_service.helpers.hardware_class import hardware_class

OWNER_HARDWARE = re.compile(r"RTX ?4090|\b4090\b|M4 Max|[Mm]easured on (?!this (computer|machine|PC|Mac)\b)")
PROVENANCE_KEYS = {"measuredOn", "chatMeasuredOn", "chip"}
# "Not tested by the maintainers" and "Not tried on a whole film" stay: they tell the reader what to expect.
INTERNAL_ID = re.compile(r"\b(?:FU|SC|SB)-\d+\b|\bD-\d{3}\b|\b[BD]\d{4}\b")
TEST_LOG = re.compile(
    r"\bnot (?:yet )?(?:been )?(?:run|timed) (?:here|on|in)\b|\bnot yet (?:run|timed)\b|\bnot tested on\b"
    r"|\bnot measured\b|\btest (?:mac|machine|box)\b|\(\d+ (?:runs|prompts)\)|\bcatalog round\b",
    re.IGNORECASE,
)

MACHINES = [
    hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": 64}),
    hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64, "gpuVramTotalGb": 24}),
    hardware_class({"platform": "linux", "arch": "x86_64", "totalMemoryGb": 64, "gpuVramTotalGb": 16}),
    hardware_class({"platform": "linux", "arch": "x86_64", "totalMemoryGb": 32, "gpuVramTotalGb": 8}),
]


def strings(value, key=""):
    if dataclasses.is_dataclass(value):
        value = vars(value)
    if isinstance(value, dict):
        for name, inner in value.items():
            if name not in PROVENANCE_KEYS:
                yield from strings(inner, str(name))
    elif isinstance(value, (list, tuple)):
        for inner in value:
            yield from strings(inner, key)
    elif isinstance(value, str):
        yield key, value


def offences(text: str, pattern: re.Pattern[str] = OWNER_HARDWARE) -> list[str]:
    return [m.group(0) for m in pattern.finditer(text)]


def catalogue_strings():
    for info in pkgutil.iter_modules(catalog.__path__):
        module = importlib.import_module(f"backend_service.catalog.{info.name}")
        for name, value in vars(module).items():
            if not name.startswith("__") and isinstance(value, (dict, list, tuple)):
                for key, text in strings(value):
                    yield f"{info.name}.{name}", key, text


class NoOwnerHardwareTextTests(unittest.TestCase):
    def test_the_pattern_catches_what_it_should(self):
        self.assertTrue(offences("an RTX 4090 held to a 16 GB card's limits"))
        self.assertTrue(offences("Peak memory 17.0 GB, measured on an Apple Silicon Mac"))
        self.assertTrue(offences("timed on an M4 Max"))
        self.assertFalse(offences("{value} tok/s, measured on this computer"))
        self.assertFalse(offences("About {value} tok/s on a similar card"))

    def test_catalogue_text(self):
        found = {f"{where} [{key}]: {text[:120]}" for where, key, text in catalogue_strings() if offences(text)}
        self.assertEqual(sorted(found), [])

    def test_no_internal_ids_or_test_log_notes(self):
        """M21, SC-8."""
        self.assertTrue(offences("faster (FU-015)", INTERNAL_ID))
        for bad in ("Not yet run here.", "Not yet run on a Mac.", "Not tested on CUDA here.",
                    "Not timed in this app yet.", "11 s per image here (3 runs)", "run on the 64 GB test Mac"):
            self.assertTrue(offences(bad, TEST_LOG), bad)
        self.assertFalse(offences("Not tried on a whole film. FP8 runs on RTX 40-series cards; 1.8x faster.", TEST_LOG))
        found = {f"{where} [{key}]: {bad} in {text[:100]}" for where, key, text in catalogue_strings() if key != "source"
                 for pattern in (INTERNAL_ID, TEST_LOG) for bad in offences(text, pattern)}
        # The screens' own "not measured" and "not timed on this computer" labels say how sure a figure is: ids only.
        root = Path(__file__).resolve().parents[1] / "src" / "locales" / "en"
        found |= {f"{path.name} [{key}]: {bad}" for path in root.glob("*.json")
                  for key, text in strings(json.loads(path.read_text(encoding="utf-8"))) for bad in offences(text, INTERNAL_ID)}
        self.assertEqual(sorted(found), [])

    def test_the_tensorfold_family_notes(self):
        from backend_service.inference import _tensorfold, _tensorfold_native

        found = [text[:120] for module in (_tensorfold, _tensorfold_native) for name, value in vars(module).items()
                 if not name.startswith("__") and isinstance(value, (dict, list, tuple))
                 for _key, text in strings([vars(v) if hasattr(v, "__dict__") else v for v in value]
                                           if isinstance(value, (list, tuple)) else value) if offences(text)]
        self.assertEqual(found, [])

    def test_fit_reasons_on_each_kind_of_computer(self):
        import copy

        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
        from backend_service.catalog.music_models import MUSIC_MODEL_FAMILIES
        from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
        from backend_service.helpers.fit import variant_fit

        found = []
        for hardware in MACHINES:
            for kind, families in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES), ("music", MUSIC_MODEL_FAMILIES)):
                for family in families:
                    for variant in family["variants"]:
                        reason = variant_fit(copy.deepcopy(variant), kind, hardware)["reason"]
                        if offences(reason):
                            found.append(f"{hardware.bucket} {variant['id']}: {reason}")
        self.assertEqual(found, [])

    def test_the_agent_guide_that_ships_in_the_app(self):
        text = (Path(__file__).resolve().parents[1] / "AGENTS.md").read_text(encoding="utf-8")
        self.assertEqual(offences(text), [])

    def test_the_english_locale_files(self):
        root = Path(__file__).resolve().parents[1] / "src" / "locales" / "en"
        found = [f"{path.name} [{key}]: {text[:120]}" for path in sorted(root.glob("*.json"))
                 for key, text in strings(json.loads(path.read_text(encoding="utf-8"))) if offences(text)]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
