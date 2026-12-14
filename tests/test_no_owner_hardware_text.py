"""Text people read never names the computers the figures were taken on, nor says "measured on <machine>".

Scanned: every string in the catalogues (notes, summaries, reasons, sources), the model advice reasons, the fit
reasons of every row on three kinds of computer, the TensorFold family notes and the English locale files. Left out:
the ``measuredOn`` provenance fields, which no screen shows (a test in the frontend holds the last one that did).
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import re
import unittest
from pathlib import Path

import backend_service.catalog as catalog
from backend_service.helpers.hardware_class import hardware_class

OWNER_HARDWARE = re.compile(r"RTX ?4090|\b4090\b|M4 Max|[Mm]easured on (?!this (computer|machine|PC|Mac)\b)")
PROVENANCE_KEYS = {"measuredOn", "chatMeasuredOn"}
# The 4-bit LTX-2.5 row: another change is rewriting its memory figures, and this note is to be reworded with it.
KNOWN = ("Measured on a 24 GB card: about 20 GB on the GPU",)

MACHINES = [
    hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": 64}),
    hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64, "gpuVramTotalGb": 24}),
    hardware_class({"platform": "linux", "arch": "x86_64", "totalMemoryGb": 64, "gpuVramTotalGb": 16}),
    hardware_class({"platform": "linux", "arch": "x86_64", "totalMemoryGb": 32, "gpuVramTotalGb": 8}),
]


def strings(value, key=""):
    if isinstance(value, dict):
        for name, inner in value.items():
            if name not in PROVENANCE_KEYS:
                yield from strings(inner, str(name))
    elif isinstance(value, (list, tuple)):
        for inner in value:
            yield from strings(inner, key)
    elif isinstance(value, str):
        yield key, value


def offences(text: str) -> list[str]:
    return [m.group(0) for m in OWNER_HARDWARE.finditer(text) if not any(text[m.start():].startswith(a) for a in KNOWN)]


class NoOwnerHardwareTextTests(unittest.TestCase):
    def test_the_pattern_catches_what_it_should(self):
        self.assertTrue(offences("an RTX 4090 held to a 16 GB card's limits"))
        self.assertTrue(offences("Peak memory 17.0 GB, measured on an Apple Silicon Mac"))
        self.assertTrue(offences("timed on an M4 Max"))
        self.assertFalse(offences("{value} tok/s, measured on this computer"))
        self.assertFalse(offences("About {value} tok/s on a similar card"))

    def test_catalogue_text(self):
        found = []
        for info in pkgutil.iter_modules(catalog.__path__):
            module = importlib.import_module(f"backend_service.catalog.{info.name}")
            for name, value in vars(module).items():
                if name.startswith("__") or not isinstance(value, (dict, list, tuple)):
                    continue
                for key, text in strings(value):
                    if offences(text):
                        found.append(f"{info.name}.{name} [{key}]: {text[:120]}")
        self.assertEqual(sorted(set(found)), [])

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

    def test_the_english_locale_files(self):
        root = Path(__file__).resolve().parents[1] / "src" / "locales" / "en"
        found = [f"{path.name} [{key}]: {text[:120]}" for path in sorted(root.glob("*.json"))
                 for key, text in strings(json.loads(path.read_text(encoding="utf-8"))) if offences(text)]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
