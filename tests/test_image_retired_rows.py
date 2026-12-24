"""IMG-01: FLUX.1 rows that ran in the full model's pipeline and never got a GGUF file are gone; what names them still opens."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.catalog import IMAGE_MODEL_FAMILIES
from backend_service.catalog.image_models import RETIRED_IMAGE_MODELS
from backend_service.helpers.images import _find_image_output, _find_image_variant
from backend_service.mcp_bridge import tools

ROWS = {row["id"]: row for family in IMAGE_MODEL_FAMILIES for row in family["variants"]}


class RetiredImageRowTests(unittest.TestCase):
    def test_a_row_with_a_gguf_file_runs_on_the_engine_that_fetches_it(self):
        """The download of a picture model takes its own repository; only stable-diffusion.cpp rows name a file in it."""
        for row in ROWS.values():
            if row.get("ggufFile"):
                self.assertEqual((row.get("engine"), row["ggufRepo"]), ("sdcpp", row["repo"]), row["id"])

    def test_both_flux_1_models_still_have_a_gguf_build_for_every_system(self):
        for name in ("schnell", "dev"):
            row = ROWS[f"leejet/FLUX.1-{name}-gguf-q4k"]
            self.assertEqual(row["engine"], "sdcpp")
            self.assertFalse(row.get("cudaOnly"))

    def test_a_retired_row_opens_the_one_that_used_the_same_files(self):
        self.assertEqual(len(RETIRED_IMAGE_MODELS), 5)
        for old, new in RETIRED_IMAGE_MODELS.items():
            self.assertNotIn(old, ROWS)
            self.assertIs(_find_image_variant(old), ROWS[new])
            self.assertEqual(ROWS[new]["repo"], new)

    def test_an_older_picture_keeps_its_name_and_points_at_the_row_of_today(self):
        with tempfile.TemporaryDirectory() as folder:
            day = Path(folder, "2026-01-02")
            day.mkdir()
            (day / "img-1.png").write_bytes(b"png")
            (day / "img-1.json").write_text(json.dumps({
                "artifactId": "img-1", "modelId": "black-forest-labs/FLUX.1-dev-gguf-q8", "modelName": "FLUX.1 Dev · GGUF Q8_0",
            }), encoding="utf-8")
            shown = _find_image_output("img-1", Path(folder))
        self.assertEqual((shown["modelId"], shown["modelName"]), ("black-forest-labs/FLUX.1-dev", "FLUX.1 Dev · GGUF Q8_0"))

    def test_a_film_that_names_one_is_made_with_the_row_of_today(self):
        with mock.patch.object(tools.bridge_models, "installed_models", return_value=[{"id": "black-forest-labs/FLUX.1-dev"}]):
            row = tools._pick_variant(mock.MagicMock(), "image", "black-forest-labs/FLUX.1-dev-gguf-q6k")
        self.assertEqual(row["id"], "black-forest-labs/FLUX.1-dev")


if __name__ == "__main__":
    unittest.main()
