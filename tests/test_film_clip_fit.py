"""A film and the Models page say the same about a clip model on an NVIDIA card, and both what its run then allows."""

import unittest

from backend_service.catalog import VIDEO_MODEL_FAMILIES
from backend_service.helpers import fit
from backend_service.helpers.hardware_class import hardware_class
from backend_service.helpers.memory_gate import gate_video_generation
from backend_service.lead import ready
from tests.storyboard_fixtures import on_computer

ROWS = [row for family in VIDEO_MODEL_FAMILIES for row in family["variants"]]


class FilmClipFitTests(unittest.TestCase):
    def fits(self):
        """Per card, memory and model: what the Models page says, what the film says at the model's own size, and what
        the check before the run says about loading it with all of the memory free but what the system keeps."""
        for card in (8, 12, 16, 24, 32, 48):
            for ram in (16, 24, 32, 64, 128):
                facts = {"platform": "windows", "arch": "amd64", "totalMemoryGb": ram, "gpuVramTotalGb": card}
                on_computer(self, **facts)
                hardware = hardware_class(facts)
                free = ram - fit._kept_free_gb(hardware)
                for row in ROWS:
                    page = fit.variant_fit(row, "video", hardware)
                    if page["needGb"] is None:
                        continue
                    width, height = (int(side) for side in str(row["recommendedResolution"]).split("x"))
                    film = ready.clip_fit(row, width, height, 24, float(card), 1.0)
                    refused = gate_video_generation(free, 50.0, model_gb=fit.run_need_gb(row, hardware), total_gb=ram)
                    yield (card, ram, row["name"]), page, film, refused

    def test_a_clip_whose_run_is_refused_does_not_fit_the_film(self):
        refusals, wrong = 0, []
        for where, page, film, refused in self.fits():
            refusals += bool(refused)
            if (refused or page.get("systemMemory")) and film["level"] != "wontfit":
                wrong.append((where, page["needGb"], film))
        self.assertEqual(wrong, [])
        self.assertGreater(refusals, 10)

    def test_a_model_that_fits_the_page_fits_the_film(self):
        self.assertEqual([where for where, page, film, _ in self.fits()
                          if page["status"] in ("fits", "tight") and film["level"] == "wontfit"], [])


if __name__ == "__main__":
    unittest.main()
