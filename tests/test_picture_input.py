"""What pictures each catalogue row takes (``helpers.media_input.picture_input``), read from the engines, and the
catalogue flags that must agree with it."""

from __future__ import annotations

import unittest

from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES, LATEST_IMAGE_TRACKED_SEEDS
from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.helpers.media_input import (
    look_picture_limit,
    picture_input,
    reference_image_limit,
    start_frame_support,
)


def _rows(families):
    return [variant for family in families for variant in family["variants"]]


def _row(families, variant_id):
    return next(variant for variant in _rows(families) if variant["id"] == variant_id)


class ImageRowTests(unittest.TestCase):
    def test_iris_takes_no_picture(self):
        answer = picture_input(_row(IMAGE_MODEL_FAMILIES, "speridlabs/iris-3b-mflux"), "image")
        self.assertEqual(answer, {"use": "none", "count": 0, "endFrame": False, "soundGuide": False})

    def test_the_edit_models_keep_a_look_from_four_pictures(self):
        for variant_id in ("black-forest-labs/flux-3-image-klein-mflux", "leejet/flux-3-image-klein-GGUF-q8",
                           "leejet/flux-3-image-klein-GGUF-q4k", "leejet/Ideogram-4.6-dev-GGUF-q4km"):
            answer = picture_input(_row(IMAGE_MODEL_FAMILIES, variant_id), "image")
            self.assertEqual((answer["use"], answer["count"]), ("look", 4), variant_id)

    def test_a_start_picture_is_a_redraw_and_carries_no_look(self):
        row = _row(IMAGE_MODEL_FAMILIES, "Qwen/Qwen-Image-2.1-mflux")
        self.assertEqual(picture_input(row, "image")["use"], "redraw")
        self.assertEqual(reference_image_limit(row), 1)  # the Studio still offers the one picture
        self.assertEqual(look_picture_limit(row), 0)  # a film's cast does not go in as that picture

    def test_the_same_weights_on_diffusers_take_none(self):
        for variant_id in ("black-forest-labs/flux-3-image-klein", "black-forest-labs/FLUX.2-klein-4B",
                           "black-forest-labs/FLUX.2-dev"):
            self.assertEqual(picture_input(_row(IMAGE_MODEL_FAMILIES, variant_id), "image")["use"], "none", variant_id)

    def test_no_variant_is_words_only(self):
        self.assertEqual(picture_input(None, "image")["use"], "none")
        self.assertEqual(picture_input({}, "video")["use"], "none")


class VideoRowTests(unittest.TestCase):
    def test_start_end_and_sound_guide(self):
        ltx = picture_input(_row(VIDEO_MODEL_FAMILIES, "dgrauet/ltx-2.3-mlx-q4"), "video")
        self.assertEqual((ltx["use"], ltx["count"], ltx["endFrame"], ltx["soundGuide"]), ("start", 2, True, True))
        wan = _row(VIDEO_MODEL_FAMILIES, "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
        self.assertEqual(picture_input(wan, "video"),
                         {"use": "start", "count": 1, "endFrame": False, "soundGuide": False})
        self.assertEqual(start_frame_support(wan), (True, False))

    def test_text_only_rows(self):
        for variant in _rows(VIDEO_MODEL_FAMILIES):
            if variant["repo"].startswith(("Wan-AI/Wan2.1", "THUDM/", "prince-canuma/")):
                self.assertEqual(picture_input(variant, "video")["use"], "none", variant["id"])


class FlagsAgreeTests(unittest.TestCase):
    """The catalogue's ``taskSupport`` says what the engine does: a row that claims a picture takes one, and a row
    that takes one says so."""

    def test_every_image_row(self):
        for variant in _rows(IMAGE_MODEL_FAMILIES):
            takes = picture_input(variant, "image")["count"] > 0
            self.assertEqual("img2img" in variant["taskSupport"], takes, variant["id"])

    def test_every_video_row(self):
        for variant in _rows(VIDEO_MODEL_FAMILIES):
            takes = picture_input(variant, "video")["use"] == "start"
            self.assertEqual("img2video" in variant["taskSupport"], takes, variant["id"])

    def test_tracked_rows_that_run_claim_no_picture(self):
        # Tracked rows load through plain diffusers, which is passed no picture. An edit-only row (no txt2img) is
        # listed for discovery and cannot be run from words, so it keeps its flag.
        for seed in LATEST_IMAGE_TRACKED_SEEDS:
            if "txt2img" in seed["taskSupport"]:
                self.assertNotIn("img2img", seed["taskSupport"], seed["repo"])

    def test_no_family_advertises_reference_pictures_it_cannot_take(self):
        for family in IMAGE_MODEL_FAMILIES:
            if any(picture_input(variant, "image")["use"] == "look" for variant in family["variants"]):
                continue
            text = " ".join([family.get("headline", ""), family.get("summary", ""), *family.get("badges", [])]).lower()
            self.assertNotIn("multi-reference", text, family["id"])
            self.assertNotIn("reference images", text, family["id"])


if __name__ == "__main__":
    unittest.main()
