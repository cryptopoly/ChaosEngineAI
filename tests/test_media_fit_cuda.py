"""Image and video fit badges on a discrete NVIDIA card follow the runtime's model offload (RTX 4090 audit).

Measured on an RTX 4090 through the app: FLUX.2 Klein 4B peaked at 9.1 and 10.3 GB (the badge said 20.8 GB and
"tight"); Wan 2.2 TI2V 5B at 17.3 GB at its recommended 1280x704 x 121 frames (badge 22 GB, "tight"). A Mac, a
DGX Spark (shared memory) and a card with room for all of it hold the whole model, and its figure is that.
"""
from __future__ import annotations

import unittest

from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.helpers.fit import variant_fit
from backend_service.helpers.hardware_class import HardwareClass, hardware_class


def _row(families, variant_id):
    for family in families:
        for variant in family["variants"]:
            if variant["id"] == variant_id:
                return dict(variant)
    raise KeyError(variant_id)


KLEIN = _row(IMAGE_MODEL_FAMILIES, "black-forest-labs/FLUX.2-klein-4B")
WAN_TI2V = _row(VIDEO_MODEL_FAMILIES, "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
LTX_4BIT = _row(VIDEO_MODEL_FAMILIES, "OzzyGT/LTX-2.3-Distilled-bnb-nf4")


def _card(gb: float) -> HardwareClass:
    return HardwareClass("cuda", f"cuda-{gb:g}", "", 64.0, gb)


class CudaOffloadFitTableTests(unittest.TestCase):
    def test_flux2_klein(self):
        expected = {8: "wont-fit", 12: "tight", 16: "fits", 24: "fits", 32: "fits", 96: "fits"}
        for gb, status in expected.items():
            fit = variant_fit(dict(KLEIN), "image", _card(gb))
            self.assertEqual(fit["status"], status, (gb, fit))
        on_24 = variant_fit(dict(KLEIN), "image", _card(24))
        self.assertEqual((on_24["needGb"], on_24["basis"], on_24["inParts"]), (10.3, "measured", True))
        on_32 = variant_fit(dict(KLEIN), "image", _card(32))  # everything stays on it (should_use_model_cpu_offload)
        self.assertEqual((on_32["needGb"], on_32["basis"], on_32.get("inParts")), (20.0, "estimated", None))

    def test_wan_ti2v(self):
        expected = {12: "wont-fit", 16: "wont-fit", 24: "tight", 32: "fits", 96: "fits"}
        for gb, status in expected.items():
            self.assertEqual(variant_fit(dict(WAN_TI2V), "video", _card(gb))["status"], status, gb)
        self.assertEqual(variant_fit(dict(WAN_TI2V), "video", _card(24))["needGb"], 18.0)
        self.assertEqual(variant_fit(dict(WAN_TI2V), "video", _card(96))["needGb"], 31.5)

    def test_measured_rows_keep_their_measurement(self):
        fit = variant_fit(dict(LTX_4BIT), "video", _card(24))
        self.assertEqual((fit["status"], fit["needGb"]), ("tight", 22.5))
        self.assertNotIn("model offload", fit["reason"])

    def test_qwen_image_2_1_is_judged_with_model_offload(self):
        # B0096: the runtime offloads it on a card that cannot hold its 36 GB, so the card holds about 55 % of it.
        q21 = _row(IMAGE_MODEL_FAMILIES, "Qwen/Qwen-Image-2.1")
        fit = variant_fit(dict(q21), "image", _card(24))
        self.assertAlmostEqual(fit["needGb"], 36.0 * 0.55, delta=0.1)
        self.assertIn("model offload", fit["reason"])

    def test_rows_the_runtime_keeps_whole_are_not_offloaded(self):
        sd = {"id": "x/sd35", "repo": "stabilityai/stable-diffusion-3.5-large", "runtime": "diffusers StableDiffusion3Pipeline",
              "sizeGb": 28.0}
        self.assertEqual(variant_fit(sd, "image", _card(24))["status"], "wont-fit")

    def test_the_system_memory_beside_the_card_counts_too(self):
        """LTX-2.5 in 4-bit was recommended on every 24 GB card and refused by its own run with 32 GB of RAM."""
        ltx = _row(VIDEO_MODEL_FAMILIES, "Lightricks/LTX-2.5-Diffusers~nf4")
        for ram, status, flags in ((32.0, "wont-fit", (True, True)), (48.0, "wont-fit", (True, None)), (64.0, "tight", (None, None))):
            fit = variant_fit(dict(ltx), "video", HardwareClass("cuda", "cuda-24", "", ram, 24.0))
            self.assertEqual((fit["status"], (fit.get("systemMemory"), fit.get("overTotal"))), (status, flags), ram)
        self.assertEqual((fit["needGb"], fit["usableGb"]), (19.5, 24.0))
        short = variant_fit(dict(ltx), "video", HardwareClass("cuda", "cuda-24", "", 48.0, 24.0))
        self.assertEqual((short["needGb"], short["usableGb"], short["basis"]), (38.0, 36.0, "estimated"))
        self.assertIn("system memory", short["reason"])

    def test_a_measured_peak_leaves_room_for_the_desktop(self):
        """19.5 GB measured on a 24 GB card does not go on one of 20, where a desktop is there as well."""
        ltx = _row(VIDEO_MODEL_FAMILIES, "Lightricks/LTX-2.5-Diffusers~nf4")
        self.assertEqual(variant_fit(dict(ltx), "video", _card(20))["status"], "wont-fit")

    def test_shared_memory_and_macs_are_unchanged(self):
        spark = hardware_class({"totalMemoryGb": 128.0, "gpuVramTotalGb": 128.0, "gpuUnifiedMemory": True})
        fit = variant_fit(dict(KLEIN), "image", spark)
        self.assertEqual((fit["status"], fit["needGb"]), ("fits", 20.0))
        mac = HardwareClass("apple", "apple-24", "", 24.0, 16.0)
        self.assertEqual(variant_fit(dict(KLEIN), "image", mac)["needGb"], 20.8)


if __name__ == "__main__":
    unittest.main()
