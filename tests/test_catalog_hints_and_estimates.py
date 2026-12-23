"""Small catalogue fixes: a Mac-only time figure, licence wording that matches the row, the MCP licence hints."""

from __future__ import annotations

import unittest
from unittest import mock

from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
from backend_service.catalog.text_models import MODEL_FAMILIES as TEXT_MODEL_FAMILIES
from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.helpers import time_estimate
from backend_service.mcp_bridge.models import _licence_hints

QWEN_SD_BASE = "leejet/Qwen-Image-2.1-GGUF-q4k"


def _row(families, variant_id):
    return next(v for f in families for v in f["variants"] if v["id"] == variant_id)


class HostTimeFigureTests(unittest.TestCase):
    def test_the_sdcpp_base_row_has_a_cuda_figure_beside_its_mac_one(self) -> None:
        row = _row(IMAGE_MODEL_FAMILIES, QWEN_SD_BASE)
        self.assertGreater(row["estimatedGenerationSeconds"], 300)  # the Apple Silicon figure
        self.assertLess(row["estimatedGenerationSecondsCuda"], 60)  # 20 to 30 s measured on the RTX 4090

    def test_the_figure_follows_the_machine(self) -> None:
        row = _row(IMAGE_MODEL_FAMILIES, QWEN_SD_BASE)
        self.assertEqual(time_estimate.catalog_seconds_for_host(row, "cuda"), row["estimatedGenerationSecondsCuda"])
        self.assertEqual(time_estimate.catalog_seconds_for_host(row, "apple"), row["estimatedGenerationSeconds"])
        self.assertIsNone(time_estimate.catalog_seconds_for_host(row, "cpu"))  # no row was timed without a card

    def test_a_row_without_a_cuda_figure_is_unchanged(self) -> None:
        self.assertEqual(time_estimate.catalog_seconds_for_host({"estimatedGenerationSeconds": 12.0}, "cuda"), 12.0)

    def test_variant_seconds_uses_this_hosts_figure(self) -> None:
        row = _row(IMAGE_MODEL_FAMILIES, QWEN_SD_BASE)
        on_vulkan = mock.patch("backend_service.helpers.engine_presence.on_vulkan", return_value=False)
        on_vulkan.start()  # what the computer of the tests would run it on
        self.addCleanup(on_vulkan.stop)
        with mock.patch("backend_service.helpers.hardware_class.host_hardware_class",
                        return_value=mock.Mock(kind="cuda")):
            cuda = time_estimate.variant_seconds(row, "image", 1024, 1024, steps=40)
        with mock.patch("backend_service.helpers.hardware_class.host_hardware_class",
                        return_value=mock.Mock(kind="apple")):
            apple = time_estimate.variant_seconds(row, "image", 1024, 1024, steps=40)
        self.assertEqual(cuda, row["estimatedGenerationSecondsCuda"])
        self.assertEqual(apple, row["estimatedGenerationSeconds"])


class LicenceWordingTests(unittest.TestCase):
    def test_nemotron_lightning_notes_name_the_licence_the_row_carries(self) -> None:
        for family in TEXT_MODEL_FAMILIES:
            if family["id"] != "nemotron-3-5-lightning":
                continue
            for variant in family["variants"]:
                self.assertEqual(variant["licence"]["name"], "OpenMDW-1.1")
                self.assertNotIn("NVIDIA open model licence", variant.get("note", ""), variant["id"])

    def test_the_ltx_2_5_mlx_note_names_the_ltx_2_x_licence(self) -> None:
        row = _row(VIDEO_MODEL_FAMILIES, "dgrauet/ltx-2.5-mlx-q4")
        self.assertEqual(row["licence"]["id"], "ltx-2.x-community")
        self.assertIn("LTX-2.x Community License", row["note"])
        self.assertNotIn("LTX-2 community licence", row["note"])


class McpLicenceHintTests(unittest.TestCase):
    def test_hints_read_the_licence_object(self) -> None:
        family = {"badges": [], "description": ""}
        gated = {"licence": {"commercial": "limited", "gated": True}, "note": ""}
        research = {"licence": {"commercial": "no", "gated": False}, "note": ""}
        open_row = {"licence": {"commercial": "yes", "gated": False}, "note": "gated and non-commercial words"}
        self.assertEqual(_licence_hints(family, gated), {"gated": True, "nonCommercial": False})
        self.assertEqual(_licence_hints(family, research), {"gated": False, "nonCommercial": True})
        # The note's wording no longer decides when the row carries a licence object.
        self.assertEqual(_licence_hints(family, open_row), {"gated": False, "nonCommercial": False})

    def test_a_row_without_a_licence_falls_back_to_the_text(self) -> None:
        hints = _licence_hints({"badges": ["Gated"], "description": ""}, {"note": "Non-commercial use."})
        self.assertEqual(hints, {"gated": True, "nonCommercial": True})

    def test_territory_gate_is_kept(self) -> None:
        hints = _licence_hints({}, {"licence": {"commercial": "yes"}, "territoryGate": {"x": 1}})
        self.assertTrue(hints["territoryRestricted"])


if __name__ == "__main__":
    unittest.main()
