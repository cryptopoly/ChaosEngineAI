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


class ChatRowNameTests(unittest.TestCase):
    """FS-06: "24 GB card" stood in the name of rows recommended to people with other cards; it is in the note now."""

    OLD_NAMES = {
        "Ternary Bonsai 2 27B GGUF (Q2_0, 24 GB card)": "prism-ml/Ternary-Bonsai-2-27B-gguf",
        "Ternary Bonsai 2.5 27B GGUF (Q2_0, 24 GB card)": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "Qwen3.6 35B A3B GGUF (ggml-org Q4_K_M, 24 GB card)": "ggml-org/Qwen3.6-35B-A3B-GGUF",
        "Qwen3.6 35B A3B MTP GGUF (UD-IQ4_XS, 24 GB card)": "unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
        "Nemotron 3.5 Lightning GGUF Q4_0 (24 GB card)": "bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF",
    }

    def test_no_name_says_which_card_it_is_for(self) -> None:
        names = [v["name"] for f in TEXT_MODEL_FAMILIES for v in f["variants"]]
        self.assertEqual([name for name in names if "GB card" in name], [])
        self.assertEqual(len(names), len(set(names)))
        for row_id in self.OLD_NAMES.values():
            self.assertIn("24 GB card", _row(TEXT_MODEL_FAMILIES, row_id)["note"])

    def test_a_saved_choice_under_the_old_name_still_finds_its_row(self) -> None:
        from backend_service.state import ChaosEngineState

        for name, row_id in self.OLD_NAMES.items():
            self.assertEqual(ChaosEngineState._find_catalog_entry(mock.Mock(), name)["id"], row_id)
            self.assertNotEqual(_row(TEXT_MODEL_FAMILIES, row_id)["name"], name)


class QuickTryTests(unittest.TestCase):
    def test_a_mac_and_a_pc_each_have_a_small_model_for_a_quick_try(self) -> None:
        rows = [v for f in TEXT_MODEL_FAMILIES for v in f["variants"] if v.get("quickTry")]
        self.assertEqual([v["backend"] for v in rows], ["mlx", "llama.cpp"])
        for row in rows:
            self.assertLess(row["sizeGb"], 2.0)
            self.assertEqual(row["launchMode"], "direct")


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
