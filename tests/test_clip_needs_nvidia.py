"""VID-13: the two 4-bit clip rows run on an NVIDIA card only. Without one they are marked in the list, never recommended,
and refused before anything is freed or loaded. The other ``cudaOnly`` rows are only not for Macs: they stay (D0305)."""

from __future__ import annotations

import unittest
from unittest import mock

from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.helpers.engine_presence import missing_engine
from backend_service.helpers.fit import platform_gate
from backend_service.helpers.video import _video_model_payloads
from backend_service.storyboard.failure import classify
from tests.test_clip_runtime_status import LTX2_CUDA, ClipRoutesCase, on_computer

LTX25_4BIT = "Lightricks/LTX-2.5-Diffusers~nf4"
ROWS = {row["id"]: row for family in VIDEO_MODEL_FAMILIES for row in family["variants"]}


class NeedsNvidiaTests(ClipRoutesCase):
    def setUp(self) -> None:
        super().setUp()
        self.driver = self.enterContext(mock.patch("backend_service.helpers.gpu.nvidia_gpu_present", return_value=False))

    def test_every_row_whose_engine_needs_a_card_is_marked_so(self) -> None:
        needs = {model for model, row in ROWS.items() if row.get("needsNvidia")}
        self.assertEqual(needs, {LTX2_CUDA, LTX25_4BIT})
        self.assertEqual(needs, {model for model, row in ROWS.items() if platform_gate(row, "video") == "cuda"})
        # A row that is only kept from Macs says what it takes on a processor.
        self.assertEqual([m for m, row in ROWS.items() if row.get("cudaOnly") and m not in needs and not row.get("runtimeFootprintCpuGb")], [])

    def test_the_list_marks_them_and_recommends_none_of_them(self) -> None:
        def rows(kind: str):
            with on_computer(kind), mock.patch("backend_service.helpers.video.is_apple_silicon", return_value=False):
                return {row["id"]: row for family in _video_model_payloads([]) for row in family["variants"]}

        without, card = rows("cpu"), rows("cuda")
        for model in (LTX2_CUDA, LTX25_4BIT):
            gap = without[model]["engineMissing"]
            self.assertEqual((gap["engine"], gap["installable"]), ("nvidia", False))
            self.assertIn("needs an NVIDIA graphics card", gap["message"])
            self.assertFalse(without[model].get("advice"))
            self.assertIsNone(card[model]["engineMissing"])
        self.assertIsNone(without["Wan-AI/Wan2.2-TI2V-5B-Diffusers"]["engineMissing"])

    def test_generate_lip_sync_and_preload_refuse_them_before_freeing_anything(self) -> None:
        for kind in ("cpu", "apple"):
            for model in (LTX2_CUDA, LTX25_4BIT):
                with self.subTest(kind=kind, model=model), on_computer(kind), \
                        mock.patch("backend_service.routes.video._unload_idle_image_runtime_for_video") as freed:
                    answers = (
                        self.client.post("/api/video/generate", json={"modelId": model, "prompt": "a lake"}),
                        self.client.post("/api/video/preload", json={"modelId": model}),
                        self.lip_sync(model),
                    )
                    self.assertIsNotNone(missing_engine(ROWS[model]))
                for answer in answers:
                    self.assertEqual(answer.status_code, 400, answer.text)
                    self.assertIn("cannot run here. It needs an NVIDIA graphics card", answer.json()["detail"])
                    self.assertEqual(classify(answer.json()["detail"]), "needs-nvidia")  # the reason a film shows
                freed.assert_not_called()

    def test_a_card_whose_memory_cannot_be_read_just_now_is_still_a_card(self) -> None:
        self.driver.return_value = True
        with on_computer("cpu"):
            self.assertIsNone(missing_engine(ROWS[LTX2_CUDA]))
            self.assertEqual(self.client.post("/api/video/preload", json={"modelId": LTX2_CUDA}).status_code, 200)

    def test_a_card_runs_them(self) -> None:
        self.assertEqual(self.client.post("/api/video/generate", json={"modelId": LTX2_CUDA, "prompt": "a lake"}).status_code, 200)
        self.assertEqual(self.client.post("/api/video/preload", json={"modelId": LTX2_CUDA}).status_code, 200)


class NegativePromptTests(ClipRoutesCase):
    def test_a_distilled_model_is_neither_given_nor_saved_with_one(self) -> None:
        """VID-18: the page sends its own default with every clip."""
        for model, kept in (("dgrauet/ltx-2.3-mlx-q4", ""), (LTX2_CUDA, ""), ("Lightricks/LTX-Video", "blurry")):
            with self.subTest(model=model), mock.patch.object(self.manager, "generate", wraps=self.manager.generate) as generate:
                answer = self.client.post("/api/video/generate", json={"modelId": model, "prompt": "a lake", "negativePrompt": "blurry"})
                self.assertEqual(answer.json()["artifact"]["negativePrompt"], kept)
                self.assertEqual(generate.call_args.args[0].negativePrompt, kept)


if __name__ == "__main__":
    unittest.main()
