"""FU-165: Studio time estimates scale with size, frames and steps (shared cases with src/utils/timeEstimate.ts)."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from backend_service.helpers.time_estimate import catalog_seconds_for_host, scaled_seconds, variant_seconds

CASES = json.loads((Path(__file__).parent / "fixtures" / "time_estimate_cases.json").read_text())["cases"]
REF = {"width": 1024, "height": 1024, "frames": 1, "steps": 8}
VREF = {"width": 768, "height": 512, "frames": 97, "steps": 8}


def _run(case: dict) -> float | None:
    req = case["request"]
    variant = {"estimatedGenerationSeconds": case["catalog"], "estimateRef": case["ref"], "engine": case.get("engine")}
    return variant_seconds(variant, case["kind"], req["width"], req["height"], req["frames"], req["steps"], hardware_kind="apple")


class SharedCasesTest(unittest.TestCase):
    def test_every_case_matches(self) -> None:
        self.assertGreaterEqual(len(CASES), 10)
        for case in CASES:
            with self.subTest(case["name"]):
                got = _run(case)
                if case["expected"] is None:
                    self.assertIsNone(got)
                else:
                    self.assertTrue(math.isclose(got, case["expected"], rel_tol=1e-9), (got, case["expected"]))

    def test_measured_cases_within_tolerance(self) -> None:
        for case in CASES:
            if "measured" not in case:
                continue
            with self.subTest(case["name"]):
                error = abs(case["expected"] - case["measured"]) / case["measured"] * 100
                self.assertLessEqual(error, case["tolerancePct"])


class EdgeTest(unittest.TestCase):
    def test_missing_reference_is_flat(self) -> None:
        self.assertEqual(scaled_seconds(40, None, 512, 512, 1, 4), 40.0)
        self.assertEqual(scaled_seconds(40, {}, 512, 512, 1, 4), 40.0)
        self.assertEqual(scaled_seconds(40, "junk", 512, 512, 1, 4), 40.0)

    def test_bad_catalog_is_none(self) -> None:
        for catalog in (None, 0, -3, "12", True, float("nan"), float("inf")):
            self.assertIsNone(scaled_seconds(catalog, REF, 512, 512, 1, 4))

    def test_zero_and_bad_inputs_never_raise(self) -> None:
        for args in ((0, 512, 1, 4), (512, 0, 1, 4), (None, None, None, None), ("a", "b", "c", "d"), (-5, 512, -1, -2)):
            got = scaled_seconds(40, REF, *args)
            self.assertIsInstance(got, float)
            self.assertGreater(got, 0)

    def test_huge_inputs_stay_finite(self) -> None:
        got = scaled_seconds(40, REF, 10**6, 10**6, 10**6, 10**6)
        self.assertTrue(math.isfinite(got))
        self.assertEqual(scaled_seconds(40, REF, 10**400, 512, 1, 4), 40.0)

    def test_monotonic_in_size_frames_and_steps(self) -> None:
        sizes = [scaled_seconds(100, VREF, s, s, 97, 8) for s in (256, 512, 768, 1024, 1536)]
        frames = [scaled_seconds(100, VREF, 768, 512, f, 8) for f in (9, 25, 49, 97, 193, 257)]
        steps = [scaled_seconds(100, VREF, 768, 512, 97, s) for s in (1, 4, 8, 16, 50)]
        for series in (sizes, frames, steps):
            self.assertEqual(series, sorted(series))
            self.assertLess(series[0], series[-1])

    def test_fixed_share_is_the_floor(self) -> None:
        ref = {**REF, "fixed": 0.5}
        self.assertAlmostEqual(scaled_seconds(40, ref, 16, 16, 1, 1), 20.0, delta=0.2)

    def test_ignores_steps(self) -> None:
        ref = {**VREF, "ignoresSteps": True}
        self.assertEqual(scaled_seconds(100, ref, 768, 512, 97, 50), 100.0)

    def test_variant_none(self) -> None:
        self.assertIsNone(variant_seconds(None, "image", 512, 512))


def _catalog_rows():
    from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
    from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES

    for kind, families in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES)):
        for family in families:
            for variant in family["variants"]:
                yield kind, variant


class CatalogRefTest(unittest.TestCase):
    def test_every_ref_has_four_positive_integers(self) -> None:
        rows = [(kind, v) for kind, v in _catalog_rows() if "estimateRef" in v]
        self.assertGreaterEqual(len(rows), 40)
        for kind, variant in rows:
            with self.subTest(variant["id"]):
                ref = variant["estimateRef"]
                for key in ("width", "height", "frames", "steps"):
                    self.assertIsInstance(ref[key], int)
                    self.assertNotIsInstance(ref[key], bool)
                    self.assertGreater(ref[key], 0)
                self.assertLessEqual(set(ref), {"width", "height", "frames", "steps", "fixed", "quad", "ignoresSteps"})
                if "fixed" in ref:
                    self.assertTrue(0 < ref["fixed"] < 1)
                if kind == "image":
                    self.assertEqual(ref["frames"], 1)
                self.assertIsNotNone(variant.get("estimatedGenerationSeconds"))

    def test_reference_settings_give_the_catalog_figure(self) -> None:
        from unittest import mock

        # Once per machine kind: a row with its own NVIDIA figure (``estimatedGenerationSecondsCuda``) gives that one
        # on a CUDA host, so the answer must not depend on the machine the suite runs on.
        for hardware_kind in ("apple", "cuda"):
            for kind, variant in _catalog_rows():
                ref = variant.get("estimateRef")
                if not ref:
                    continue
                with self.subTest(variant["id"], hardware=hardware_kind), mock.patch(
                    "backend_service.helpers.hardware_class.host_hardware_class",
                    return_value=mock.Mock(kind=hardware_kind),
                ), mock.patch("backend_service.helpers.engine_presence.on_vulkan", return_value=False):
                    got = variant_seconds(variant, kind, ref["width"], ref["height"], ref["frames"], ref["steps"])
                    catalog = catalog_seconds_for_host(variant, hardware_kind, kind)
                    if catalog is None:  # taken on the other kind of computer
                        self.assertIsNone(got)
                    else:
                        self.assertEqual(got, round(float(catalog), 1))

    def test_image_fit_sees_the_nvidia_time_on_a_cuda_host(self) -> None:
        """The fit pass ranks by ``estimatedGenerationSeconds``, so the CUDA override must come first."""
        from unittest import mock

        from backend_service.helpers import images

        seen: dict[str, float] = {}

        def record(families, _kind, _hardware=None):
            for family in families:
                for variant in family.get("variants") or []:
                    if "estimatedGenerationSecondsCuda" in variant:
                        seen[variant["id"]] = variant["estimatedGenerationSeconds"]
            return families

        with mock.patch.object(images, "annotate_fit", side_effect=record), \
                mock.patch.object(images, "annotate_recommendations", side_effect=lambda f, *_a: f):
            payload = images._image_model_payloads([], mock.Mock(kind="cuda"))
        rows = {v["id"]: v for f in payload for v in f.get("variants") or []}
        self.assertTrue(seen, "no image row carries an NVIDIA time")
        for variant_id, seconds in seen.items():
            self.assertEqual(seconds, rows[variant_id]["estimatedGenerationSecondsCuda"], variant_id)

    def test_without_a_card_no_row_shows_a_time_taken_on_another_kind_of_computer(self) -> None:
        """"About 7 s" stood beside "works, but slowly": every catalogue time was taken on a card or a Mac."""
        from unittest import mock

        from backend_service.helpers import hardware_class as hc
        from backend_service.helpers.images import _image_model_payloads
        from backend_service.helpers.video import _video_model_payloads
        from backend_service.mcp_bridge import models as bridge_models

        timed = {}
        for name, facts in (("pc", {"platform": "linux", "arch": "x86_64", "totalMemoryGb": 64}),
                            ("card", {"platform": "linux", "arch": "x86_64", "totalMemoryGb": 64, "gpuVramTotalGb": 24})):
            here = hc.hardware_class(facts)
            with mock.patch.object(hc, "host_hardware_class", return_value=here), \
                    mock.patch("backend_service.helpers.video.is_apple_silicon", return_value=False), \
                    mock.patch("backend_service.helpers.images.is_apple_silicon", return_value=False):
                families = {"image": _image_model_payloads([], here, live=False), "video": _video_model_payloads([], here, live=False)}
                rows = [(kind, v) for kind, fams in families.items() for f in fams for v in f["variants"]]
                shown = {v["id"] for kind, v in rows if v.get("estimatedGenerationSeconds")
                         or variant_seconds(v, kind, 1024, 1024, 97) or any(p["seconds"] for p in v.get("advice") or [])}
                timed[name] = shown
                runs = {v["id"] for _, v in rows if v["fit"]["status"] != "unknown"}  # the others need another kind of computer
                self.assertEqual({v["id"] for _, v in rows if v["fit"].get("onProcessor")}, runs if name == "pc" else set())
                if name == "pc":
                    # The order by speed stays, though no time is said.
                    fast, slow = "black-forest-labs/FLUX.1-schnell", "black-forest-labs/FLUX.1-dev"
                    with mock.patch.object(bridge_models, "installed_models", return_value=[
                            {"id": i, "fit": "fits", "secondsPerStill": None} for i in ("not/known", slow, fast)]):
                        self.assertEqual(bridge_models.default_model(mock.Mock(), "image")["id"], fast)
        self.assertEqual(timed["pc"], set())
        self.assertGreater(len(timed["card"]), 20)

    def test_a_picture_time_is_shown_only_on_the_kind_of_computer_it_was_taken_on(self) -> None:
        """IMG-07: a Mac said "About 2 s" for FLUX.1 Dev Hyper-SD, a card's figure, and a PC with a card "About 1 min 54 s"
        for FLUX.1 Schnell, a Mac's."""
        from unittest import mock

        from backend_service.helpers import hardware_class as hc
        from backend_service.helpers.images import _find_image_variant, _image_model_payloads
        from backend_service.helpers.time_estimate import curve_seconds
        from backend_service.mcp_bridge import models as bridge_models

        klein_q8, klein_q4 = "leejet/flux-3-image-klein-GGUF-q8", "leejet/flux-3-image-klein-GGUF-q4k"
        hyper, schnell = "black-forest-labs/FLUX.1-dev-hyper-sd-8step", "leejet/FLUX.1-schnell-gguf-q4k"
        ideogram, iris = "leejet/Ideogram-4.6-dev-GGUF-q4km", "speridlabs/iris-3b-mflux"
        known = {
            "mac": {klein_q4: 63.0, schnell: 114.0, iris: 10.5, klein_q8: None, hyper: None, ideogram: None,
                    "black-forest-labs/FLUX.1-dev-mflux": None, "black-forest-labs/FLUX.1-schnell-mflux": None},
            "card": {klein_q4: 5.5, klein_q8: 5.5, hyper: 2.4, ideogram: 8.5, schnell: None},
        }
        for name, facts in (("mac", {"platform": "darwin", "arch": "arm64", "totalMemoryGb": 64}),
                            ("card", {"platform": "linux", "arch": "x86_64", "totalMemoryGb": 64, "gpuVramTotalGb": 24})):
            here = hc.hardware_class(facts)
            with mock.patch.object(hc, "host_hardware_class", return_value=here), \
                    mock.patch("backend_service.helpers.images.is_apple_silicon", return_value=name == "mac"), \
                    mock.patch("backend_service.helpers.engine_presence.sdcpp_device", return_value={"mac": "mps", "card": "cuda"}[name]):
                rows = {v["id"]: v for f in _image_model_payloads([], here, live=False) for v in f["variants"]}
                self.assertEqual({i: rows[i]["estimatedGenerationSeconds"] for i in known[name]}, known[name])
                for row_id, seconds in known[name].items():
                    run = variant_seconds(_find_image_variant(row_id), "image", 1024, 1024)
                    self.assertEqual(run is None, seconds is None, (name, row_id))
                    self.assertTrue(curve_seconds(_find_image_variant(row_id), "image", 1024, 1024), "sizes still compare")
                # The model taken when none is named is the quickest one still, whichever computer its time is from.
                with mock.patch.object(bridge_models, "installed_models", return_value=[
                        {"id": i, "fit": "fits", "secondsPerStill": variant_seconds(_find_image_variant(i), "image", 768, 432)}
                        for i in (schnell, hyper)]):
                    self.assertEqual(bridge_models.default_model(mock.Mock(), "image")["id"], hyper)

    def test_payloads_carry_the_ref(self) -> None:
        from unittest import mock

        from backend_service.helpers.images import _image_model_payloads
        from backend_service.helpers.video import _video_model_payloads

        with mock.patch("backend_service.helpers.video.is_apple_silicon", return_value=False):
            video = _video_model_payloads([])
        image = _image_model_payloads([])
        rows = {v["id"]: v for family in video + image for v in family["variants"]}
        self.assertEqual(rows["Wan-AI/Wan2.2-TI2V-5B-Diffusers"]["estimateRef"]["steps"], 50)
        if "speridlabs/iris-3b-mflux" in rows:  # the mflux rows are listed on Apple Silicon only
            self.assertEqual(rows["speridlabs/iris-3b-mflux"]["estimateRef"]["width"], 1024)


if __name__ == "__main__":
    unittest.main()
