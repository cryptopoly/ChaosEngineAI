"""Tests for the MLX-only catalog filter.

Validates that ``filter_mlx_only_families`` strips Apple-only variants on
non-Apple hosts and leaves them visible on Apple Silicon. The detector
covers explicit ``mlxOnly`` flags, ``engine`` markers, and the runtime
strings used by the live catalog.
"""

from __future__ import annotations

import unittest

from backend_service.helpers.platform_filter import (
    filter_mlx_only_families,
    is_apple_silicon,
    is_mlx_only_variant,
)


def _flux_dev_gguf() -> dict[str, object]:
    return {
        "id": "black-forest-labs/FLUX.1-dev-gguf-q8",
        "name": "FLUX.1 Dev · GGUF Q8_0",
        "engine": None,
        "runtime": "Stub diffusion pipeline",
        "styleTags": ["general", "detailed", "gguf"],
    }


def _flux_dev_mflux() -> dict[str, object]:
    return {
        "id": "black-forest-labs/FLUX.1-dev-mflux",
        "name": "FLUX.1 Dev · mflux (MLX)",
        "engine": "mflux",
        "runtime": "mflux (MLX native)",
        "styleTags": ["general", "detailed", "apple-silicon"],
    }


def _ltx2_distilled_mlx() -> dict[str, object]:
    return {
        "id": "prince-canuma/LTX-2-distilled",
        "name": "LTX-2 · distilled (MLX)",
        "runtime": "mlx-video (MLX native)",
        "styleTags": ["general", "fast", "motion", "mlx"],
    }


def _wan_diffusers() -> dict[str, object]:
    return {
        "id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "name": "Wan 2.1 T2V 1.3B",
        "runtime": "diffusers (MPS / CUDA)",
        "styleTags": ["general", "motion"],
    }


class IsAppleSiliconTests(unittest.TestCase):
    def test_darwin_arm64_is_apple_silicon(self) -> None:
        self.assertTrue(is_apple_silicon(system="Darwin", machine="arm64"))

    def test_darwin_x86_64_is_not_apple_silicon(self) -> None:
        self.assertFalse(is_apple_silicon(system="Darwin", machine="x86_64"))

    def test_windows_is_not_apple_silicon(self) -> None:
        self.assertFalse(is_apple_silicon(system="Windows", machine="AMD64"))

    def test_linux_is_not_apple_silicon(self) -> None:
        self.assertFalse(is_apple_silicon(system="Linux", machine="x86_64"))


class IsMlxOnlyVariantTests(unittest.TestCase):
    def test_mflux_engine_marker(self) -> None:
        self.assertTrue(is_mlx_only_variant(_flux_dev_mflux()))

    def test_mlx_video_runtime_marker(self) -> None:
        self.assertTrue(is_mlx_only_variant(_ltx2_distilled_mlx()))

    def test_ltx2_mlx_engine_rows_are_apple_only(self) -> None:
        self.assertTrue(is_mlx_only_variant({
            "id": "dgrauet/ltx-2.5-mlx-q4",
            "runtime": "ltx-2-mlx (MLX native)",
        }))

    def test_explicit_mlx_only_flag(self) -> None:
        variant = {"id": "x", "name": "x", "mlxOnly": True}
        self.assertTrue(is_mlx_only_variant(variant))

    def test_diffusers_runtime_is_not_mlx_only(self) -> None:
        self.assertFalse(is_mlx_only_variant(_wan_diffusers()))

    def test_gguf_variant_is_not_mlx_only(self) -> None:
        self.assertFalse(is_mlx_only_variant(_flux_dev_gguf()))

    def test_engine_field_case_insensitive(self) -> None:
        variant = {"id": "x", "engine": "MFlux"}
        self.assertTrue(is_mlx_only_variant(variant))


class FilterMlxOnlyFamiliesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.flux_family = {
            "id": "flux-dev",
            "name": "FLUX.1 Dev",
            "variants": [_flux_dev_gguf(), _flux_dev_mflux()],
        }
        self.ltx_only_family = {
            "id": "ltx-2",
            "name": "LTX-2 (MLX)",
            "variants": [_ltx2_distilled_mlx()],
        }
        self.wan_family = {
            "id": "wan-2-1",
            "name": "Wan 2.1",
            "variants": [_wan_diffusers()],
        }

    def test_apple_silicon_passes_everything_through(self) -> None:
        families = [self.flux_family, self.ltx_only_family, self.wan_family]
        result = filter_mlx_only_families(families, on_apple_silicon=True)
        self.assertEqual(len(result), 3)
        self.assertEqual([f["id"] for f in result], ["flux-dev", "ltx-2", "wan-2-1"])

    def test_non_apple_drops_mlx_variants(self) -> None:
        families = [self.flux_family]
        result = filter_mlx_only_families(families, on_apple_silicon=False)
        self.assertEqual(len(result), 1)
        ids = [v["id"] for v in result[0]["variants"]]
        self.assertEqual(ids, ["black-forest-labs/FLUX.1-dev-gguf-q8"])

    def test_non_apple_drops_mlx_only_families(self) -> None:
        """A family whose only variant is MLX-only disappears entirely."""
        families = [self.flux_family, self.ltx_only_family, self.wan_family]
        result = filter_mlx_only_families(families, on_apple_silicon=False)
        ids = [f["id"] for f in result]
        self.assertEqual(ids, ["flux-dev", "wan-2-1"])

    def test_does_not_mutate_input(self) -> None:
        families = [self.flux_family]
        original_variant_count = len(families[0]["variants"])
        _ = filter_mlx_only_families(families, on_apple_silicon=False)
        self.assertEqual(len(families[0]["variants"]), original_variant_count)

    def test_empty_input_returns_empty(self) -> None:
        self.assertEqual(filter_mlx_only_families([], on_apple_silicon=True), [])
        self.assertEqual(filter_mlx_only_families([], on_apple_silicon=False), [])


class CudaOnlyVariantTests(unittest.TestCase):
    """Wan 2.2 TI2V-5B is hidden on Apple Silicon (MPS corrupts its output) and shown everywhere else."""

    def _families(self) -> list[dict[str, object]]:
        cuda = {"id": "wan-ti2v", "name": "Wan 2.2 TI2V 5B", "runtime": "diffusers WanPipeline", "cudaOnly": True}
        plain = {"id": "wan-21", "name": "Wan 2.1", "runtime": "diffusers WanPipeline"}
        return [{"id": "wan-2-2", "variants": [cuda]}, {"id": "wan-2-1", "variants": [plain]}]

    def test_a_mac_does_not_see_a_cuda_only_row_or_its_empty_family(self) -> None:
        shown = filter_mlx_only_families(self._families(), on_apple_silicon=True)
        self.assertEqual([f["id"] for f in shown], ["wan-2-1"])

    def test_other_computers_keep_it(self) -> None:
        shown = filter_mlx_only_families(self._families(), on_apple_silicon=False)
        self.assertEqual([f["id"] for f in shown], ["wan-2-2", "wan-2-1"])

    def test_the_live_catalog_marks_ti2v_cuda_only(self) -> None:
        from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES

        rows = {v["repo"]: v for f in VIDEO_MODEL_FAMILIES for v in f["variants"]}
        self.assertIs(rows["Wan-AI/Wan2.2-TI2V-5B-Diffusers"].get("cudaOnly"), True)
        self.assertNotIn("cudaOnly", rows["Wan-AI/Wan2.2-T2V-A14B-Diffusers"])

    def test_a_mac_is_not_offered_the_nunchaku_rows(self) -> None:
        # FU-490: a Nunchaku download has no bf16 transformer to fall back to, so on a Mac the row could only fail.
        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES

        def nunchaku_ids(families: list[dict[str, object]]) -> list[str]:
            return [v["id"] for f in families for v in f["variants"] if v.get("nunchakuRepo")]

        self.assertEqual(len(nunchaku_ids(IMAGE_MODEL_FAMILIES)), 2)
        self.assertEqual(nunchaku_ids(filter_mlx_only_families(IMAGE_MODEL_FAMILIES, on_apple_silicon=True)), [])
        self.assertEqual(len(nunchaku_ids(filter_mlx_only_families(IMAGE_MODEL_FAMILIES, on_apple_silicon=False))), 2)
        mac = {v["id"] for f in filter_mlx_only_families(IMAGE_MODEL_FAMILIES, on_apple_silicon=True) for v in f["variants"]}
        self.assertIn("black-forest-labs/FLUX.1-schnell", mac)
        self.assertIn("black-forest-labs/FLUX.1-dev", mac)

    def test_shared_download_siblings_name_only_rows_this_host_shows(self) -> None:
        # Seen on the Mac: FLUX.1 Schnell's "shares storage" siblings listed the hidden Nunchaku row.
        mac = {"id": "schnell-mflux", "engine": "mflux", "sharedRepoSiblings": 2, "sharedRepoSiblingIds": ["schnell", "schnell-nunchaku"]}
        plain = {"id": "schnell", "sharedRepoSiblings": 2, "sharedRepoSiblingIds": ["schnell-mflux", "schnell-nunchaku"]}
        cuda = {"id": "schnell-nunchaku", "cudaOnly": True, "sharedRepoSiblings": 2, "sharedRepoSiblingIds": ["schnell-mflux", "schnell"]}
        families = [{"id": "schnell", "variants": [mac, plain, cuda]}]
        shown = {v["id"]: v for v in filter_mlx_only_families(families, on_apple_silicon=True)[0]["variants"]}
        self.assertEqual((shown["schnell"]["sharedRepoSiblings"], shown["schnell"]["sharedRepoSiblingIds"]), (1, ["schnell-mflux"]))
        self.assertEqual(shown["schnell-mflux"]["sharedRepoSiblingIds"], ["schnell"])
        other = {v["id"]: v for v in filter_mlx_only_families(families, on_apple_silicon=False)[0]["variants"]}
        self.assertEqual(other["schnell"]["sharedRepoSiblingIds"], ["schnell-nunchaku"])
        self.assertEqual(plain["sharedRepoSiblingIds"], ["schnell-mflux", "schnell-nunchaku"])  # input left alone

    def test_a_mac_with_no_cuda_only_rows_gets_the_input_back_untouched(self) -> None:
        families = [{"id": "x", "variants": [_flux_dev_gguf()]}]
        self.assertIs(filter_mlx_only_families(families, on_apple_silicon=True), families)


if __name__ == "__main__":
    unittest.main()
