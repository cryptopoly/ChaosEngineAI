"""Tests for Phase 2.0.5-B pre-flight memory gate.

The gate refuses chat generations when the host is already memory-starved
(low available RAM or high pressure). It must produce actionable refusals
without false-positive blocks during normal operation.
"""

import sys
import re
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

from backend_service.helpers.memory_gate import (
    gate_chat_generation,
    gate_image_generation,
    gate_video_generation,
    model_memory_gb,
)


class GateChatGenerationTests(unittest.TestCase):
    def test_passes_when_memory_is_healthy(self):
        result = gate_chat_generation(available_gb=12.0, pressure_percent=45.0)
        self.assertIsNone(result)

    def test_refuses_when_available_below_floor(self):
        result = gate_chat_generation(available_gb=0.4, pressure_percent=70.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["code"], "memory_gate_low_available")
        self.assertIn("0.4", result["message"])
        self.assertIn("free", result["message"])

    def test_refuses_when_pressure_exceeds_ceiling(self):
        # Ceiling raised to 98% in the post-launch tuning pass — only
        # near-OOM pressure trips the gate now since macOS routinely
        # sits at 90-97% during normal use thanks to compression.
        result = gate_chat_generation(available_gb=2.5, pressure_percent=99.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["code"], "memory_gate_high_pressure")
        self.assertIn("99", result["message"])

    def test_passes_at_high_macos_pressure_with_headroom(self):
        # 95% pressure with several GB free is normal macOS — must not
        # trip the gate. This is the regression fix from the user
        # report ("models that ran fine before now blocked at 97%").
        result = gate_chat_generation(available_gb=4.0, pressure_percent=95.0)
        self.assertIsNone(result)

    def test_low_available_takes_precedence_over_pressure(self):
        # When both signals trip, the low-available message is more
        # actionable (smaller numbers users intuitively grasp), so check it
        # wins the dispatch order.
        result = gate_chat_generation(available_gb=0.2, pressure_percent=99.0)
        self.assertEqual(result["code"], "memory_gate_low_available")

    def test_custom_thresholds_override_defaults(self):
        # A more permissive caller (e.g. a tiny test prompt) can lower the
        # floor without breaking the default policy for normal callers.
        result = gate_chat_generation(
            available_gb=0.5,
            pressure_percent=70.0,
            min_available_gb=0.25,
            max_pressure_percent=92.0,
        )
        self.assertIsNone(result)

    def test_boundary_at_floor_passes(self):
        # `>=` floor passes — only strictly-below trips the gate. Otherwise
        # a system stable at exactly the floor would be perpetually refused.
        result = gate_chat_generation(available_gb=1.0, pressure_percent=70.0)
        self.assertIsNone(result)


class GateImageGenerationTests(unittest.TestCase):
    def test_passes_when_memory_is_healthy(self):
        result = gate_image_generation(available_gb=12.0, pressure_percent=45.0)
        self.assertIsNone(result)

    def test_refuses_below_image_floor(self):
        # Image needs more headroom than chat — 3.5 GB is fine for chat
        # but should trip the image gate (default 4 GB floor).
        result = gate_image_generation(available_gb=3.5, pressure_percent=70.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["code"], "memory_gate_image_low_available")

    def test_refuses_when_image_pressure_high(self):
        result = gate_image_generation(available_gb=10.0, pressure_percent=96.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["code"], "memory_gate_image_high_pressure")


class GateImageModelSizeTests(unittest.TestCase):
    def test_refuses_a_model_larger_than_free_memory(self):
        # Qwen-Image (57 GB) on a 64 GB Mac: the OS kills the backend mid-load.
        result = gate_image_generation(
            available_gb=56.0, pressure_percent=30.0, model_gb=57.0, model_name="Qwen-Image",
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["code"], "memory_gate_image_model_too_large")
        self.assertIn("Qwen-Image", result["message"])
        self.assertIn("56.0", result["message"])

    def test_passes_a_model_that_fits(self):
        self.assertIsNone(gate_image_generation(
            available_gb=40.0, pressure_percent=30.0, model_gb=23.8, model_name="FLUX.1 Dev",
        ))

    def test_the_models_figure_is_asked_for_as_it_is(self):
        # Qwen-Image-2.1 peaks at 50 GB: a tenth on top would refuse a 64 GB Mac with 54 GB free, and no screen says 55.
        args = dict(pressure_percent=30.0, model_gb=50.0, model_name="Qwen-Image-2.1")
        self.assertIsNone(gate_image_generation(available_gb=54.0, **args))
        self.assertIsNotNone(gate_image_generation(available_gb=48.0, **args))

    def test_on_cuda_the_size_is_judged_against_free_gpu_memory_not_ram(self):
        # RTX 4090 (about 22 GB free) in a 128 GB workstation: FLUX.1 dev at 4096 x 4096 needs ~54 GB more.
        args = dict(
            pressure_percent=30.0, model_gb=23.8, model_name="FLUX.1 Dev",
            width=4096, height=4096, reference_pixels=1024 * 1024, footprint_gb=23.8,
        )
        by_ram = gate_image_generation(available_gb=120.0, **args)
        self.assertIsNone(by_ram)
        by_gpu = gate_image_generation(available_gb=120.0, size_available_gb=22.0, **args)
        self.assertIsNotNone(by_gpu)
        self.assertEqual(by_gpu["code"], "memory_gate_image_size_too_large")
        self.assertIn("GPU memory", by_gpu["message"])

    def test_on_cuda_a_size_that_fits_the_card_passes_even_when_ram_could_not_hold_it(self):
        result = gate_image_generation(
            available_gb=30.0, pressure_percent=30.0, model_gb=23.8, model_name="FLUX.1 Dev",
            width=2048, height=2048, reference_pixels=1024 * 1024, footprint_gb=23.8,
            size_available_gb=22.0,
        )
        self.assertIsNone(result)

    def test_no_size_means_no_size_check(self):
        self.assertIsNone(gate_image_generation(available_gb=8.0, pressure_percent=30.0))


class GateVideoGenerationTests(unittest.TestCase):
    def test_passes_when_memory_is_healthy(self):
        result = gate_video_generation(available_gb=18.0, pressure_percent=40.0)
        self.assertIsNone(result)

    def test_video_floor_strictest_of_three(self):
        # 5 GB available is fine for chat (1 GB) and image (4 GB) but
        # below the video floor (6 GB).
        result = gate_video_generation(available_gb=5.0, pressure_percent=70.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["code"], "memory_gate_video_low_available")

    def test_refuses_when_video_pressure_high(self):
        result = gate_video_generation(available_gb=20.0, pressure_percent=94.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["code"], "memory_gate_video_high_pressure")


class RunAnywayGateTests(unittest.TestCase):
    """The person's "Run anyway": it lifts the two estimates of what the run takes and nothing else."""

    GATES = ((gate_image_generation, "image"), (gate_video_generation, "video"))

    def gate(self, gate, available=30.0, pressure=40.0, **over):
        terms = {"model_gb": 37.0, "model_name": "Big", "width": 1024, "height": 1024, "reference_pixels": 1024 * 1024,
                 "total_gb": 48.0, "run_anyway": True, **over}
        return gate(available, pressure, **terms)

    def test_a_yes_lifts_the_models_and_the_sizes_estimate(self):
        for gate, kind in self.GATES:
            with self.subTest(kind):
                self.assertEqual(self.gate(gate, run_anyway=False)["code"], f"memory_gate_{kind}_model_too_large")
                self.assertIsNone(self.gate(gate))
                large = {"model_gb": 25.0, "width": 2048, "height": 2048}
                self.assertEqual(self.gate(gate, run_anyway=False, **large)["code"], f"memory_gate_{kind}_size_too_large")
                self.assertIsNone(self.gate(gate, **large))

    def test_a_yes_never_lifts_what_protects_the_computer(self):
        for gate, kind in self.GATES:
            with self.subTest(kind):
                self.assertEqual(self.gate(gate, available=3.0)["code"], f"memory_gate_{kind}_low_available")
                self.assertEqual(self.gate(gate, pressure=97.0)["code"], f"memory_gate_{kind}_high_pressure")

    def test_a_size_that_takes_more_than_all_the_memory_never_starts_unless_it_is_the_cards_own(self):
        huge = {"model_gb": 25.0, "width": 4096, "height": 4096}
        for gate, kind in self.GATES:
            with self.subTest(kind):
                refused = self.gate(gate, **huge)
                self.assertEqual(refused["code"], f"memory_gate_{kind}_size_too_large")
                self.assertRegex(refused["message"], r"48 GB in all\. Try \d+x\d+ or smaller\.$")
                self.assertEqual(self.gate(gate, run_anyway=False, size_available_gb=8.0, **huge)["code"], refused["code"])
                self.assertIsNone(self.gate(gate, size_available_gb=8.0, **huge))

    def test_a_model_larger_than_all_the_memory_never_starts_and_says_so(self):
        for gate, kind in self.GATES:
            for run_anyway in (True, False):
                with self.subTest(kind, run_anyway=run_anyway):
                    refused = self.gate(gate, model_gb=60.0, run_anyway=run_anyway)
                    self.assertEqual(refused["code"], f"memory_gate_{kind}_model_too_large")
                    self.assertRegex(refused["message"], "about 6[06] GB of free memory")
                    self.assertIn("48 GB in all", refused["message"])
                    self.assertNotIn("Close other apps", refused["message"])


if __name__ == "__main__":
    unittest.main()


class MacosReclaimableMemoryTests(unittest.TestCase):
    """psutil's "available" misses active file cache; the OS's own level does not."""

    def _run(self, *, platform: str, level: int | None = 87):
        from unittest import mock

        from backend_service.helpers import memory_gate

        with mock.patch("sys.platform", platform), \
                mock.patch.object(memory_gate, "_memorystatus_level", return_value=level):
            return memory_gate._macos_reclaimable_gb(64 * 1024 ** 3)

    def test_uses_the_os_level_on_macos(self):
        self.assertAlmostEqual(self._run(platform="darwin"), 64 * 0.87, places=3)

    def test_is_none_off_macos(self):
        self.assertIsNone(self._run(platform="linux"))

    def test_ignores_an_unreadable_level(self):
        self.assertIsNone(self._run(platform="darwin", level=None))
        self.assertIsNone(self._run(platform="darwin", level=0))

    @unittest.skipUnless(sys.platform == "darwin", "the level is macOS's own")
    def test_the_level_read_here_is_the_one_the_system_tool_prints(self):
        import subprocess

        from backend_service.helpers import memory_gate

        printed = subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, check=True)
        self.assertAlmostEqual(memory_gate._memorystatus_level(), int(printed.stdout), delta=5)

    def test_snapshot_never_reports_less_than_psutil(self):
        from unittest import mock

        from backend_service.helpers import memory_gate

        with mock.patch.object(memory_gate, "_macos_reclaimable_gb", return_value=10.0):
            available_gb, _ = memory_gate.snapshot_memory_signals()
        import psutil

        self.assertGreaterEqual(available_gb, round(psutil.virtual_memory().available / 1024 ** 3, 1) - 1.0)


class PressureSignalTests(unittest.TestCase):
    """Pressure comes from available memory; swap must not count as in use."""

    GB = 1024 ** 3

    def _signals(self, *, total_gb, available_gb, swap_used_gb, macos_level_gb=None):
        from types import SimpleNamespace
        from unittest import mock

        from backend_service.helpers import memory_gate

        vm = SimpleNamespace(total=int(total_gb * self.GB), available=int(available_gb * self.GB), used=0)
        swap = SimpleNamespace(used=int(swap_used_gb * self.GB), total=int(64 * self.GB))
        with mock.patch("psutil.virtual_memory", return_value=vm), \
                mock.patch("psutil.swap_memory", return_value=swap), \
                mock.patch.object(memory_gate, "_macos_reclaimable_gb", return_value=macos_level_gb), \
                mock.patch.object(memory_gate, "_worker_footprint_gb", return_value=0.0):  # not this test run's own
            return memory_gate.snapshot_memory_signals()

    def test_lingering_swap_does_not_raise_pressure(self):
        # Live reading from a 64 GB Mac whose OS rated pressure normal: the old
        # formula (used + compressed + swap) gave 100% once a 33 GB model loaded.
        available, pressure = self._signals(total_gb=64, available_gb=34.4, swap_used_gb=11.6)
        self.assertEqual(available, 34.4)
        self.assertAlmostEqual(pressure, 46.25, delta=0.1)

    def test_macos_level_raises_available_and_lowers_pressure(self):
        available, pressure = self._signals(
            total_gb=64, available_gb=34.4, swap_used_gb=11.6, macos_level_gb=64 * 0.85,
        )
        self.assertEqual(available, 54.4)
        self.assertAlmostEqual(pressure, 15.0, places=1)

    def test_a_large_loaded_model_still_lets_chat_through(self):
        # 33 GB model resident, 20 GB still available, 12 GB swap: proceed.
        available, pressure = self._signals(total_gb=64, available_gb=20.0, swap_used_gb=12.0)
        self.assertIsNone(gate_chat_generation(available, pressure))

    def test_nearly_out_of_memory_is_still_refused(self):
        available, pressure = self._signals(total_gb=64, available_gb=0.6, swap_used_gb=0)
        self.assertIsNotNone(gate_chat_generation(available, pressure))
        self.assertIsNotNone(gate_video_generation(available, pressure))

    def test_pressure_helper_bounds(self):
        from backend_service.helpers.memory_gate import pressure_percent_from_available

        self.assertEqual(pressure_percent_from_available(0, 5), 0.0)
        self.assertEqual(pressure_percent_from_available(64, 80), 0.0)
        self.assertEqual(pressure_percent_from_available(64, 0), 100.0)


class ModelMemoryTests(unittest.TestCase):
    def test_apple_silicon_prefers_the_mps_runtime_footprint(self):
        from backend_service.helpers.memory_gate import model_memory_gb

        row = {"sizeGb": 16.4, "runtimeFootprintGb": 14.0, "runtimeFootprintMpsGb": 23.0}
        self.assertEqual(model_memory_gb(row, apple_silicon=True), 23.0)
        self.assertEqual(model_memory_gb({"sizeGb": 6.9, "runtimeFootprintGb": 14.0}, apple_silicon=True), 14.0)
        self.assertEqual(model_memory_gb({"sizeGb": 10.0}, apple_silicon=True), 13.0)  # as the Models page says it

    def test_beside_a_card_the_files_pass_through_system_memory(self):
        """The row's peak is the card's there (14 GB on it, 7 GB of files): what system memory needs is the files."""
        from backend_service.helpers.memory_gate import model_memory_gb

        self.assertAlmostEqual(model_memory_gb({"sizeGb": 7.0, "runtimeFootprintGb": 14.0}, apple_silicon=False), 7.7)
        self.assertAlmostEqual(model_memory_gb({"sizeGb": 45.0, "runtimeFootprintGb": 39.0}, apple_silicon=False), 49.5)
        self.assertIsNone(model_memory_gb({}, apple_silicon=False))

    def test_a_row_can_declare_what_loading_really_needs(self):
        """Wan 2.2 TI2V-5B: 34 GB on disk (fp32 transformer), ~24 GB to load as bf16. The disk size refused a 64 GB PC."""
        from backend_service.helpers.memory_gate import model_memory_gb

        row = {"sizeGb": 34.2, "runtimeFootprintGb": 22.0, "loadMemoryGb": 24.0}
        self.assertEqual(model_memory_gb(row, apple_silicon=False), 24.0)
        self.assertEqual(model_memory_gb({**row, "runtimeFootprintMpsGb": 30.0}, apple_silicon=True), 30.0)  # the Mac keeps its own
        from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES

        ti2v = next(v for f in VIDEO_MODEL_FAMILIES for v in f["variants"] if v["repo"] == "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
        self.assertLess(model_memory_gb(ti2v, apple_silicon=False), 30.0)

    def test_without_a_card_the_gate_asks_for_the_catalogues_figure(self):
        """FLUX.1 Dev GGUF asked for 6.8 GB where the Models page said 31.1: a run at 20 GB free would have swapped."""
        from backend_service.catalog import IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES
        from backend_service.helpers import fit, hardware_class, render_need
        from backend_service.helpers.memory_gate import gate_image_generation, model_memory_gb

        pc = hardware_class.hardware_class({"platform": "linux", "arch": "x86_64", "totalMemoryGb": 48})
        with mock.patch("platform.system", return_value="Linux"), \
                mock.patch.object(hardware_class, "host_hardware_class", return_value=pc):
            for kind, families in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES)):
                for row in (v for f in families for v in f["variants"]):
                    shown = fit.variant_fit(row, kind, pc)["needGb"]
                    if shown is not None:
                        self.assertEqual(round(model_memory_gb(row), 1), shown, row["id"])
            dev = next(v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if v["id"] == "black-forest-labs/FLUX.1-dev-gguf-q4ks")
            self.assertEqual(model_memory_gb(dev), 31.1)
            refused = gate_image_generation(20.0, 40.0, **render_need.image_terms(dev, 1024, 1024))
            self.assertIsNone(gate_image_generation(36.0, 40.0, **render_need.image_terms(dev, 1024, 1024)))
        self.assertEqual(refused["code"], "memory_gate_image_model_too_large")

    def test_the_gate_asks_for_the_figure_the_screens_show(self):
        """FLUX.1 Dev Q8 on a 48 GB computer: the Studio said 37 GB and the gate wanted 41, a tenth more that nothing showed."""
        from backend_service.catalog import IMAGE_MODEL_FAMILIES
        from backend_service.helpers import fit, hardware_class, render_need
        from backend_service.helpers.memory_gate import gate_image_generation

        rows = [v for f in IMAGE_MODEL_FAMILIES for v in f["variants"]]
        pc = hardware_class.hardware_class({"platform": "linux", "arch": "x86_64", "totalMemoryGb": 48})
        mac = hardware_class.hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": 48})
        for host, system, machine, judged in (
            (pc, "Linux", "x86_64", rows),
            (mac, "Darwin", "arm64", [v for v in rows if v.get("runtimeFootprintMpsGb") or v.get("runtimeFootprintGb")]),
        ):
            with mock.patch("platform.system", return_value=system), mock.patch("platform.machine", return_value=machine), \
                    mock.patch.object(hardware_class, "host_hardware_class", return_value=host):
                for row in judged:
                    shown = fit.variant_fit(row, "image", host)["needGb"]
                    if shown is None or shown < 5:
                        continue
                    terms = render_need.image_terms(row, 1024, 1024)
                    with self.subTest(row=row["id"], host=host.kind):
                        self.assertIsNone(gate_image_generation(shown + 0.06, 40.0, **terms))
                        refused = gate_image_generation(shown - 0.06, 40.0, **terms)
                        asked = float(re.search(r"about (\d+) GB", refused["message"]).group(1))
                        self.assertAlmostEqual(asked, shown, delta=0.6)

    def test_video_model_too_large_is_refused(self):
        result = gate_video_generation(available_gb=30.0, pressure_percent=40.0, model_gb=48.0, model_name="LTX-2.3")
        self.assertEqual(result["code"], "memory_gate_video_model_too_large")
        self.assertIn("LTX-2.3", result["message"])
        self.assertIsNone(gate_video_generation(available_gb=50.0, pressure_percent=40.0, model_gb=48.0))


class WarmPipelineGateTests(unittest.TestCase):
    """A pipeline the backend already holds must not count against its own next request."""

    TOTAL = 31.0
    WAN = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

    def _signals(self, available):
        from backend_service.helpers.memory_gate import pressure_percent_from_available

        return available, pressure_percent_from_available(self.TOTAL, available)

    def _video(self, loaded, requested, model_gb, loaded_gb, available=2.6, rss=25.0):
        from backend_service.helpers.memory_gate import adjust_for_resident

        available, pressure = self._signals(available)
        adj = adjust_for_resident(
            available, pressure, loaded=loaded, requested=requested,
            loaded_estimate_gb=loaded_gb, total_gb=self.TOTAL, rss_gb=rss,
            vram_free_gb=None, vram_reserved_gb=0.0,
        )
        return gate_video_generation(
            adj["available_gb"], adj["pressure_percent"],
            model_gb=None if adj["reuse"] else model_gb, model_name="Wan", reuse_resident=adj["reuse"],
        )

    def test_warm_same_model_is_allowed(self):
        # 2.6 GB free with the 25 GB pipeline resident was refused before.
        self.assertIsNone(self._video(self.WAN, self.WAN, 22.0, 22.0))

    def test_cold_with_little_free_memory_is_still_refused(self):
        refusal = self._video(None, self.WAN, 22.0, None)
        self.assertEqual(refusal["code"], "memory_gate_video_model_too_large")

    def test_warm_different_model_that_fits_after_unload_is_allowed(self):
        self.assertIsNone(self._video(self.WAN, "other/repo", 20.0, 22.0))

    def test_warm_different_model_too_big_even_after_unload_is_refused(self):
        refusal = self._video(self.WAN, "other/huge", 60.0, 22.0)
        self.assertEqual(refusal["code"], "memory_gate_video_model_too_large")

    def test_reclaim_is_capped_by_what_the_process_holds(self):
        from backend_service.helpers.memory_gate import adjust_for_resident

        adj = adjust_for_resident(
            2.6, 91.6, loaded="a", requested="b", loaded_estimate_gb=40.0,
            total_gb=31.0, rss_gb=3.0, vram_free_gb=None, vram_reserved_gb=0.0,
        )
        self.assertAlmostEqual(adj["available_gb"], 5.6)

    def test_vram_reserved_by_the_resident_pipeline_is_added_on_swap_only(self):
        from backend_service.helpers.memory_gate import adjust_for_resident

        kw = dict(loaded_estimate_gb=10.0, total_gb=64.0, rss_gb=10.0, vram_free_gb=4.0, vram_reserved_gb=18.0)
        swap = adjust_for_resident(30.0, 50.0, loaded="a", requested="b", **kw)
        reuse = adjust_for_resident(30.0, 50.0, loaded="a", requested="a", **kw)
        self.assertEqual(swap["size_available_gb"], 22.0)
        self.assertEqual(reuse["size_available_gb"], 4.0)

    def test_image_warm_same_model_allowed_and_too_big_refused(self):
        from backend_service.helpers.memory_gate import adjust_for_resident

        available, pressure = self._signals(2.6)
        adj = adjust_for_resident(
            available, pressure, loaded="img/a", requested="img/a", loaded_estimate_gb=12.0,
            total_gb=self.TOTAL, rss_gb=14.0,
        )
        self.assertIsNone(gate_image_generation(
            adj["available_gb"], adj["pressure_percent"], model_gb=None, reuse_resident=adj["reuse"]))
        swap = adjust_for_resident(
            available, pressure, loaded="img/a", requested="img/b", loaded_estimate_gb=12.0,
            total_gb=self.TOTAL, rss_gb=14.0,
        )
        self.assertIsNone(gate_image_generation(swap["available_gb"], swap["pressure_percent"], model_gb=10.0))
        refusal = gate_image_generation(swap["available_gb"], swap["pressure_percent"], model_gb=40.0)
        self.assertEqual(refusal["code"], "memory_gate_image_model_too_large")


class ResidentCreditOnReuseTests(unittest.TestCase):
    """Reusing the resident pipeline must not read its own memory as host pressure."""

    TOTAL = 63.9

    def _reuse(self, available, rss, estimate, **gate):
        from backend_service.helpers.memory_gate import (
            adjust_for_resident, pressure_percent_from_available,
        )

        adj = adjust_for_resident(
            available, pressure_percent_from_available(self.TOTAL, available),
            loaded="Lightricks/LTX-2.3", requested="Lightricks/LTX-2.3",
            loaded_estimate_gb=estimate, total_gb=self.TOTAL, rss_gb=rss,
        )
        self.assertTrue(adj["reuse"])
        return adj, gate_video_generation(
            adj["available_gb"], adj["pressure_percent"], model_gb=None, reuse_resident=True, **gate)

    def test_installed_app_case_is_allowed_on_reuse(self):
        # 98.4% pressure, 1.0 GB free, 45 GB resident, 63.9 GB total.
        adj, refusal = self._reuse(1.0, 45.0, 48.0)
        self.assertIsNone(refusal)
        self.assertAlmostEqual(adj["available_gb"], 46.0)
        self.assertLess(adj["pressure_percent"], 30.0)

    def test_credit_is_capped_by_catalog_footprint_and_rss(self):
        adj, _ = self._reuse(1.0, 45.0, 20.0)
        self.assertAlmostEqual(adj["available_gb"], 21.0)
        adj, _ = self._reuse(1.0, 3.0, 48.0)
        self.assertAlmostEqual(adj["available_gb"], 4.0)

    def test_other_processes_eating_ram_still_refuse(self):
        # ~94% pressure with a small resident share: 4 GB free + 1 GB credit is below the video floor.
        _, refusal = self._reuse(4.0, 1.0, 48.0)
        self.assertEqual(refusal["code"], "memory_gate_video_low_available")
        # Free RAM minus the credit truly short for a chat-sized floor.
        _, refusal = self._reuse(0.2, 0.5, 48.0)
        self.assertEqual(refusal["code"], "memory_gate_video_low_available")

    def test_too_big_model_is_still_refused(self):
        adj, _ = self._reuse(1.0, 45.0, 48.0)
        refusal = gate_video_generation(adj["available_gb"], adj["pressure_percent"], model_gb=120.0)
        self.assertEqual(refusal["code"], "memory_gate_video_model_too_large")

    def test_image_gate_reuse_with_credit(self):
        from backend_service.helpers.memory_gate import adjust_for_resident, pressure_percent_from_available

        kw = dict(loaded="i/a", requested="i/a", loaded_estimate_gb=20.0, total_gb=self.TOTAL)
        adj = adjust_for_resident(1.0, pressure_percent_from_available(self.TOTAL, 1.0), rss_gb=22.0, **kw)
        self.assertIsNone(gate_image_generation(
            adj["available_gb"], adj["pressure_percent"], model_gb=None, reuse_resident=True))
        adj = adjust_for_resident(1.0, pressure_percent_from_available(self.TOTAL, 1.0), rss_gb=0.5, **kw)
        refusal = gate_image_generation(
            adj["available_gb"], adj["pressure_percent"], model_gb=None, reuse_resident=True)
        self.assertEqual(refusal["code"], "memory_gate_image_low_available")


class _Asked(Exception):
    def __init__(self, config):
        super().__init__("asked")
        self.config = config


class WhatIsLoadedTests(unittest.TestCase):
    """Two builds of one repository are two models to the memory gate: a GGUF file in memory does not make the full
    weights "nothing to load". The engines and the catalogue are the real ones; nothing is loaded."""

    FLUX = "black-forest-labs/FLUX.1-dev"
    WAN = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
    LTX = "Lightricks/LTX-2.5-Diffusers"
    QWEN = "Qwen/Qwen-Image-2.1"

    @classmethod
    def setUpClass(cls):
        import backend_service.app  # noqa: F401 - the route modules can only be imported after it
        from backend_service.catalog import IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES

        cls.rows = {kind: {row["id"]: row for family in families for row in family["variants"]}
                    for kind, families in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES))}

    def _request(self, kind, model, **fields):
        from backend_service.models import ImageGenerationRequest, VideoGenerationRequest

        return (ImageGenerationRequest if kind == "image" else VideoGenerationRequest)(modelId=model, prompt="p", **fields)

    def _config(self, kind, row, body):
        """The settings the engine is really given for this row and request."""
        from backend_service import media_artifacts

        runtime = mock.Mock()
        runtime.generate.side_effect = lambda config: (_ for _ in ()).throw(_Asked(config))
        make = media_artifacts._generate_image_artifacts if kind == "image" else media_artifacts._generate_video_artifact
        with mock.patch.object(media_artifacts, "_require_engine"), self.assertRaises(_Asked) as asked:
            make(body, row, runtime)
        return asked.exception.config

    def _holding(self, kind, row, body):
        """The runtime after a run of this row: what its engine remembers of it."""
        from backend_service.image_runtime import ImageRuntimeManager
        from backend_service.video_runtime import VideoRuntimeManager

        runtime = ImageRuntimeManager() if kind == "image" else VideoRuntimeManager()
        engine = runtime._diffusers if kind == "image" else runtime._engine
        engine._pipeline, engine._loaded_repo = object(), row["repo"]
        engine._loaded_variant_key = engine._compute_variant_key(self._config(kind, row, body))
        return runtime

    def _asked(self, kind, runtime, row, body, free_gb=200.0, worker=None):
        """What the gate of the route is asked: ``model_gb`` is None when the model counts as loaded already."""
        from backend_service.helpers import memory_gate
        from backend_service.routes import images as images_route, video as video_route

        refusal = {"code": "asked", "message": "Asked.", "say": {}}
        request = mock.MagicMock()
        state = request.app.state.chaosengine
        state.image_runtime = state.video_runtime = runtime
        gate = f"gate_{kind}_generation"
        with mock.patch.object(memory_gate, gate, return_value=refusal) as asked, \
                mock.patch.object(memory_gate, "snapshot_memory_signals", return_value=(free_gb, 20.0)), \
                mock.patch.object(memory_gate, "process_rss_gb", return_value=30.0), \
                mock.patch.object(memory_gate, "cuda_free_vram_gb", return_value=None), \
                mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(total=256 * 1024 ** 3)), \
                mock.patch("backend_service.image_runtime.mflux_engine._WORKER", worker), \
                mock.patch("backend_service.image_runtime.mflux_engine._WARM_REPO", worker and self.QWEN), \
                mock.patch("backend_service.helpers.chat_room.make_room", return_value=False), \
                mock.patch.object(images_route, "_nunchaku_generation_block", return_value=None), \
                mock.patch.object(images_route, "_unload_idle_video_runtime_for_image"), \
                self.assertRaises(HTTPException):
            if kind == "image":
                images_route._generate_image_locked(request, body)
            else:
                video_route._video_memory_gate(request, row, "video generation", body)
        state.add_log.assert_called()
        self.assertFalse([c.args for c in state.add_log.call_args_list if "skipped" in c.args[-1]])
        return asked.call_args

    def test_another_build_of_the_loaded_repository_is_loaded_anew(self):
        q4, q8, lora = f"{self.FLUX}-gguf-q4ks", f"{self.FLUX}-gguf-q8", f"{self.FLUX}-turbo-alpha"
        wan_q4, causvid = "city96/Wan2.1-T2V-14B-gguf-q4km", f"{self.WAN}-causvid"
        for kind, held, asked in (
            ("image", q4, self.FLUX), ("image", self.FLUX, q4), ("image", q4, q8), ("image", self.FLUX, lora),
            ("image", self.FLUX, f"{self.FLUX}-nunchaku-int4"), ("image", self.FLUX, f"{self.FLUX}-mflux"),
            ("video", wan_q4, self.WAN), ("video", self.WAN, causvid), ("video", f"{self.LTX}~nf4", self.LTX),
        ):
            rows = self.rows[kind]
            self.assertEqual(rows[held]["repo"], rows[asked]["repo"])
            runtime = self._holding(kind, rows[held], self._request(kind, held))
            with self.subTest(held=held, asked=asked):
                self.assertEqual(self._asked(kind, runtime, rows[asked], self._request(kind, asked)).kwargs["model_gb"],
                                 model_memory_gb(rows[asked]))
            with self.subTest(held=held, asked="the same"):
                self.assertIsNone(self._asked(kind, runtime, rows[held], self._request(kind, held)).kwargs["model_gb"])

    def test_the_memory_given_back_is_that_of_the_build_that_is_loaded(self):
        """At most what its own row takes, not what the first row of the repository takes."""
        q4 = self.rows["image"][f"{self.FLUX}-gguf-q4ks"]
        other = self.rows["image"]["stabilityai/stable-diffusion-xl-base-1.0"]
        runtime = self._holding("image", q4, self._request("image", q4["id"], previewVae=True))
        with mock.patch("backend_service.helpers.memory_gate.model_memory_gb", side_effect=lambda row: 7.0 if row is q4 else 25.0):
            call = self._asked("image", runtime, other, self._request("image", other["id"]), free_gb=10.0)
        self.assertEqual(call.args[0], 17.0)

    def test_the_warm_mlx_engine_is_asked_what_it_holds(self):
        full, eight = (self.rows["image"][f"{self.QWEN}-mflux{tail}"] for tail in ("", "-q8"))
        self.assertEqual((full["repo"], full.get("mfluxQuantize"), eight["repo"], eight["mfluxQuantize"]), (self.QWEN, None, self.QWEN, 8))
        from backend_service.image_runtime import ImageRuntimeManager

        def worker(bits, model="qwen-image-2.1"):
            return mock.Mock(running=lambda: True, status=lambda: {"loaded": {"model": model, "quantize": bits}, "footprint_gb": 20.0})

        for held, bits in ((full, None), (eight, 8)):
            for asked in (full, eight):
                with self.subTest(held=held["id"], asked=asked["id"]):
                    call = self._asked("image", ImageRuntimeManager(), asked, self._request("image", asked["id"]), free_gb=50.0, worker=worker(bits))
                    self.assertEqual(call.kwargs["model_gb"], None if held is asked else model_memory_gb(asked))
                    # Its process gives its memory back before the other build loads; this one holds none of it.
                    if held is not asked:
                        self.assertEqual(call.args[0], 70.0)

        # A cancelled picture of another model leaves that one in the engine, or none: this one has to be loaded again.
        for model in ("flux3-image-klein", None):
            call = self._asked("image", ImageRuntimeManager(), full, self._request("image", full["id"]), free_gb=50.0, worker=worker(None, model))
            self.assertEqual((call.kwargs["model_gb"], call.args[0]), (model_memory_gb(full), 70.0), model)

    def test_the_build_is_named_as_the_engine_itself_names_it(self):
        """Every catalogue row on the diffusers engines, with each switch of a request that changes what is loaded."""
        from backend_service.helpers import resident_pipeline
        from backend_service.image_runtime import DiffusersTextToImageEngine
        from backend_service.video_runtime import DiffusersVideoEngine

        switches = {"image": ({}, {"previewVae": True}, {"fp8LayerwiseCasting": True}),
                    "video": ({}, {"previewVae": True}, {"useNf4": True}, {"startImagePath": "/a.png"},
                              {"startImagePath": "/a.png", "endImagePath": "/b.png"})}
        for kind, engine, key in (("image", DiffusersTextToImageEngine(), resident_pipeline.picture_key),
                                  ("video", DiffusersVideoEngine(), resident_pipeline.clip_key)):
            for model, row in self.rows[kind].items():
                if row.get("engine") in ("mflux", "sdcpp") or model.startswith("dgrauet/"):
                    continue
                for fields in switches[kind]:
                    body = self._request(kind, model, **fields)
                    self.assertEqual(key(row, body), engine._compute_variant_key(self._config(kind, row, body)), (model, fields))

    def test_a_warm_ltx_clip_model_is_reused_whatever_the_request_switches(self):
        row = self.rows["video"]["dgrauet/ltx-2.5-mlx-q4"]
        runtime = SimpleNamespace(capabilities=lambda: {"loadedModelRepo": row["repo"]}, _engine=SimpleNamespace(_loaded_variant_key=None))
        for fields in ({}, {"startImagePath": "/a.png"}, {"previewVae": True, "useNf4": True}):
            self.assertIsNone(self._asked("video", runtime, row, self._request("video", row["id"], **fields)).kwargs["model_gb"])


class WorkerFootprintTests(unittest.TestCase):
    """The macOS level does not move when an MLX worker loads, so what workers hold comes off it."""

    def _available(self, *, psutil_gb, level_gb, workers_gb):
        from unittest import mock

        from backend_service.helpers import memory_gate

        with mock.patch.object(memory_gate, "_macos_reclaimable_gb", return_value=level_gb), \
                mock.patch.object(memory_gate, "_worker_footprint_gb", return_value=workers_gb):
            return memory_gate.available_memory_gb(64 * 1024 ** 3, int(psutil_gb * 1024 ** 3))

    def test_a_loaded_worker_is_not_counted_as_free(self):
        self.assertAlmostEqual(self._available(psutil_gb=27.2, level_gb=54.4, workers_gb=18.8), 35.6)

    def test_never_below_what_psutil_reports(self):
        self.assertAlmostEqual(self._available(psutil_gb=27.2, level_gb=30.0, workers_gb=18.8), 27.2)


class ReadingCostTests(unittest.TestCase):
    """PF-6: a time estimate takes many memory readings, and each one started ``sysctl`` and asked every process on the
    machine for its parent (23 readings, 1.7 s of CPU). A reading is taken anew each time, so it has to be cheap."""

    def test_a_reading_starts_no_program_and_walks_no_process_list(self):
        from unittest import mock

        import psutil

        from backend_service.helpers import memory_gate

        walk = mock.Mock(side_effect=AssertionError("walked every process"))
        with mock.patch("subprocess.Popen", side_effect=AssertionError("started a program")), \
                mock.patch.object(psutil.Process, "children", walk):
            available_gb, _ = memory_gate.snapshot_memory_signals()
        self.assertGreater(available_gb, 0)
        walk.assert_not_called()

    def test_a_second_reading_sees_what_changed_since_the_first(self):
        from types import SimpleNamespace
        from unittest import mock

        from backend_service.helpers import memory_gate

        readings = [SimpleNamespace(total=64 * 1024 ** 3, available=gb * 1024 ** 3) for gb in (30, 12)]
        with mock.patch("psutil.virtual_memory", side_effect=readings), \
                mock.patch.object(memory_gate, "_macos_reclaimable_gb", return_value=None):
            self.assertEqual([memory_gate.snapshot_memory_signals()[0] for _ in readings], [30.0, 12.0])


class ChildPidsTests(unittest.TestCase):
    """A worker missed here would be counted as free memory, so the kernel's answer must be psutil's."""

    def _family(self) -> int:
        """A child that has a child of its own; returns the child's pid."""
        import subprocess

        # The grandchild says when it runs: a virtual environment's Python on Windows is two processes, the second a moment later.
        script = ("import subprocess, sys; p = subprocess.Popen([sys.executable, '-c',"
                  "'import sys; print(\\'runs\\', flush=True); sys.stdin.read()'],"
                  "stdin=subprocess.PIPE); print(p.pid, flush=True); sys.stdin.read()")
        child = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

        def end() -> None:
            child.stdin.close()  # ends the child, whose own child then loses its input and ends too
            child.wait()
            child.stdout.close()

        self.addCleanup(end)
        said = {child.stdout.readline().strip(), child.stdout.readline().strip()}
        self.grandchild = int((said - {"runs"}).pop())
        return child.pid

    def test_finds_children_and_their_children_as_psutil_does(self):
        import os

        import psutil

        from backend_service.helpers.memory_gate import child_pids

        child = self._family()
        self.assertLessEqual({child, self.grandchild}, set(child_pids(os.getpid())))
        self.assertEqual(sorted(child_pids(child)), sorted(p.pid for p in psutil.Process(child).children(recursive=True)))

    def test_the_direct_children_come_without_their_own(self):
        import os
        from unittest import mock

        import psutil

        from backend_service.helpers import memory_gate

        child = self._family()
        for kernel_call in ("works", "fails"):
            with self.subTest(kernel_call), \
                    mock.patch.object(memory_gate, "_macos_direct_children",
                                      memory_gate._macos_direct_children if kernel_call == "works" else mock.Mock(side_effect=OSError)):
                found = memory_gate.direct_child_pids(os.getpid())
                self.assertIn(child, found)
                self.assertNotIn(self.grandchild, found)
                self.assertEqual(memory_gate.direct_child_pids(child), [p.pid for p in psutil.Process(child).children()])

    @unittest.skipUnless(sys.platform == "darwin", "macOS's own call")
    def test_a_status_poll_walks_no_process_list(self):
        from unittest import mock

        import psutil

        from backend_service.inference import RuntimeController

        child = self._family()
        controller = RuntimeController()
        controller.engine = mock.Mock(worker=None, process_pid=lambda: child, **{"process.poll.return_value": None})
        with mock.patch.object(psutil.Process, "children", side_effect=AssertionError("walked every process")) as walk:
            controller.prune_stale_backend_children(grace_seconds=0.0)
            self.assertGreater(controller._engine_resident_bytes(controller.engine), 0)
        walk.assert_not_called()

    @unittest.skipUnless(sys.platform == "darwin", "macOS's own call")
    def test_the_kernel_call_answers_by_itself(self):
        from backend_service.helpers.memory_gate import _macos_direct_children

        child = self._family()
        self.assertEqual(_macos_direct_children(child), [self.grandchild])
        self.assertEqual(_macos_direct_children(self.grandchild), [])

    def test_psutil_answers_when_the_kernel_call_fails(self):
        import os
        from unittest import mock

        from backend_service.helpers import memory_gate

        child = self._family()
        with mock.patch.object(memory_gate, "_macos_direct_children", side_effect=OSError):
            self.assertLessEqual({child, self.grandchild}, set(memory_gate.child_pids(os.getpid())))
