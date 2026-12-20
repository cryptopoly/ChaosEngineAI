"""The speech model fit label (B1413): a figure is called measured only where it is the memory the gate compares."""

from __future__ import annotations

import unittest

from backend_service.helpers.hardware_class import HardwareClass
from backend_service.helpers.voice_fit import voice_fit

CUDA_24 = HardwareClass(kind="cuda", bucket="cuda-24", label="NVIDIA, 24 GB", total_gb=24.0, usable_gb=22.0)
APPLE_64 = HardwareClass(kind="apple", bucket="apple-64", label="Apple Silicon, 64 GB", total_gb=64.0, usable_gb=48.0)


class VoiceFitLabelTests(unittest.TestCase):
    def test_a_card_figure_on_an_nvidia_machine_is_measured(self):
        fit = voice_fit(4.25, "NVIDIA RTX 4090 24 GB, Windows 11", True, CUDA_24)
        self.assertEqual(fit["basis"], "measured")
        self.assertEqual(fit["reason"], "Peak memory 4.2 GB while speaking")

    def test_a_process_memory_figure_on_an_nvidia_machine_is_an_estimate(self):
        fit = voice_fit(0.87, "Apple M4 Max, 64 GB, 2026-11-09", True, CUDA_24)
        self.assertEqual(fit["basis"], "estimated")
        self.assertIn("process memory, not GPU memory", fit["reason"])
        self.assertNotIn("Apple", fit["reason"])

    def test_a_mac_figure_on_a_mac_stays_measured(self):
        fit = voice_fit(0.87, "Apple M4 Max, 64 GB, 2026-11-09", True, APPLE_64)
        self.assertEqual(fit["basis"], "measured")


if __name__ == "__main__":
    unittest.main()
