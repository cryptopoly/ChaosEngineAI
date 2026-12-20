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


class GpuRowNameTests(unittest.TestCase):
    def test_the_gpu_suffix_stays_only_where_the_mac_twin_is_shown(self):
        # B0350: a PC folds the Mac twins away, so its text names "Qwen3-TTS 0.6B Base", as the screens do.
        from backend_service.catalog.voice_models import gpu_row_name

        self.assertEqual(gpu_row_name("Qwen3-TTS 0.6B Base (GPU)", "win32"), "Qwen3-TTS 0.6B Base")
        self.assertEqual(gpu_row_name("VoxCPM2 (GPU)", "linux"), "VoxCPM2")
        self.assertEqual(gpu_row_name("VoxCPM2 (GPU)", "darwin"), "VoxCPM2 (GPU)")
        self.assertEqual(gpu_row_name("Orpheus 3B (GGUF)", "win32"), "Orpheus 3B (GGUF)")


if __name__ == "__main__":
    unittest.main()
