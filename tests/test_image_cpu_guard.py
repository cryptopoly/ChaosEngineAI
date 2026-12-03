"""A CPU image load that cannot fit in RAM is refused with a clear message instead of OOM-killing the backend."""
import tempfile
import unittest
from pathlib import Path

from backend_service.image_runtime.device import cpu_load_refusal, snapshot_weights_gb


class CpuLoadGuardTests(unittest.TestCase):
    def test_fits_in_ram_is_allowed(self) -> None:
        self.assertIsNone(cpu_load_refusal(weights_gb=4, available_gb=16, nvidia_present=False))

    def test_too_big_is_refused_with_numbers(self) -> None:
        message = cpu_load_refusal(weights_gb=30, available_gb=25, nvidia_present=False)
        self.assertIsNotNone(message)
        self.assertIn("60.0 GB", message)
        self.assertIn("25.0 GB", message)
        self.assertIn("quantised", message)

    def test_nvidia_without_cuda_points_at_the_gpu_runtime(self) -> None:
        message = cpu_load_refusal(weights_gb=30, available_gb=25, nvidia_present=True)
        self.assertIn("GPU runtime", message)

    def test_snapshot_size_counts_weight_files_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.safetensors").write_bytes(b"x" * 1024)
            (root / "readme.md").write_bytes(b"x" * 4096)
            self.assertAlmostEqual(snapshot_weights_gb(root), 1024 / (1024 ** 3))


if __name__ == "__main__":
    unittest.main()
