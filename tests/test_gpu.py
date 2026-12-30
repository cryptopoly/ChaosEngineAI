import subprocess
import sys
import unittest
from unittest.mock import patch, MagicMock

from backend_service.helpers import gpu as gpu_module
from backend_service.helpers.gpu import (
    GPUMonitor,
    get_device_vram_total_gb,
    get_gpu_metrics,
    gpu_status_snapshot,
    nvidia_driver_needs_restart,
    nvidia_gpu_present,
    reset_torch_status_cache,
    reset_vram_total_cache,
)


_EXPECTED_KEYS = {"gpu_name", "vram_total_gb", "vram_used_gb", "utilization_pct", "temperature_c", "power_w"}


class GPUMonitorSnapshotTests(unittest.TestCase):
    def test_snapshot_returns_expected_keys(self):
        monitor = GPUMonitor()
        snapshot = monitor.snapshot()
        self.assertIsInstance(snapshot, dict)
        for key in _EXPECTED_KEYS:
            self.assertIn(key, snapshot)

    def test_snapshot_gpu_name_is_string(self):
        monitor = GPUMonitor()
        snapshot = monitor.snapshot()
        self.assertIsInstance(snapshot["gpu_name"], str)

    def test_snapshot_vram_values_are_numeric_or_none(self):
        # ``None`` is a valid response when neither torch.cuda nor
        # nvidia-smi can answer — we deliberately don't fall back to
        # system RAM via psutil any more (would mislead the safety
        # estimator). Numeric otherwise.
        monitor = GPUMonitor()
        snapshot = monitor.snapshot()
        self.assertIsInstance(snapshot["vram_total_gb"], (int, float, type(None)))
        self.assertIsInstance(snapshot["vram_used_gb"], (int, float, type(None)))


class GPUMonitorNvidiaTests(unittest.TestCase):
    @patch("backend_service.helpers.gpu.subprocess.check_output")
    @patch.object(GPUMonitor, "_snapshot_torch_cuda", return_value=None)
    def test_nvidia_smi_parsing(self, _mock_torch_path, mock_check_output):
        # Match what ``nvidia-smi --query-gpu=name --format=csv,noheader``
        # actually emits for a consumer card — the marketing name keeps
        # the "GeForce" prefix. Live-confirmed against an RTX 4090 over
        # WSL2 GPU passthrough on 2026-05-18. The parser is intentionally
        # pass-through so the surface matches user expectations on the
        # Diagnostics tab.
        #
        # ``_snapshot_torch_cuda`` is also patched to None so the parser
        # always falls through to the nvidia-smi codepath we want to
        # exercise — otherwise on a CUDA host (WSL passthrough, native
        # Linux + RTX, etc.) torch.cuda short-circuits before
        # ``subprocess.check_output`` is ever called, and the mock
        # ``8192`` MB stays unused.
        mock_check_output.return_value = (
            "NVIDIA GeForce RTX 4090, 24576, 8192, 45, 62, 280.5"
        )
        monitor = GPUMonitor()
        monitor._system = "Linux"  # Force NVIDIA path
        snapshot = monitor._snapshot_nvidia()

        self.assertEqual(snapshot["gpu_name"], "NVIDIA GeForce RTX 4090")
        self.assertAlmostEqual(snapshot["vram_total_gb"], 24.0, places=0)
        self.assertAlmostEqual(snapshot["vram_used_gb"], 8.0, places=0)
        self.assertEqual(snapshot["utilization_pct"], 45.0)
        self.assertEqual(snapshot["temperature_c"], 62.0)
        self.assertAlmostEqual(snapshot["power_w"], 280.5)

    @patch("backend_service.helpers.gpu.subprocess.check_output")
    def test_nvidia_smi_not_found_falls_back(self, mock_check_output):
        mock_check_output.side_effect = FileNotFoundError("nvidia-smi not found")
        monitor = GPUMonitor()
        monitor._system = "Linux"
        snapshot = monitor._snapshot_nvidia()
        # Should still return a valid dict with all keys
        for key in _EXPECTED_KEYS:
            self.assertIn(key, snapshot)

    @patch("backend_service.helpers.gpu.subprocess.check_output")
    def test_nvidia_smi_answers_first_and_the_torch_probe_is_skipped(self, mock_check_output):
        # RTX 4090 run: the torch probe spawns a Python child importing torch (~2.6 s on
        # Windows) and loses utilisation/temperature/power, so it must only be a fallback.
        mock_check_output.return_value = "NVIDIA GeForce RTX 4090, 24576, 2048, 7, 41, 35.2"
        monitor = GPUMonitor()
        monitor._system = "Windows"
        with patch.object(GPUMonitor, "_snapshot_torch_cuda") as torch_probe:
            snapshot = monitor._snapshot_nvidia()
        torch_probe.assert_not_called()
        self.assertEqual(snapshot["utilization_pct"], 7.0)
        self.assertEqual(snapshot["temperature_c"], 41.0)

    @patch("backend_service.helpers.gpu.subprocess.check_output")
    def test_torch_probe_is_the_fallback_when_nvidia_smi_is_missing(self, mock_check_output):
        mock_check_output.side_effect = FileNotFoundError("nvidia-smi not found")
        monitor = GPUMonitor()
        monitor._system = "Windows"
        fallback = {"gpu_name": "NVIDIA GeForce RTX 4090", "vram_total_gb": 24.0, "vram_used_gb": 1.0,
                    "utilization_pct": None, "temperature_c": None, "power_w": None}
        with patch.object(GPUMonitor, "_snapshot_torch_cuda", return_value=fallback) as torch_probe:
            snapshot = monitor._snapshot_nvidia()
        torch_probe.assert_called_once()
        self.assertEqual(snapshot, fallback)

    @patch("backend_service.helpers.gpu.subprocess.check_output")
    def test_nvidia_smi_malformed_output(self, mock_check_output):
        mock_check_output.return_value = "garbage output"
        monitor = GPUMonitor()
        monitor._system = "Linux"
        snapshot = monitor._snapshot_nvidia()
        # Should fall back gracefully
        for key in _EXPECTED_KEYS:
            self.assertIn(key, snapshot)


class GPUMonitorMacOSTests(unittest.TestCase):
    @patch("backend_service.helpers.gpu.subprocess.check_output")
    def test_macos_snapshot_with_sysctl(self, mock_check_output):
        def side_effect(cmd, **kwargs):
            if "machdep.cpu.brand_string" in cmd:
                return "Apple M2 Ultra"
            if "hw.memsize" in cmd:
                return str(48 * 1024**3)  # 48 GB
            return ""

        mock_check_output.side_effect = side_effect
        monitor = GPUMonitor()
        monitor._system = "Darwin"

        # Patch psutil import inside the method
        with patch.dict("sys.modules", {"psutil": MagicMock()}):
            import sys
            mock_psutil = sys.modules["psutil"]
            mock_mem = MagicMock()
            mock_mem.used = 16 * 1024**3
            mock_mem.total = 48 * 1024**3
            mock_psutil.virtual_memory.return_value = mock_mem

            snapshot = monitor._snapshot_macos()

        self.assertEqual(snapshot["gpu_name"], "Apple M2 Ultra")
        self.assertAlmostEqual(snapshot["vram_total_gb"], 48.0, places=0)

    @patch("backend_service.helpers.gpu.subprocess.check_output")
    def test_macos_sysctl_failure_graceful(self, mock_check_output):
        mock_check_output.side_effect = Exception("sysctl failed")
        monitor = GPUMonitor()
        monitor._system = "Darwin"
        snapshot = monitor._snapshot_macos()
        # Should still return a dict with defaults
        self.assertIn("gpu_name", snapshot)
        self.assertEqual(snapshot["gpu_name"], "Apple Silicon")


class GetGPUMetricsTests(unittest.TestCase):
    def test_returns_dict_with_expected_keys(self):
        metrics = get_gpu_metrics()
        self.assertIsInstance(metrics, dict)
        for key in _EXPECTED_KEYS:
            self.assertIn(key, metrics)


class CachedVramTotalTests(unittest.TestCase):
    """The cache is what keeps the video runtime probe under 15s on Windows."""

    def setUp(self):
        reset_vram_total_cache()

    def tearDown(self):
        reset_vram_total_cache()

    def test_caches_value_after_first_call(self):
        with patch.object(gpu_module._monitor, "snapshot") as mock_snapshot:
            mock_snapshot.return_value = {"vram_total_gb": 24.0}
            first = get_device_vram_total_gb()
            second = get_device_vram_total_gb()
            third = get_device_vram_total_gb()
        self.assertEqual(first, 24.0)
        self.assertEqual(second, 24.0)
        self.assertEqual(third, 24.0)
        # Snapshot must only be called ONCE — that's the whole point of the
        # cache. If this fails the Windows probe regression is back.
        mock_snapshot.assert_called_once()

    def test_caches_none_when_detection_fails(self):
        with patch.object(gpu_module._monitor, "snapshot") as mock_snapshot:
            mock_snapshot.side_effect = RuntimeError("boom")
            first = get_device_vram_total_gb()
            second = get_device_vram_total_gb()
        self.assertIsNone(first)
        self.assertIsNone(second)
        mock_snapshot.assert_called_once()

    def test_caches_none_for_zero_or_missing_value(self):
        with patch.object(gpu_module._monitor, "snapshot") as mock_snapshot:
            mock_snapshot.return_value = {"vram_total_gb": 0}
            self.assertIsNone(get_device_vram_total_gb())
        with patch.object(gpu_module._monitor, "snapshot") as mock_snapshot:
            # Already cached as None — the second snapshot should never be called.
            mock_snapshot.return_value = {"vram_total_gb": 12.0}
            self.assertIsNone(get_device_vram_total_gb())
            mock_snapshot.assert_not_called()


class GpuStatusSnapshotTests(unittest.TestCase):
    """The /api/system/gpu-status endpoint feeds the frontend CPU-fallback banner."""

    def setUp(self):
        # Each test gets a fresh subprocess probe — without this, the first
        # test's cached value bleeds into the next, and platform/cuda mocks
        # would silently no-op.
        reset_torch_status_cache()

    def test_snapshot_has_expected_shape(self):
        with patch(
            "backend_service.helpers.torch_status._probe_torch_status_subprocess",
            return_value={"torchImported": False, "cudaAvailable": False, "mpsAvailable": False},
        ):
            snapshot = gpu_status_snapshot()
        for key in (
            "platform",
            "nvidiaGpuDetected",
            "torchImported",
            "torchCudaAvailable",
            "torchMpsAvailable",
            "cpuFallbackWarning",
            "recommendation",
        ):
            self.assertIn(key, snapshot)
        self.assertIsInstance(snapshot["platform"], str)
        self.assertIsInstance(snapshot["nvidiaGpuDetected"], bool)
        self.assertIsInstance(snapshot["cpuFallbackWarning"], bool)

    @patch("backend_service.helpers.gpu.platform.system", return_value="Windows")
    @patch("backend_service.helpers.gpu.nvidia_gpu_present", return_value=True)
    @patch(
        "backend_service.helpers.torch_status._probe_torch_status_subprocess",
        return_value={"torchImported": True, "cudaAvailable": False, "mpsAvailable": False},
    )
    def test_recommendation_when_nvidia_present_but_cuda_unavailable(self, _probe, _nv, _plat):
        snapshot = gpu_status_snapshot()
        self.assertTrue(snapshot["torchImported"])
        self.assertFalse(snapshot["torchCudaAvailable"])
        self.assertTrue(snapshot["cpuFallbackWarning"])
        self.assertIsNotNone(snapshot["recommendation"])
        # The button alone: it picks the wheels by the driver, and a pip line names no Python (IMG-20).
        self.assertIn("Install CUDA torch", snapshot["recommendation"])
        for command in ("pip install", "http", "cu124"):
            self.assertNotIn(command, snapshot["recommendation"])

    @patch("backend_service.helpers.gpu.platform.system", return_value="Windows")
    @patch("backend_service.helpers.gpu.nvidia_gpu_present", return_value=True)
    @patch(
        "backend_service.helpers.torch_status._probe_torch_status_subprocess",
        return_value={"torchImported": True, "cudaAvailable": True, "mpsAvailable": False},
    )
    def test_no_warning_when_cuda_available(self, _probe, _nv, _plat):
        snapshot = gpu_status_snapshot()
        self.assertTrue(snapshot["torchCudaAvailable"])
        self.assertFalse(snapshot["cpuFallbackWarning"])
        self.assertIsNone(snapshot["recommendation"])

    @patch("backend_service.helpers.gpu.platform.system", return_value="Darwin")
    @patch("backend_service.helpers.gpu.nvidia_gpu_present", return_value=False)
    @patch(
        "backend_service.helpers.torch_status._probe_torch_status_subprocess",
        return_value={"torchImported": True, "cudaAvailable": False, "mpsAvailable": True},
    )
    def test_no_warning_on_macos_even_with_cpu_torch(self, _probe, _nv, _plat):
        snapshot = gpu_status_snapshot()
        self.assertFalse(snapshot["cpuFallbackWarning"])
        self.assertIsNone(snapshot["recommendation"])

    def test_snapshot_does_not_import_torch_in_process(self):
        """Regression: importing torch in-process locks DLLs/PYDs (numpy,
        yaml, torch/lib/*.dll) on Windows, which then blocks
        /api/setup/install-gpu-bundle from upgrading those packages in the
        extras tree (pip's --upgrade --target rmtree fails with WinError 5).
        The probe MUST stay subprocess-only.
        """
        # Simulate the subprocess saying torch is importable. If the
        # backend implementation accidentally falls back to an in-process
        # ``import torch`` we'd see ``torch`` show up in ``sys.modules``
        # (a real torch wheel isn't required for the assertion — the test
        # asserts the *absence* of an in-process import attempt).
        had_torch = "torch" in sys.modules
        with patch(
            "backend_service.helpers.torch_status._probe_torch_status_subprocess",
            return_value={"torchImported": True, "cudaAvailable": True, "mpsAvailable": False},
        ):
            gpu_status_snapshot()
        if not had_torch:
            self.assertNotIn(
                "torch", sys.modules,
                "gpu_status_snapshot must not import torch in-process — the import "
                "locks torch/lib/*.dll on Windows and blocks pip --upgrade --target.",
            )

    def test_snapshot_caches_subprocess_result(self):
        """Calling the snapshot twice must only spawn one subprocess —
        repeated polls from the frontend (every 10s) shouldn't pay for
        a fresh Python boot each time.
        """
        with patch(
            "backend_service.helpers.torch_status._probe_torch_status_subprocess",
            return_value={"torchImported": True, "cudaAvailable": True, "mpsAvailable": False},
        ) as mock_probe:
            gpu_status_snapshot()
            gpu_status_snapshot()
            gpu_status_snapshot()
        self.assertEqual(mock_probe.call_count, 1)

    def test_reset_torch_status_cache_re_probes(self):
        """After a successful install, the install worker must reset the
        cache so the stale "torch not importable" answer doesn't survive."""
        with patch(
            "backend_service.helpers.torch_status._probe_torch_status_subprocess",
            return_value={"torchImported": False, "cudaAvailable": False, "mpsAvailable": False},
        ) as mock_probe:
            first = gpu_status_snapshot()
            self.assertFalse(first["torchImported"])
        reset_torch_status_cache()
        with patch(
            "backend_service.helpers.torch_status._probe_torch_status_subprocess",
            return_value={"torchImported": True, "cudaAvailable": True, "mpsAvailable": False},
        ) as mock_probe:
            second = gpu_status_snapshot()
        self.assertTrue(second["torchImported"])
        self.assertTrue(second["torchCudaAvailable"])

    def test_a_driver_update_without_a_restart_asks_for_the_restart_not_for_another_torch(self):
        """B1698: after an update on Linux nvidia-smi cannot talk to the loaded driver until the computer restarts."""
        mismatch = subprocess.CompletedProcess([], 18, stdout=(
            "Failed to initialize NVML: Driver/library version mismatch\nNVML library version: 620.85\n"), stderr="")
        silent = subprocess.CompletedProcess([], 9, stdout="", stderr=(
            "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."))
        fine = subprocess.CompletedProcess([], 0, stdout="GPU 0: NVIDIA card (UUID: GPU-1)\n", stderr="")
        probe = {"torchImported": True, "cudaAvailable": False, "mpsAvailable": False}
        with patch("backend_service.helpers.gpu.platform.system", return_value="Linux"), \
                patch("backend_service.helpers.gpu.nvidia_gpu_present", return_value=True), \
                patch("backend_service.helpers.torch_status._probe_torch_status_subprocess", return_value=probe):
            for answer, restart in ((mismatch, True), (silent, False), (fine, False)):
                with patch("backend_service.helpers.gpu.subprocess.run", return_value=answer):
                    self.assertEqual(nvidia_driver_needs_restart(), restart)
                    snapshot = gpu_status_snapshot()
                self.assertEqual((snapshot["driverRestartNeeded"], snapshot["cpuFallbackWarning"]), (restart, not restart))
        with patch("backend_service.helpers.gpu.platform.system", return_value="Windows"), \
                patch("backend_service.helpers.gpu.subprocess.run", side_effect=AssertionError("not asked on Windows")):
            self.assertFalse(nvidia_driver_needs_restart())

    def test_the_cuda_engine_card_says_restart_too(self):
        from backend_service.helpers import llama_cuda

        with patch.object(llama_cuda, "host_os", return_value="linux"), patch.object(llama_cuda, "host_arch", return_value="x64"), \
                patch.object(llama_cuda, "nvidia_driver_major", return_value=None), \
                patch("backend_service.helpers.gpu.nvidia_driver_needs_restart", side_effect=[True, False]):
            self.assertIn("Restart the computer", llama_cuda.plan()["message"])
            self.assertIn("No NVIDIA driver found", llama_cuda.plan()["message"])

    def test_nvidia_gpu_present_respects_path(self):
        with patch("backend_service.helpers.gpu.shutil.which", return_value="/usr/bin/nvidia-smi"):
            self.assertTrue(nvidia_gpu_present())
        with patch("backend_service.helpers.gpu.shutil.which", return_value=None):
            self.assertFalse(nvidia_gpu_present())


@unittest.skipUnless(hasattr(subprocess, "CREATE_NO_WINDOW"), "Windows-only flag")
class WindowsConsoleSuppressionTests(unittest.TestCase):
    """nvidia-smi must not pop a console window on Windows."""

    def test_subprocess_kwargs_includes_create_no_window(self):
        self.assertIn("creationflags", gpu_module._SUBPROCESS_KWARGS)
        self.assertEqual(
            gpu_module._SUBPROCESS_KWARGS["creationflags"],
            subprocess.CREATE_NO_WINDOW,
        )


if __name__ == "__main__":
    unittest.main()


class FreeVramTests(unittest.TestCase):
    def setUp(self) -> None:
        from backend_service.helpers import gpu

        gpu.reset_vram_total_cache()
        self.gpu = gpu

    def tearDown(self) -> None:
        self.gpu.reset_vram_total_cache()

    def test_free_is_total_minus_used(self) -> None:
        from unittest import mock

        with mock.patch.object(self.gpu._monitor, "snapshot", return_value={"vram_total_gb": 24.0, "vram_used_gb": 5.5}):
            self.assertEqual(self.gpu.get_device_vram_free_gb(), 18.5)

    def test_unreadable_card_gives_none(self) -> None:
        from unittest import mock

        with mock.patch.object(self.gpu._monitor, "snapshot", return_value={"vram_total_gb": None, "vram_used_gb": None}):
            self.assertIsNone(self.gpu.get_device_vram_free_gb())

    def test_not_a_cuda_host_gives_none(self) -> None:
        from unittest import mock

        from backend_service.helpers import hardware_class as hc
        from backend_service.helpers.memory_gate import cuda_free_vram_gb

        apple = hc.HardwareClass("apple", "apple-64", "Apple Silicon, 64 GB", 64.0, 51.8)
        with mock.patch.object(hc, "host_hardware_class", return_value=apple):
            self.assertIsNone(cuda_free_vram_gb())


class MetricsRouteTests(unittest.TestCase):
    def test_gpu_route_does_not_block_the_event_loop(self):
        # As ``async def`` the route ran the blocking snapshot on the event loop and froze
        # every other request while the UI polled it (RTX 4090 run, Windows).
        import inspect

        from backend_service.routes import metrics

        self.assertFalse(inspect.iscoroutinefunction(metrics.gpu_snapshot))
