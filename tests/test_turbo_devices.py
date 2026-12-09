"""llama-server-turbo built without CUDA on an NVIDIA machine: the --list-devices probe, its cache, and the flag the
TurboQuant card reads."""
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.helpers import turbo_devices as td

CPU_ONLY = "Available devices:\n  (none)\n"
CUDA = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4090 (24128 MiB, 22811 MiB free)\n"


class ParseDevicesTests(unittest.TestCase):
    def test_none_is_an_empty_list_and_devices_are_listed(self):
        self.assertEqual(td.parse_devices(CPU_ONLY), [])
        self.assertEqual(td.parse_devices(CUDA), ["CUDA0: NVIDIA GeForce RTX 4090 (24128 MiB, 22811 MiB free)"])
        self.assertIsNone(td.parse_devices("error: unknown argument"))


@unittest.skipIf(os.name == "nt", "shell script stand-in")
class TurboCpuOnlyTests(unittest.TestCase):
    def setUp(self):
        td.reset_cache()
        self.addCleanup(td.reset_cache)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.binary = Path(self.tmp.name) / "llama-server-turbo"

    def _write(self, output: str) -> None:
        self.binary.write_text(f"#!/bin/sh\nprintf '%s' '{output}'\n")
        self.binary.chmod(self.binary.stat().st_mode | stat.S_IXUSR)

    def test_a_build_without_cuda_on_an_nvidia_machine_is_cpu_only(self):
        self._write(CPU_ONLY)
        self.assertTrue(td.turbo_cpu_only(str(self.binary), nvidia_gpu=True))
        self.assertFalse(td.turbo_cpu_only(str(self.binary), nvidia_gpu=False))

    def test_a_cuda_build_is_not(self):
        self._write(CUDA)
        self.assertFalse(td.turbo_cpu_only(str(self.binary), nvidia_gpu=True))

    def test_a_missing_binary_or_a_failed_probe_says_nothing(self):
        self.assertFalse(td.turbo_cpu_only(str(self.binary), nvidia_gpu=True))
        self._write("garbage")
        self.assertFalse(td.turbo_cpu_only(str(self.binary), nvidia_gpu=True))

    def test_the_probe_runs_once_per_build(self):
        self._write(CPU_ONLY)
        with mock.patch.object(td, "_probe", wraps=td._probe) as probe:
            for _ in range(5):
                td.turbo_cpu_only(str(self.binary), nvidia_gpu=True)
            self.assertEqual(probe.call_count, 1)
            # A rebuild (new size and time) is probed again.
            self._write(CUDA)
            os.utime(self.binary, ns=(1, 2_000_000_000_000_000_000))
            self.assertFalse(td.turbo_cpu_only(str(self.binary), nvidia_gpu=True))
            self.assertEqual(probe.call_count, 2)


if __name__ == "__main__":
    unittest.main()
