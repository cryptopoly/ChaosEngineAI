"""The Mac's chip and model are read from ``system_profiler`` once, not on every workspace poll."""

import json
import unittest
from unittest.mock import patch

from backend_service.helpers import system_hardware


PROFILE = json.dumps({"SPHardwareDataType": [{"chip_type": "Apple M9", "machine_model": "Mac99,1"}]})


class AppleHardwareSummaryCacheTests(unittest.TestCase):
    def setUp(self):
        system_hardware._APPLE_HARDWARE_PARTS = None
        self.addCleanup(setattr, system_hardware, "_APPLE_HARDWARE_PARTS", None)

    def test_system_profiler_runs_once_and_memory_stays_live(self):
        with patch.object(system_hardware.platform, "system", return_value="Darwin"), \
                patch.object(system_hardware, "_safe_run", return_value=PROFILE) as run:
            first = system_hardware._apple_hardware_summary(64.0)
            second = system_hardware._apple_hardware_summary(128.0)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(first, "Apple M9 / Mac99,1 / 64 GB unified memory")
        self.assertEqual(second, "Apple M9 / Mac99,1 / 128 GB unified memory")

    def test_a_failed_read_is_not_kept(self):
        with patch.object(system_hardware.platform, "system", return_value="Darwin"), \
                patch.object(system_hardware, "_safe_run", side_effect=[None, "not json", PROFILE]) as run:
            self.assertIsNone(system_hardware._apple_hardware_summary(64.0))
            self.assertIsNone(system_hardware._apple_hardware_summary(64.0))
            self.assertEqual(
                system_hardware._apple_hardware_summary(64.0), "Apple M9 / Mac99,1 / 64 GB unified memory"
            )
        self.assertEqual(run.call_count, 3)

    def test_other_systems_never_run_it(self):
        with patch.object(system_hardware.platform, "system", return_value="Linux"), \
                patch.object(system_hardware, "_safe_run") as run:
            self.assertIsNone(system_hardware._apple_hardware_summary(64.0))
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
