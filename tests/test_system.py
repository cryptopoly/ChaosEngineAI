import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.helpers.system import _get_top_memory_for_pid, _parse_top_mem_value
from backend_service.helpers.system_processes import _list_llm_processes


class TopMemoryParsingTests(unittest.TestCase):
    def test_parse_top_mem_value_handles_gigabytes_with_suffix(self):
        self.assertEqual(_parse_top_mem_value("85G+"), 85.0)

    def test_parse_top_mem_value_handles_megabytes(self):
        self.assertAlmostEqual(_parse_top_mem_value("1172M"), 1172 / 1024, places=4)

    def test_get_top_memory_for_pid_parses_single_pid_output(self):
        completed = SimpleNamespace(
            returncode=0,
            stdout="PID  MEM\n404  1377M\n",
        )
        with mock.patch("backend_service.helpers.system_processes.platform.system", return_value="Darwin"):
            with mock.patch("backend_service.helpers.system_processes.subprocess.run", return_value=completed):
                self.assertAlmostEqual(_get_top_memory_for_pid(404), 1377 / 1024, places=4)


class RunningProcessListTests(unittest.TestCase):
    """The Dashboard process table lists model workers, not whatever mentions one."""

    @staticmethod
    def _process(pid: int, name: str, cmdline: list[str]):
        return SimpleNamespace(pid=pid, info={"pid": pid, "name": name, "cmdline": cmdline}, is_running=lambda: True)

    def setUp(self) -> None:
        # Each test looks at its own processes, not at those the last scan found.
        forget = mock.patch("backend_service.helpers.system_processes._LAST_SCAN", None)
        forget.start()
        self.addCleanup(forget.stop)

    def _listed(self, processes):
        described = lambda pid, **_: {"pid": pid, "name": "p", "owner": "System", "memoryGb": 1.0, "cpuPercent": 0.0, "kind": "other"}
        with mock.patch("backend_service.helpers.system_processes.platform.system", return_value="Linux"), \
                mock.patch("backend_service.helpers.system_processes.psutil.process_iter", return_value=processes), \
                mock.patch("backend_service.helpers.system_processes._describe_process", side_effect=described):
            return [item["pid"] for item in _list_llm_processes()]

    def test_model_workers_are_listed(self):
        self.assertEqual(
            self._listed([
                self._process(1, "Python", ["/x/Python", "-m", "backend_service.mlx_worker"]),
                self._process(2, "llama-server", ["/x/llama-server", "--port", "9000"]),
            ]),
            [1, 2],
        )

    def test_a_program_that_only_mentions_a_worker_or_an_other_agent_app_is_not_listed(self):
        self.assertEqual(
            self._listed([
                self._process(10, "claude.exe", ["/Users/me/.openclaw/tools/node/bin/claude.exe", "--chrome-native-host"]),
                self._process(11, "claude", ["claude", "--append-system-prompt", "restart the mlx_worker and llama-server"]),
                self._process(12, "node", ["node", "script.js", "--note", "llama-cli"]),
            ]),
            [],
        )

    def test_scan_asks_only_for_name_and_command_line(self):
        # FU-173: memory_info / cpu_percent for every process cost 0.44 s per UI poll on
        # Windows (290 processes) and slowed a running generation by 13 to 16 %.
        with mock.patch("backend_service.helpers.system_processes.psutil.process_iter", return_value=[]) as scan:
            _list_llm_processes()
        attrs = set(scan.call_args.args[0])
        self.assertEqual(attrs, {"pid", "name", "cmdline"})

    def test_a_process_psutil_cannot_read_does_not_break_the_snapshot(self):
        # Seen in a full pytest run on macOS: psutil's C reader raised SystemError for a process that
        # changed while it was read, inside process_iter, and app start-up failed with it.
        def broken_scan(_attrs):
            yield self._process(1, "Python", ["/x/Python", "-m", "backend_service.mlx_worker"])
            raise SystemError("<built-in function proc_cmdline> returned a result with an exception set")

        with mock.patch("backend_service.helpers.system_processes.platform.system", return_value="Linux"), \
                mock.patch("backend_service.helpers.system_processes.psutil.process_iter", side_effect=broken_scan):
            self.assertEqual(_list_llm_processes(), [])

    def test_the_model_programs_found_are_kept_for_ten_seconds_and_read_anew(self):
        # PF-6: reading every command line on the machine is the dear part of a UI poll.
        running = self._process(1, "llama-server", ["/x/llama-server"])
        held = iter([2 * 1024 ** 3, 5 * 1024 ** 3, 7 * 1024 ** 3])
        module = "backend_service.helpers.system_processes"
        with mock.patch(f"{module}.psutil.process_iter", return_value=[running]) as scan, \
                mock.patch(f"{module}.time.monotonic", side_effect=[100.0, 105.0, 110.5, 112.0]), \
                mock.patch(f"{module}._describe_process",
                           side_effect=lambda pid: {"pid": pid, "memoryGb": next(held) / 1024 ** 3, "cpuPercent": 0.0}):
            self.assertEqual([_list_llm_processes()[0]["memoryGb"] for _ in range(3)], [2.0, 5.0, 7.0])
            self.assertEqual(scan.call_count, 2)
            running.is_running = lambda: False
            self.assertEqual(_list_llm_processes(), [])  # it ended meanwhile
            self.assertEqual(scan.call_count, 2)

    def test_describing_model_programs_starts_no_other_program(self):
        # On a Mac each one started ``top``, several at once, and at every start of the backend.
        import os

        with mock.patch("backend_service.helpers.system_processes.psutil.process_iter",
                        return_value=[self._process(os.getpid(), "llama-server", ["/x/llama-server"])]), \
                mock.patch("subprocess.Popen", side_effect=AssertionError("started a program")):
            (row,) = _list_llm_processes()
        self.assertEqual(row["pid"], os.getpid())
        self.assertGreaterEqual(row["memoryGb"], 0.0)


class HeldMemoryTests(unittest.TestCase):
    def test_the_macos_footprint_is_shown_and_the_resident_set_where_there_is_none(self):
        import os

        import psutil

        from backend_service.helpers.system_processes import _describe_process

        module = "backend_service.helpers.system_processes"
        # Metal buffers: 24 GB held with a 1.6 GB resident set.
        with mock.patch(f"{module}.process_footprint_bytes", return_value=24 * 1024 ** 3):
            self.assertEqual(_describe_process(os.getpid())["memoryGb"], 24.0)
        with mock.patch(f"{module}.process_footprint_bytes", return_value=0), \
                mock.patch.object(psutil.Process, "memory_info", return_value=SimpleNamespace(rss=3 * 1024 ** 3)):
            self.assertEqual(_describe_process(os.getpid())["memoryGb"], 3.0)


if __name__ == "__main__":
    unittest.main()


class OwnedHereTests(unittest.TestCase):
    def test_a_child_is_owned_here_and_this_process_is_not(self) -> None:
        # Another backend's workers match the same markers; only this backend's children get a Stop button.
        import subprocess
        import sys

        from backend_service.helpers.system_processes import _describe_process

        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        described = _describe_process(child.pid)
        self.assertIsNotNone(described)
        self.assertTrue(described["ownedHere"])
        import os

        self.assertFalse(_describe_process(os.getppid())["ownedHere"])
