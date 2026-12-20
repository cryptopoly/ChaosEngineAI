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
        return SimpleNamespace(info={"pid": pid, "name": name, "cmdline": cmdline})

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

    def test_macos_top_is_not_run_when_no_model_process_exists(self):
        # Startup and every idle UI poll paid 0.7 s for a ``top`` call nobody read.
        with mock.patch("backend_service.helpers.system_processes.platform.system", return_value="Darwin"), \
             mock.patch("backend_service.helpers.system_processes.psutil.process_iter", return_value=[]), \
             mock.patch("backend_service.helpers.system_processes._get_top_memory_map") as top:
            self.assertEqual(_list_llm_processes(), [])
        top.assert_not_called()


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
        described = _describe_process(child.pid, top_mem={})
        self.assertIsNotNone(described)
        self.assertTrue(described["ownedHere"])
        import os

        self.assertFalse(_describe_process(os.getppid(), top_mem={})["ownedHere"])
