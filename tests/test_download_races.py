"""Two quick requests for one repo, and a pause at an awkward moment: one download at a time, always stoppable."""
from __future__ import annotations

import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from backend_service.state import ChaosEngineState

REPO = "org/model"


class _Process:
    """A download process that runs until it is ended, or answers ``returncode`` at once."""

    def __init__(self, returncode: int | None = None) -> None:
        self.returncode = returncode
        self.ended = threading.Event()

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.ended.wait(timeout)
        return self.returncode

    def terminate(self):
        self.returncode = -15
        self.ended.set()

    kill = terminate


class _Stuck(_Process):
    """One that not even a kill ends in time: it waits for a drive that does not answer."""

    def wait(self, timeout=None):
        if timeout is not None:
            raise subprocess.TimeoutExpired("download", timeout)
        return super().wait()

    def kill(self):
        pass

    def terminate(self):
        pass


class DownloadRaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.state = ChaosEngineState(
            library_provider=lambda: [], settings_path=root / "settings.json",
            benchmarks_path=root / "benchmarks.json", chat_sessions_path=root / "chats.json",
        )
        self.started: list[_Process] = []
        self.next: list[_Process] = []
        self.companions: list = []
        self.lookup = threading.Event()  # the Hub answers once this is set
        self.lookup.set()
        self.asked = threading.Event()

        def preflight(repo):
            if self.asked.is_set() and not self.lookup.is_set():
                # A second lookup while the first is held: let the first one start its download, then answer.
                self.lookup.set()
                self._wait(lambda: self.started)
            self.asked.set()
            self.lookup.wait(5)
            return 1.0

        def spawn(repo, *args, **kwargs):
            process = self.next.pop(0) if self.next else _Process()
            self.started.append(process)
            return process

        for target, options in (
            ("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", {"side_effect": preflight}),
            ("backend_service.helpers.huggingface._hf_repo_downloaded_bytes", {"return_value": 0}),
            ("backend_service.helpers.huggingface._hub_repo_files", {"return_value": {"files": []}}),
            ("backend_service.helpers.companions.companion_downloads", {"side_effect": lambda repo: self.companions}),
            ("backend_service.state.downloads.hub_selection.plan", {"return_value": None}),
            ("backend_service.state.downloads._spawn_snapshot_download", {"side_effect": spawn}),
        ):
            patcher = mock.patch(target, **options)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(lambda: [process.terminate() for process in self.started])

    def _wait(self, condition):
        until = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), until, "did not happen in time")
            time.sleep(0.01)

    def _begin(self):
        """A start that is held at the Hub lookup."""
        self.lookup.clear()
        self.asked.clear()
        answer: list = []
        thread = threading.Thread(target=lambda: answer.append(self.state.start_download(REPO)), daemon=True)
        thread.start()
        self.assertTrue(self.asked.wait(5))
        return thread, answer

    def test_a_second_request_during_the_hub_lookup_starts_no_second_download(self):
        first, _ = self._begin()
        second = self.state.start_download(REPO)
        self.assertEqual(second["state"], "downloading")
        self.lookup.set()
        first.join(5)
        self._wait(lambda: self.started)
        time.sleep(0.1)
        self.assertEqual(len(self.started), 1)
        self.state.cancel_download(REPO)
        self.assertEqual(self.state._downloads[REPO]["state"], "cancelled")
        self.assertTrue(self.started[0].ended.is_set())

    def test_a_pause_or_a_delete_holds_also_when_the_program_outlives_a_kill(self):
        for stop, expected in ((self.state.cancel_download, "cancelled"), (self.state.delete_download, None)):
            with self.subTest(stop.__name__):
                stuck = _Stuck()
                self.addCleanup(stuck.ended.set)
                self.next, self.started = [stuck], []
                self.state.start_download(REPO)
                self._wait(lambda: REPO in self.state._download_processes)
                stop(REPO)
                self.assertEqual(self.state._downloads.get(REPO, {}).get("state"), expected)

    def test_a_pause_or_a_delete_during_the_hub_lookup_holds(self):
        for stop, expected in ((self.state.cancel_download, "cancelled"), (self.state.delete_download, None)):
            with self.subTest(expected=expected):
                first, answer = self._begin()
                stop(REPO)
                self.lookup.set()
                first.join(5)
                time.sleep(0.1)
                self.assertEqual(answer[0]["state"], "cancelled")
                self.assertEqual(self.state._downloads.get(REPO, {}).get("state"), expected)
                self.assertEqual(self.started, [])

    def test_a_failed_lookup_frees_the_repo(self):
        with mock.patch("backend_service.state.downloads.hub_selection.plan", side_effect=KeyError("odd answer")), \
                self.assertRaises(KeyError):
            self.state.start_download(REPO)
        self.assertNotIn(REPO, self.state._downloads)
        self.assertEqual(self.state.start_download(REPO)["state"], "downloading")
        self._wait(lambda: self.started)

    def test_a_process_whose_download_was_replaced_is_ended(self):
        self.state.start_download(REPO)
        self._wait(lambda: REPO in self.state._download_processes)
        with self.state._lock:
            self.state._download_tokens[REPO] = "a newer download"
        self._wait(self.started[0].ended.is_set)

    def test_a_pause_during_the_companion_files_is_a_pause(self):
        self.companions = [("org/drafter", ["*.gguf"]), ("org/encoder", ["*"])]
        self.next = [_Process(returncode=0)]
        self.state.start_download(REPO)
        self._wait(lambda: len(self.started) == 2)
        self.state.cancel_download(REPO)
        self._wait(lambda: REPO not in self.state._download_tokens)
        self.assertEqual(self.state._downloads[REPO]["state"], "cancelled")
        self.assertEqual(len(self.started), 2)


if __name__ == "__main__":
    unittest.main()
