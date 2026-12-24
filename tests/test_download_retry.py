"""A download goes on by itself after a lost connection, ends at a refusal, and stops with the backend (MS-08, MS-09).

The download process is the real one, against a Hub of our own on 127.0.0.1; no request leaves the computer.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from backend_service import voice_clone
from backend_service.helpers import download_retry, hub_selection
from backend_service.state import ChaosEngineState, downloads
from backend_service.state.downloads import stop_downloads

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases.stand_in_hub import StandInHub, partial_bytes, wait_for  # noqa: E402

MB = 1024 * 1024
REPO = "acme/Tiny-Chat"


class RetryTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.weights = os.urandom(MB) * 60
        self.hub = StandInHub({REPO: {"config.json": b"{}", "model.safetensors": self.weights}})
        self.addCleanup(self.hub.close)
        self.cache = root / "hub"
        env = {**self.hub.app_env(), "HF_HUB_CACHE": str(self.cache), "CHAOSENGINE_EXTRA_HUB_DIRS": "", "HF_TOKEN": ""}
        for patcher in (
            mock.patch.dict(os.environ, env),
            self.hub.reads(),
            mock.patch.object(download_retry, "PAUSES_S", (0.1,) * 200),
        ):
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        os.environ.pop("HUGGINGFACE_HUB_CACHE", None)
        self.state = ChaosEngineState(
            library_provider=lambda: [], settings_path=root / "settings.json",
            benchmarks_path=root / "benchmarks.json", chat_sessions_path=root / "chats.json",
        )
        self.addCleanup(stop_downloads, self.state)

    def _record(self) -> dict:
        return self.state._downloads.get(REPO) or {}

    def _wait(self, condition, what: str) -> None:
        self.assertTrue(wait_for(condition), f"{what} did not happen: {self._record()}")

    def _lose_the_connection_at(self, size: int) -> None:
        """Start the download, let ``size`` bytes of the weights arrive and drop the line."""
        self.hub.hold_after = size
        self.assertEqual(self.state.start_download(REPO)["state"], "downloading")
        self._wait(lambda: partial_bytes(self.cache) >= size, "the first part")
        self.hub.cut()
        self.hub.hold_after = None
        self.hub._released.set()
        self._wait(lambda: self._record().get("retrying"), "a second try")
        self.assertEqual(self._record()["state"], "downloading")

    def _activity(self) -> list[str]:
        return [f"{item['title']}: {item['detail']}" for item in self.state.activity]

    def test_a_lost_connection_is_waited_out_and_the_download_goes_on_where_it_was(self) -> None:
        self._lose_the_connection_at(50 * MB)
        self.hub.restore()
        self._wait(lambda: self._record()["state"] != "downloading", "the end")
        self.assertEqual((self._record()["state"], self._record()["error"]), ("completed", None))
        self.assertNotIn("retrying", self._record())
        weights = [first for name, first in self.hub.served if name == "model.safetensors"]
        self.assertGreater(weights[-1], 0, "the file was fetched from its start again")
        found = next(self.cache.glob("models--acme--Tiny-Chat/snapshots/*/model.safetensors"))
        self.assertEqual(found.read_bytes(), self.weights)
        self.assertIn(f"Download finished: {REPO}", self._activity())

    def test_pause_ends_the_waiting(self) -> None:
        with mock.patch.object(download_retry, "PAUSES_S", (600.0,)):
            self._lose_the_connection_at(40 * MB)
            self.assertEqual(self.state.cancel_download(REPO)["state"], "cancelled")
            self._wait(lambda: REPO not in self.state._download_tokens, "the end of the worker")
        self.assertEqual(self._record()["state"], "cancelled")
        self.assertNotIn("retrying", self._record())

    def test_delete_ends_the_waiting(self) -> None:
        with mock.patch.object(download_retry, "PAUSES_S", (600.0,)):
            self._lose_the_connection_at(40 * MB)
            self.assertEqual(self.state.delete_download(REPO)["state"], "deleted")
        self.assertEqual(self.state._downloads, {})
        self.assertFalse((self.cache / "models--acme--Tiny-Chat").exists())

    def test_it_gives_up_when_the_connection_does_not_come_back(self) -> None:
        with mock.patch.object(download_retry, "PAUSES_S", (0.1, 0.1)):
            self._lose_the_connection_at(40 * MB)
            self._wait(lambda: self._record()["state"] == "failed", "giving up")
        self.assertEqual(self._record()["error"], download_retry.LOST)
        self.assertIn(f"Download failed: {REPO}: {download_retry.LOST}", self._activity())

    def _one_file_from_before(self) -> None:
        folder = self.cache / "models--acme--Tiny-Chat"
        (folder / "snapshots" / self.hub.sha(REPO)).mkdir(parents=True)
        (folder / "snapshots" / self.hub.sha(REPO) / "config.json").write_bytes(b"{}")
        (folder / "refs").mkdir()
        (folder / "refs" / "main").write_text(self.hub.sha(REPO))

    def test_one_file_from_before_is_not_taken_for_the_model_when_the_line_is_gone_at_the_start(self) -> None:
        # Another page of the app fetched the settings of the model before. The Hub library then answers "is here" when
        # it cannot ask what else there is.
        self._one_file_from_before()
        with socket.socket() as nobody:
            nobody.bind(("127.0.0.1", 0))
            no_answer = f"http://127.0.0.1:{nobody.getsockname()[1]}"
        spawn, tries = downloads._spawn_snapshot_download, []

        def first_without_a_line(repo, env, *args, **kwargs):
            tries.append(repo)
            return spawn(repo, {**env, "HF_ENDPOINT": no_answer} if len(tries) == 1 else env, *args, **kwargs)

        with mock.patch.object(downloads, "_spawn_snapshot_download", first_without_a_line):
            self.state.start_download(REPO)
            self._wait(lambda: self._record()["state"] != "downloading", "the end")
        self.assertEqual((self._record()["state"], self._record()["error"]), ("completed", None))
        self.assertEqual(len(tries), 2)
        found = next(self.cache.glob("models--acme--Tiny-Chat/snapshots/*/model.safetensors"))
        self.assertEqual(found.read_bytes(), self.weights)

    def test_a_refusal_ends_it_at_once(self) -> None:
        for status in (401, 403, 404):
            with self.subTest(status=status):
                self.state.start_download(REPO)
                self._wait(lambda: self._record()["state"] != "downloading", "the first end")
                self.state.delete_download(REPO)
                self._one_file_from_before()
                # The app's own look at the repo went well, the download process is refused.
                self.hub.refuse[REPO] = status
                with mock.patch("backend_service.state.downloads.download_retry.Tries") as tries:
                    self.state.start_download(REPO)
                    self._wait(lambda: self._record()["state"] != "downloading", "the refusal")
                tries.return_value.wait.assert_not_called()
                self.assertEqual(self._record()["state"], "failed")
                self.hub.refuse.clear()
                self.state.delete_download(REPO)

    def test_a_retry_beside_a_complete_copy_leaves_that_copy_however_it_ends(self) -> None:
        # The repository is complete in another model folder, and the download goes there: that is where the app loads it.
        library = self.cache.parent / "library"
        complete = library / "models--acme--Tiny-Chat" / "snapshots" / "before" / "model.safetensors"
        complete.parent.mkdir(parents=True)
        complete.write_bytes(b"the person's own")
        with mock.patch.dict(os.environ, {"CHAOSENGINE_EXTRA_HUB_DIRS": str(library)}):
            for ending in ("refused", "running", "paused"):
                for names_its_folder in (True, False):
                    with self.subTest(ending=ending, names_its_folder=names_its_folder):
                        self._one_file_from_before()
                        stub = self.cache / "models--acme--Tiny-Chat"
                        if ending == "refused":
                            self.hub.refuse[REPO] = 401
                            self.state.start_download(REPO)
                            self._wait(lambda: self._record()["state"] == "failed", "the refusal")
                            self.hub.refuse.clear()
                        else:
                            self.hub.hold_after = 40 * MB
                            self.state.start_download(REPO)
                            self._wait(lambda: partial_bytes(library) >= 40 * MB, "the first part")
                            if ending == "paused":
                                self.state.cancel_download(REPO)
                        folder = {"path": str(stub)} if names_its_folder else {}
                        self.assertEqual(self.state.delete_download(REPO, **folder, keep_complete=True)["state"], "deleted")
                        self.assertFalse(stub.exists())
                        self.assertEqual(complete.read_bytes(), b"the person's own")
                        self.assertEqual(self.state._downloads, {})
                        self.assertEqual(self.state._download_processes, {})
                        shutil.rmtree(complete.parents[2] / "blobs", ignore_errors=True)

    def test_a_cancelled_download_takes_what_it_fetched_and_leaves_a_model_from_before(self) -> None:
        # Two weight files without an index: once the first is here, the folder reads as a complete model.
        self.hub.repos[REPO] = {"config.json": b"{}", "model.safetensors": b"small", "more.safetensors": self.weights}
        folder = self.cache / "models--acme--Tiny-Chat"
        self.hub.hold_after = 40 * MB
        for pause in (False, True):
            with self.subTest(pause=pause):
                self.state.start_download(REPO)
                self._wait(lambda: partial_bytes(self.cache) >= 40 * MB and any(folder.glob("snapshots/*/model.safetensors")), "the first file")
                if pause:  # what a resumed download fetched before is its own as well
                    self.state.cancel_download(REPO)
                    self.state.start_download(REPO)
                self.assertEqual(self.state.delete_download(REPO, keep_complete=True)["state"], "deleted")
                self.assertFalse(folder.exists())
        before = folder / "snapshots" / "before" / "model.safetensors"
        before.parent.mkdir(parents=True)
        before.write_bytes(b"the person's own")
        self.state.start_download(REPO)
        self._wait(lambda: partial_bytes(self.cache) >= 40 * MB, "the first part")
        self.assertEqual(self.state.delete_download(REPO, keep_complete=True)["state"], "deleted")
        self.assertEqual(before.read_bytes(), b"the person's own")
        self.assertEqual(partial_bytes(self.cache), 0)
        self.assertEqual(self.state._downloads, {})

    def test_the_download_process_itself_takes_away_the_word_of_before_when_the_model_is_whole(self) -> None:
        """The backend may be gone by then. The files of another repo are not all of that one."""
        folder = self.cache / "models--acme--Tiny-Chat"
        folder.mkdir(parents=True)
        for model, left in (("acme/Another", True), (REPO, False)):
            hub_selection.write_before(folder, {"hadModel": False, "hadRevision": None, "hadVersions": []})
            process = downloads._spawn_snapshot_download(REPO, {**os.environ, "CHAOSENGINE_DOWNLOAD_OF": model}, None)
            self.assertEqual(process.wait(60), 0)
            self.assertEqual((folder / hub_selection.BEFORE_NAME).exists(), left)

    @unittest.skipIf(os.name == "nt", "the desktop app ends the processes of a killed backend there")
    def test_a_download_does_not_go_on_without_its_backend(self) -> None:
        self.hub.hold_after = 40 * MB
        backend = ("import os, subprocess, time; from backend_service.state._helpers import _spawn_snapshot_download as start; "
                   f"print(start({REPO!r}, dict(os.environ), subprocess.DEVNULL).pid, flush=True); time.sleep(600)")
        env = {**os.environ, "HF_HUB_DOWNLOAD_TIMEOUT": "600"}  # else it ends by itself when the Hub is silent
        with subprocess.Popen([sys.executable, "-c", backend], stdout=subprocess.PIPE, text=True, env=env) as killed:
            self.addCleanup(killed.kill)
            pid = int(killed.stdout.readline())
            self._wait(lambda: partial_bytes(self.cache) >= 40 * MB, "the first part")
            killed.kill()

        def ended() -> bool:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            return False

        gone = wait_for(ended)
        if not gone:
            os.kill(pid, 9)
        self.assertTrue(gone, "the download goes on")

    def test_the_backend_takes_its_download_processes_along(self) -> None:
        self.hub.hold_after = 40 * MB
        self.state.start_download(REPO)
        self._wait(lambda: REPO in self.state._download_processes, "the download process")
        process = self.state._download_processes[REPO]
        with self.state._lock:  # a request that holds the lock does not hold up the end
            done = threading.Thread(target=stop_downloads, args=(self.state,))
            done.start()
            done.join(20)
            self.assertFalse(done.is_alive())
            self.assertIsNotNone(process.poll())
        self._wait(lambda: self._record()["state"] == "cancelled", "the end of the worker")

    def test_a_speech_model_download_stops_with_the_backend_too(self) -> None:
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        self.addCleanup(process.kill)
        control = {"cancel": threading.Event(), "proc": process}
        with mock.patch.dict(voice_clone._CONTROL, {"some-voice": control}, clear=True):
            stop_downloads(self.state)
        self.assertIsNotNone(process.poll())
        self.assertTrue(control["cancel"].is_set())

    def test_a_speech_model_download_tries_again_and_goes_on(self) -> None:
        self.hub.hold_after = 40 * MB
        control: dict = {"cancel": threading.Event(), "proc": None}
        failed: list[BaseException] = []

        def fetch() -> None:
            try:
                voice_clone._fetch_repo(control, REPO, self.hub.sha(REPO), None)
            except BaseException as exc:  # noqa: BLE001
                failed.append(exc)

        worker = threading.Thread(target=fetch)
        worker.start()
        self._wait(lambda: partial_bytes(self.cache) >= 40 * MB, "the first part")
        self.hub.cut()
        self.hub.hold_after = None
        self.hub._released.set()
        self._wait(lambda: control.get("retrying"), "a second try")
        self.hub.restore()
        worker.join(60)
        self.assertFalse(worker.is_alive())
        self.assertEqual(failed, [])
        self.assertTrue(list(self.cache.glob("models--acme--Tiny-Chat/snapshots/*/model.safetensors")))


class PauseTests(unittest.TestCase):
    def test_the_pauses_grow_and_start_over_after_new_bytes(self) -> None:
        waited: list[float] = []
        clock = [0.0]

        def sleep(seconds: float) -> None:
            clock[0] += seconds

        with mock.patch.object(download_retry, "PAUSES_S", (1.0, 2.0)), \
                mock.patch.object(download_retry.time, "monotonic", lambda: clock[0]), \
                mock.patch.object(download_retry.time, "sleep", sleep):
            tries = download_retry.Tries()
            for got in (5, 5, 9, 9):
                before = clock[0]
                self.assertTrue(tries.wait(got, lambda: False))
                waited.append(clock[0] - before)
            self.assertFalse(tries.wait(9, lambda: False))
            self.assertFalse(download_retry.Tries().wait(1, lambda: True))
        self.assertEqual(waited, [1.0, 2.0, 1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
