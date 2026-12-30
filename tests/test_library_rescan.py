"""Scan again (SC-9): it answers at once, runs one scan at a time and keeps what it found in a folder that is away."""

import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers.settings import _save_settings
from backend_service.state import ChaosEngineState
from tests.test_state_async_library import _fake_system_snapshot


class RescanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self.tmp.name)
        self.drive = root / "drive"
        self.models = self.drive / "models"
        self.models.mkdir(parents=True)
        self.other = root / "other"
        self.other.mkdir()
        self._add(self.models, "Qwen3-8B-Q4_K_M.gguf")
        self._add(self.other, "gemma-3-4b-it-Q4_K_M.gguf")
        self.kwargs = dict(
            system_snapshot_provider=_fake_system_snapshot,
            settings_path=root / "settings.json",
            benchmarks_path=root / "benchmarks.json",
            chat_sessions_path=root / "chat-sessions.json",
            library_cache_path=root / "library_cache.json",
        )
        self.state = ChaosEngineState(**self.kwargs)
        self._wait(self.state)
        self.state.settings["modelDirectories"] = [
            {"id": "drive", "label": "Drive", "path": str(self.models), "enabled": True, "source": "user"},
            {"id": "other", "label": "Other", "path": str(self.other), "enabled": True, "source": "user"},
        ]
        self.state._library(force=True)

    def tearDown(self) -> None:
        self.state.shutdown()
        self.tmp.cleanup()

    @staticmethod
    def _add(folder: Path, name: str) -> None:
        (folder / name).write_bytes(b"GGUF" + b"\0" * 64)

    @staticmethod
    def _wait(state: ChaosEngineState) -> None:
        deadline = time.monotonic() + 10
        while (state._library_scan_started or not state._library_scan_done.is_set()) and time.monotonic() < deadline:
            time.sleep(0.01)

    def _names(self) -> set[str]:
        return {item["name"] for item in self.state._library()}

    def _folder(self, folder_id: str) -> dict:
        folders = self.state._settings_payload(self.state._library())["modelDirectories"]
        return next(item for item in folders if item["id"] == folder_id)

    def test_a_scan_that_ends_while_the_answer_is_made_is_not_ready_with_the_old_list(self) -> None:
        """The screen reads the workspace until it says "ready", so that answer has to hold what the scan found."""
        client = TestClient(create_app(state=self.state, api_token="t"))
        self._add(self.other, "Added-Q4_K_M.gguf")
        read = self.state._library

        def scan_ends_after_the_read() -> list:
            before = read()
            self.state.rescan_library()
            self._wait(self.state)
            return before

        self.state._library_scan_done.clear()  # the button was pressed
        with mock.patch.object(self.state, "_library", scan_ends_after_the_read):
            first = client.get("/api/workspace", headers={"Authorization": "Bearer t"}).json()
        self.assertEqual(first["libraryStatus"], "scanning")
        second = client.get("/api/workspace", headers={"Authorization": "Bearer t"}).json()
        self.assertEqual(second["libraryStatus"], "ready")
        self.assertIn("Added-Q4_K_M", {item["name"] for item in second["library"]})

    def test_the_route_answers_at_once_and_a_second_press_starts_nothing(self) -> None:
        release, calls = threading.Event(), []

        def slow(directories):
            calls.append(1)
            release.wait(10)
            return [{"name": "new", "path": str(self.other), "directoryPath": str(self.other)}]

        with mock.patch("backend_service.state._discover_local_models", side_effect=slow):
            client = TestClient(create_app(state=self.state, api_token="app-token"))
            client.headers.update({"Authorization": "Bearer app-token"})
            began = time.monotonic()
            first = client.post("/api/models/rescan")
            second = client.post("/api/models/rescan")
            self.assertLess(time.monotonic() - began, 5)
            self.assertEqual(first.json(), {"libraryStatus": "scanning", "started": True})
            self.assertEqual(second.json(), {"libraryStatus": "scanning", "started": False})
            self.assertEqual(self._names(), {"Qwen3-8B-Q4_K_M", "gemma-3-4b-it-Q4_K_M"})  # the old list, meanwhile
            release.set()
            self._wait(self.state)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self._names(), {"new"})

    def test_a_load_finds_a_model_copied_into_the_folder_since_the_last_scan(self) -> None:
        """AA-18: without a rescan the load said "isn't downloaded"."""
        client = TestClient(create_app(state=self.state, api_token="app-token"))
        client.headers.update({"Authorization": "Bearer app-token"})
        self._add(self.models, "copied-Q4_K_M.gguf")
        found = []

        def load(request):
            found.append(self.state._find_library_entry(request.path, request.modelRef))
            return {}

        with mock.patch.object(self.state, "load_model", load):
            answer = client.post("/api/models/load", json={"modelRef": "copied-Q4_K_M"})
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(found[0]["name"], "copied-Q4_K_M")
        # One that is nowhere is still refused, after one look; one that is known starts no scan.
        with mock.patch("backend_service.state._discover_local_models", return_value=[]) as scan:
            refused = client.post("/api/models/load", json={"modelRef": "nobody/nowhere"})
            self.assertEqual((refused.status_code, scan.call_count), (409, 1), refused.text)
        self.state._library(force=True)
        with mock.patch("backend_service.state._discover_local_models") as scan, \
                mock.patch.object(self.state, "load_model", return_value={}):
            client.post("/api/models/load", json={"modelRef": "copied-Q4_K_M"})
            scan.assert_not_called()

    def test_a_scan_that_was_already_running_reads_as_scanning_until_it_ends(self) -> None:
        release = threading.Event()
        with mock.patch("backend_service.state._discover_local_models", side_effect=lambda _d: release.wait(10) and []):
            self.state._kick_library_scan(force=True)  # a change of folders, say: the status says "ready" for these
            self.assertTrue(self.state._library_scan_done.is_set())
            self.assertFalse(self.state.rescan_library())
            self.assertFalse(self.state._library_scan_done.is_set())
            release.set()
            self._wait(self.state)
        self.assertTrue(self.state._library_scan_done.is_set())

    def test_an_older_scan_that_ends_does_not_say_the_newer_one_is_done(self) -> None:
        in_old, end_old, end_new = threading.Event(), threading.Event(), threading.Event()

        def scan(_directories):
            if not in_old.is_set():
                in_old.set()
                end_old.wait(10)
            else:
                end_new.wait(10)
            return []

        with mock.patch("backend_service.state._discover_local_models", side_effect=scan):
            old = threading.Thread(target=lambda: self.state._library(force=True))
            old.start()
            self.assertTrue(in_old.wait(5))
            self.assertTrue(self.state.rescan_library())
            end_old.set()
            old.join(5)
            self.assertFalse(self.state._library_scan_done.is_set())
            self.assertFalse(self.state.rescan_library())
            end_new.set()
            self._wait(self.state)
        self.assertTrue(self.state._library_scan_done.is_set())

    def test_a_new_file_is_found_and_a_deleted_one_goes(self) -> None:
        self._add(self.other, "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf")
        (self.other / "gemma-3-4b-it-Q4_K_M.gguf").unlink()
        self.assertTrue(self.state.rescan_library())
        self._wait(self.state)
        self.assertEqual(self._names(), {"Qwen3-8B-Q4_K_M", "Mistral-7B-Instruct-v0.3-Q4_K_M"})
        self.assertEqual(self._folder("other")["awayModelCount"], 0)

    def test_models_of_a_folder_that_is_away_are_counted_and_come_back_with_it(self) -> None:
        parked = Path(self.tmp.name) / "unplugged"
        shutil.move(str(self.drive), str(parked))
        self.assertEqual(self._names(), {"gemma-3-4b-it-Q4_K_M"})
        self.assertFalse(self.state._library_scan_started)  # a list read is no reason to scan while the drive is away
        for _ in range(2):
            self.assertTrue(self.state.rescan_library())
            self._wait(self.state)
            self.assertEqual(self._names(), {"gemma-3-4b-it-Q4_K_M"})
            self.assertEqual((self._folder("drive")["exists"], self._folder("drive")["awayModelCount"]), (False, 1))
        self.assertEqual({item["name"] for item in self.state._library(force=True)}, {"gemma-3-4b-it-Q4_K_M"})

        _save_settings(self.state.settings, self.state._settings_path)
        self.state.shutdown()
        self.state = ChaosEngineState(**self.kwargs)  # the app is started again, still without the drive
        self._wait(self.state)
        self.assertEqual((self._folder("drive")["exists"], self._folder("drive")["awayModelCount"]), (False, 1))

        shutil.move(str(parked), str(self.drive))
        self.assertEqual(self._names(), {"Qwen3-8B-Q4_K_M", "gemma-3-4b-it-Q4_K_M"})
        self.assertEqual(self._folder("drive")["awayModelCount"], 0)

    @unittest.skipIf(sys.platform == "win32" or not getattr(os, "geteuid", lambda: 1)(), "needs a folder that refuses its list")
    def test_models_of_a_folder_that_refuses_its_list_but_not_its_files_stay(self) -> None:
        self.models.chmod(0o311)
        both = {"Qwen3-8B-Q4_K_M", "gemma-3-4b-it-Q4_K_M"}
        for _ in range(2):
            self.assertTrue(self.state.rescan_library())
            self._wait(self.state)
            self.assertEqual(self._names(), both)
            self.assertEqual(self._folder("drive")["awayModelCount"], 0)  # they are listed, so none is said to be missing
        (self.models / "Qwen3-8B-Q4_K_M.gguf").unlink()
        self.assertEqual((self._names(), self._folder("drive")["awayModelCount"]), ({"gemma-3-4b-it-Q4_K_M"}, 1))

    def test_a_drive_that_goes_while_its_scan_ends_leaves_each_model_once(self) -> None:
        with mock.patch("backend_service.state._folder_reachable", return_value=False):
            self.assertTrue(self.state.rescan_library())
            self._wait(self.state)
        paths = [item["path"] for item in self.state._library_cache[1]]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(len(paths), 2)

    def test_adding_another_folder_while_one_is_away_does_not_forget_it(self) -> None:
        shutil.rmtree(self.drive)
        extra = Path(self.tmp.name) / "extra"
        extra.mkdir()
        client = TestClient(create_app(state=self.state, api_token="app-token"))
        folders = [*self.state.settings["modelDirectories"], {"id": "extra", "label": "Extra", "path": str(extra)}]
        response = client.patch("/api/settings", json={"modelDirectories": folders}, headers={"Authorization": "Bearer app-token"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self._folder("drive")["awayModelCount"], 1)

    def test_a_folder_taken_off_the_list_is_forgotten_even_while_away(self) -> None:
        shutil.rmtree(self.drive)
        self.state.settings["modelDirectories"] = self.state.settings["modelDirectories"][1:]
        self.assertTrue(self.state.rescan_library())
        self._wait(self.state)
        self.assertEqual({item["name"] for item in self.state._library_cache[1]}, {"gemma-3-4b-it-Q4_K_M"})

    def test_downloads_and_the_loaded_model_keep_their_state(self) -> None:
        download = {"repo": "a/b", "state": "downloading", "progress": 0.4}
        self.state._downloads["a/b"] = download
        loaded = mock.Mock()
        with mock.patch.object(self.state.runtime, "loaded_model", loaded):
            self.assertTrue(self.state.rescan_library())
            self._wait(self.state)
            self.assertIs(self.state.runtime.loaded_model, loaded)
        self.assertIs(self.state._downloads["a/b"], download)
        self.assertEqual(download, {"repo": "a/b", "state": "downloading", "progress": 0.4})


if __name__ == "__main__":
    unittest.main()
