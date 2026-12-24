"""A partial settings update keeps the settings it does not name, and saved favourites load back after a restart."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.state import ChaosEngineState
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot, make_test_client


class PartialSettingsUpdateTests(unittest.TestCase):
    def _client(self, settings_path: Path):
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=settings_path,
            benchmarks_path=settings_path.parent / "benchmark-history.json",
            chat_sessions_path=settings_path.parent / "chat-sessions.json",
        )
        state.runtime = FakeRuntime()
        return make_test_client(state), state

    def test_an_update_of_one_setting_keeps_the_others_and_a_restart_reads_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            client, state = self._client(path)
            client.patch("/api/settings", json={"autoStartServer": True, "favoriteModelRefs": ["org/a", "org/b"]})
            shared = Path(tmp) / "shared"
            self.assertEqual(client.post("/api/settings/lmstudio-dir", json={"path": str(shared)}).status_code, 200)
            state.settings["advancedLogprobs"] = True

            settings = client.patch("/api/settings", json={"locale": "de"}).json()["settings"]
            self.assertIs(settings["autoStartServer"], True)
            self.assertEqual(state.settings["lmstudioDir"], str(shared.resolve()))
            self.assertIs(state.settings["advancedLogprobs"], True)

            again, _ = self._client(path)
            settings = again.get("/api/settings").json()["settings"]
            self.assertIs(settings["autoStartServer"], True)
            self.assertEqual(settings["favoriteModelRefs"], ["org/a", "org/b"])
            self.assertEqual(settings["locale"], "de")
            self.assertEqual(again.get("/api/settings/storage").json()["lmstudioDir"], str(shared.resolve()))

    def test_a_small_max_tokens_is_kept_as_it_was_set(self):
        """The slider starts at 256 and the Max speed preset sets 2,048; both came back as 4,096."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            client, _ = self._client(path)
            saved = client.patch("/api/settings", json={"launchPreferences": {"maxTokens": 300, "contextTokens": 2048}})
            self.assertEqual(saved.json()["settings"]["launchPreferences"]["maxTokens"], 300)
            again, _ = self._client(path)
            launch = again.get("/api/settings").json()["settings"]["launchPreferences"]
            self.assertEqual((launch["maxTokens"], launch["contextTokens"]), (300, 2048))

    def test_a_new_model_folder_or_none_asks_for_a_restart_when_the_shell_named_the_old_one(self):
        """The shell starts the backend with HF_HOME, and at times HF_HUB_CACHE, set to the saved folder."""
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp).resolve() / "old", Path(tmp).resolve() / "new"
            shell = {"HF_HOME": str(old)}
            both = {**shell, "HF_HUB_CACHE": str(old / "hub")}
            for case, live, path, expected in (
                ("cleared", shell, "", True), ("cleared, both set", both, "", True),
                ("a new folder", shell, str(new), True), ("a new folder, both set", both, str(new), True),
                ("the same folder", both, str(old), False), ("cleared, none was set", {}, "", False),
                ("a first folder", {}, str(new), True),
            ):
                with self.subTest(case), mock.patch.dict("os.environ", live):
                    for name in {"HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"} - set(live):
                        os.environ.pop(name, None)
                    client, _ = self._client(Path(tmp) / "settings.json")
                    answer = client.post("/api/settings/storage", json={"hfCachePath": path}).json()
                    self.assertIs(answer["restartRequired"], expected)
                    # The screen asks again when it is opened, and has to show the same button.
                    self.assertIs(client.get("/api/settings/storage").json()["restartRequired"], expected)

    def test_after_the_restart_no_model_folder_waits_for_one(self):
        """The next backend runs with what was saved. A person's own HF_HOME with nothing saved here is no change."""
        with tempfile.TemporaryDirectory() as tmp:
            path, folder = Path(tmp) / "settings.json", Path(tmp).resolve() / "hf"
            for case, saved, live in (("saved", str(folder), folder), ("one beside it", str(folder), Path(f"{folder}2")),
                                      ("their own HF_HOME", "", folder)):
                with self.subTest(case), mock.patch.dict("os.environ", {"HF_HOME": str(live), "HF_HUB_CACHE": "", "HUGGINGFACE_HUB_CACHE": ""}):
                    path.write_text(json.dumps({"hfCachePath": saved}), encoding="utf-8")
                    client, _ = self._client(path)
                    self.assertIs(client.get("/api/settings/storage").json()["restartRequired"], case == "one beside it")

    @unittest.skipUnless(sys.platform == "win32", "a Windows drive path is only absolute on Windows")
    def test_a_windows_data_folder_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._client(Path(tmp) / "settings.json")
            target = "D:\\ChaosData"
            with mock.patch("backend_service.state.settings_state._migrate_data_directory", return_value={}) as migrate, \
                    mock.patch("backend_service.state.settings_state._save_data_location") as save:
                response = client.patch("/api/settings", json={"dataDirectory": target})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(migrate.called and save.called)
            self.assertIs(response.json()["restartRequired"], True)
            self.assertEqual(client.patch("/api/settings", json={"dataDirectory": "relative/data"}).status_code, 400)

    def test_changes_saved_with_a_data_folder_move_reach_the_new_folder(self):
        from backend_service.helpers.secret_store import secrets_path

        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old"
            old.mkdir()
            new = Path(tmp) / "new"
            client, _ = self._client(old / "settings.json")
            location = mock.Mock(data_dir=old.resolve(), bootstrap_dir=old.resolve())
            with mock.patch("backend_service.app.DATA_LOCATION", location), \
                    mock.patch("backend_service.state.settings_state._save_data_location"):
                client.patch("/api/settings", json={"huggingFaceToken": "hf_moveTest1234"})
                response = client.patch("/api/settings", json={"dataDirectory": str(new), "clockFormat": "12h"})
            self.assertEqual(response.status_code, 200, response.text)
            moved = json.loads((new / "settings.json").read_text(encoding="utf-8"))
            self.assertEqual(moved["clockFormat"], "12h")
            self.assertNotIn("hf_moveTest1234", (new / "settings.json").read_text(encoding="utf-8"))
            self.assertFalse((new / "secrets.json").exists())
            self.assertEqual(secrets_path(new.resolve() / "settings.json"), old.resolve() / "secrets.json")

    def test_a_saved_cache_path_is_not_shown_as_the_current_location_before_a_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, _ = self._client(Path(tmp) / "settings.json")
            running = Path(tmp) / "running-hf"
            saved = Path(tmp) / "new-hf"
            env = {"HF_HOME": str(running), "HF_HUB_CACHE": "", "HUGGINGFACE_HUB_CACHE": ""}
            with mock.patch.dict("os.environ", env):
                self.assertEqual(client.post("/api/settings/storage", json={"hfCachePath": str(saved)}).status_code, 200)
                snapshot = client.get("/api/settings/storage").json()
            self.assertEqual(snapshot["configuredPath"], str(saved.resolve()))
            self.assertEqual(snapshot["effectivePath"], str(running.resolve()))
            self.assertEqual(snapshot["effectiveHubPath"], str((running / "hub").resolve()))

    def test_favourites_in_the_file_are_cleaned_on_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"favoriteModelRefs": ["org/a", 3, "", "org/b"]}), encoding="utf-8")
            client, _ = self._client(path)
            self.assertEqual(client.get("/api/settings").json()["settings"]["favoriteModelRefs"], ["org/a", "org/b"])


if __name__ == "__main__":
    unittest.main()
