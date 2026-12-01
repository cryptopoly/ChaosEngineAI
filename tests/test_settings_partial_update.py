"""A partial settings update keeps the settings it does not name, and saved favourites load back after a restart."""

import json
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
