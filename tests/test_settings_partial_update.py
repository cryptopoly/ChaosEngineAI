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

    def test_max_tokens_below_the_default_stays_as_it_was_chosen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            client, state = self._client(path)
            chosen = {**client.get("/api/settings").json()["settings"]["launchPreferences"], "maxTokens": 1024}
            saved = client.patch("/api/settings", json={"launchPreferences": chosen}).json()["settings"]
            self.assertEqual(saved["launchPreferences"]["maxTokens"], 1024)
            again, _state = self._client(path)
            self.assertEqual(again.get("/api/settings").json()["settings"]["launchPreferences"]["maxTokens"], 1024)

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

    def test_accepting_the_terms_is_not_a_settings_change_in_the_feed(self):
        with tempfile.TemporaryDirectory() as tmp:
            client, state = self._client(Path(tmp) / "settings.json")
            feed = lambda: [item["title"] for item in state.activity]
            before = feed()
            saved = client.patch("/api/settings", json={"termsAcceptedVersion": 1}).json()["settings"]
            self.assertEqual(saved["termsAcceptedVersion"], 1)
            self.assertEqual(feed(), before)
            client.patch("/api/settings", json={"termsAcceptedVersion": 1, "locale": "de"})
            self.assertEqual(feed()[0], "Settings updated")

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



class ModelDirectoryChangeTests(unittest.TestCase):
    """MS-18: one change at a time, on the list as it is saved now."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.models = self.root / "Models"
        self.models.mkdir()
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=lambda: [],
            settings_path=self.root / "settings.json", benchmarks_path=self.root / "benchmark-history.json",
            chat_sessions_path=self.root / "chat-sessions.json",
        )
        state.runtime = FakeRuntime()
        self.client = make_test_client(state)

    def _change(self, **change):
        return self.client.patch("/api/settings", json={"modelDirectoryChange": change})

    def _listed(self) -> dict[str, dict]:
        entries = self.client.get("/api/settings").json()["settings"]["modelDirectories"]
        return {entry["label"]: entry for entry in entries if entry["source"] == "user"}

    def _refused(self, status: int, key: str, **change):
        before = self._listed()
        response = self._change(**change)
        self.assertEqual((response.status_code, response.json()["detail"]["say"]["key"]), (status, f"modelDirectory.{key}"))
        self.assertEqual(self._listed(), before)

    def test_two_windows_keep_each_others_folders(self):
        other = self.root / "Other"
        other.mkdir()
        self.assertEqual(self._change(action="add", label="A dir", path=str(self.models)).status_code, 200)
        # The second window was opened before: it knows nothing of "A dir".
        self.assertEqual(self._change(action="add", label="B dir", path=f" {other} ").status_code, 200)
        listed = self._listed()
        self.assertEqual({label: entry["path"] for label, entry in listed.items()},
                         {"A dir": str(self.models), "B dir": str(other)})
        self.assertNotEqual(listed["A dir"]["id"], listed["B dir"]["id"])
        self.assertEqual(self._change(action="update", id=listed["A dir"]["id"], enabled=False).status_code, 200)
        self.assertEqual(self._change(action="remove", id=listed["B dir"]["id"]).status_code, 200)
        self.assertEqual({label: entry["enabled"] for label, entry in self._listed().items()}, {"A dir": False})
        # Taken out in one window: gone in the other too, which says so when it changes it and is content when it removes it.
        self._refused(404, "gone", action="update", id=listed["B dir"]["id"], enabled=False)
        self.assertEqual(self._change(action="remove", id=listed["B dir"]["id"]).status_code, 200)

    def test_a_folder_listed_already_a_file_and_half_a_path_are_refused(self):
        self._change(action="add", label="Mine", path=str(self.models))
        for same in (self.models, f"{self.models}{os.sep}", self.models / ".." / "Models"):
            self._refused(409, "listed", action="add", label="Again", path=str(same))
        self._refused(409, "listed", action="add", label="Cache", path="~/.cache/huggingface/hub")
        file = self.models / "tiny.gguf"
        file.write_bytes(b"GGUF")
        self._refused(400, "file", action="add", label="File", path=str(file))
        for half in ("Models", "", "."):
            self._refused(400, "relative", action="add", label="Half", path=half)
        self._refused(400, "file", action="update", id=self._listed()["Mine"]["id"], path=str(file))
        self.assertEqual(self._change(action="update", id=self._listed()["Mine"]["id"], path=str(self.models)).status_code, 200)

    def test_a_link_to_a_listed_folder_is_the_same_folder(self):
        self._change(action="add", label="Mine", path=str(self.models))
        link = self.root / "link"
        try:
            link.symlink_to(self.models, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        self._refused(409, "listed", action="add", label="Link", path=str(link))

    def test_a_folder_that_is_not_there_now_can_be_added(self):
        self.assertEqual(self._change(action="add", label="Drive", path=str(self.root / "unplugged")).status_code, 200)
        self.assertIs(self._listed()["Drive"]["exists"], False)
        self._refused(409, "listed", action="add", label="Again", path=str(self.root / "unplugged"))

    def test_a_program_that_sends_the_whole_list_gets_the_same_answers(self):
        current = self.client.get("/api/settings").json()["settings"]["modelDirectories"]
        folders = [{key: entry[key] for key in ("id", "label", "path", "enabled", "source")} for entry in current]
        mine = {"id": "m", "label": "Mine", "path": str(self.models)}
        self.assertEqual(self.client.patch("/api/settings", json={"modelDirectories": [*folders, mine]}).status_code, 200)
        twice = self.client.patch("/api/settings", json={"modelDirectories": [*folders, mine, {
            "id": "n", "label": "Twice", "path": str(self.models / ".." / "Models")}]})
        self.assertEqual(twice.status_code, 409)
        self.assertEqual(list(self._listed()), ["Mine"])


if __name__ == "__main__":
    unittest.main()
