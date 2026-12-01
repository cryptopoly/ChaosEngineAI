"""API keys are saved apart from settings.json, in a folder that does not move with the data."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.helpers.secret_store import secrets_path
from backend_service.helpers.settings import DataLocation, _load_settings, _save_settings

TOKEN = "hf_test_token"
PROVIDER = {"id": "remote", "label": "Remote", "apiBase": "https://example.test/v1", "model": "m", "apiKey": "sk-test"}


class SecretStoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = mock.patch.dict(os.environ)  # loading a token exports it
        env.start()
        self.addCleanup(env.stop)

    def _load(self, path: Path) -> dict:
        return _load_settings(path, 8876, path.parent)

    def _settings(self, path: Path) -> dict:
        settings = self._load(path)
        settings.update(huggingFaceToken=TOKEN, remoteProviders=[dict(PROVIDER)])
        return settings

    def test_keys_are_not_written_to_the_settings_file_and_load_back(self):
        path = self.root / "settings.json"
        _save_settings(self._settings(path), path)
        text = path.read_text(encoding="utf-8")
        self.assertNotIn(TOKEN, text)
        self.assertNotIn("sk-test", text)
        loaded = self._load(path)
        self.assertEqual(loaded["huggingFaceToken"], TOKEN)
        self.assertEqual(loaded["remoteProviders"][0]["apiKey"], "sk-test")

    def test_keys_saved_by_an_earlier_build_move_out_on_load(self):
        path = self.root / "settings.json"
        path.write_text(json.dumps({"huggingFaceToken": TOKEN, "remoteProviders": [PROVIDER]}), encoding="utf-8")
        self.assertEqual(self._load(path)["huggingFaceToken"], TOKEN)
        self.assertNotIn(TOKEN, path.read_text(encoding="utf-8"))
        self.assertNotIn("sk-test", path.read_text(encoding="utf-8"))
        self.assertEqual(self._load(path)["remoteProviders"][0]["apiKey"], "sk-test")

    def test_clearing_the_token_stays_cleared(self):
        path = self.root / "settings.json"
        settings = self._settings(path)
        _save_settings(settings, path)
        settings["huggingFaceToken"] = ""
        _save_settings(settings, path)
        self.assertEqual(self._load(path)["huggingFaceToken"], "")

    def test_an_unreadable_settings_file_keeps_the_keys(self):
        path = self.root / "settings.json"
        _save_settings(self._settings(path), path)
        path.write_text("{", encoding="utf-8")
        self.assertEqual(self._load(path)["huggingFaceToken"], TOKEN)

    def test_a_moved_data_folder_holds_no_keys(self):
        home, moved = self.root / "home", self.root / "synced"
        (home / ".chaosengine").mkdir(parents=True)
        (home / ".chaosengine" / ".location.json").write_text(
            json.dumps({"dataDirectory": str(moved)}), encoding="utf-8")
        with mock.patch("pathlib.Path.home", return_value=home):
            location = DataLocation()
        path = location.settings_path
        _save_settings(self._settings(path), path)
        self.assertEqual(secrets_path(path), home / ".chaosengine" / "secrets.json")
        self.assertIn(TOKEN, secrets_path(path).read_text(encoding="utf-8"))
        for file in location.data_dir.rglob("*"):
            if file.is_file():
                self.assertNotIn(TOKEN, file.read_text(encoding="utf-8"), file.name)


if __name__ == "__main__":
    unittest.main()
