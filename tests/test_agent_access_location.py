"""The agent token lives in the profile folder, not the (possibly synced) data folder."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.mcp_bridge import access

_REAL_PATH = access._path
_REAL_LEGACY_PATH = access._legacy_path

class AgentAccessLocationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.profile = root / "profile" / "agent_access.json"
        self.legacy = root / "synced-data" / "agent_access.json"
        for name, target in (("_path", self.profile), ("_legacy_path", self.legacy)):
            patcher = mock.patch.object(access, name, lambda target=target: target)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_path_is_the_profile_folder_whatever_the_data_folder(self):
        from backend_service.app import DATA_LOCATION

        with mock.patch.object(DATA_LOCATION, "data_dir", Path("/elsewhere/synced")):
            self.assertEqual(_REAL_PATH(), Path(DATA_LOCATION.bootstrap_dir) / "agent_access.json")
        self.assertIsNone(_REAL_LEGACY_PATH())  # under pytest the real data folder is never read

    def test_new_token_is_written_to_the_profile_only(self):
        token = access.get_token()
        self.assertEqual(json.loads(self.profile.read_text(encoding="utf-8"))["token"], token)
        self.assertFalse(self.legacy.exists())

    def test_token_in_the_old_data_folder_carries_over_once(self):
        self.legacy.parent.mkdir(parents=True)
        self.legacy.write_text(json.dumps({"enabled": True, "token": "old-token", "scopes": ["read"]}), encoding="utf-8")
        self.assertTrue(access.is_enabled())
        self.assertEqual(access.get_token(), "old-token")
        self.assertEqual(json.loads(self.profile.read_text(encoding="utf-8"))["token"], "old-token")
        self.assertFalse(self.legacy.is_file())  # the live token no longer sits in the (maybe synced) data folder
        # Once in the profile, an old copy is no longer read.
        rotated = access.rotate_token()
        self.legacy.write_text(json.dumps({"token": "stale"}), encoding="utf-8")
        self.assertEqual(access.get_token(), rotated)

    def test_profile_file_wins_over_the_old_one(self):
        for path, token in ((self.profile, "profile-token"), (self.legacy, "legacy-token")):
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"token": token}), encoding="utf-8")
        self.assertEqual(access.get_token(), "profile-token")


if __name__ == "__main__":
    unittest.main()
