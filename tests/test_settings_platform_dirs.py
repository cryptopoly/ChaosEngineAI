"""The default MLX cache folder is a Mac folder: off a Mac it is not listed (B0458)."""

from __future__ import annotations

import unittest
from unittest import mock

from backend_service.helpers import settings as settings_helpers


class MacOnlyDefaultTests(unittest.TestCase):
    def _ids(self, platform: str) -> list[str]:
        entries = [dict(entry) for entry in settings_helpers.DEFAULT_MODEL_DIRECTORIES]
        with mock.patch.object(settings_helpers.sys, "platform", platform):
            return [row["id"] for row in settings_helpers._normalize_model_directories(entries)]

    def test_mac_keeps_the_mlx_cache(self) -> None:
        self.assertIn("mlx-cache", self._ids("darwin"))

    def test_a_pc_drops_a_missing_default_mlx_cache(self) -> None:
        with mock.patch.object(settings_helpers.Path, "is_dir", return_value=False):
            self.assertNotIn("mlx-cache", self._ids("win32"))
            self.assertIn("hf-cache", self._ids("win32"))
            with mock.patch.object(settings_helpers.sys, "platform", "linux"):
                ids = [row["id"] for row in settings_helpers._default_model_directories()]
            self.assertNotIn("mlx-cache", ids)

    def test_a_user_folder_named_like_it_stays(self) -> None:
        entry = {"id": "mlx-cache", "label": "Mine", "path": "D:/mlx", "enabled": True, "source": "user"}
        with mock.patch.object(settings_helpers.sys, "platform", "win32"):
            rows = settings_helpers._normalize_model_directories([entry])
        self.assertEqual([row["label"] for row in rows], ["Mine"])
