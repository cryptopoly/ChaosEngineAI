"""A pin change must re-run pip even when the old sounds environment still imports (FU-646)."""

from __future__ import annotations

import unittest
from unittest import mock

from backend_service import music_sound_env as env


class SoundPackPinTests(unittest.TestCase):
    def _run(self, marker):
        commands: list[list[str]] = []
        python = mock.Mock()
        python.exists.return_value = True
        with mock.patch.object(env, "lane_unavailable_reason", return_value=None), \
             mock.patch.object(env.music_env, "_python_supported", return_value=True), \
             mock.patch.object(env.music_env, "checkpoints_dir"), mock.patch.object(env.music_env, "library_dir"), \
             mock.patch.object(env.music_env, "tmp_dir"), mock.patch.object(env, "venv_python", return_value=python), \
             mock.patch.object(env, "read_marker", return_value=marker), mock.patch.object(env, "_verify", return_value={}), \
             mock.patch.object(env, "_write_marker"), mock.patch.object(env, "_with_sa3", return_value=True), \
             mock.patch.object(env, "_sa3_marker", return_value="new"), \
             mock.patch.object(env.shutil, "disk_usage", return_value=mock.Mock(free=1e12)), \
             mock.patch.object(env, "_run", side_effect=lambda c, *a, **k: commands.append(c) or ""):
            env._run_install()
        return commands

    def test_old_pin_reinstalls(self):
        commands = self._run({"version": env.SAT_VERSION, "sa3": "old"})
        self.assertTrue(any("--force-reinstall" in c for c in commands))

    def test_no_marker_reinstalls(self):
        commands = self._run(None)
        self.assertTrue(any("--force-reinstall" in c for c in commands))

    def test_current_pin_only_verifies(self):
        self.assertEqual(self._run({"version": env.SAT_VERSION, "sa3": "new"}), [])


if __name__ == "__main__":
    unittest.main()
