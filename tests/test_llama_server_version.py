"""llama-server ``--version`` parsing for the Setup status route (old and b12649+ formats)."""

import subprocess
import unittest
from pathlib import Path
from unittest import mock

from backend_service.routes.setup import llama_server


def _proc(stderr: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr=stderr)


class VersionStringTests(unittest.TestCase):
    def test_old_format(self):
        with mock.patch.object(llama_server.subprocess, "run", return_value=_proc("version: 12441 (164ab018f)\n")):
            self.assertEqual(llama_server._version_string(Path("x")), ("12441 (164ab018f)", "12441"))

    def test_b12649_format(self):
        blob = "version: 1.0.0-dev (build 12649, commit 1f8baae28)\nbuilt with Clang 22.1.8 for Windows x86_64\n"
        with mock.patch.object(llama_server.subprocess, "run", return_value=_proc(blob)):
            self.assertEqual(llama_server._version_string(Path("x")), ("12649 (1f8baae28)", "12649"))


class UpgradeHintTests(unittest.TestCase):
    def test_windows_and_linux_point_at_the_app_installer(self):
        for system in ("Windows", "Linux"):
            with mock.patch.object(llama_server.platform, "system", return_value=system):
                hint = llama_server._upgrade_command()
            text = " ".join(str(value) for value in hint.values()).lower()
            self.assertIn("cuda build for chat models (nvidia)", text)
            self.assertIsNone(hint["command"])
            for manager in ("scoop", "winget", "chocolatey", "curl"):
                self.assertNotIn(manager, text)

    def test_mac_keeps_homebrew(self):
        with mock.patch.object(llama_server.platform, "system", return_value="Darwin"):
            self.assertEqual(llama_server._upgrade_command()["command"], "brew upgrade llama.cpp")


if __name__ == "__main__":
    unittest.main()
