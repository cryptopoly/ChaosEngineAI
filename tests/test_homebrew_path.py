"""D0156: Setup install processes reach the Homebrew folders on macOS (PATH appended, never prepended)."""

from __future__ import annotations

import unittest
from unittest import mock

from backend_service.helpers.homebrew_path import with_homebrew_path

_FINDER_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


class HomebrewPathTests(unittest.TestCase):
    def test_a_finder_opened_mac_gets_both_folders_appended(self) -> None:
        env = with_homebrew_path({"PATH": _FINDER_PATH, "HOME": "/Users/x"}, platform="darwin")
        self.assertEqual(env["PATH"], _FINDER_PATH + ":/opt/homebrew/bin:/usr/local/bin")
        self.assertEqual(env["HOME"], "/Users/x")

    def test_folders_already_on_path_keep_their_place_and_are_not_repeated(self) -> None:
        path = "/usr/local/bin:/usr/bin:/opt/homebrew/bin"
        self.assertEqual(with_homebrew_path({"PATH": path}, platform="darwin")["PATH"], path)
        self.assertEqual(with_homebrew_path({"PATH": "/opt/homebrew/bin:/usr/bin"}, platform="darwin")["PATH"],
                         "/opt/homebrew/bin:/usr/bin:/usr/local/bin")

    def test_no_path_at_all(self) -> None:
        self.assertEqual(with_homebrew_path({}, platform="darwin")["PATH"], "/opt/homebrew/bin:/usr/local/bin")

    def test_other_platforms_are_unchanged(self) -> None:
        for platform in ("linux", "win32"):
            self.assertEqual(with_homebrew_path({"PATH": _FINDER_PATH}, platform=platform), {"PATH": _FINDER_PATH})

    def test_the_input_is_not_modified_and_os_environ_is_the_default(self) -> None:
        source = {"PATH": _FINDER_PATH}
        with_homebrew_path(source, platform="darwin")
        self.assertEqual(source, {"PATH": _FINDER_PATH})
        with mock.patch.dict("os.environ", {"PATH": _FINDER_PATH}, clear=True),                 mock.patch("backend_service.helpers.homebrew_path.sys.platform", "darwin"):
            self.assertTrue(with_homebrew_path()["PATH"].endswith(":/usr/local/bin"))


class InstallLaunchTests(unittest.TestCase):
    """Every Setup install that runs a script or brew passes the helper's environment."""

    def test_the_script_installers_use_it(self) -> None:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "backend_service" / "routes" / "setup"
        for name in ("_script_install_job.py", "_install_helpers.py"):
            self.assertIn("with_homebrew_path(", (root / name).read_text(encoding="utf-8"), name)
        for name in ("ltx2.py", "mflux.py", "mtplx.py", "tensorfold.py"):
            text = (root / name).read_text(encoding="utf-8")
            self.assertIn("run_install_script(", text, name)
            self.assertNotIn("Popen(", text, name)
        init = (root / "__init__.py").read_text(encoding="utf-8")
        self.assertEqual(init.count("env=with_homebrew_path()"), 1)
        # system-package installs (brew, the llama-server-turbo build) run through the background job module
        self.assertIn("with_homebrew_path()", (root / "system_install.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
