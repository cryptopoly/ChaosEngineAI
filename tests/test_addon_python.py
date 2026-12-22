"""The engines with their own venv (mflux, ltx-2-mlx, MTPLX, TensorFold) outlive an app update.

Every test builds real, tiny venvs on a fake unpacked runtime in a temporary folder; nothing is downloaded.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service import ltx2_mlx_runtime
from backend_service.helpers import addon_python
from backend_service.image_runtime import mflux_engine
from backend_service.inference import capabilities, mtplx_engine, tensorfold_engine
from backend_service.inference.base import BackendCapabilities
from backend_service.routes.setup import ltx2, mflux, mtplx, tensorfold

PYTHON_FOLDER = f"python{sys.version_info[0]}.{sys.version_info[1]}"


def _tree(root: Path) -> dict[str, object]:
    """Every file and link below ``root``, with what it holds or points to."""
    return {
        str(path.relative_to(root)): os.readlink(path) if path.is_symlink() else path.read_bytes()
        for path in root.rglob("*")
        if path.is_symlink() or path.is_file()
    }


class _UnpackedRuntime(unittest.TestCase):
    """A backend that runs on the ``new`` runtime, with the one before it (``old``) still on disk."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name).resolve()
        self.data = self.tmp / "home" / ".chaosengine"
        self.runtimes = self.tmp / "chaosengine-embedded-runtime"
        self.old = self._runtime("old")
        self.new = self._runtime("new")
        self._patch(mock.patch.object(Path, "home", return_value=self.tmp / "home"))
        self._patch(mock.patch.object(sys, "base_prefix", str(self.new)))

    def _patch(self, patcher) -> None:
        patcher.start()
        self.addCleanup(patcher.stop)

    def _runtime(self, build: str) -> Path:
        home = self.runtimes / f"darwin-aarch64-{build}" / "python" / "home"
        (home / "bin").mkdir(parents=True)
        (home / "bin" / "python3").symlink_to(sys._base_executable)
        return home


@unittest.skipIf(os.name == "nt", "bash installers, Apple Silicon only")
class RepairTests(_UnpackedRuntime):
    def setUp(self) -> None:
        super().setUp()
        self.venv = self.data / "mflux-venv"
        version_file = self.data / "bin" / "mflux.version"
        self._patch(mock.patch.object(mflux_engine, "MFLUX_VENV_DIR", self.venv))
        self._patch(mock.patch.object(mflux_engine, "MFLUX_VERSION_FILE", version_file))
        self._patch(mock.patch.object(mflux_engine, "_apple_silicon", return_value=True))
        self._build(self.old)
        version_file.parent.mkdir(parents=True)
        version_file.write_text("0.25.0\n", encoding="utf-8")

    def _build(self, python_home: Path) -> None:
        python = sys._base_executable
        subprocess.run([python, "-m", "venv", "--without-pip", str(self.venv)], check=True)
        # This machine's Python names itself in the venv it makes, wherever it is called from. The packaged one is
        # relocatable and names its own folder, so the same link and lines are written here by hand.
        for link in (self.venv / "bin").glob("python*"):
            if os.path.isabs(os.readlink(link)):
                link.unlink()
                link.symlink_to(python_home / "bin" / "python3")
        config = self.venv / "pyvenv.cfg"
        text = config.read_text(encoding="utf-8")
        config.write_text(text.replace(os.path.dirname(python), str(python_home / "bin")), encoding="utf-8")
        (self.venv / "bin" / "mflux-generate").write_text("", encoding="utf-8")
        (self.venv / "lib" / PYTHON_FOLDER / "site-packages" / "engine_code.py").write_text("OK = 'engine'\n")

    def _prune(self) -> None:
        shutil.rmtree(self.old.parents[1])

    def _assert_engine_runs(self) -> None:
        out = subprocess.run(
            [str(self.venv / "bin" / "python"), "-c", "import engine_code; print(engine_code.OK)"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(out.stdout.strip(), "engine")
        self.assertNotIn("chaosengine-embedded-runtime", (self.venv / "pyvenv.cfg").read_text(encoding="utf-8"))
        self.assertTrue(mflux_engine.MfluxImageEngine().probe()["available"])

    def test_a_venv_whose_runtime_is_gone_works_again_with_the_packages_it_had(self) -> None:
        self._prune()
        self.assertFalse(mflux_engine.is_installed())
        addon_python.repair_addon_venvs()
        self._assert_engine_runs()

    def test_a_venv_repaired_before_its_runtime_goes_outlives_it(self) -> None:
        addon_python.repair_addon_venvs()
        self._prune()
        self._assert_engine_runs()

    def test_a_venv_of_another_python_version_is_left_alone_and_reads_as_not_installed(self) -> None:
        (self.venv / "lib" / PYTHON_FOLDER).rename(self.venv / "lib" / "python3.0")
        self._prune()
        before = _tree(self.venv)
        addon_python.repair_addon_venvs()
        self.assertEqual(_tree(self.venv), before)
        self.assertFalse(mflux_engine.is_installed())
        probe = mflux_engine.MfluxImageEngine().probe()
        self.assertFalse(probe["available"])
        self.assertIn("Install it again", probe["reason"])

    def test_a_repair_that_fails_puts_the_venv_back_as_it_was(self) -> None:
        self._prune()
        before = _tree(self.venv)
        broken = self.tmp / "broken-python"
        broken.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
        broken.chmod(0o755)
        with mock.patch.object(addon_python, "lasting_python", return_value=str(broken)), \
                self.assertLogs(addon_python.logger, "WARNING"):
            addon_python.repair_addon_venvs()
        self.assertEqual(_tree(self.venv), before)
        self.assertFalse(mflux_engine.is_installed())

    def _repair_with(self, script: str) -> None:
        """A repair whose Python is this shell script: called with ``-m venv --upgrade``, then as ``bin/python -c``."""
        python = self.tmp / "scripted-python"
        python.write_text(f"#!/bin/sh\nVENV='{self.venv}'\n{script}\n", encoding="utf-8")
        python.chmod(0o755)
        with mock.patch.object(addon_python, "lasting_python", return_value=str(python)), \
                self.assertLogs(addon_python.logger, "WARNING"):
            addon_python.repair_addon_venvs()

    def test_a_repair_that_fails_after_its_upgrade_puts_the_venv_back_too(self) -> None:
        self._prune()
        before = _tree(self.venv)
        self._repair_with(
            '[ "$1" = -m ] || exit 3\n'
            "echo 'command = python3 -m venv --without-pip --upgrade /venv' > \"$VENV/pyvenv.cfg\""
        )
        self.assertEqual(_tree(self.venv), before)

    def test_a_repair_that_fails_leaves_an_install_that_replaced_the_venv_alone(self) -> None:
        # The install uses the same lasting Python, so its links have the repair's target. In the second round the
        # upgrade writes its lines over the install's.
        self._prune()
        installed = self.tmp / "installed"
        shutil.copytree(self.venv, installed, symlinks=True)
        for link in (installed / "bin").glob("python*"):
            if os.path.isabs(os.readlink(link)):
                link.unlink()
                link.symlink_to(self.tmp / "scripted-python")
        for options in ("", "--without-pip --upgrade "):
            with self.subTest(options):
                (installed / "pyvenv.cfg").write_text(f"command = python3 -m venv {options}/venv\n", encoding="utf-8")
                shutil.rmtree(self.venv)
                self._build(self.old)
                self._repair_with(f"rm -rf \"$VENV\"; cp -R '{installed}' \"$VENV\"; exit 3")
                self.assertEqual(_tree(self.venv), _tree(installed))

    def test_a_repair_that_fails_leaves_an_install_that_kept_the_links_alone(self) -> None:
        # ``python -m venv`` over a venv keeps the links it finds, so this install runs on the one the repair set.
        self._prune()
        self._repair_with("echo 'command = python3 -m venv /venv' > \"$VENV/pyvenv.cfg\"; exit 3")
        self.assertEqual((self.venv / "pyvenv.cfg").read_text(encoding="utf-8"), "command = python3 -m venv /venv\n")
        self.assertTrue((self.venv / "bin" / "python").exists())

    def test_a_source_checkout_changes_no_venv(self) -> None:
        self._prune()
        before = _tree(self.venv)
        with mock.patch.object(sys, "base_prefix", "/usr/local"):
            addon_python.repair_addon_venvs()
        self.assertEqual(_tree(self.venv), before)

    def test_a_venv_on_a_python_that_stays_is_not_touched(self) -> None:
        shutil.rmtree(self.venv)
        own = self.tmp / "own-python"
        (own / "bin").mkdir(parents=True)
        (own / "bin" / "python3").symlink_to(sys._base_executable)
        self._build(own)
        before = _tree(self.venv)
        addon_python.repair_addon_venvs()
        self.assertEqual(_tree(self.venv), before)
        self.assertFalse((self.data / "voice-python").exists())  # and no Python was copied for it


class NotInstalledTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "Apple Silicon only")
    def test_ltx2_with_a_dead_python_reads_as_not_installed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            venv, version_file = Path(tmp) / "ltx2-venv", Path(tmp) / "ltx2.version"
            (venv / "bin").mkdir(parents=True)
            (venv / "bin" / "ltx-2-mlx").write_text("", encoding="utf-8")
            (venv / "bin" / "python").symlink_to(Path(tmp) / "gone" / "python3")
            version_file.write_text("0.18.0\n", encoding="utf-8")
            with mock.patch.object(ltx2_mlx_runtime, "LTX2_VENV_DIR", venv), \
                    mock.patch.object(ltx2_mlx_runtime, "LTX2_VERSION_FILE", version_file), \
                    mock.patch.object(ltx2_mlx_runtime, "_apple_silicon", return_value=True):
                self.assertFalse(ltx2_mlx_runtime.is_installed())
                status = ltx2_mlx_runtime.Ltx2MlxVideoEngine().probe()
        self.assertFalse(status.realGenerationAvailable)
        self.assertIn("Install it again", status.message)

    @unittest.skipIf(os.name == "nt", "Apple Silicon only")
    def test_mtplx_and_tensorfold_say_that_their_python_is_gone(self) -> None:
        for route, status, engine in ((mtplx, mtplx.mtplx_status, "MTPLX"), (tensorfold, tensorfold.tensorfold_status, "TensorFold")):
            with self.subTest(engine), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(route, f"_{engine.upper()}_VENV_DIR", Path(tmp) / "venv"), \
                    mock.patch.object(route, f"_{engine.upper()}_VERSION_FILE", Path(tmp) / "the.version"), \
                    mock.patch.object(tensorfold, "_apple_silicon", lambda: True), \
                    mock.patch("backend_service.inference._tensorfold_native.find_binary", lambda environ=None: None):
                self.assertEqual((status()["installed"], status()["reason"]), (False, None))  # never installed
                folder = Path(tmp) / "venv" / "bin"
                folder.mkdir(parents=True)
                (folder / "tensorfold").touch()
                (Path(tmp) / "the.version").write_text("1.2.3\n", encoding="utf-8")
                (folder / "python").symlink_to(sys._base_executable)
                self.assertEqual((status()["installed"], status()["reason"]), (True, None))
                (folder / "python").unlink()
                (folder / "python").symlink_to(Path(tmp) / "gone" / "python3")
                self.assertFalse(status()["installed"])
                self.assertEqual(status()["reason"], f"{engine} no longer works: the Python it was installed with is gone. "
                                                     "Install it again from the launch settings.")

    @unittest.skipIf(os.name == "nt", "Apple Silicon only")
    def test_a_native_tensorfold_hides_an_older_install_whose_python_is_gone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(tensorfold, "_TENSORFOLD_VENV_DIR", Path(tmp)), \
                mock.patch("backend_service.routes.setup.tensorfold_native.native_status", return_value={
                    "installed": True, "version": "1.0", "binary": "/x", "gate": {"offered": True}, "families": []}), \
                mock.patch.object(tensorfold, "_use_native_status", lambda: True):
            (Path(tmp) / "bin").mkdir()
            (Path(tmp) / "bin" / "python").symlink_to(Path(tmp) / "gone")
            self.assertIsNone(tensorfold.tensorfold_status()["reason"])

    @unittest.skipIf(os.name == "nt", "Apple Silicon only")
    def test_both_engines_tell_a_python_that_is_gone_from_an_install_that_never_was(self) -> None:
        nothing = BackendCapabilities(pythonExecutable=sys.executable, mlxAvailable=True, mlxLmAvailable=True, mlxUsable=True)
        arguments = dict.fromkeys((
            "model_ref", "model_name", "canonical_repo", "source", "backend", "path", "runtime_target", "cache_strategy", "cache_bits",
            "fp16_layers", "fused_attention", "fit_model_in_memory", "context_tokens"))
        for name, engine, binary in (("MTPLX", mtplx_engine.MtplxEngine(nothing), "_mtplx_bin"),
                                     ("TensorFold", tensorfold_engine.TensorFoldEngine(nothing), "_tensorfold_bin")):
            with tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(sys.modules[type(engine).__module__], f"_{name.upper()}_VENV", Path(tmp)):
                starts = (lambda: engine.load_model(**arguments), getattr(engine, binary))
                for start in starts:
                    with self.subTest(f"{name} never installed"), self.assertRaisesRegex(RuntimeError, f"^{name} is not installed"):
                        start()
                (Path(tmp) / "bin").mkdir()
                (Path(tmp) / "bin" / "python").symlink_to(Path(tmp) / "gone")
                for start in starts:
                    with self.subTest(f"{name}: its Python is gone"), self.assertRaisesRegex(RuntimeError, f"^{name} no longer works: the Python"):
                        start()

    def test_the_repair_knows_the_folder_of_every_engine(self) -> None:
        folders = {
            mflux_engine.MFLUX_VENV_DIR.name, ltx2_mlx_runtime.LTX2_VENV_DIR.name,
            capabilities._MTPLX_VENV.name, capabilities._TENSORFOLD_VENV.name,
        }
        self.assertEqual(set(addon_python.ADDON_VENVS), folders)


@unittest.skipIf(os.name == "nt", "bash installers, Apple Silicon only")
class InstallerPythonTests(_UnpackedRuntime):
    def _python_given_to(self, route) -> str:
        """Run ``route``'s install job with a script that only notes the PYTHON it was given."""
        noted = self.tmp / "noted.txt"
        script = self.tmp / "install.sh"
        script.write_text(f'echo "${{PYTHON-unset}}" > "{noted}"\n', encoding="utf-8")
        job = type(route._JOB)()
        with mock.patch.object(route, "_INSTALL_SCRIPT", script), mock.patch.object(route, "_JOB", job), \
                mock.patch.dict(os.environ):
            os.environ.pop("PYTHON", None)
            route._job_worker(*([[]] if route is tensorfold else []))  # its extras: none
        self.assertEqual(job.phase, "done", job.error)
        return noted.read_text(encoding="utf-8").strip()

    def test_new_installs_are_built_on_a_python_that_stays(self) -> None:
        for route in (mflux, ltx2, mtplx, tensorfold):
            with self.subTest(route.__name__):
                python = self._python_given_to(route)
                self.assertTrue(python.startswith(str(self.data / "voice-python")), python)
                self.assertTrue(Path(python).exists())

    def test_a_source_checkout_keeps_the_choice_of_the_script(self) -> None:
        with mock.patch.object(sys, "base_prefix", "/usr/local"):
            for route in (mflux, ltx2, mtplx, tensorfold):
                with self.subTest(route.__name__):
                    self.assertEqual(self._python_given_to(route), "unset")

    def test_the_mtplx_script_takes_a_python_in_a_folder_with_a_space(self) -> None:
        python = self.tmp / "a folder" / "python3"
        python.parent.mkdir()
        # Says arm64, then 3.12, then refuses to build the venv: all this test needs.
        python.write_text(
            '#!/bin/sh\ncase "$2" in\n*machine*) echo arm64 ;;\n*version_info*) echo 3.12 ;;\n*) echo "venv asked for"; exit 9 ;;\nesac\n',
            encoding="utf-8",
        )
        python.chmod(0o755)
        script = Path(mtplx.__file__).parents[3] / "scripts" / "install-mtplx.sh"
        run = subprocess.run(
            ["bash", str(script)], capture_output=True, text=True,
            env={**os.environ, "HOME": str(self.tmp / "home"), "PYTHON": str(python)},
        )
        self.assertIn("venv asked for", run.stdout + run.stderr)
        self.assertEqual(run.returncode, 9)


class StartTests(unittest.TestCase):
    def test_the_repair_runs_when_the_backend_starts(self) -> None:
        import threading

        from fastapi.testclient import TestClient

        from backend_service.app import create_app

        ran = threading.Event()
        with mock.patch.object(addon_python, "repair_addon_venvs", ran.set), \
                mock.patch("backend_service.app._reconcile_storyboards"), \
                TestClient(create_app(state=mock.MagicMock(), api_token="test")):
            self.assertTrue(ran.wait(10))


if __name__ == "__main__":
    unittest.main()
