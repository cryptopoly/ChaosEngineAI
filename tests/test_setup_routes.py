"""Tests for the setup routes — package installation, turbo update check."""

import json
import os
import sys
import tempfile
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.routes.setup._gpu_pins import torch_specs
from backend_service.routes.setup import _installable_system_packages
from backend_service.app import create_app
from backend_service.routes.setup import _cleanup_mlx_video_shadow_metadata
from backend_service.state import ChaosEngineState

TEST_API_TOKEN = "test-api-token"


def own_sys_and_subprocess(case: unittest.TestCase) -> None:
    """B1419: give the setup route modules their own ``sys`` and ``subprocess`` names for ``case``. The tests patch
    ``<module>.sys.platform`` and ``<module>.subprocess.run``; through the shared modules that changed them for every
    thread, so another thread's subprocess call (a hardware read) was counted, or saw another platform."""
    import importlib
    from types import SimpleNamespace

    for name in ("backend_service.routes.setup", "backend_service.routes.setup._install_helpers"):
        module = importlib.import_module(name)
        for attr, real in (("sys", sys), ("subprocess", subprocess)):
            patcher = mock.patch.object(module, attr, SimpleNamespace(**vars(real)))
            patcher.start()
            case.addCleanup(patcher.stop)


class RuntimePathTests(unittest.TestCase):
    def test_env_extras_are_inserted_on_sys_path(self):
        from backend_service.runtime_paths import ensure_extras_on_sys_path

        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp) / "site-packages"
            extras.mkdir()
            original_sys_path = list(sys.path)
            try:
                with mock.patch.dict(os.environ, {"CHAOSENGINE_EXTRAS_SITE_PACKAGES": str(extras)}):
                    inserted = ensure_extras_on_sys_path()
                    self.assertEqual(os.environ["PYTHONPATH"].split(os.pathsep)[0], str(extras))
                self.assertEqual(inserted, [extras])
                self.assertIn(str(extras), sys.path)
            finally:
                sys.path[:] = original_sys_path

    def test_legacy_tauri_app_data_extras_are_import_candidates(self):
        # ``_user_data_base`` only consults ``LOCALAPPDATA`` when
        # ``sys.platform == "win32"``. On macOS dev boxes and the
        # ubuntu-latest CI runner that branch is skipped, so just
        # patching the env var leaves the legacy candidate path
        # rooted at the host's real ``~/Library/Application Support``
        # / ``~/.local/share`` instead of the temp dir we created
        # below — and the assertion fails because the legacy dir we
        # mkdir'd isn't where the helper looks. Patch
        # ``sys.platform`` to ``win32`` for the duration of this test
        # so the Windows branch is exercised regardless of host OS.
        from backend_service import runtime_paths
        from backend_service.runtime_paths import ensure_extras_on_sys_path

        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "com.chaosengineai.desktop" / "extras" / tag / "site-packages"
            legacy.mkdir(parents=True)
            original_sys_path = list(sys.path)
            try:
                with mock.patch.object(runtime_paths.sys, "platform", "win32"), \
                    mock.patch.dict(
                        os.environ,
                        {"LOCALAPPDATA": tmp, "CHAOSENGINE_EXTRAS_SITE_PACKAGES": ""},
                        clear=False,
                    ):
                    inserted = ensure_extras_on_sys_path()
                self.assertIn(legacy, inserted)
                self.assertIn(str(legacy), sys.path)
            finally:
                sys.path[:] = original_sys_path


def _fake_system_snapshot():
    return {
        "platform": "Darwin",
        "arch": "arm64",
        "hardwareSummary": "Test Machine",
        "backendLabel": "test",
        "appVersion": "0.0.0-test",
        "availableCacheStrategies": [],
        "dflash": {"available": False, "mlxAvailable": False, "vllmAvailable": False, "supportedModels": []},
        "vllmAvailable": False,
        "mlxAvailable": False,
        "mlxLmAvailable": False,
        "mlxUsable": False,
        "ggufAvailable": True,
        "converterAvailable": False,
        "nativePython": "/usr/bin/python3",
        "llamaServerPath": "/usr/local/bin/llama-server",
        "llamaServerTurboPath": None,
        "llamaCliPath": None,
        "nativeRuntimeMessage": None,
        "totalMemoryGb": 64,
        "availableMemoryGb": 32,
        "usedMemoryGb": 32,
        "swapUsedGb": 0,
        "swapTotalGb": 0,
        "compressedMemoryGb": 0,
        "memoryPressurePercent": 50.0,
        "cpuUtilizationPercent": 10.0,
        "gpuUtilizationPercent": None,
        "spareHeadroomGb": 26.0,
        "battery": None,
        "runningLlmProcesses": [],
        "uptimeMinutes": 1.0,
    }


class FakeRuntime:
    """Minimal runtime stub for setup route tests."""

    class _Caps:
        pythonExecutable = "/usr/bin/python3"

        def to_dict(self):
            return {"pythonExecutable": self.pythonExecutable, "ggufAvailable": True}

    capabilities = _Caps()

    def refresh_capabilities(self, *, force=False):
        return self.capabilities

    def status(self, **kwargs):
        return {"engine": "mock", "loadedModel": None, "nativeBackends": {}}


class SetupRouteTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        state = ChaosEngineState(
            system_snapshot_provider=_fake_system_snapshot,
            settings_path=Path(self.tempdir.name) / "settings.json",
            benchmarks_path=Path(self.tempdir.name) / "benchmarks.json",
            chat_sessions_path=Path(self.tempdir.name) / "chats.json",
        )
        state.runtime = FakeRuntime()
        # Several tests patch ``subprocess.run`` for the whole process. On a Mac the capability refresh after an
        # install reads ``sysctl iogpu.wired_limit_mb`` through it, which those mocks counted or answered.
        wired = mock.patch("backend_service.helpers.hardware_class._wired_limit_gb", return_value=None)
        wired.start()
        self.addCleanup(wired.stop)
        own_sys_and_subprocess(self)
        self.client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
        self.client.headers.update({"Authorization": f"Bearer {TEST_API_TOKEN}"})

    def tearDown(self):
        self.tempdir.cleanup()

    # ------------------------------------------------------------------
    # Pip package install
    # ------------------------------------------------------------------

    def test_manual_install_packages_answer_400_with_instructions(self):
        for package in ("nunchaku", "sageattention"):
            response = self.client.post("/api/setup/install-package", json={"package": package})
            self.assertEqual(response.status_code, 400, package)
            self.assertIn("GitHub", str(response.json()["detail"]), package)

    def test_mflux_is_sent_to_a_command_that_runs(self):
        """No install puts chaosengine-cli on the path, so the answer gives the whole line."""
        from backend_service.helpers.torch_status import cli_command

        resp = self.client.post("/api/setup/install-package", json={"package": "mflux"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn(f"or run {cli_command('mflux-install')} in a terminal.", resp.json()["detail"]["message"])

    def test_install_pip_rejects_unknown_package(self):
        resp = self.client.post("/api/setup/install-package", json={"package": "evil-package"})
        self.assertEqual(resp.status_code, 400)

    def test_install_pip_unknown_legacy_package_falls_through_to_400(self):
        """FU-030: ``chaosengine`` was previously a manual install candidate
        with a clone-and-install message. The strategy is gone now; the
        package should fall through to the standard "not in allowed
        install list" 400 like any other unknown id."""
        resp = self.client.post("/api/setup/install-package", json={"package": "chaosengine"})
        self.assertEqual(resp.status_code, 400)
        detail = resp.json()["detail"]
        detail_text = detail["message"] if isinstance(detail, dict) else detail
        self.assertIn("not in the allowed install list", detail_text)

    def test_install_pip_accepts_whitelisted_package(self):
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            resp = self.client.post("/api/setup/install-package", json={"package": "dflash-mlx"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertIn("capabilities", body)

    def test_install_pip_persists_to_extras_dir(self):
        """install-package must use ``--target`` so packaged builds keep
        the install across app rebuilds. Without this, mlx-video etc.
        get wiped from the embedded site-packages on every release.
        """
        target_path = Path("/tmp/test-extras-site-packages")
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run, \
             mock.patch("backend_service.routes.setup._extras_site_packages") as mock_extras:
            mock_extras.return_value = target_path
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            resp = self.client.post("/api/setup/install-package", json={"package": "mlx-video"})
        self.assertEqual(resp.status_code, 200)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--target", cmd)
        target_idx = cmd.index("--target")
        # Compare via str(Path(...)) so Windows backslashes vs Unix forward
        # slashes don't fail the assertion — we care that the target arg
        # matches the patched extras path, not the literal separator style.
        self.assertEqual(cmd[target_idx + 1], str(target_path))
        # mlx-video is now pinned to the GitHub source (PyPI ships an
        # unrelated 0.1.0 utilities package). Match on the spec prefix.
        self.assertTrue(
            any("mlx-video" in arg for arg in cmd),
            f"mlx-video spec missing from pip cmd: {cmd}",
        )
        self.assertTrue(
            any("github.com/Blaizzy/mlx-video" in arg for arg in cmd),
            f"mlx-video spec must point to Blaizzy git URL: {cmd}",
        )

    def test_kvpress_install_leaves_the_apps_torch_alone(self):
        """``pip --target`` ignores what the app runs on, so kvpress's ``torch>=2.3`` pulled PyPI's CPU torch into the
        extras folder over the GPU runtime's CUDA torch (RTX 4090, 2026-11-19): it installs without dependencies."""
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run,              mock.patch("backend_service.routes.setup._extras_site_packages", return_value=Path("/tmp/x-extras")):
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            self.client.post("/api/setup/install-package", json={"package": "kvpress"})
            kv_cmd = mock_run.call_args[0][0]
            self.client.post("/api/setup/install-package", json={"package": "mlx-video"})
            other_cmd = mock_run.call_args[0][0]
        self.assertIn("--no-deps", kv_cmd)
        self.assertLess(kv_cmd.index("--no-deps"), kv_cmd.index("kvpress>=0.5.3"))
        self.assertNotIn("--no-deps", other_cmd)

    def test_triattention_install_leaves_the_gpu_runtime_torch_alone(self):
        """B1455: TriAttention's unpinned torch and huggingface-hub would replace the GPU runtime's in the extras folder."""
        # Linux: native Windows refuses TriAttention before pip runs (no triton build there).
        with mock.patch("backend_service.routes.setup.sys.platform", "linux"), \
                mock.patch("backend_service.routes.setup.subprocess.run") as mock_run, \
                mock.patch("backend_service.routes.setup._extras_site_packages", return_value=Path("/tmp/x-extras")):
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            self.client.post("/api/setup/install-package", json={"package": "triattention"})
            cmd = mock_run.call_args[0][0]
        spec = next(arg for arg in cmd if arg.startswith("triattention @ "))
        self.assertIn("--no-deps", cmd)
        self.assertLess(cmd.index("--no-deps"), cmd.index(spec))

    def test_windows_says_at_once_that_vllm_and_triattention_cannot_install(self):
        """vLLM and triton have no Windows build: the route answers 400 with the way out and never runs pip."""
        for package, hint in (("vllm", "Install vLLM in WSL"), ("triattention", "triton")):
            with mock.patch("backend_service.routes.setup.sys.platform", "win32"),                  mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
                resp = self.client.post("/api/setup/install-package", json={"package": package})
            self.assertEqual(resp.status_code, 400, package)
            self.assertIn(hint, json.dumps(resp.json()))
            mock_run.assert_not_called()

    def test_vllm_never_goes_into_the_shared_folder(self):
        """Its torch and huggingface-hub replaced the GPU runtime's there: Linux starts the job for vLLM's own
        environment, a Mac is told there is no build, and neither runs pip on the shared folder."""
        from backend_service.routes.setup import _INSTALLABLE_PIP_PACKAGES

        self.assertNotIn("vllm", _INSTALLABLE_PIP_PACKAGES)
        job = {"id": "vllm-1", "phase": "installing", "message": "Starting the vLLM install...", "done": False}
        with mock.patch("backend_service.routes.setup.sys.platform", "linux"), \
                mock.patch("backend_service.routes.setup.start_install_vllm", return_value=job) as start, \
                mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            resp = self.client.post("/api/setup/install-package", json={"package": "vllm"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["job"], job)
        self.assertEqual(resp.json()["statusPath"], "/api/setup/install-vllm/status")
        start.assert_called_once()
        mock_run.assert_not_called()
        with mock.patch("backend_service.routes.setup.sys.platform", "darwin"), \
                mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            resp = self.client.post("/api/setup/install-package", json={"package": "vllm"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("own environment", json.dumps(resp.json()))
        mock_run.assert_not_called()

    def test_the_mlx_turboquant_package_is_skipped_off_macos(self):
        """D0167: on Windows and Linux TurboQuant is the turbo binary alone; the MLX pip step does not run."""
        for platform in ("win32", "linux"):
            with mock.patch("backend_service.routes.setup.sys.platform", platform), \
                    mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
                resp = self.client.post("/api/setup/install-package", json={"package": "turboquant-mlx"})
            self.assertEqual(resp.status_code, 200, platform)
            self.assertTrue(resp.json()["ok"], platform)
            self.assertIn("Skipped", resp.json()["output"])
            mock_run.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("backend_service.routes.setup.sys.platform", "darwin"), \
                mock.patch("backend_service.routes.setup.subprocess.run") as mock_run, \
                mock.patch("backend_service.routes.setup._extras_site_packages", return_value=Path(tmp)):
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            resp = self.client.post("/api/setup/install-package", json={"package": "turboquant-mlx"})
        self.assertEqual(resp.status_code, 200)
        mock_run.assert_called_once()
        self.assertIn("turboquant-mlx-full", mock_run.call_args.args[0])

    def test_a_brand_new_extras_folder_is_put_on_sys_path_before_the_reprobe(self):
        """A first install on a fresh profile creates the extras folder after the backend started: the route puts it on
        sys.path before re-probing, so the package is seen without a restart (RTX 4090, 2026-11-19, 380cbd27)."""
        order: list[str] = []
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run, \
             mock.patch("backend_service.routes.setup._extras_site_packages", return_value=Path("/tmp/x-extras")), \
             mock.patch("backend_service.runtime_paths.ensure_extras_on_sys_path",
                        side_effect=lambda: order.append("sys.path") or []) as ensure, \
             mock.patch("importlib.invalidate_caches",
                        side_effect=lambda: order.append("invalidate")):
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            resp = self.client.post("/api/setup/install-package", json={"package": "dflash-mlx"})
        self.assertEqual(resp.status_code, 200)
        ensure.assert_called_once_with()
        self.assertEqual(order[:2], ["sys.path", "invalidate"])

    def test_mlx_video_install_cannot_pull_a_newer_mlx(self):
        """mlx-video's unbounded mlx-vlm dependency is held to the app's mlx
        series by the constraint file, not by a fixed version that goes stale
        when the app's mlx moves."""
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run, \
             mock.patch("backend_service.routes.setup._extras_site_packages", return_value=Path("/tmp/x-extras")), \
             mock.patch("backend_service.routes.setup._write_mlx_constraint", return_value=Path("/tmp/x-extras/c.txt")):
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            self.client.post("/api/setup/install-package", json={"package": "mlx-video"})
        cmd = mock_run.call_args[0][0]
        self.assertIn("mlx-vlm>=0.6.3", cmd)
        self.assertEqual(Path(cmd[cmd.index("-c") + 1]), Path("/tmp/x-extras/c.txt"))
        self.assertFalse(any(arg.startswith("mlx>=") or arg.startswith("mlx<") for arg in cmd), cmd)

    def test_every_overlay_install_passes_the_mlx_constraint_file(self):
        """Any package can have an unbounded mlx dependency (mlx-audio does),
        so the constraint goes on every install, not only mlx-video's."""
        constraint = Path("/tmp/x-extras") / ".chaosengine-mlx-constraints.txt"
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run, \
             mock.patch("backend_service.routes.setup._extras_site_packages", return_value=Path("/tmp/x-extras")), \
             mock.patch("backend_service.routes.setup._write_mlx_constraint", return_value=constraint):
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            self.client.post("/api/setup/install-package", json={"package": "mlx-audio"})
        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[cmd.index("-c") + 1], str(constraint))
        self.assertLess(cmd.index("-c"), cmd.index("mlx-audio"))

    def test_hosts_without_mlx_get_no_constraint(self):
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run, \
             mock.patch("backend_service.routes.setup._extras_site_packages", return_value=Path("/tmp/x-extras")), \
             mock.patch("backend_service.routes.setup._write_mlx_constraint", return_value=None):
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            self.client.post("/api/setup/install-package", json={"package": "faster-whisper"})
        self.assertNotIn("-c", mock_run.call_args[0][0])

    def test_other_packages_get_no_companion_pins(self):
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            self.client.post("/api/setup/install-package", json={"package": "dflash-mlx"})
        self.assertFalse(any(arg.startswith("mlx>=") for arg in mock_run.call_args[0][0]))

    def test_cleanup_mlx_video_shadow_metadata_keeps_blaizzy_dist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shadow = root / "mlx_video-0.1.0.dist-info"
            blaizzy = root / "mlx_video-0.0.1.dist-info"
            shadow.mkdir()
            blaizzy.mkdir()
            (shadow / "METADATA").write_text(
                "Name: mlx-video\nProject-URL: Repository, https://github.com/AmiraniLabs/mlx-video\n",
                encoding="utf-8",
            )
            (blaizzy / "METADATA").write_text(
                "Name: mlx-video\nProject-URL: Repository, https://github.com/Blaizzy/mlx-video\n",
                encoding="utf-8",
            )

            removed = _cleanup_mlx_video_shadow_metadata(root)

            self.assertEqual(removed, ["mlx_video-0.1.0.dist-info"])
            self.assertFalse(shadow.exists())
            self.assertTrue(blaizzy.exists())

    def test_install_pip_reports_failure(self):
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=1, stdout="", stderr="ERROR: No matching distribution")
            resp = self.client.post("/api/setup/install-package", json={"package": "turboquant"})
        body = resp.json()
        self.assertFalse(body["ok"])
        self.assertIn("No matching distribution", body["output"])

    def test_install_dflash_points_at_vllm_instead_of_pypi_package(self):
        """FU-091: PyPI ``dflash`` collides with our ``dflash/`` module."""
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            resp = self.client.post("/api/setup/install-package", json={"package": "dflash"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("vLLM", resp.json()["detail"]["message"])
        mock_run.assert_not_called()

    def test_install_pip_accepts_imageio(self):
        """Video Studio installs this directly when the mp4 encoder is missing."""
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=0, stdout="Successfully installed imageio", stderr="")
            resp = self.client.post("/api/setup/install-package", json={"package": "imageio"})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["ok"])
        # Confirm we actually invoked pip install with the right distribution name.
        cmd = mock_run.call_args[0][0]
        self.assertIn("imageio", cmd)

    def test_install_pip_accepts_imageio_ffmpeg(self):
        """The ffmpeg plugin is the other half of mp4 export — must also be whitelisted."""
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=0, stdout="Successfully installed imageio-ffmpeg", stderr="")
            resp = self.client.post("/api/setup/install-package", json={"package": "imageio-ffmpeg"})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["ok"])
        cmd = mock_run.call_args[0][0]
        self.assertIn("imageio-ffmpeg", cmd)

    def test_video_output_deps_are_whitelisted(self):
        """Regression guard — the Video Studio install button targets these exact keys.

        If someone renames or removes them we want the test suite to scream before
        the UI starts handing users a 400 on ``/api/setup/install-package``.
        """
        from backend_service.routes.setup import _INSTALLABLE_PIP_PACKAGES

        self.assertIn("imageio", _INSTALLABLE_PIP_PACKAGES)
        self.assertIn("imageio-ffmpeg", _INSTALLABLE_PIP_PACKAGES)
        # Distribution names should match the short keys so the UI doesn't need
        # its own translation table.
        self.assertEqual(_INSTALLABLE_PIP_PACKAGES["imageio"], "imageio")
        self.assertEqual(_INSTALLABLE_PIP_PACKAGES["imageio-ffmpeg"], "imageio-ffmpeg")

    def test_video_model_tokenizer_deps_are_whitelisted(self):
        """LTX-Video / Wan / Hunyuan / CogVideoX need these tokenizer packages.

        The Studio's "Install missing video dependencies" button targets these
        exact keys; if the install allow-list drops them, the user gets a 400
        and the button looks broken instead of unblocking generation.
        """
        from backend_service.routes.setup import _INSTALLABLE_PIP_PACKAGES

        for pkg in ("tiktoken", "sentencepiece", "protobuf", "ftfy"):
            self.assertIn(
                pkg,
                _INSTALLABLE_PIP_PACKAGES,
                f"{pkg} must be whitelisted so the Studio install button works",
            )
            self.assertEqual(_INSTALLABLE_PIP_PACKAGES[pkg], pkg)

    def test_install_pip_accepts_tiktoken(self):
        """LTX-Video's exact missing-dep error — the user-reported case."""
        with mock.patch("backend_service.routes.setup.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(
                returncode=0, stdout="Successfully installed tiktoken", stderr=""
            )
            resp = self.client.post("/api/setup/install-package", json={"package": "tiktoken"})
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["ok"])
        cmd = mock_run.call_args[0][0]
        self.assertIn("tiktoken", cmd)

    # ------------------------------------------------------------------
    # System package install
    # ------------------------------------------------------------------

    def test_install_system_rejects_unknown_package(self):
        resp = self.client.post("/api/setup/install-system-package", json={"package": "evil"})
        self.assertEqual(resp.status_code, 400)

    def _fake_popen(self, lines=("build complete\n",), returncode=0, side_effect=None):
        """A Popen stand-in for the system-install job: yields ``lines`` and exits with ``returncode``."""
        from backend_service.routes.setup import system_install

        system_install.reset_jobs()
        calls: list[tuple[tuple, dict]] = []

        class FakeProcess:
            pid = 999999

            def __init__(self, *args, **kwargs):
                calls.append((args, kwargs))
                if side_effect is not None:
                    raise side_effect
                self.stdout = iter(lines)
                self.returncode = None

            def wait(self, timeout=None):
                self.returncode = returncode
                return returncode

            def poll(self):
                return self.returncode

        # B1419: the job module's own ``subprocess`` name only. Patching ``subprocess.Popen`` itself took another
        # thread's call too (a hardware read running ``system_profiler``), which then came first in ``calls``.
        from types import SimpleNamespace

        local = SimpleNamespace(**vars(subprocess))
        local.Popen = FakeProcess
        return mock.patch.object(system_install, "subprocess", local), calls

    def test_install_system_accepts_llama_server_turbo(self):
        patch, calls = self._fake_popen()
        with patch:
            resp = self.client.post("/api/setup/install-system-package", json={"package": "llama-server-turbo"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["output"], "build complete")
        self.assertIn("capabilities", body)
        # stdout and stderr merged, so the terminal shows both in order
        kwargs = calls[0][1]
        self.assertEqual(kwargs["stdout"], subprocess.PIPE)
        self.assertEqual(kwargs["stderr"], subprocess.STDOUT)

    def test_install_system_llama_server_turbo_runs_the_script_this_platform_can_start(self):
        for platform, shell, script in (
            ("win32", "powershell", "build-llama-turbo.ps1"),
            ("darwin", "bash", "build-llama-turbo.sh"),
            ("linux", "bash", "build-llama-turbo.sh"),
        ):
            with mock.patch("backend_service.routes.setup.sys.platform", platform):
                cmd = _installable_system_packages("python")["llama-server-turbo"]
            self.assertEqual(cmd[0], shell, platform)
            self.assertEqual(Path(cmd[-1]).name, script, platform)
            self.assertTrue(Path(cmd[-1]).is_file(), cmd[-1])

    def test_install_system_package_reaches_homebrew_on_a_finder_opened_mac(self):
        # D0156: launchd's PATH lacks Homebrew, so ``brew`` and the turbo builder's cmake were not found.
        # PYTEST_CURRENT_TEST stays: the Host check accepts the test client's ``testserver`` only under pytest.
        finder = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": "/Users/x",
                  "PYTEST_CURRENT_TEST": os.environ.get("PYTEST_CURRENT_TEST", "test")}
        patch, calls = self._fake_popen(lines=())
        with mock.patch.dict(os.environ, finder, clear=True), \
                mock.patch("backend_service.helpers.homebrew_path.sys.platform", "darwin"), patch:
            self.client.post("/api/setup/install-system-package", json={"package": "llama.cpp"})
        self.assertEqual(calls[0][1]["env"]["PATH"],
                         "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin")

    def test_install_system_has_no_time_limit_and_reports_a_failed_exit(self):
        # The old 600 s subprocess.run timeout cut off healthy CUDA builds of llama-server-turbo.
        patch, _ = self._fake_popen(lines=("==> Cloning\n", "fatal: boom\n"), returncode=2)
        with patch:
            body = self.client.post("/api/setup/install-system-package", json={"package": "llama.cpp"}).json()
        self.assertFalse(body["ok"])
        self.assertIn("fatal: boom", body["output"])
        self.assertIn("Exited with code 2.", body["output"])

    def test_install_system_missing_binary_does_not_suggest_brew_for_non_brew(self):
        # Before the fix, *any* FileNotFoundError from a system-package
        # install emitted "Install Homebrew first: https://brew.sh" — even
        # on Windows, even for the turbo builder. The user-visible hint must now be
        # scoped to brew commands only.
        patch, _ = self._fake_popen(side_effect=FileNotFoundError())
        with patch:
            resp = self.client.post("/api/setup/install-system-package", json={"package": "llama-server-turbo"})
        body = resp.json()
        self.assertFalse(body["ok"])
        self.assertNotIn("Homebrew", body["output"])
        self.assertNotIn("brew.sh", body["output"])

    def test_install_system_missing_brew_still_suggests_homebrew(self):
        # The Homebrew hint remains correct for llama.cpp on a fresh Mac
        # with no brew installed — scoping the message shouldn't regress
        # the one place it was right.
        patch, _ = self._fake_popen(side_effect=FileNotFoundError())
        with patch:
            resp = self.client.post("/api/setup/install-system-package", json={"package": "llama.cpp"})
        body = resp.json()
        self.assertFalse(body["ok"])
        self.assertIn("Homebrew", body["output"])

    def test_system_install_streams_lines_while_it_runs_and_can_be_cancelled(self):
        # A real child process (a Python one-liner standing in for the build script): the status shows lines
        # before the child exits, the newest ``==>`` line is the step, and Cancel stops it.
        import sys as _sys
        import time as _time

        from backend_service.routes.setup import system_install

        system_install.reset_jobs()
        script = (
            "import sys, time\n"
            "print('==> Cloning the fork', flush=True)\n"
            "print('remote: counting objects', file=sys.stderr, flush=True)\n"
            "time.sleep(30)\n"
        )
        fake = {"llama.cpp": [_sys.executable, "-c", script]}
        with mock.patch("backend_service.routes.setup._installable_system_packages", return_value=fake):
            started = self.client.post("/api/setup/system-install/start", json={"package": "llama.cpp"}).json()
            self.assertEqual(started["status"], "running")
            deadline = _time.time() + 10
            status = {}
            while _time.time() < deadline:
                status = self.client.get("/api/setup/system-install/status", params={"package": "llama.cpp"}).json()
                if "remote: counting objects" in status["output"]:
                    break
                _time.sleep(0.1)
            self.assertEqual(status["status"], "running")
            self.assertEqual(status["step"], "Cloning the fork")
            self.assertIn("==> Cloning the fork", status["output"])
            self.assertIn("remote: counting objects", status["output"])  # stderr merged in
            again = self.client.post("/api/setup/system-install/start", json={"package": "llama.cpp"}).json()
            self.assertEqual(again["startedAt"], started["startedAt"])  # one job per package
            self.client.post("/api/setup/system-install/cancel", json={"package": "llama.cpp"})
            job = system_install.get_job("llama.cpp")
            self.assertTrue(job.done.wait(10))
            final = self.client.get("/api/setup/system-install/status", params={"package": "llama.cpp"}).json()
        self.assertEqual(final["status"], "cancelled")
        self.assertFalse(final["ok"])
        self.assertTrue(final["done"])
        self.assertIn("capabilities", final)

    def test_a_running_install_is_not_pruned_as_an_orphan_llama_server(self):
        # The backend terminates untracked children whose command line names llama-server, and reaps them, which
        # made a killed install read as "success" (exit code 0). A running install job is tracked.
        import sys as _sys
        import time as _time

        from backend_service.inference.controller import RuntimeController
        from backend_service.routes.setup import system_install

        system_install.reset_jobs()
        script = "import time  # cmake --build build --target llama-server\nprint('==> building', flush=True)\ntime.sleep(30)\n"
        fake = {"llama-server-turbo": [_sys.executable, "-c", script]}
        with mock.patch("backend_service.routes.setup._installable_system_packages", return_value=fake):
            self.client.post("/api/setup/system-install/start", json={"package": "llama-server-turbo"})
            job = system_install.get_job("llama-server-turbo")
            deadline = _time.time() + 10
            while job.process is None and _time.time() < deadline:
                _time.sleep(0.05)
            try:
                controller = RuntimeController()
                self.assertIn(job.process.pid, controller._tracked_process_pids())
                controller.prune_stale_backend_children(grace_seconds=0)
                self.assertEqual(job.status, "running")
                self.assertIsNone(job.process.poll())
            finally:
                system_install.cancel_job("llama-server-turbo")
                self.assertTrue(job.done.wait(10))

    def test_system_install_status_rejects_unknown_package(self):
        resp = self.client.get("/api/setup/system-install/status", params={"package": "evil"})
        self.assertEqual(resp.status_code, 400)

    # ------------------------------------------------------------------
    # Refresh capabilities
    # ------------------------------------------------------------------

    def test_refresh_capabilities_returns_dict(self):
        resp = self.client.post("/api/setup/refresh-capabilities")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("capabilities", resp.json())

    # ------------------------------------------------------------------
    # CUDA torch install (Windows/Linux NVIDIA fallback)
    # ------------------------------------------------------------------

    def _no_nvidia_driver(self):
        """The install order probes ``nvidia-smi``; pin "no driver" so the result does not depend on the host."""
        for name in ("nvidia_driver_major", "nvidia_driver_cuda"):
            patcher = mock.patch(f"backend_service.helpers.llama_cuda.{name}", return_value=None)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _patch_cuda_helpers(self):
        """Neutralise the pre-install helpers so tests focus on the pip loop.

        ``_site_packages_for`` and ``_purge_broken_distributions`` add
        their own subprocess and filesystem side effects that would
        confuse the subprocess.run mock below; patching them to no-op
        keeps each test asserting exactly the behaviour it names.

        ``_extras_site_packages`` is redirected to a per-test temp dir so
        the real user-persistent extras tree (which may contain torch
        installs the user cares about) is never touched during tests.
        """
        self._no_nvidia_driver()
        extras_dir = Path(self.tempdir.name) / "extras"
        extras_dir.mkdir(parents=True, exist_ok=True)
        return (
            mock.patch("backend_service.routes.setup.cuda_torch._site_packages_for", return_value=None),
            mock.patch("backend_service.routes.setup.cuda_torch._purge_broken_distributions", return_value=[]),
            mock.patch("backend_service.routes.setup.cuda_torch._extras_site_packages", return_value=extras_dir),
        )

    def test_install_cuda_torch_stops_at_first_success(self):
        """First working index wins — we must not keep trying after success."""
        sp_patch, purge_patch, extras_patch = self._patch_cuda_helpers()
        with sp_patch, purge_patch, extras_patch, mock.patch(
            "backend_service.routes.setup.cuda_torch._read_python_version", return_value="3.12.5"
        ):
            with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run") as mock_run:
                mock_run.return_value = mock.Mock(
                    returncode=0, stdout="Successfully installed torch-2.5.0+cu124", stderr=""
                )
                resp = self.client.post("/api/setup/install-cuda-torch", json={})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertTrue(body["requiresRestart"])
        from backend_service.routes.setup._install_helpers import cuda_torch_indexes
        self.assertEqual(body["indexUrl"], cuda_torch_indexes()[0])
        self.assertEqual(body["pythonVersion"], "3.12.5")
        self.assertFalse(body["noWheelForPython"])
        # Only one index should have been attempted — cu124 succeeded so
        # cu126 / cu128 / cu121 / nightly must not be tried. Each successful
        # attempt issues three pip calls: pass 1 swaps torch (--no-deps),
        # pass 2 fills in any missing transitive deps, then torchvision.
        self.assertEqual(len(body["attempts"]), 1)
        # ``subprocess.run`` is patched for the whole process, so count the pip calls only: the capability refresh
        # after the install also runs ``sysctl`` on a Mac (a macOS runner counted 4).
        pip_calls = [c for c in mock_run.call_args_list if "pip" in (c.args[0] if c.args else [])]
        self.assertEqual(len(pip_calls), 3)
        self.assertTrue(body["torchvisionOk"])
        self.assertEqual(body["failedPackages"], [])

    def test_install_cuda_torch_surfaces_failed_torchvision(self):
        """torch lands but torchvision does not: the result must say so instead of a clean success."""
        call_results = [
            mock.Mock(returncode=0, stdout="Successfully installed torch", stderr=""),
            mock.Mock(returncode=0, stdout="Requirement already satisfied", stderr=""),
            mock.Mock(returncode=1, stdout="", stderr="ERROR: torchvision failed"),
        ]
        sp_patch, purge_patch, extras_patch = self._patch_cuda_helpers()
        with sp_patch, purge_patch, extras_patch, mock.patch(
            "backend_service.routes.setup.cuda_torch._read_python_version", return_value="3.12.5"
        ):
            with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run", side_effect=call_results):
                resp = self.client.post("/api/setup/install-cuda-torch", json={})
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertFalse(body["torchvisionOk"])
        self.assertEqual(body["failedPackages"], ["torchvision"])

    def test_install_cuda_torch_targets_extras_directory(self):
        """Install must land in the extras site-packages dir, not the venv.

        Regression guard for the Windows video-on-CPU bug: the endpoint
        used to call pip without ``--target`` so torch landed in the
        read-only bundled venv and was ignored at import time in favour
        of a stale CPU wheel already on PYTHONPATH. Fix: install to
        extras so PYTHONPATH prepends it ahead of the bundled venv.
        """
        sp_patch, purge_patch, extras_patch = self._patch_cuda_helpers()
        with sp_patch, purge_patch, extras_patch, mock.patch(
            "backend_service.routes.setup.cuda_torch._read_python_version", return_value="3.12.5"
        ):
            with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run") as mock_run:
                mock_run.return_value = mock.Mock(returncode=0, stdout="ok", stderr="")
                resp = self.client.post("/api/setup/install-cuda-torch", json={})
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertIn("targetDir", body)
        self.assertTrue(body["targetDir"].endswith("extras"))
        # Every pip invocation must carry --target <extras> so pip writes
        # there instead of the venv's site-packages.
        for call_args in mock_run.call_args_list:
            cmd = call_args[0][0]
            self.assertIn("--target", cmd)
            target_idx = cmd.index("--target")
            self.assertEqual(cmd[target_idx + 1], body["targetDir"])

    def test_install_cuda_torch_purges_stale_torch_from_extras(self):
        """Stale torch + nvidia-* dirs are wiped before the reinstall.

        The user's field report: extras had both ``torch-2.6.0+cu124.dist-info``
        and a ``torch-2.11.0+cpu`` package folder from a prior clobber. Python
        couldn't resolve either cleanly. The endpoint now purges the family
        before reinstalling so the fresh install starts clean.
        """
        extras_dir = Path(self.tempdir.name) / "extras_with_stale"
        extras_dir.mkdir(parents=True, exist_ok=True)
        # Simulate the broken state from the user's real extras dir.
        (extras_dir / "torch-2.6.0+cu124.dist-info").mkdir()
        (extras_dir / "torch-2.6.0+cu124.dist-info" / "METADATA").write_text("Version: 2.6.0+cu124")
        (extras_dir / "torch").mkdir()
        (extras_dir / "torch" / "__init__.py").write_text("# stale")
        (extras_dir / "nvidia_cublas_cu12").mkdir()
        (extras_dir / "torchvision").mkdir()  # SIBLING — must survive the purge
        (extras_dir / "torchvision" / "__init__.py").write_text("# keep me")

        with mock.patch(
            "backend_service.routes.setup.cuda_torch._site_packages_for", return_value=None,
        ), mock.patch(
            "backend_service.routes.setup.cuda_torch._purge_broken_distributions", return_value=[],
        ), mock.patch(
            "backend_service.routes.setup.cuda_torch._extras_site_packages", return_value=extras_dir,
        ), mock.patch(
            "backend_service.routes.setup.cuda_torch._read_python_version", return_value="3.12.5",
        ):
            with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run") as mock_run:
                mock_run.return_value = mock.Mock(returncode=0, stdout="ok", stderr="")
                resp = self.client.post("/api/setup/install-cuda-torch", json={})

        self.assertEqual(resp.status_code, 200)
        # Stale torch + its nvidia runtime dep must be gone.
        self.assertFalse((extras_dir / "torch").exists())
        self.assertFalse((extras_dir / "torch-2.6.0+cu124.dist-info").exists())
        self.assertFalse((extras_dir / "nvidia_cublas_cu12").exists())
        # But torchvision is a separate package — must not be touched.
        self.assertTrue((extras_dir / "torchvision").exists())

    def test_install_cuda_torch_falls_through_to_later_indexes(self):
        """If cu124 has no wheel for the user's Python, move on to cu126."""
        call_results = [
            # cu124 swap fails → deps pass skipped
            mock.Mock(returncode=1, stdout="", stderr="ERROR: No matching distribution found for torch"),
            # cu126 swap succeeds → deps pass runs
            mock.Mock(returncode=0, stdout="Successfully installed torch-2.6.0+cu126", stderr=""),
            mock.Mock(returncode=0, stdout="Requirement already satisfied: sympy", stderr=""),
            mock.Mock(returncode=0, stdout="Successfully installed torchvision", stderr=""),
        ]
        sp_patch, purge_patch, extras_patch = self._patch_cuda_helpers()
        with sp_patch, purge_patch, extras_patch, mock.patch(
            "backend_service.routes.setup.cuda_torch._read_python_version", return_value="3.13.1"
        ):
            with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run", side_effect=call_results):
                resp = self.client.post("/api/setup/install-cuda-torch", json={})
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(len(body["attempts"]), 2)
        self.assertFalse(body["attempts"][0]["ok"])
        self.assertTrue(body["attempts"][1]["ok"])
        from backend_service.routes.setup._install_helpers import cuda_torch_indexes
        self.assertEqual(body["indexUrl"], cuda_torch_indexes()[1])
        self.assertFalse(body["noWheelForPython"])

    def test_install_cuda_torch_reports_failure_after_all_attempts(self):
        """All indexes fail — surface the last error to the UI."""
        fail = mock.Mock(returncode=1, stdout="", stderr="ERROR: Install failed, disk full")
        sp_patch, purge_patch, extras_patch = self._patch_cuda_helpers()
        with sp_patch, purge_patch, extras_patch, mock.patch(
            "backend_service.routes.setup.cuda_torch._read_python_version", return_value="3.12.5"
        ):
            with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run", return_value=fail):
                resp = self.client.post("/api/setup/install-cuda-torch", json={})
        body = resp.json()
        self.assertFalse(body["ok"])
        self.assertFalse(body["requiresRestart"])
        self.assertIsNone(body["indexUrl"])
        from backend_service.routes.setup._install_helpers import cuda_torch_indexes
        specs = torch_specs(body["pythonVersion"])
        self.assertEqual(len(body["attempts"]), len(cuda_torch_indexes()) * len(specs))
        # Generic failure (not a wheel mismatch) must NOT be flagged as
        # noWheelForPython — the user can usefully retry.
        self.assertFalse(body["noWheelForPython"])

    def test_install_cuda_torch_flags_no_wheel_when_every_attempt_misses(self):
        """Python 3.14 case — every index returns "No matching distribution".

        The UI uses noWheelForPython to tell the user their Python version
        is the problem, not the CUDA index, so they stop retrying.
        """
        no_wheel = mock.Mock(
            returncode=1,
            stdout="",
            stderr="ERROR: Could not find a version that satisfies the requirement torch "
                   "(from versions: none)\nERROR: No matching distribution found for torch",
        )
        sp_patch, purge_patch, extras_patch = self._patch_cuda_helpers()
        with sp_patch, purge_patch, extras_patch, mock.patch(
            "backend_service.routes.setup.cuda_torch._read_python_version", return_value="3.14.0"
        ):
            with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run", return_value=no_wheel):
                resp = self.client.post("/api/setup/install-cuda-torch", json={})
        body = resp.json()
        self.assertFalse(body["ok"])
        self.assertTrue(body["noWheelForPython"])
        self.assertEqual(body["pythonVersion"], "3.14.0")

    def test_install_cuda_torch_sweeps_broken_stub_dists(self):
        """Broken ``~<pkg>`` dirs are removed before pip runs.

        Real-world trigger: a prior interrupted pip install leaves
        ``~arkupsafe/`` in site-packages. Without cleanup, subsequent
        installs print a "Ignoring invalid distribution" warning and
        sometimes fail mid-install trying to heal the stub.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            broken = tmp_path / "~arkupsafe"
            broken.mkdir()
            (broken / "stub.txt").write_text("leftover")

            extras_dir = Path(self.tempdir.name) / "extras_for_stub_test"
            extras_dir.mkdir(parents=True, exist_ok=True)

            with mock.patch(
                "backend_service.routes.setup.cuda_torch._site_packages_for", return_value=tmp_path,
            ), mock.patch(
                "backend_service.routes.setup.cuda_torch._extras_site_packages", return_value=extras_dir,
            ), mock.patch(
                "backend_service.routes.setup.cuda_torch._read_python_version", return_value="3.12.5"
            ):
                with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run") as mock_run:
                    mock_run.return_value = mock.Mock(returncode=0, stdout="", stderr="")
                    resp = self.client.post("/api/setup/install-cuda-torch", json={})

            self.assertEqual(resp.status_code, 200)
            self.assertFalse(broken.exists(), "broken ~arkupsafe stub should be removed")

    # ------------------------------------------------------------------
    # Helpers — torch purge + constraint pin
    # ------------------------------------------------------------------

    def test_purge_stale_torch_removes_torch_family_only(self):
        """Purge removes torch + nvidia-* but leaves torchvision / other packages alone."""
        from backend_service.routes.setup import _purge_stale_torch_from_extras

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Targets — must be removed.
            (root / "torch").mkdir()
            (root / "torch-2.5.0+cu124.dist-info").mkdir()
            (root / "nvidia_cublas_cu12").mkdir()
            (root / "nvidia-cudnn-cu12").mkdir()
            # Bystanders — must survive.
            (root / "torchvision").mkdir()
            (root / "torchaudio").mkdir()
            (root / "diffusers").mkdir()

            removed = _purge_stale_torch_from_extras(root)

            self.assertIn("torch", removed)
            self.assertIn("torch-2.5.0+cu124.dist-info", removed)
            self.assertIn("nvidia_cublas_cu12", removed)
            self.assertIn("nvidia-cudnn-cu12", removed)
            self.assertFalse((root / "torch").exists())
            self.assertTrue((root / "torchvision").exists())
            self.assertTrue((root / "torchaudio").exists())
            self.assertTrue((root / "diffusers").exists())

    def test_find_installed_torch_version_parses_metadata(self):
        """Version is read from the dist-info's METADATA file."""
        from backend_service.routes.setup import _find_installed_torch_version

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dist = root / "torch-2.6.0+cu124.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: torch\nVersion: 2.6.0+cu124\nSummary: Tensors...\n"
            )
            self.assertEqual(_find_installed_torch_version(root), "2.6.0+cu124")

    def test_find_installed_torch_version_trusts_the_package_over_a_stale_dist_info(self):
        """A CPU torch that overwrote the CUDA one is reported as CPU, so the repair pass runs.

        pip --target keeps the CUDA wheel's dist-info, which sorts first; seen on Windows, where PyPI's
        torch is the CPU build.
        """
        from backend_service.routes.setup import _find_installed_torch_version, _is_cuda_torch_version

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, version in (("torch-2.14.1+cu130.dist-info", "2.14.1+cu130"), ("torch-2.14.1.dist-info", "2.14.1")):
                (root / name).mkdir()
                (root / name / "METADATA").write_text(f"Name: torch\nVersion: {version}\n")
            (root / "torch").mkdir()
            (root / "torch" / "version.py").write_text(
                "from typing import Optional\n__version__ = '2.14.1+cpu'\ncuda: Optional[str] = None\n"
            )
            self.assertEqual(_find_installed_torch_version(root), "2.14.1+cpu")
            self.assertFalse(_is_cuda_torch_version(_find_installed_torch_version(root)))

    def test_find_installed_torch_version_returns_none_when_missing(self):
        from backend_service.routes.setup import _find_installed_torch_version

        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(_find_installed_torch_version(Path(tmp)))

    def test_is_cuda_torch_version_rejects_cpu_local_segment(self):
        from backend_service.routes.setup import _is_cuda_torch_version

        self.assertTrue(_is_cuda_torch_version("2.6.0+cu124"))
        self.assertTrue(_is_cuda_torch_version("2.7.0+CU128"))
        self.assertFalse(_is_cuda_torch_version("2.6.0+cpu"))
        self.assertFalse(_is_cuda_torch_version("2.6.0"))
        self.assertFalse(_is_cuda_torch_version(None))

    def test_gpu_bundle_torch_install_forces_reinstall(self):
        """Existing CPU torch must not satisfy the CUDA bundle torch step."""
        from backend_service.routes.setup import (
            _GpuBundleJobState,
            _install_torch_walking_indexes,
        )

        with mock.patch("backend_service.routes.setup.gpu_bundle._run_pip_install") as run_pip:
            run_pip.return_value = (True, "Successfully installed torch")
            ok, index_url = _install_torch_walking_indexes(
                "python", Path("/tmp/extras"), _GpuBundleJobState(),
            )

        self.assertTrue(ok)
        self.assertIsNotNone(index_url)
        first_flags = run_pip.call_args_list[0].args[4]
        self.assertIn("--force-reinstall", first_flags)
        self.assertIn("--no-deps", first_flags)

    def test_write_torch_constraint_produces_pip_parseable_pin(self):
        """Constraint file must be a valid pip constraints.txt format with
        the local-version segment stripped.

        Regression: with the local segment kept (``torch==2.6.0+cu124``), pip
        treats the constraint as unsatisfiable when resolving accelerate /
        bitsandbytes against default PyPI, because PyPI ships only CPU torch
        wheels (no ``+cu124``). The base-version pin ``torch==2.6.0`` matches
        the installed CUDA wheel per PEP 440 (a public-only specifier ignores
        local segments) AND keeps pip from swapping torch for a CPU wheel.
        """
        from backend_service.routes.setup import _write_torch_constraint

        with tempfile.TemporaryDirectory() as tmp:
            path = _write_torch_constraint(Path(tmp), "2.6.0+cu124")
            self.assertTrue(path.exists())
            content = path.read_text()
            self.assertEqual(content.strip(), "torch==2.6.0")

    def test_write_torch_constraint_handles_version_without_local(self):
        """A bare version (no ``+local`` segment) must be written as-is."""
        from backend_service.routes.setup import _write_torch_constraint

        with tempfile.TemporaryDirectory() as tmp:
            path = _write_torch_constraint(Path(tmp), "2.6.0")
            self.assertEqual(path.read_text().strip(), "torch==2.6.0")

    def test_run_pip_install_passes_upgrade_strategy_only_if_needed(self):
        """Without this flag pip can eagerly upgrade torch's transitive deps,
        pulling the CPU wheel from default PyPI and clobbering the CUDA wheel
        installed by step 1 of the bundle. Regression: v0.7.2 install logs
        showed ``Successfully installed ... torch-2.6.0`` (CPU) immediately
        after the cu124 install, breaking image / video gen.
        """
        from backend_service.routes.setup import _run_pip_install

        with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            _run_pip_install("python", "diffusers>=0.30.0", Path("/tmp/extras"), None, [])
        cmd = mock_run.call_args[0][0]
        self.assertIn("--upgrade-strategy", cmd)
        idx = cmd.index("--upgrade-strategy")
        self.assertEqual(cmd[idx + 1], "only-if-needed")

    def test_run_pip_install_puts_target_on_pythonpath(self):
        """Pip's ``--target`` writes wheels to extras but doesn't add it
        to sys.path, so pip's resolver doesn't see those wheels as
        already-installed. We splice extras onto PYTHONPATH for the child
        process so pip reads the dist-info we just wrote and skips
        torch reinstalls during accelerate / bitsandbytes resolves.
        """
        from backend_service.routes.setup import _run_pip_install

        target = Path("/tmp/test-extras")
        with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            _run_pip_install("python", "accelerate>=0.34.0", target, None, [])
        # subprocess.run gets env via kwarg; assert PYTHONPATH starts with target
        call_kwargs = mock_run.call_args.kwargs
        self.assertIn("env", call_kwargs)
        env = call_kwargs["env"]
        self.assertIn("PYTHONPATH", env)
        self.assertTrue(
            env["PYTHONPATH"].startswith(str(target)),
            f"PYTHONPATH must start with target dir, got: {env['PYTHONPATH']!r}",
        )

    def test_run_pip_install_preserves_existing_pythonpath(self):
        """If the parent process already has PYTHONPATH set (Tauri injects
        the bundled site-packages), we must prepend extras rather than
        replacing — otherwise pip's child can't find the bundled packages
        it needs to run pip itself.
        """
        from backend_service.routes.setup import _run_pip_install

        target = Path("/tmp/test-extras")
        original_pythonpath = "/some/bundled/site-packages"
        with mock.patch.dict(os.environ, {"PYTHONPATH": original_pythonpath}, clear=False), \
             mock.patch("backend_service.routes.setup._install_helpers.subprocess.run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=0, stdout="OK", stderr="")
            _run_pip_install("python", "diffusers", target, None, [])
        env = mock_run.call_args.kwargs["env"]
        # Both target and original entries are present; target comes first.
        self.assertIn(original_pythonpath, env["PYTHONPATH"])
        self.assertTrue(env["PYTHONPATH"].startswith(str(target)))

    def test_install_cuda_torch_default_list_starts_with_cu124(self):
        """cu124 is the broadest 3.9-3.13 match; cu121 must not be first anymore."""
        from backend_service.routes.setup import _CUDA_TORCH_INDEXES
        self.assertTrue(_CUDA_TORCH_INDEXES[0].endswith("cu124"))
        self.assertIn("https://download.pytorch.org/whl/cu126", _CUDA_TORCH_INDEXES)
        self.assertIn("https://download.pytorch.org/whl/cu128", _CUDA_TORCH_INDEXES)
        # cu121 is still in the list for old Python + old driver combos,
        # just no longer leading.
        self.assertIn("https://download.pytorch.org/whl/cu121", _CUDA_TORCH_INDEXES)
        # The nightly index is our last-resort for bleeding-edge Python
        # (e.g. 3.14) — PyTorch sometimes ships nightly wheels before the
        # stable index catches up.
        self.assertIn("https://download.pytorch.org/whl/nightly/cu128", _CUDA_TORCH_INDEXES)
        self.assertEqual(_CUDA_TORCH_INDEXES[-1], "https://download.pytorch.org/whl/nightly/cu128")

    def test_cuda_torch_order_follows_the_driver_and_cpu(self):
        """Blackwell (RTX 50, DGX Spark) needs CUDA 12.8+; Linux ARM64 has no cu124 build."""
        from backend_service.routes.setup._install_helpers import _CUDA_TORCH_INDEXES, cuda_torch_indexes

        self._no_nvidia_driver()
        cu130 = "https://download.pytorch.org/whl/cu130"
        cu128 = "https://download.pytorch.org/whl/cu128"
        self.assertEqual(cuda_torch_indexes(driver_major=None, machine="aarch64"), [cu130, cu128])
        self.assertEqual(cuda_torch_indexes(driver_major=580, machine="aarch64"), [cu130, cu128])
        newest = cuda_torch_indexes(driver_major=590, machine="x86_64")
        self.assertEqual(newest[:2], [cu130, cu128])
        self.assertEqual(len(newest), len(set(newest)))
        self.assertEqual(cuda_torch_indexes(driver_major=575, machine="x86_64")[0], cu128)
        self.assertEqual(cuda_torch_indexes(driver_major=550, machine="x86_64"), _CUDA_TORCH_INDEXES)
        self.assertEqual(cuda_torch_indexes(driver_major=None, machine="x86_64"), _CUDA_TORCH_INDEXES)

    def test_cuda_torch_order_uses_the_newest_cuda_the_driver_supports(self):
        """Driver 621.14 reports CUDA 13.5; PyTorch's newest index is cu134, then cu132 and cu130."""
        from backend_service.routes.setup._install_helpers import cuda_torch_indexes

        base = "https://download.pytorch.org/whl/"
        cu134, cu132, cu130, cu128 = (base + n for n in ("cu134", "cu132", "cu130", "cu128"))
        newest = cuda_torch_indexes(driver_major=621, machine="x86_64", driver_cuda=(13, 5))
        self.assertEqual(newest[:4], [cu134, cu132, cu130, cu128])
        self.assertEqual(len(newest), len(set(newest)))
        self.assertEqual(cuda_torch_indexes(driver_major=600, machine="x86_64", driver_cuda=(13, 4))[0], cu134)
        self.assertEqual(cuda_torch_indexes(driver_major=595, machine="x86_64", driver_cuda=(13, 3))[0], cu132)
        self.assertEqual(cuda_torch_indexes(driver_major=591, machine="x86_64", driver_cuda=(13, 1))[:2], [cu130, cu128])
        # a driver of 580+ whose CUDA version could not be read still gets cu130, as before
        self.assertEqual(cuda_torch_indexes(driver_major=591, machine="x86_64", driver_cuda=None)[:2], [cu130, cu128])
        # Linux ARM64 takes the newest tiers too, and only the CUDA 13 / 12.8 builds that exist for it
        self.assertEqual(cuda_torch_indexes(driver_major=621, machine="aarch64", driver_cuda=(13, 5)), [cu134, cu132, cu130, cu128])

    def test_the_driver_cuda_version_is_read_from_the_nvidia_smi_header(self):
        """Old drivers print "CUDA Version: 13.1", newer ones "CUDA UMD Version: 13.5"."""
        from backend_service.helpers import llama_cuda

        header = "| NVIDIA-SMI 621.14   KMD Version: 621.14   CUDA UMD Version: 13.5 |\n"
        legacy = "| NVIDIA-SMI 591.86   Driver Version: 591.86   CUDA Version: 13.1 |\n"
        for text, expected in ((header, (13, 5)), (legacy, (13, 1)), ("no driver here", None)):
            done = mock.Mock(returncode=0, stdout=text)
            with mock.patch.object(llama_cuda.shutil, "which", return_value="nvidia-smi"):
                with mock.patch.object(llama_cuda.subprocess, "run", return_value=done):
                    self.assertEqual(llama_cuda.nvidia_driver_cuda(), expected, text)
        with mock.patch.object(llama_cuda.shutil, "which", return_value=None):
            self.assertIsNone(llama_cuda.nvidia_driver_cuda())

    # ------------------------------------------------------------------
    # Turbo update check
    # ------------------------------------------------------------------

    def test_turbo_update_check_not_installed(self):
        with mock.patch("backend_service.routes.setup.turbo._TURBO_VERSION_FILE", Path("/nonexistent")):
            with mock.patch("backend_service.routes.setup.turbo._CHAOSENGINE_BIN_DIR", Path("/nonexistent")):
                resp = self.client.get("/api/setup/turbo-update-check")
        body = resp.json()
        self.assertFalse(body["installed"])
        self.assertIsNone(body["installedCommit"])
        self.assertFalse(body["updateAvailable"])

    def test_turbo_update_check_installed_up_to_date(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".version", delete=False) as f:
            f.write("abc123def456\nfeature/planarquant-kv-cache\n2026-01-01T00:00:00Z\n")
            version_path = Path(f.name)

        bin_dir = version_path.parent
        turbo_bin = bin_dir / ("llama-server-turbo.exe" if sys.platform == "win32" else "llama-server-turbo")
        turbo_bin.touch()

        try:
            with (
                mock.patch("backend_service.routes.setup.turbo._TURBO_VERSION_FILE", version_path),
                mock.patch("backend_service.routes.setup.turbo._CHAOSENGINE_BIN_DIR", bin_dir),
                mock.patch("backend_service.routes.setup.turbo._fetch_turbo_remote_head", return_value="abc123def456"),
            ):
                resp = self.client.get("/api/setup/turbo-update-check")
            body = resp.json()
            self.assertTrue(body["installed"])
            self.assertEqual(body["installedCommit"], "abc123def456")
            self.assertFalse(body["updateAvailable"])
        finally:
            version_path.unlink(missing_ok=True)
            turbo_bin.unlink(missing_ok=True)

    def test_turbo_update_check_update_available(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".version", delete=False) as f:
            f.write("oldcommithash1\nfeature/planarquant-kv-cache\n2026-01-01T00:00:00Z\n")
            version_path = Path(f.name)

        bin_dir = version_path.parent
        turbo_bin = bin_dir / ("llama-server-turbo.exe" if sys.platform == "win32" else "llama-server-turbo")
        turbo_bin.touch()

        try:
            with (
                mock.patch("backend_service.routes.setup.turbo._TURBO_VERSION_FILE", version_path),
                mock.patch("backend_service.routes.setup.turbo._CHAOSENGINE_BIN_DIR", bin_dir),
                mock.patch("backend_service.routes.setup.turbo._fetch_turbo_remote_head", return_value="newcommithash2"),
            ):
                resp = self.client.get("/api/setup/turbo-update-check")
            body = resp.json()
            self.assertTrue(body["installed"])
            self.assertTrue(body["updateAvailable"])
            self.assertNotEqual(body["installedCommit"], body["remoteCommit"])
        finally:
            version_path.unlink(missing_ok=True)
            turbo_bin.unlink(missing_ok=True)


class InstallGpuBundleTests(unittest.TestCase):
    """Tests for the async ``/api/setup/install-gpu-bundle`` endpoint.

    The endpoint kicks off a background thread and returns immediately;
    tests use a ``threading.Event`` to drive the worker to each state
    synchronously (no real polling / sleep), then assert the status
    endpoint reports what the UI needs to drive its progress bar.
    """

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        state = ChaosEngineState(
            system_snapshot_provider=_fake_system_snapshot,
            settings_path=Path(self.tempdir.name) / "settings.json",
            benchmarks_path=Path(self.tempdir.name) / "benchmarks.json",
            chat_sessions_path=Path(self.tempdir.name) / "chats.json",
        )
        state.runtime = FakeRuntime()
        self.client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
        self.client.headers.update({"Authorization": f"Bearer {TEST_API_TOKEN}"})

        own_sys_and_subprocess(self)
        # Target the bundle install at a throwaway temp dir so the test
        # doesn't scribble in a real user profile — the endpoint honours
        # CHAOSENGINE_EXTRAS_SITE_PACKAGES when set.
        self.extras_dir = Path(self.tempdir.name) / "extras" / "site-packages"
        self._env_patch = mock.patch.dict(
            "os.environ",
            {"CHAOSENGINE_EXTRAS_SITE_PACKAGES": str(self.extras_dir)},
        )
        self._env_patch.start()

        # A job record for this test alone: one left running would be seen by every test after it.
        import backend_service.routes.setup as setup_module
        self._setup_module = setup_module
        own_job = mock.patch.object(setup_module.gpu_bundle, "_GPU_BUNDLE_JOB", setup_module._GpuBundleJobState())
        own_job.start()
        self.addCleanup(own_job.stop)

    def tearDown(self):
        self._env_patch.stop()
        self.tempdir.cleanup()

    def test_status_before_any_install_reports_idle(self):
        resp = self.client.get("/api/setup/install-gpu-bundle/status")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["phase"], "idle")
        self.assertFalse(body["done"])
        self.assertEqual(body["packageIndex"], 0)

    def test_bundle_info_exposes_target_and_packages(self):
        resp = self.client.get("/api/setup/gpu-bundle-info")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["targetDir"], str(self.extras_dir))
        self.assertGreaterEqual(len(body["packages"]), 5)
        # torch must come first so the walking CUDA-index logic runs before
        # other packages attempt to resolve against a missing torch.
        self.assertEqual(body["packages"][0]["label"], "torch")

    def test_start_install_happy_path_reaches_done(self):
        """End-to-end: start, let the worker run to completion, assert done."""
        # Mock the underlying pip install to always succeed.
        def fake_run(*args, **kwargs):
            return mock.Mock(returncode=0, stdout="Successfully installed", stderr="")

        # Mock _verify_cuda so we don't try to actually spawn a subprocess
        # that imports torch.
        with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run", side_effect=fake_run), \
             mock.patch("backend_service.routes.setup.gpu_bundle._verify_cuda", return_value=(True, "cuda_available=true")), \
             mock.patch("backend_service.routes.setup.gpu_bundle._free_bytes", return_value=100_000_000_000), \
             mock.patch("backend_service.routes.setup.gpu_bundle._read_python_version", return_value="3.13.1"), \
             mock.patch("backend_service.routes.setup.gpu_bundle.platform.system", return_value="Linux"), \
             mock.patch("backend_service.routes.setup.gpu_bundle.platform.machine", return_value="x86_64"):
            start_resp = self.client.post("/api/setup/install-gpu-bundle", json={})
            self.assertEqual(start_resp.status_code, 200)
            # Wait for the background thread to finish. The worker is daemon=True
            # and the test env has no real network / disk — it exits in milliseconds.
            import time as _time
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                if status["done"]:
                    break
                _time.sleep(0.05)

        self.assertTrue(status["done"])
        self.assertEqual(status["phase"], "done")
        self.assertTrue(status["requiresRestart"])
        self.assertTrue(status["cudaVerified"])
        self.assertEqual(status["pythonVersion"], "3.13.1")
        self.assertIsNotNone(status["indexUrlUsed"])

    def _fake_locked_torch(self):
        """A torch folder whose DLL cannot be opened for writing (stands in for a DLL the backend has loaded)."""
        import os
        import stat

        dll = self.extras_dir / "torch" / "lib" / "c10.dll"
        dll.parent.mkdir(parents=True)
        dll.write_bytes(b"x")
        (self.extras_dir / "torch" / "version.py").write_text("__version__ = '2.14.1+cu130'\n", encoding="utf-8")
        os.chmod(dll, stat.S_IREAD)
        def writable() -> None:
            try:
                os.chmod(dll, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass  # the temporary folder is already gone

        self.addCleanup(writable)
        return dll

    def test_locked_torch_dlls_are_found_on_windows_only(self):
        from backend_service.routes.setup import _install_helpers

        self._fake_locked_torch()
        with mock.patch.object(_install_helpers.sys, "platform", "win32"):
            self.assertEqual(_install_helpers.locked_torch_files(self.extras_dir), ["c10.dll"])
        with mock.patch.object(_install_helpers.sys, "platform", "linux"):
            self.assertEqual(_install_helpers.locked_torch_files(self.extras_dir), [])

    def test_install_with_torch_loaded_changes_nothing_and_says_to_restart(self):
        """RTX 4090 run: the clean-up removed torch's Python files, kept the locked DLLs and left torch unusable."""
        from backend_service.routes.setup import _install_helpers

        self._fake_locked_torch()
        with mock.patch.object(_install_helpers.sys, "platform", "win32"),              mock.patch("backend_service.routes.setup.gpu_bundle._free_bytes", return_value=100_000_000_000),              mock.patch("backend_service.routes.setup.gpu_bundle._read_python_version", return_value="3.12.10"),              mock.patch("backend_service.routes.setup.gpu_bundle.platform.system", return_value="Windows"),              mock.patch("backend_service.routes.setup._install_helpers.subprocess.run") as pip:
            self.client.post("/api/setup/install-gpu-bundle", json={})
            import time as _time
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                if status["done"]:
                    break
                _time.sleep(0.05)

        self.assertEqual(status["phase"], "error")
        self.assertIn("Restart Backend", status["error"])
        self.assertTrue((self.extras_dir / "torch" / "version.py").exists())  # nothing was deleted
        pip.assert_not_called()

    def test_install_keeps_the_tested_cuda_torch_and_adds_torchvision(self):
        """A runtime installed before torchvision joined the bundle: torch is not fetched again, torchvision lands."""
        from backend_service.routes.setup._gpu_pins import TORCH_PIN, TORCHVISION_PIN

        pip_calls: list[tuple[str, str | None]] = []

        def fake_pip(_python, spec, _target, pip_index_url, _flags):
            pip_calls.append((spec, pip_index_url))
            return True, f"Successfully installed {spec}"

        with mock.patch(
            "backend_service.routes.setup.gpu_bundle._find_installed_torch_version",
            return_value=f"{TORCH_PIN}+cu134",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._install_torch_walking_indexes",
        ) as walk, mock.patch(
            "backend_service.routes.setup.gpu_bundle._purge_stale_torch_from_extras",
        ) as purge, mock.patch(
            "backend_service.routes.setup.gpu_bundle._run_pip_install", side_effect=fake_pip,
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._verify_cuda", return_value=(True, "cuda_available=true"),
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._free_bytes", return_value=100_000_000_000,
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._read_python_version", return_value="3.12.10",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle.platform.system", return_value="Linux",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle.platform.machine", return_value="x86_64",
        ), mock.patch("backend_service.routes.setup._gpu_pins.sys.platform", "win32"):
            self.client.post("/api/setup/install-gpu-bundle", json={})
            import time as _time
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                if status["done"]:
                    break
                _time.sleep(0.05)

        walk.assert_not_called()
        purge.assert_not_called()
        self.assertIn(
            (f"torchvision=={TORCHVISION_PIN}", "https://download.pytorch.org/whl/cu134"), pip_calls,
        )
        self.assertFalse([spec for spec, _ in pip_calls if spec.startswith("torch==") or spec.startswith("torch>")])

    def _run_bundle_with_current_torch(self, fake_pip, *, platform_override: str = "linux") -> dict:
        """Run the bundle with the tested CUDA torch already in extras (the fast path) and return the final status."""
        from backend_service.routes.setup import _install_helpers
        from backend_service.routes.setup._gpu_pins import TORCH_PIN

        with mock.patch(
            "backend_service.routes.setup.gpu_bundle._find_installed_torch_version",
            return_value=f"{TORCH_PIN}+cu134",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._install_torch_walking_indexes",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._purge_stale_torch_from_extras",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._run_pip_install", side_effect=fake_pip,
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._verify_cuda", return_value=(True, "cuda_available=true"),
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._free_bytes", return_value=100_000_000_000,
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._read_python_version", return_value="3.12.10",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle.platform.system", return_value="Linux",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle.platform.machine", return_value="x86_64",
        ), mock.patch("backend_service.routes.setup._gpu_pins.sys.platform", "win32"), \
                mock.patch.object(_install_helpers.sys, "platform", platform_override):
            self.client.post("/api/setup/install-gpu-bundle", json={})
            import time as _time
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                if status["done"]:
                    break
                _time.sleep(0.05)
        return status

    def _write_torchvision(self, version: str) -> Path:
        package = self.extras_dir / "torchvision"
        package.mkdir(parents=True, exist_ok=True)
        (self.extras_dir / f"torchvision-{version}.dist-info").mkdir(parents=True, exist_ok=True)
        return package

    def _write_package(self, name: str, version: str) -> None:
        info = self.extras_dir / f"{name}-{version}.dist-info"
        (self.extras_dir / name).mkdir(parents=True, exist_ok=True)
        info.mkdir(parents=True, exist_ok=True)
        (self.extras_dir / name / "__init__.py").write_text(version, encoding="utf-8")
        (self.extras_dir / name / "_core.pyd").write_bytes(b"x")
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
        (info / "RECORD").write_text("".join(
            f"{path},,\n" for path in (f"{name}/__init__.py", f"{name}/_core.pyd", f"{info.name}/METADATA", f"{info.name}/RECORD")
        ), encoding="utf-8")

    def test_loaded_packages_are_moved_aside_before_pip_and_restored_when_not_replaced(self):
        """A loaded numpy cannot be deleted on Windows: pip stopped there and never moved soundfile in (2026-12-31)."""
        from backend_service.routes.setup import _install_helpers

        for name, version in (("numpy", "2.5.5"), ("extra", "1.0"), ("idle", "1.0")):
            self._write_package(name, version)
        earlier = self.extras_dir.parent / "stale-core" / "scipy-1.0.in-use"
        earlier.mkdir(parents=True)
        seen: list[bool] = []

        def fake_pip(_python, spec, _target, _index, _flags):
            seen.append((self.extras_dir / "numpy" / "_core.pyd").exists())
            if spec.startswith("librosa"):
                self._write_package("numpy", "2.4.4")
            return True, f"Successfully installed {spec}"

        with mock.patch.object(_install_helpers, "_is_locked", lambda path: path.parent.name in ("numpy", "extra")):
            status = self._run_bundle_with_current_torch(fake_pip, platform_override="win32")

        self.assertEqual(status["phase"], "done", status)
        self.assertFalse(seen[0])
        self.assertEqual((self.extras_dir / "numpy" / "__init__.py").read_text(encoding="utf-8"), "2.4.4")
        self.assertFalse((self.extras_dir / "numpy-2.5.5.dist-info").exists())
        self.assertEqual((self.extras_dir / "extra" / "__init__.py").read_text(encoding="utf-8"), "1.0")
        self.assertTrue((self.extras_dir / "idle" / "_core.pyd").exists())
        self.assertFalse(earlier.exists())

    def test_failed_torchvision_is_reported_not_success(self):
        """A torchvision row with ok False must not end in a clean "GPU support installed"."""
        def fake_pip(_python, spec, _target, _index, _flags):
            if spec.startswith("torchvision"):
                return False, "ERROR: torchvision failed"
            return True, f"Successfully installed {spec}"

        status = self._run_bundle_with_current_torch(fake_pip)
        self.assertEqual(status["phase"], "done")
        self.assertIn("torchvision", status["message"])
        self.assertIn("failed", status["message"])

    def test_packages_that_need_torch_never_bring_another_torch(self):
        flags: dict[str, list[str]] = {}

        def fake_pip(_python, spec, _target, _index, extra):
            flags[spec.split(">=")[0].split("==")[0]] = extra
            return True, f"Successfully installed {spec}"

        self._run_bundle_with_current_torch(fake_pip)
        self.assertEqual({name for name, extra in flags.items() if "--no-deps" in extra},
                         {"torchvision", "accelerate", "bitsandbytes"})

    def test_a_file_held_for_a_moment_is_tried_again(self):
        """Windows refuses to replace a file that another process holds."""
        tries: list[str] = []

        def fake_pip(_python, spec, _target, _index, _flags):
            tries.append(spec)
            if spec.startswith("diffusers") and tries.count(spec) == 1:
                return False, "PermissionError: [WinError 5] Access is denied: 'charset_normalizer\\cd.pyd'"
            if spec.startswith("ftfy"):
                return False, "ERROR: No matching distribution found for ftfy"
            return True, f"Successfully installed {spec}"

        with mock.patch("backend_service.routes.setup.gpu_bundle._LOCK_RETRY_SECONDS", 0.0):
            status = self._run_bundle_with_current_torch(fake_pip)
        self.assertEqual([sum(s.startswith(name) for s in tries) for name in ("diffusers", "ftfy")], [2, 1])
        self.assertEqual({a["package"]: a["ok"] for a in status["attempts"] if a.get("package") in ("diffusers", "ftfy")},
                         {"diffusers": True, "ftfy": False})

    def test_matching_torchvision_is_not_reinstalled(self):
        from backend_service.routes.setup._gpu_pins import TORCHVISION_PIN

        self._write_torchvision(f"{TORCHVISION_PIN}+cu134")
        specs: list[str] = []

        def fake_pip(_python, spec, _target, _index, _flags):
            specs.append(spec)
            return True, f"Successfully installed {spec}"

        status = self._run_bundle_with_current_torch(fake_pip)
        self.assertEqual(status["phase"], "done")
        self.assertFalse([s for s in specs if s.startswith("torchvision")])
        rows = [a for a in status["attempts"] if a.get("phase") == "torchvision"]
        self.assertTrue(rows and rows[-1]["ok"])
        self.assertNotIn("failed", status["message"])

    def test_locked_torchvision_stops_with_restart_message(self):
        """An older torchvision whose ``_C.pyd`` the backend has loaded: stop before pip touches it."""
        import os
        import stat

        package = self._write_torchvision("0.20.0")
        pyd = package / "_C.pyd"
        pyd.write_bytes(b"x")
        os.chmod(pyd, stat.S_IREAD)
        self.addCleanup(lambda: os.chmod(pyd, stat.S_IWRITE | stat.S_IREAD) if pyd.exists() else None)
        specs: list[str] = []

        def fake_pip(_python, spec, _target, _index, _flags):
            specs.append(spec)
            return True, "ok"

        status = self._run_bundle_with_current_torch(fake_pip, platform_override="win32")
        self.assertEqual(status["phase"], "error")
        self.assertIn("Restart Backend", status["error"])
        self.assertIn("torchvision", status["error"])
        self.assertEqual(specs, [])
        self.assertTrue(pyd.exists())

    def test_start_install_repairs_cpu_torch_after_dependency_clobber(self):
        """A ``+cpu`` local version is still a clobber and must be repaired."""
        index_url = "https://download.pytorch.org/whl/cu124"
        pip_calls: list[tuple[str, str | None, list[str]]] = []

        def fake_pip(_python, spec, _target, pip_index_url, extra_flags):
            pip_calls.append((spec, pip_index_url, list(extra_flags)))
            return True, f"Successfully installed {spec}"

        with mock.patch(
            "backend_service.routes.setup.gpu_bundle._install_torch_walking_indexes",
            return_value=(True, index_url),
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._find_installed_torch_version",
            side_effect=["2.6.0+cu124", "2.6.0+cpu"],
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._run_pip_install",
            side_effect=fake_pip,
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._verify_cuda",
            return_value=(True, "cuda_available=true"),
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._free_bytes",
            return_value=100_000_000_000,
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle._read_python_version",
            return_value="3.13.1",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle.platform.system",
            return_value="Linux",
        ), mock.patch(
            "backend_service.routes.setup.gpu_bundle.platform.machine",
            return_value="x86_64",
        ):
            self.client.post("/api/setup/install-gpu-bundle", json={})
            import time as _time
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                if status["done"]:
                    break
                _time.sleep(0.05)

        self.assertEqual(status["phase"], "done")
        self.assertTrue(status["cudaVerified"])
        self.assertTrue(any(a.get("phase") == "torch-repair" for a in status["attempts"]))
        repair_calls = [
            call for call in pip_calls
            if call[0] == "torch==2.6.0" and call[1] == index_url
        ]
        # The repair restores the same torch, not whatever the index has newest.
        self.assertEqual(len(repair_calls), 1)
        self.assertIn("--force-reinstall", repair_calls[0][2])

    def test_start_install_fails_when_disk_space_low(self):
        """A preflight check stops the install before any pip calls."""
        with mock.patch("backend_service.routes.setup.gpu_bundle._free_bytes", return_value=1_000_000), \
             mock.patch("backend_service.routes.setup.gpu_bundle._read_python_version", return_value="3.13.1"):
            self.client.post("/api/setup/install-gpu-bundle", json={})
            import time as _time
            deadline = _time.time() + 3.0
            while _time.time() < deadline:
                status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                if status["done"]:
                    break
                _time.sleep(0.05)

        self.assertTrue(status["done"])
        self.assertEqual(status["phase"], "error")
        self.assertIn("GB free", status["error"])

    def test_start_install_flags_no_wheel_for_python(self):
        """When every CUDA index returns 'no matching distribution', surface it."""
        def no_wheel_run(*args, **kwargs):
            return mock.Mock(
                returncode=1,
                stdout="",
                stderr="ERROR: Could not find a version that satisfies the requirement torch\n"
                       "ERROR: No matching distribution found for torch",
            )

        with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run", side_effect=no_wheel_run), \
             mock.patch("backend_service.routes.setup.gpu_bundle._free_bytes", return_value=100_000_000_000), \
             mock.patch("backend_service.routes.setup.gpu_bundle._purge_stale_torch_from_extras", return_value=["torch"]), \
             mock.patch("backend_service.routes.setup.gpu_bundle._read_python_version", return_value="3.14.0"), \
             mock.patch("backend_service.routes.setup.gpu_bundle.platform.system", return_value="Linux"), \
             mock.patch("backend_service.routes.setup.gpu_bundle.platform.machine", return_value="x86_64"):
            self.client.post("/api/setup/install-gpu-bundle", json={})
            import time as _time
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                if status["done"]:
                    break
                _time.sleep(0.05)

        self.assertTrue(status["done"])
        self.assertEqual(status["phase"], "error")
        self.assertTrue(status["noWheelForPython"])
        self.assertIn("3.14.0", status["error"])

    def test_apple_silicon_skips_cuda_walk_and_still_runs_remaining_packages(self):
        """On Apple Silicon, torch CUDA install is skipped; remaining bundle still runs."""
        pip_calls: list[str] = []

        def fake_run(cmd, *args, **kwargs):
            # Track which packages pip was asked to install so we can confirm
            # mlx-video appears (added only on Apple Silicon) and torch does
            # not (skipped on Apple Silicon).
            if isinstance(cmd, (list, tuple)):
                joined = " ".join(str(c) for c in cmd)
                pip_calls.append(joined)
            return mock.Mock(returncode=0, stdout="Successfully installed", stderr="")

        with mock.patch("backend_service.routes.setup._install_helpers.subprocess.run", side_effect=fake_run), \
             mock.patch("backend_service.routes.setup.gpu_bundle._free_bytes", return_value=100_000_000_000), \
             mock.patch("backend_service.routes.setup.gpu_bundle._read_python_version", return_value="3.13.1"), \
             mock.patch("backend_service.routes.setup.gpu_bundle.platform.system", return_value="Darwin"), \
             mock.patch("backend_service.routes.setup.gpu_bundle.platform.machine", return_value="arm64"):
            self.client.post("/api/setup/install-gpu-bundle", json={})
            import time as _time
            deadline = _time.time() + 5.0
            while _time.time() < deadline:
                status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                if status["done"]:
                    break
                _time.sleep(0.05)

        self.assertTrue(status["done"])
        self.assertEqual(status["phase"], "done")
        self.assertTrue(status["cudaVerified"])
        self.assertIsNone(status["indexUrlUsed"])
        # Torch was never pip-installed (we use the bundled MPS torch).
        self.assertFalse(any("torch>=2.4.0" in call for call in pip_calls))
        # Diffusers still got installed (regression guard for the Apple Silicon branch).
        self.assertTrue(any("diffusers" in call for call in pip_calls))

    def test_apple_silicon_installs_the_torchvision_of_the_torch_in_use(self):
        """B1715: the video check asks for torchvision, which the Mac app does not ship. It goes in last, since a
        package before it can bring a torch of its own, and from PyPI, which has the Mac builds."""
        cases = {"2.11.0": "torchvision==0.26.*", None: "torchvision==0.29.2"}  # None: only the torch the app ships
        for in_extras, wanted in cases.items():
            for lands in (True, False):
                with self.subTest(in_extras=in_extras, lands=lands):
                    calls: list[tuple[str, str | None, list[str]]] = []

                    def fake_pip(_python, spec, _target, index_url, flags):
                        calls.append((spec, index_url, flags))
                        return lands or not spec.startswith("torchvision"), "pip output"

                    setup = "backend_service.routes.setup.gpu_bundle."
                    with mock.patch(setup + "_find_installed_torch_version", return_value=in_extras), \
                         mock.patch(setup + "importlib.metadata.version", return_value="2.15.0"), \
                         mock.patch(setup + "_run_pip_install", side_effect=fake_pip), \
                         mock.patch(setup + "_free_bytes", return_value=100_000_000_000), \
                         mock.patch(setup + "_read_python_version", return_value="3.12.10"), \
                         mock.patch(setup + "platform.system", return_value="Darwin"), \
                         mock.patch(setup + "platform.machine", return_value="arm64"):
                        self.client.post("/api/setup/install-gpu-bundle", json={})
                        import time as _time
                        deadline = _time.time() + 5.0
                        while _time.time() < deadline:
                            status = self.client.get("/api/setup/install-gpu-bundle/status").json()
                            if status["done"]:
                                break
                            _time.sleep(0.05)

                    self.assertEqual(calls[-1], (wanted, None, ["--force-reinstall", "--no-deps"]))
                    constraint = Path(calls[0][2][-1]).read_text(encoding="utf-8")
                    self.assertIn(f"torch=={in_extras or '2.15.0'}", constraint)
                    self.assertEqual("torchvision" in status["message"], not lands)

    def test_second_start_while_running_returns_existing_job(self):
        """Don't spawn two installers in parallel — UI gets whichever started first."""
        # Prime the job state as if an install is already running.
        import backend_service.routes.setup as setup_module
        setup_module.gpu_bundle._GPU_BUNDLE_JOB.phase = "downloading"
        setup_module.gpu_bundle._GPU_BUNDLE_JOB.id = "existing-job-id"
        setup_module.gpu_bundle._GPU_BUNDLE_JOB.done = False
        setup_module.gpu_bundle._GPU_BUNDLE_JOB.package_current = "torch"

        with mock.patch("backend_service.routes.setup.gpu_bundle._free_bytes", return_value=100_000_000_000), \
             mock.patch("backend_service.routes.setup.gpu_bundle._read_python_version", return_value="3.13.1"):
            resp = self.client.post("/api/setup/install-gpu-bundle", json={})
        body = resp.json()
        self.assertEqual(body["id"], "existing-job-id")
        self.assertEqual(body["phase"], "downloading")
        self.assertEqual(body["packageCurrent"], "torch")


class DllLockDetectionTests(unittest.TestCase):
    """``_looks_like_dll_lock`` is a Windows-specific heuristic that swaps a
    generic pip rmtree failure for an actionable 'restart backend, retry
    install' message. Pure-function unit tests because this path is hard
    to exercise end-to-end on a Linux CI runner.
    """

    def test_matches_winerror_5_on_torch_dll(self):
        from backend_service.routes.setup import _looks_like_dll_lock
        output = (
            "ERROR: Exception:\n"
            "shutil.rmtree(target_item_dir)\n"
            "PermissionError: [WinError 5] Access is denied: "
            "'C:\\\\Users\\\\Dan\\\\AppData\\\\Local\\\\ChaosEngineAI\\\\extras\\\\site-packages\\\\torch\\\\lib\\\\asmjit.dll'"
        )
        self.assertTrue(_looks_like_dll_lock(output))

    def test_does_not_match_unrelated_pip_failure(self):
        from backend_service.routes.setup import _looks_like_dll_lock
        # A generic "no matching distribution" failure (the Python 3.14
        # wheel-missing case) must NOT be misclassified as a DLL lock —
        # otherwise users on unsupported Python get the wrong advice.
        output = (
            "ERROR: Could not find a version that satisfies the requirement torch>=2.4.0\n"
            "ERROR: No matching distribution found for torch>=2.4.0"
        )
        self.assertFalse(_looks_like_dll_lock(output))

    def test_does_not_match_locked_non_torch_file(self):
        from backend_service.routes.setup import _looks_like_dll_lock
        # WinError 5 on a non-torch file (e.g. some editor-locked script)
        # shouldn't point users at the "restart backend" remedy, because
        # restarting the backend won't release unrelated file handles.
        output = "PermissionError: [WinError 5] Access is denied: 'C:\\\\something-else\\\\config.json'"
        self.assertFalse(_looks_like_dll_lock(output))


class TorchUpgradeHelperUnitTests(unittest.TestCase):
    """Pure-function tests for the torch-upgrade detection helpers.

    These don't need a TestClient or a backend — they exercise the version
    parsing, classification, and rollback move/restore primitives in
    isolation so a regression here surfaces with a fast, focused test.
    """

    def test_extract_cuda_tag_handles_cuda_variants(self):
        from backend_service.routes.setup._install_helpers import _extract_cuda_tag
        self.assertEqual(_extract_cuda_tag("2.6.0+cu124"), "cu124")
        self.assertEqual(_extract_cuda_tag("2.6.0+cu128"), "cu128")
        self.assertEqual(_extract_cuda_tag("2.6.1+cu121"), "cu121")

    def test_extract_cuda_tag_returns_none_for_cpu_and_bare(self):
        from backend_service.routes.setup._install_helpers import _extract_cuda_tag
        self.assertIsNone(_extract_cuda_tag("2.6.0+cpu"))
        self.assertIsNone(_extract_cuda_tag("2.6.0"))
        self.assertIsNone(_extract_cuda_tag(None))
        self.assertIsNone(_extract_cuda_tag(""))
        # ROCm / XPU / arbitrary local tags must not be misread as CUDA.
        self.assertIsNone(_extract_cuda_tag("2.6.0+rocm6.0"))

    def test_index_url_for_cuda_tag(self):
        from backend_service.routes.setup._install_helpers import _index_url_for_cuda_tag
        self.assertEqual(
            _index_url_for_cuda_tag("cu124"),
            "https://download.pytorch.org/whl/cu124",
        )
        self.assertEqual(
            _index_url_for_cuda_tag("CU128"),  # normalise case
            "https://download.pytorch.org/whl/cu128",
        )
        # Anything that doesn't look like cu<N> must short-circuit.
        self.assertIsNone(_index_url_for_cuda_tag(None))
        self.assertIsNone(_index_url_for_cuda_tag("cpu"))
        self.assertIsNone(_index_url_for_cuda_tag("rocm6.0"))

    def test_parse_version_triple(self):
        from backend_service.routes.setup._install_helpers import _parse_version_triple
        self.assertEqual(_parse_version_triple("2.6.0"), (2, 6, 0))
        self.assertEqual(_parse_version_triple("2.6.1+cu124"), (2, 6, 1))
        self.assertEqual(_parse_version_triple("2.7"), (2, 7, 0))
        # Pre-release suffix on patch — strip digits-only.
        self.assertEqual(_parse_version_triple("2.6.0rc1"), (2, 6, 0))
        self.assertIsNone(_parse_version_triple("not-a-version"))

    def test_classify_torch_upgrade(self):
        from backend_service.routes.setup._install_helpers import _classify_torch_upgrade
        self.assertEqual(_classify_torch_upgrade("2.6.0+cu124", "2.6.1+cu124"), "patch")
        self.assertEqual(_classify_torch_upgrade("2.6.0+cu124", "2.7.0+cu124"), "minor")
        self.assertEqual(_classify_torch_upgrade("2.6.0+cu124", "3.0.0+cu124"), "major")
        # Same version → no upgrade.
        self.assertIsNone(_classify_torch_upgrade("2.6.0+cu124", "2.6.0+cu124"))
        # Latest is older → no upgrade (this can happen if the user has a
        # nightly wheel and the stable index lags).
        self.assertIsNone(_classify_torch_upgrade("2.7.0+cu124", "2.6.0+cu124"))

    def test_query_latest_torch_version_parses_first_line_shape(self):
        from backend_service.routes.setup._install_helpers import _query_latest_torch_version
        # The preferred pip output: ``torch (X.Y.Z+local)`` on the first line.
        stdout = "torch (2.6.1+cu124)\nAvailable versions: 2.6.1+cu124, 2.6.0+cu124, 2.5.1+cu124\n"
        with mock.patch(
            "backend_service.routes.setup._install_helpers.subprocess.run",
            return_value=mock.Mock(returncode=0, stdout=stdout, stderr=""),
        ):
            result = _query_latest_torch_version("/usr/bin/python3", "https://download.pytorch.org/whl/cu124")
        self.assertEqual(result, "2.6.1+cu124")

    def test_query_latest_torch_version_falls_back_to_available_versions(self):
        from backend_service.routes.setup._install_helpers import _query_latest_torch_version
        # Some pip versions omit the leading "torch (...)" header — we must
        # still extract the first entry from "Available versions: ...".
        stdout = "Available versions: 2.6.1+cu124, 2.6.0+cu124, 2.5.1+cu124\n"
        with mock.patch(
            "backend_service.routes.setup._install_helpers.subprocess.run",
            return_value=mock.Mock(returncode=0, stdout=stdout, stderr=""),
        ):
            result = _query_latest_torch_version("/usr/bin/python3", "https://download.pytorch.org/whl/cu124")
        self.assertEqual(result, "2.6.1+cu124")

    def test_query_latest_torch_version_returns_none_on_failure(self):
        from backend_service.routes.setup._install_helpers import _query_latest_torch_version
        # Non-zero exit → None (network failure, pip API drift, etc.).
        with mock.patch(
            "backend_service.routes.setup._install_helpers.subprocess.run",
            return_value=mock.Mock(returncode=1, stdout="", stderr="ERROR"),
        ):
            result = _query_latest_torch_version("/usr/bin/python3", "https://download.pytorch.org/whl/cu124")
        self.assertIsNone(result)

    def test_abi_dependents_present_finds_top_level_package_dir(self):
        from backend_service.routes.setup._install_helpers import _abi_dependents_present
        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp)
            (extras / "bitsandbytes").mkdir()
            (extras / "torchao").mkdir()
            # Unrelated packages should be ignored.
            (extras / "numpy").mkdir()
            found = _abi_dependents_present(extras)
            self.assertIn("bitsandbytes", found)
            self.assertIn("torchao", found)
            self.assertNotIn("numpy", found)
            self.assertNotIn("nunchaku", found)

    def test_abi_dependents_present_finds_dist_info_fallback(self):
        from backend_service.routes.setup._install_helpers import _abi_dependents_present
        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp)
            # No top-level package dir, only the dist-info — covers the
            # case where pip cleared the package folder but left metadata.
            (extras / "bitsandbytes-0.45.0.dist-info").mkdir()
            (extras / "bitsandbytes-0.45.0.dist-info" / "METADATA").write_text(
                "Name: bitsandbytes\nVersion: 0.45.0\n", encoding="utf-8",
            )
            found = _abi_dependents_present(extras)
            self.assertIn("bitsandbytes", found)

    def test_nunchaku_is_manual_install_not_pypi(self):
        """PyPI 'nunchaku' is an unrelated project — the allowlist must not
        install it; the endpoint answers with manual wheel instructions."""
        from backend_service.routes.setup import (
            _INSTALLABLE_PIP_PACKAGES,
            _MANUAL_INSTALL_MESSAGES,
        )
        self.assertNotIn("nunchaku", _INSTALLABLE_PIP_PACKAGES)
        self.assertIn("unrelated project", _MANUAL_INSTALL_MESSAGES["nunchaku"])
        self.assertIn("{python}", _MANUAL_INSTALL_MESSAGES["nunchaku"])
        # sageattention==2.2.0 never resolved on PyPI (max is 1.0.6).
        self.assertNotIn("sageattention", _INSTALLABLE_PIP_PACKAGES)
        self.assertIn("{python}", _MANUAL_INSTALL_MESSAGES["sageattention"])

    def test_abi_rebuild_never_reinstalls_nunchaku_or_sageattention_from_pypi(self):
        """The rebuild reinstalls by bare PyPI name. PyPI 'nunchaku' is an
        unrelated project and PyPI 'sageattention' tops out at 1.0.6, so a
        rebuild would clobber a real SVDQuant / SageAttention-2 install."""
        from backend_service.routes.setup._install_helpers import _abi_dependents_present
        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp)
            (extras / "nunchaku").mkdir()
            (extras / "sageattention").mkdir()
            self.assertEqual(_abi_dependents_present(extras), [])

    def test_move_torch_to_rollback_moves_torch_and_nvidia_dirs(self):
        from backend_service.routes.setup._install_helpers import _move_torch_to_rollback
        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp)
            torch_dir = extras / "torch"
            torch_dir.mkdir()
            (torch_dir / "version.py").write_text("__version__ = '2.6.0+cu124'\n")
            dist_info = extras / "torch-2.6.0+cu124.dist-info"
            dist_info.mkdir()
            (extras / "nvidia_cublas_cu12").mkdir()
            (extras / "diffusers").mkdir()  # Should NOT be moved.

            rollback = _move_torch_to_rollback(extras, "2.6.0+cu124")
            self.assertIsNotNone(rollback)
            assert rollback is not None  # mypy

            self.assertTrue(rollback.exists())
            self.assertTrue(rollback.name.startswith(".torch-rollback-"))
            self.assertFalse(torch_dir.exists())
            self.assertFalse(dist_info.exists())
            self.assertFalse((extras / "nvidia_cublas_cu12").exists())
            # Unrelated package stays put.
            self.assertTrue((extras / "diffusers").exists())
            # Moved entries actually landed in the rollback dir.
            self.assertTrue((rollback / "torch").exists())
            self.assertTrue((rollback / "nvidia_cublas_cu12").exists())

    def test_move_torch_to_rollback_returns_none_when_nothing_to_move(self):
        from backend_service.routes.setup._install_helpers import _move_torch_to_rollback
        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp)
            (extras / "diffusers").mkdir()  # Not torch.
            # No torch dirs present — should return None and NOT leave an
            # empty rollback dir behind.
            result = _move_torch_to_rollback(extras, "2.6.0+cu124")
            self.assertIsNone(result)
            stubs = [p.name for p in extras.iterdir() if p.name.startswith(".torch-rollback-")]
            self.assertEqual(stubs, [])

    def test_restore_torch_from_rollback_round_trips(self):
        from backend_service.routes.setup._install_helpers import (
            _move_torch_to_rollback,
            _restore_torch_from_rollback,
        )
        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp)
            (extras / "torch").mkdir()
            (extras / "torch" / "version.py").write_text("__version__ = '2.6.0+cu124'\n")
            (extras / "torch-2.6.0+cu124.dist-info").mkdir()
            (extras / "nvidia_cublas_cu12").mkdir()

            rollback = _move_torch_to_rollback(extras, "2.6.0+cu124")
            self.assertIsNotNone(rollback)
            assert rollback is not None

            # Simulate the new install putting partial files in extras —
            # restore should wipe these before moving the rollback back.
            (extras / "torch").mkdir()
            (extras / "torch" / "stub.py").write_text("# half install\n")

            ok = _restore_torch_from_rollback(extras, rollback)
            self.assertTrue(ok)
            self.assertFalse(rollback.exists())
            # Original version.py is back where it belongs.
            version_path = extras / "torch" / "version.py"
            self.assertTrue(version_path.is_file())
            self.assertIn("2.6.0+cu124", version_path.read_text())
            self.assertTrue((extras / "torch-2.6.0+cu124.dist-info").exists())
            self.assertTrue((extras / "nvidia_cublas_cu12").exists())

    def test_cleanup_old_torch_rollbacks_keeps_most_recent(self):
        import time as _time
        from backend_service.routes.setup._install_helpers import _cleanup_old_torch_rollbacks
        with tempfile.TemporaryDirectory() as tmp:
            extras = Path(tmp)
            # Create three rollback dirs with deterministic mtimes so the
            # ordering is stable across filesystems.
            old1 = extras / ".torch-rollback-2.5.0_cu124"
            old2 = extras / ".torch-rollback-2.5.1_cu124"
            recent = extras / ".torch-rollback-2.6.0_cu124"
            for entry in (old1, old2, recent):
                entry.mkdir()
            now = _time.time()
            os.utime(old1, (now - 300, now - 300))
            os.utime(old2, (now - 200, now - 200))
            os.utime(recent, (now, now))

            removed = _cleanup_old_torch_rollbacks(extras, keep=1)
            self.assertIn(old1.name, removed)
            self.assertIn(old2.name, removed)
            self.assertNotIn(recent.name, removed)
            self.assertTrue(recent.exists())
            self.assertFalse(old1.exists())
            self.assertFalse(old2.exists())


class TorchUpgradeRouteTests(unittest.TestCase):
    """End-to-end tests for /api/setup/torch-upgrade-available + /upgrade-torch.

    Mocks the extras directory + the pip-index subprocess so we don't need
    a real torch install or a real PyTorch download index to drive these.
    """

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        state = ChaosEngineState(
            system_snapshot_provider=_fake_system_snapshot,
            settings_path=Path(self.tempdir.name) / "settings.json",
            benchmarks_path=Path(self.tempdir.name) / "benchmarks.json",
            chat_sessions_path=Path(self.tempdir.name) / "chats.json",
        )
        state.runtime = FakeRuntime()
        self.client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
        self.client.headers.update({"Authorization": f"Bearer {TEST_API_TOKEN}"})

        self.extras = Path(self.tempdir.name) / "extras"
        self.extras.mkdir()

        # A job record for this test alone — pytest reuses a single process.
        from backend_service.routes.setup import torch_upgrade as upgrade_module
        self._upgrade_module = upgrade_module
        own_job = mock.patch.object(upgrade_module, "_UPGRADE_JOB", upgrade_module._TorchUpgradeJobState())
        own_job.start()
        self.addCleanup(own_job.stop)

    def tearDown(self):
        self.tempdir.cleanup()

    def _install_fake_torch(self, version: str) -> None:
        """Stand up a fake torch dist-info so _find_installed_torch_version reports it."""
        dist_info = self.extras / f"torch-{version}.dist-info"
        dist_info.mkdir(parents=True, exist_ok=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: torch\nVersion: {version}\n",
            encoding="utf-8",
        )
        torch_pkg = self.extras / "torch"
        torch_pkg.mkdir(exist_ok=True)
        (torch_pkg / "version.py").write_text(f"__version__ = '{version}'\n")

    def test_available_apple_silicon_short_circuits(self):
        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=True,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._extras_site_packages",
            return_value=self.extras,
        ):
            resp = self.client.get("/api/setup/torch-upgrade-available")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["available"])
        self.assertEqual(body["reason"], "apple-silicon")

    def test_available_torch_missing(self):
        # Extras dir empty → torch-not-installed reason.
        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._extras_site_packages",
            return_value=self.extras,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=False,
        ):
            resp = self.client.get("/api/setup/torch-upgrade-available")
        body = resp.json()
        self.assertFalse(body["available"])
        self.assertEqual(body["reason"], "torch-not-installed")

    def test_available_cpu_wheel(self):
        self._install_fake_torch("2.6.0+cpu")
        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._extras_site_packages",
            return_value=self.extras,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=False,
        ):
            resp = self.client.get("/api/setup/torch-upgrade-available")
        body = resp.json()
        self.assertFalse(body["available"])
        self.assertEqual(body["reason"], "cpu-wheel")
        self.assertEqual(body["current"], "2.6.0+cpu")

    def test_available_already_latest(self):
        self._install_fake_torch("2.6.1+cu124")
        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._extras_site_packages",
            return_value=self.extras,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=False,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._query_latest_torch_version",
            return_value="2.6.1+cu124",
        ):
            resp = self.client.get("/api/setup/torch-upgrade-available")
        body = resp.json()
        self.assertFalse(body["available"])
        self.assertEqual(body["reason"], "already-latest")
        self.assertEqual(body["current"], "2.6.1+cu124")
        self.assertEqual(body["latest"], "2.6.1+cu124")

    def test_available_happy_path_patch(self):
        self._install_fake_torch("2.6.0+cu124")
        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._extras_site_packages",
            return_value=self.extras,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=False,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._query_latest_torch_version",
            return_value="2.6.1+cu124",
        ):
            resp = self.client.get("/api/setup/torch-upgrade-available")
        body = resp.json()
        self.assertTrue(body["available"])
        self.assertEqual(body["current"], "2.6.0+cu124")
        self.assertEqual(body["latest"], "2.6.1+cu124")
        self.assertEqual(body["upgradeType"], "patch")
        # Patch bumps don't trigger rebuilds — the C++ ABI is stable.
        self.assertEqual(body["rebuildPackages"], [])
        self.assertEqual(body["indexUrl"], "https://download.pytorch.org/whl/cu124")

    def test_available_happy_path_minor_lists_rebuild_packages(self):
        self._install_fake_torch("2.6.0+cu124")
        # Make bitsandbytes + torchao look installed so the rebuild list
        # picks them up.
        (self.extras / "bitsandbytes").mkdir()
        (self.extras / "torchao").mkdir()
        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._extras_site_packages",
            return_value=self.extras,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=False,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._query_latest_torch_version",
            return_value="2.7.0+cu124",
        ):
            resp = self.client.get("/api/setup/torch-upgrade-available")
        body = resp.json()
        self.assertTrue(body["available"])
        self.assertEqual(body["upgradeType"], "minor")
        self.assertIn("bitsandbytes", body["rebuildPackages"])
        self.assertIn("torchao", body["rebuildPackages"])

    def test_available_index_query_failed_surfaces_reason(self):
        self._install_fake_torch("2.6.0+cu124")
        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._extras_site_packages",
            return_value=self.extras,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=False,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._query_latest_torch_version",
            return_value=None,
        ):
            resp = self.client.get("/api/setup/torch-upgrade-available")
        body = resp.json()
        self.assertFalse(body["available"])
        self.assertEqual(body["reason"], "index-query-failed")
        # Carries the current version so the UI can render a helpful
        # "we couldn't reach the pip index for cu124" diagnostic.
        self.assertEqual(body["current"], "2.6.0+cu124")
        self.assertEqual(body["indexUrl"], "https://download.pytorch.org/whl/cu124")

    def test_upgrade_apple_silicon_rejected(self):
        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=True,
        ):
            resp = self.client.post("/api/setup/upgrade-torch", json={"rebuildDependents": True})
        # Apple Silicon doesn't run CUDA torch; the endpoint must refuse
        # rather than kick off a doomed pip walk.
        self.assertEqual(resp.status_code, 400)

    def test_upgrade_status_starts_idle(self):
        resp = self.client.get("/api/setup/upgrade-torch/status")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["phase"], "idle")
        self.assertFalse(body["done"])
        self.assertIsNone(body["currentVersion"])
        self.assertIsNone(body["targetVersion"])

    def test_upgrade_second_start_while_running_returns_existing(self):
        # Prime a fake running job in the singleton — the second POST
        # should return THIS job, not start a parallel one.
        from backend_service.routes.setup import torch_upgrade as upgrade_module
        upgrade_module._UPGRADE_JOB.phase = "upgrading"
        upgrade_module._UPGRADE_JOB.id = "existing-upgrade-id"
        upgrade_module._UPGRADE_JOB.current_version = "2.6.0+cu124"
        upgrade_module._UPGRADE_JOB.target_version = "2.6.1+cu124"
        upgrade_module._UPGRADE_JOB.done = False

        with mock.patch(
            "backend_service.routes.setup.torch_upgrade._is_apple_silicon", return_value=False,
        ), mock.patch(
            "backend_service.routes.setup.torch_upgrade._extras_site_packages",
            return_value=self.extras,
        ):
            resp = self.client.post("/api/setup/upgrade-torch", json={"rebuildDependents": True})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["id"], "existing-upgrade-id")
        self.assertEqual(body["phase"], "upgrading")
        self.assertEqual(body["currentVersion"], "2.6.0+cu124")
        self.assertEqual(body["targetVersion"], "2.6.1+cu124")


if __name__ == "__main__":
    unittest.main()


def _write_dist(site: Path, name: str, version: str) -> None:
    dist = site / f"{name}-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")


class MlxSeriesConstraintTests(unittest.TestCase):
    """An overlay install must not bring an mlx newer than the app's (FU-098)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base = self.root / "base-site-packages"
        self.extras = self.root / "extras" / "site-packages"
        self.base.mkdir()
        self.extras.mkdir(parents=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _with_sys_path(self, *entries: Path):
        return mock.patch.object(sys, "path", [str(entry) for entry in entries])

    def test_the_constraint_follows_the_apps_own_mlx(self):
        from backend_service.routes.setup._install_helpers import _write_mlx_constraint

        _write_dist(self.base, "mlx", "0.31.2")
        with self._with_sys_path(self.extras, self.base):
            path = _write_mlx_constraint(self.extras)

        self.assertEqual(path, self.extras / ".chaosengine-mlx-constraints.txt")
        self.assertEqual(
            path.read_text(encoding="utf-8").splitlines(),
            ["mlx>=0.31,<0.32", "mlx-metal>=0.31,<0.32"],
        )

    def test_a_polluted_overlay_does_not_redefine_the_apps_mlx(self):
        from backend_service.routes.setup._install_helpers import _app_mlx_series

        _write_dist(self.base, "mlx", "0.31.2")
        _write_dist(self.extras, "mlx", "0.32.3")
        with self._with_sys_path(self.extras, self.base):
            self.assertEqual(_app_mlx_series(self.extras), (0, 31))

    def test_no_constraint_where_the_app_has_no_mlx(self):
        from backend_service.routes.setup._install_helpers import _write_mlx_constraint

        _write_dist(self.base, "numpy", "2.0.0")
        with self._with_sys_path(self.extras, self.base):
            self.assertIsNone(_write_mlx_constraint(self.extras))
        self.assertFalse((self.extras / ".chaosengine-mlx-constraints.txt").exists())


class GpuBundleContentsTests(unittest.TestCase):
    """The GPU bundle must carry the packages features import lazily (ftfy, bitsandbytes)."""

    def test_bundle_lists_ftfy_and_bitsandbytes_for_every_cuda_platform(self):
        from backend_service.routes.setup.gpu_bundle import _GPU_BUNDLE_PACKAGES

        labels = {label for label, _ in _GPU_BUNDLE_PACKAGES}
        self.assertTrue({"ftfy", "bitsandbytes", "librosa"} <= labels)  # librosa: lip sync's log-mel
        # No platform marker: the bundle installs them on Windows (win_amd64 wheel) and Linux alike.
        for label, spec in _GPU_BUNDLE_PACKAGES:
            if label in ("ftfy", "bitsandbytes"):
                self.assertNotIn(";", spec)
