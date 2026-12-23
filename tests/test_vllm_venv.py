"""vLLM's own environment on native Linux: paths and marker, the install job, the server engine, routing.

Nothing here installs vLLM, starts a server or asks the GPU; a throwaway home stands in for the user's.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend_service import vllm_venv
from backend_service.inference import vllm_venv_engine as engine_module
from backend_service.inference.base import BackendCapabilities
from backend_service.inference.vllm_venv_engine import (
    VllmVenvEngine,
    build_serve_command,
    kv_cache_bytes,
    request_error,
)
from backend_service.routes.setup import vllm_venv as route

_GIB = 1024**3
_REAL_POPEN = subprocess.Popen  # the engine tests patch ``subprocess.Popen`` for everyone
_VERSIONS = {"vllm": vllm_venv.VLLM_VERSION, "torch": "2.14.0+cu130", "python": "3.12.16"}


class _Home(unittest.TestCase):
    """A throwaway home on a pretend Linux host with an NVIDIA GPU."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        for patcher in (
            mock.patch.object(Path, "home", return_value=self.home),
            mock.patch.object(sys, "platform", "linux"),
            mock.patch("platform.machine", return_value="x86_64"),
            mock.patch("backend_service.helpers.gpu.nvidia_gpu_present", return_value=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake_install(self) -> None:
        python = vllm_venv.venv_python()
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("", encoding="utf-8")
        vllm_venv.write_marker(_VERSIONS)


class EnvironmentTests(_Home):
    def test_an_install_counts_only_with_its_marker_and_its_python(self):
        self.assertIsNone(vllm_venv.installed_version())
        self.fake_install()
        self.assertEqual(vllm_venv.installed_version(), vllm_venv.VLLM_VERSION)
        vllm_venv.venv_python().unlink()
        self.assertIsNone(vllm_venv.installed_version())
        self.fake_install()
        self.assertFalse(vllm_venv.left_unfinished())
        vllm_venv.mark_unfinished()
        self.assertTrue(vllm_venv.left_unfinished())
        self.assertIsNone(vllm_venv.installed_version())

    def test_a_marker_that_is_not_ours_reads_as_not_installed(self):
        self.fake_install()
        for text in ("not json", "[]", '{"schema": 99, "vllm": "1.0"}'):
            (vllm_venv.venv_dir() / "chaosengine-vllm.json").write_text(text, encoding="utf-8")
            self.assertIsNone(vllm_venv.installed_version(), text)

    def test_windows_never_reads_the_linux_environment(self):
        self.fake_install()
        with mock.patch.object(sys, "platform", "win32"):
            self.assertIsNone(vllm_venv.installed_version())
            self.assertIsNotNone(vllm_venv.unsupported_reason())

    def test_a_host_without_an_nvidia_gpu_is_refused_with_the_reason(self):
        self.assertIsNone(vllm_venv.unsupported_reason())
        with mock.patch("backend_service.helpers.gpu.nvidia_gpu_present", return_value=False):
            self.assertIn("NVIDIA", vllm_venv.unsupported_reason() or "")

    def test_a_copy_in_the_shared_folder_is_found_and_left_alone(self):
        shared = self.home / "extras"
        (shared / "vllm").mkdir(parents=True)
        (shared / "vllm-0.28.1.dist-info").mkdir()
        with mock.patch("backend_service.runtime_paths.extras_site_package_candidates", return_value=[shared]):
            self.assertEqual(vllm_venv.shared_install(), {"version": "0.28.1", "path": str(shared)})
        self.assertTrue((shared / "vllm").is_dir())

    def test_the_pip_command_pins_the_exact_version_into_the_venv(self):
        command = vllm_venv.install_command((3, 12))
        self.assertEqual(command[0], str(self.home / ".chaosengine/vllm-venv/bin/python"))
        self.assertIn(f"vllm=={vllm_venv.VLLM_VERSION}", command)
        self.assertIn("--constraint", command)
        self.assertNotIn("--target", command)
        # The tested package set was resolved on Python 3.12; another Python resolves its own.
        self.assertNotIn("--constraint", vllm_venv.install_command((3, 13)))

    def test_the_child_environment_has_no_app_packages_and_a_work_folder_on_disk(self):
        with mock.patch.dict(os.environ, {"PYTHONPATH": "/extras", "PYTHONHOME": "/bundle"}):
            env = vllm_venv.install_env()
        self.assertNotIn("/extras", env.get("PYTHONPATH", ""))
        self.assertNotIn("PYTHONHOME", env)
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")
        self.assertTrue(env["TMPDIR"].startswith(str(self.home)))
        self.assertTrue(env["PATH"].startswith(str(vllm_venv.venv_dir() / "bin")))

    def test_the_constraints_file_agrees_with_the_pin(self):
        lines = vllm_venv.CONSTRAINTS.read_text(encoding="utf-8").splitlines()
        self.assertIn(f"vllm=={vllm_venv.VLLM_VERSION}", lines)
        names = {line.split("==")[0] for line in lines if "==" in line}
        self.assertLessEqual({"torch", "transformers", "huggingface-hub"}, {n.replace("_", "-") for n in names})


class InstallJobTests(_Home):
    def setUp(self) -> None:
        super().setUp()
        route._JOB.__init__()
        self.runtime = mock.Mock(engine=None, _warm_pool={})
        app = FastAPI()
        app.include_router(route.router)
        app.state.chaosengine = mock.Mock(runtime=self.runtime)
        self.client = TestClient(app)
        self.commands: list[list[str]] = []
        self.fail_at: str | None = None
        smi = mock.Mock(returncode=0, stdout="GPU 0: NVIDIA GeForce RTX 4090\n", stderr="")
        for patcher in (
            mock.patch.object(route.subprocess, "run", return_value=smi),
            mock.patch.object(route.subprocess, "Popen", side_effect=self._popen),
            mock.patch.object(route.shutil, "disk_usage", return_value=mock.Mock(free=300e9)),
            mock.patch.object(vllm_venv, "missing_prerequisites", return_value=[]),
            mock.patch("backend_service.voice_env._base_python", return_value="/base/python"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _popen(self, command, **_kwargs):
        self.commands.append(command)
        if command[1:3] == ["-m", "venv"]:
            vllm_venv.venv_python().parent.mkdir(parents=True, exist_ok=True)
            vllm_venv.venv_python().write_text("", encoding="utf-8")
        text = json.dumps(_VERSIONS) + "\n" if "-c" in command else "ok\n"
        failed = self.fail_at is not None and self.fail_at in " ".join(command)
        return mock.Mock(stdout=io.StringIO("ERROR: no match\n" if failed else text), wait=lambda: int(failed))

    def _run_job(self) -> dict:
        started = self.client.post("/api/setup/install-vllm")
        self.assertEqual(started.status_code, 200, started.text)
        for _ in range(3000):
            job = self.client.get("/api/setup/install-vllm/status").json()
            if job["done"]:
                return job
            time.sleep(0.01)
        self.fail("the job did not end")

    def test_the_job_builds_the_environment_and_marks_it(self):
        before = self.client.get("/api/setup/vllm-status").json()
        self.assertEqual((before["supported"], before["installed"]), (True, False))
        job = self._run_job()
        self.assertEqual((job["phase"], job["error"], job["percent"]), ("done", None, 100.0))
        self.assertEqual([a["phase"] for a in job["attempts"]],
                         ["preflight", "venv", "pip-upgrade", "pip-vllm", "verify"])
        self.assertEqual(self.commands[0], ["/base/python", "-m", "venv", str(vllm_venv.venv_dir())])
        # Every later step runs the environment's own Python, so nothing can land in the app's folders.
        self.assertTrue(all(c[0] == str(vllm_venv.venv_python()) for c in self.commands[1:]))
        after = self.client.get("/api/setup/vllm-status").json()
        self.assertEqual((after["installed"], after["version"], after["updateAvailable"]),
                         (True, vllm_venv.VLLM_VERSION, False))
        self.assertFalse(vllm_venv.work_dir().exists())
        self.runtime.refresh_capabilities.assert_called_once_with(force=True)

    def test_a_failed_pip_step_leaves_it_not_installed_and_keeps_the_downloads(self):
        self.fake_install()
        self.fail_at = "vllm=="
        job = self._run_job()
        self.assertEqual(job["phase"], "error")
        self.assertFalse(job["attempts"][-1]["ok"])
        self.assertIn("no match", job["attempts"][-1]["output"])
        self.assertIsNone(vllm_venv.installed_version())
        self.assertTrue(vllm_venv.work_dir().is_dir())
        self.assertNotIn("--clear", self.commands[0])
        # pip would call the half-written packages "already satisfied", so the next try starts the venv over.
        self.fail_at = None
        self.commands.clear()
        self.assertEqual(self._run_job()["phase"], "done")
        self.assertIn("--clear", self.commands[0])

    def test_a_failure_before_pip_keeps_a_working_install(self):
        self.fake_install()
        with mock.patch.object(route.shutil, "disk_usage", return_value=mock.Mock(free=3e9)):
            job = self._run_job()
        self.assertIn("GB free", job["error"])
        self.assertEqual(vllm_venv.installed_version(), vllm_venv.VLLM_VERSION)

    def test_missing_system_packages_are_named(self):
        with mock.patch.object(vllm_venv, "missing_prerequisites", return_value=["build-essential"]):
            job = self._run_job()
        self.assertIn("sudo apt install -y build-essential", job["error"])
        self.assertEqual(self.commands, [])

    def test_an_unsupported_host_and_a_loaded_model_are_refused(self):
        with mock.patch.object(vllm_venv, "unsupported_reason", return_value="no GPU here"):
            self.assertEqual(self.client.post("/api/setup/install-vllm").status_code, 400)
        loaded = VllmVenvEngine(BackendCapabilities(pythonExecutable="", mlxAvailable=False, mlxLmAvailable=False,
                                                    mlxUsable=False))
        self.runtime.engine = loaded
        with mock.patch.object(loaded, "process_pid", return_value=4321):
            self.assertEqual(self.client.post("/api/setup/install-vllm").status_code, 409)
        self.assertEqual(self.commands, [])


class ServeCommandTests(_Home):
    def _command(self, **over):
        values = {"model": "/models/a b", "served_name": "org/name", "port": 5555, "context_tokens": 8192,
                  "gpu_share": 0.31, **over}
        return build_serve_command(**values)

    def test_it_listens_on_this_computer_only_and_serves_the_ref(self):
        command = self._command()
        self.assertEqual(command[:5], [str(vllm_venv.venv_python()), "-m", "vllm.entrypoints.cli.main", "serve",
                                       "/models/a b"])
        self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
        self.assertEqual(command[command.index("--served-model-name") + 1], "org/name")
        self.assertEqual(command[command.index("--gpu-memory-utilization") + 1], "0.31")
        self.assertNotIn("--speculative-config", command)

    def test_remote_code_only_for_a_catalog_row_that_asks_for_it(self):
        # FU-532: a pasted repo's own Python never runs.
        from backend_service.catalog import capabilities

        self.assertNotIn("--trust-remote-code", self._command())
        self.assertIn("--trust-remote-code", self._command(trust_remote_code=True))
        self.assertFalse(capabilities.trusts_remote_code("someone/custom-code", None))
        self.assertFalse(capabilities.trusts_remote_code("Qwen/Qwen3.8-27B-FP8", None))
        family = {"variants": [{"id": "org/needs-code", "repo": "org/needs-code", "trustRemoteCode": True}]}
        with mock.patch.object(capabilities, "MODEL_FAMILIES", [family]):
            self.assertTrue(capabilities.trusts_remote_code("local-name", "Org/Needs-Code"))
            self.assertFalse(capabilities.trusts_remote_code("org/needs-code-fork", None))

    def test_a_draft_is_passed_as_one_json_argument(self):
        config = {"method": "dflash", "model": "org/draft", "num_speculative_tokens": 7}
        command = self._command(speculative_config=config)
        self.assertEqual(json.loads(command[command.index("--speculative-config") + 1]), config)

    def test_a_dflash_draft_with_auto_map_runs_no_remote_code(self):
        # z-lab/Qwen3.5-27B-DFlash carries an ``auto_map``; vLLM 0.35 runs DFlashDraftModel from its own registry
        # and gives the draft the target's trust setting, so neither the draft nor the target is trusted.
        from backend_service.inference import _vllm_server

        with mock.patch("backend_service.vllm_engine._dflash_num_speculative_tokens", return_value=15):
            config, _note = _vllm_server.dflash_speculative_config(
                vllm_version="0.35.0", canonical_repo="Qwen/Qwen3.5-27B", path=None, model_ref="Qwen/Qwen3.5-27B")
        self.assertEqual(config, {"method": "dflash", "model": "z-lab/Qwen3.5-27B-DFlash",
                                  "num_speculative_tokens": 15})
        self.assertNotIn("--trust-remote-code", self._command(speculative_config=config))

    def test_the_kv_estimate_reads_the_models_config(self):
        folder = self.home / "model"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({
            "hidden_size": 1024, "num_attention_heads": 16, "num_key_value_heads": 8, "num_hidden_layers": 28,
            "head_dim": 128}), encoding="utf-8")
        self.assertEqual(kv_cache_bytes(str(folder), 1000), 2 * 2 * 28 * 8 * 128 * 1000)
        self.assertEqual(kv_cache_bytes("org/not-a-folder", 1000), 0)


class EngineTests(_Home):
    def setUp(self) -> None:
        super().setUp()
        self.fake_install()
        self.engine = VllmVenvEngine(BackendCapabilities(pythonExecutable="", mlxAvailable=False,
                                                         mlxLmAvailable=False, mlxUsable=False))
        self.process = mock.Mock(pid=2**22 + 1)
        self.process.poll.return_value = None
        popen = mock.patch.object(engine_module.subprocess, "Popen", return_value=self.process)
        self.popen = popen.start()
        self.addCleanup(popen.stop)
        for patcher in (
            mock.patch.object(engine_module, "gpu_free_total_bytes", return_value=(24 * _GIB, 24 * _GIB)),
            mock.patch.object(VllmVenvEngine, "_wait_for_server"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _remove_log(self):
        # Close the server's log first: Windows refuses to delete a file that is still open.
        handle = getattr(self.engine, "log_handle", None)
        if handle is not None and not handle.closed:
            handle.close()
        if self.engine.log_path:
            self.engine.log_path.unlink(missing_ok=True)

    def _load(self, **over):
        values = {"model_ref": "org/name", "model_name": "Name", "canonical_repo": "org/name", "source": "library",
                  "backend": "vllm", "path": None, "runtime_target": None, "cache_strategy": "native",
                  "cache_bits": 0, "fp16_layers": 0, "fused_attention": False, "fit_model_in_memory": True,
                  "context_tokens": 4096, **over}
        self.addCleanup(self._remove_log)
        return self.engine.load_model(**values)

    def test_the_key_travels_in_the_environment_and_not_on_the_command_line(self):
        self._load()
        args, kwargs = self.popen.call_args
        key = kwargs["env"]["VLLM_API_KEY"]
        self.assertGreater(len(key), 30)
        self.assertNotIn(key, " ".join(args[0]))
        self.assertEqual(self.engine._request_headers(), {"Authorization": f"Bearer {key}"})
        self.assertEqual(kwargs["cwd"], str(vllm_venv.venv_dir()))
        self.assertNotIn("shell", kwargs)
        # The app ends its backend's process group; the server has to be in it.
        self.assertNotIn("start_new_session", kwargs)

    def test_another_cache_strategy_loads_native_and_says_so(self):
        info = self._load(cache_strategy="triattention", cache_bits=3)
        self.assertEqual((info.engine, info.cacheStrategy, info.cacheBits), ("vllm", "native", 0))
        self.assertIn("without cache compression", info.runtimeNote)

    def test_nothing_starts_when_vllm_is_not_installed(self):
        vllm_venv.mark_unfinished()
        with self.assertRaisesRegex(RuntimeError, "Settings > Accelerators"):
            self._load()
        self.popen.assert_not_called()

    def test_a_failed_start_is_cleaned_up(self):
        with mock.patch.object(VllmVenvEngine, "_wait_for_server", side_effect=RuntimeError("out of memory")):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self._load()
        self.process.terminate.assert_called()
        self.assertIsNone(self.engine.process)
        self.assertIsNone(self.engine._api_key)

    def test_the_request_carries_thinking_samplers_schema_and_usage(self):
        self._load()
        payload = self.engine._chat_payload(
            messages=[], max_tokens=10, temperature=0.0, stream=True, tools=[{"type": "function"}],
            thinking_mode="off", samplers={"top_p": 0.9, "repeat_penalty": 1.1, "mirostat": 2},
            json_schema={"type": "object"})
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual((payload["top_p"], payload["repetition_penalty"]), (0.9, 1.1))
        self.assertNotIn("mirostat", payload)
        self.assertEqual(payload["response_format"]["json_schema"]["schema"], {"type": "object"})
        self.assertEqual(payload["tool_choice"], "none")
        self.assertEqual(payload["stream_options"], {"include_usage": True})

    def test_a_reply_limit_above_the_context_is_lowered_to_it(self):
        self._load(context_tokens=4096)
        request = {"messages": [], "temperature": 0.0, "stream": False, "tools": None, "thinking_mode": None,
                   "samplers": None, "json_schema": None}
        self.assertEqual(self.engine._chat_payload(max_tokens=8192, **request)["max_tokens"], 4096)
        self.assertEqual(self.engine._chat_payload(max_tokens=100, **request)["max_tokens"], 100)

    def test_errors_read_as_messages_and_one_to_fix_is_a_400(self):
        from backend_service.helpers.request_guards import RequestNotUsable

        def error(code: int, body: str) -> RuntimeError:
            return request_error(urllib.error.HTTPError("http://x", code, "Bad", {}, io.BytesIO(body.encode())), 4096)

        too_long = error(400, json.dumps({"error": {"message": "maximum context length", "param": "input_tokens"}}))
        self.assertIsInstance(too_long, RequestNotUsable)
        self.assertIn("4,096 tokens", str(too_long))
        other = error(400, json.dumps({"error": {"message": "bad schema", "param": None}}))
        self.assertEqual((type(other), str(other)), (RequestNotUsable, "bad schema"))
        broken = error(500, "boom")
        self.assertEqual((type(broken), str(broken)), (RuntimeError, "boom"))

    def test_a_child_that_outlives_the_server_is_killed(self):
        sleeper = _REAL_POPEN([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(sleeper.kill)
        import psutil

        self._load()
        self.engine._children = {sleeper.pid: psutil.Process(sleeper.pid)}
        self.engine.unload_model()
        self.assertIsNotNone(sleeper.wait(timeout=10))


class RoutingTests(_Home):
    def _engine(self, *, venv: bool, in_process: bool = False, tri_in_process: bool = False, strategy="native"):
        from backend_service.inference import engine_selection
        from backend_service.inference.controller import RuntimeController

        runtime = RuntimeController()
        runtime.capabilities = BackendCapabilities(
            pythonExecutable="", mlxAvailable=False, mlxLmAvailable=False, mlxUsable=False,
            vllmAvailable=venv or in_process, vllmVenvAvailable=venv)
        with mock.patch.object(engine_selection, "_triattention_runs_in_process", return_value=tri_in_process):
            return type(runtime._select_engine(backend="vllm", runtime_target="org/name", path=None,
                                               cache_strategy=strategy)).__name__

    def test_its_own_environment_comes_first(self):
        self.assertEqual(self._engine(venv=True), "VllmVenvEngine")
        self.assertEqual(self._engine(venv=False, in_process=True), "VLLMEngine")

    def test_triattention_stays_in_process_only_where_it_works(self):
        self.assertEqual(self._engine(venv=True, strategy="triattention"), "VllmVenvEngine")
        self.assertEqual(self._engine(venv=True, tri_in_process=True, strategy="triattention"), "VLLMEngine")

    def test_triattention_says_it_cannot_use_the_installed_vllm(self):
        from cache_compression import registry

        self.fake_install()
        strategy = registry.get("triattention")
        with mock.patch.object(type(strategy), "_vllm_installed", return_value=False):
            reason = strategy.vllm_blocked_reason()
        self.assertIn("cannot run with the vLLM that the app installs", reason or "")

    def test_dflash_reads_the_version_of_the_environment(self):
        import dflash

        self.fake_install()
        self.assertEqual(dflash.vllm_version(), vllm_venv.VLLM_VERSION)


class VllmPoolEstimateTests(unittest.TestCase):
    """B1414: vLLM reserves its pool (weights x 1.3 plus the KV allowance, at least 6 GiB) when it starts, so the chat
    memory estimate for a vLLM row is at least that pool."""

    def _fit(self, variant):
        from backend_service.helpers.fit import variant_fit
        from backend_service.helpers.hardware_class import hardware_class

        pc = hardware_class({"platform": "Linux", "arch": "x86_64", "totalMemoryGb": 64.0, "gpuVramTotalGb": 80.0})
        return variant_fit(variant, "chat", pc)

    def test_a_vllm_row_needs_its_pool(self):
        from backend_service.inference._vllm_server import reserved_bytes

        row = {"id": "x/y", "repo": "x/y", "format": "Transformers", "backend": "vllm", "sizeGb": 30.0, "paramsB": 27.0}
        fit = self._fit(row)
        pool = reserved_bytes(int(30.0 * 1024 ** 3), 0) / 1024 ** 3
        self.assertGreaterEqual(fit["needGb"], round(pool, 1) - 0.1)
        self.assertIn("vLLM reserves", fit["reason"])
        small = self._fit({**row, "sizeGb": 1.0, "paramsB": 0.6})
        self.assertGreaterEqual(small["needGb"], 6.0)

    def test_other_engines_keep_the_plain_estimate(self):
        row = {"id": "x/y", "repo": "x/y", "format": "GGUF", "backend": "llama.cpp", "sizeGb": 30.0, "paramsB": 27.0}
        fit = self._fit(row)
        self.assertNotIn("vLLM", fit["reason"])
        self.assertLess(fit["needGb"], 30.0 * 1.3)


if __name__ == "__main__":
    unittest.main()
