"""Splash engine (D0219): family matching, GGUF and draft discovery, serve command, routing, install route."""

from __future__ import annotations

import hashlib
import io
import os
import signal
import subprocess
import sys
import tarfile
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import psutil

from backend_service.inference import _splash


class FamilyTests(unittest.TestCase):
    def test_matches_served_families(self):
        cases = {
            "lmstudio-community/Qwen4-35B-A3B-GGUF": "Qwen4-35B-A3B",
            "unsloth/Qwen3.8-27B-GGUF": "Qwen3.8-27B",
            "unsloth/Qwen3.6-35B-A3B-GGUF": "Qwen3.6-35B-A3B",
            "unsloth/Ornith-1.5-122B-GGUF": "Qwen3.5-122B-A10B",
            "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF": "Qwen3.8-Flash-Next",
            "unsloth/flint-GGUF": "Flint",
            "unsloth/Inkling-2-Mini-GGUF": "Inkling-2-Mini",
        }
        for name, family in cases.items():
            self.assertEqual(_splash.match_family(name).name, family, name)

    def test_drafts_and_other_models_do_not_match(self):
        for name in ("RadixArk/Qwen4-35B-A3B-Dflash2", "Qwen/Qwen3-8B", "z-lab/Qwen3.8-27B-DFlash2", None):
            self.assertIsNone(_splash.match_family(name), name)


class FileTests(unittest.TestCase):
    def test_gguf_file_skips_projectors_and_finds_local_draft(self):
        with TemporaryDirectory() as tmp:
            repo = Path(tmp) / "lmstudio-community" / "Qwen4-35B-A3B-GGUF"
            repo.mkdir(parents=True)
            (repo / "mmproj-Qwen4-35B-A3B-BF16.gguf").write_bytes(b"x")
            model = repo / "Qwen4-35B-A3B-Q4_K_M.gguf"
            model.write_bytes(b"x")
            self.assertEqual(_splash.gguf_file(str(repo)), model)
            self.assertEqual(_splash.gguf_file(str(model)), model)
            self.assertEqual(_splash.find_mmproj(model), repo / "mmproj-Qwen4-35B-A3B-BF16.gguf")
            draft = Path(tmp) / "RadixArk" / "Qwen4-35B-A3B-Dflash2"
            draft.mkdir(parents=True)
            (draft / "config.json").write_text("{}")
            (draft / "model.safetensors").write_bytes(b"x")
            family = _splash.match_family("Qwen4-35B-A3B-GGUF")
            with mock.patch("backend_service.helpers.hf_cache_paths._hf_repo_snapshot_dir", return_value=None):
                self.assertEqual(_splash.find_local_draft(family, model), draft)

    def test_draft_label_is_the_repo_id(self):
        # B-6: a Hugging Face cache draft is a snapshot folder named after its commit hash.
        snapshot = Path("/hf/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4")
        self.assertEqual(_splash.draft_label(snapshot), "z-lab/Qwen3.8-27B-DFlash2")
        self.assertEqual(_splash.draft_label(Path("/lib/RadixArk/Qwen4-35B-A3B-Dflash2")), "RadixArk/Qwen4-35B-A3B-Dflash2")

    def test_serve_command_is_local_and_keyed(self):
        root, model = Path("/r"), Path("/m/Qwen4.gguf")
        command = _splash.build_serve_command(
            root, model, port=9001, served_name="local/Qwen4", api_key="k", context=16384,
            draft_dir=Path("/d"), mmproj=None,
        )
        # str(Path(...)) on the expected side: Windows writes these with backslashes
        self.assertEqual(command[:3], [str(root / "python" / "bin" / "python3"), "-I", str(root / "install" / "launcher.py")])
        for flag, value in (("--port", "9001"), ("--host", "127.0.0.1"), ("--api-key", "k"),
                            ("--draft-model", str(Path("/d"))), ("--max-context", "16384"), ("--model-dir", str(model))):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn("--offline", command)
        self.assertIn("--language-only", command)
        no_draft = _splash.build_serve_command(
            root, model, port=1, served_name="n", api_key="k", context=None, draft_dir=None, mmproj=Path("/p.gguf"),
        )
        self.assertNotIn("--offline", no_draft)
        self.assertNotIn("--language-only", no_draft)
        self.assertEqual(no_draft[no_draft.index("--mmproj") + 1], str(Path("/p.gguf")))


class RoutingTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(_splash, "enabled", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _controller(self, *, splash: bool):
        from backend_service.inference.controller import RuntimeController

        controller = RuntimeController()
        controller.capabilities.splashAvailable = splash
        controller.capabilities.ggufAvailable = True
        controller.capabilities.tensorfoldAvailable = False
        controller.capabilities.tensorfoldNativeAvailable = False
        return controller

    def _select(self, controller, *, backend="llama.cpp", spec=True, target="/m/lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf"):
        with mock.patch("backend_service.inference.engine_selection._raise_if_folder_has_no_weights"):
            return controller._select_engine(
                backend=backend, runtime_target=target, path=target,
                model_ref="lmstudio-community/Qwen4-35B-A3B-GGUF", speculative_decoding=spec,
            )

    def test_installed_splash_takes_served_gguf_with_speculative_on(self):
        from backend_service.inference.llama_cpp_engine import LlamaCppEngine
        from backend_service.inference.splash_engine import SplashEngine

        controller = self._controller(splash=True)
        self.assertIsInstance(self._select(controller), SplashEngine)
        self.assertIsInstance(self._select(controller, spec=False), LlamaCppEngine)
        other = "/m/Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
        with mock.patch("backend_service.inference.engine_selection._raise_if_folder_has_no_weights"):
            engine = controller._select_engine(backend="llama.cpp", runtime_target=other, path=other,
                                               model_ref="Qwen/Qwen3-8B-GGUF", speculative_decoding=True)
        self.assertIsInstance(engine, LlamaCppEngine)

    def test_a_model_with_its_table_in_another_file_stays_on_llama(self):
        from backend_service.inference.llama_cpp_engine import LlamaCppEngine

        with TemporaryDirectory() as folder:
            model = Path(folder) / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
            model.write_bytes(b"x")
            table = Path(folder) / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
            table.parent.mkdir()
            table.write_bytes(b"x")
            self.assertIsInstance(self._select(self._controller(splash=True), target=str(model)), LlamaCppEngine)

    def test_unticked_splash_leaves_the_load_on_llama(self):
        from backend_service.inference.llama_cpp_engine import LlamaCppEngine
        from backend_service.inference.splash_engine import SplashEngine

        controller = self._controller(splash=True)
        with mock.patch.object(_splash, "enabled", return_value=False):
            self.assertIsInstance(self._select(controller), LlamaCppEngine)
            self.assertIsInstance(self._select(controller, backend="splash"), SplashEngine)

    def test_not_installed_stays_on_llama_and_explicit_request_explains(self):
        from backend_service.inference.llama_cpp_engine import LlamaCppEngine

        controller = self._controller(splash=False)
        self.assertIsInstance(self._select(controller), LlamaCppEngine)
        with self.assertRaisesRegex(RuntimeError, "not installed"):
            self._select(controller, backend="splash")

    def test_startup_failure_falls_back_to_llama(self):
        from backend_service.inference.splash_engine import SplashEngine

        controller = self._controller(splash=True)
        label = controller._startup_fallback_label(
            SplashEngine(controller.capabilities), model_ref="x", canonical_repo=None, runtime_target=None, path=None
        )
        self.assertEqual(label, "Splash")


class EnabledSwitchTests(unittest.TestCase):
    def test_switching_off_and_on_again(self):
        with TemporaryDirectory() as home, mock.patch.object(_splash, "install_root", lambda: Path(home) / "splash"):
            self.assertTrue(_splash.enabled())
            _splash.set_enabled(False)
            self.assertFalse(_splash.enabled())
            _splash.set_enabled(True)
            self.assertTrue(_splash.enabled())


class InstallTests(unittest.TestCase):
    def _archive(self, folder: Path) -> tuple[Path, str]:
        archive = folder / _splash.ARCHIVE
        with tarfile.open(archive, "w:gz") as bundle:
            for name in ("engine/splash", "python/bin/python3", "install/launcher.py"):
                data = b"#!/bin/sh\n"
                info = tarfile.TarInfo(f"{_splash.ARCHIVE_ROOT}/{name}")
                info.size, info.mode = len(data), 0o755
                bundle.addfile(info, io.BytesIO(data))
        return archive, hashlib.sha256(archive.read_bytes()).hexdigest()

    def test_install_unpacks_verified_archive_and_refuses_a_bad_digest(self):
        from backend_service.routes.setup import splash as route
        from backend_service.routes.setup.tensorfold_native import InstallError

        with TemporaryDirectory() as tmp, mock.patch("pathlib.Path.home", return_value=Path(tmp)):
            archive, digest = self._archive(Path(tmp))

            def fake_download(url, target, progress):
                self.assertEqual(url, _splash.ARCHIVE_URL)
                target.write_bytes(archive.read_bytes())

            with mock.patch.object(route, "_download", fake_download), mock.patch.object(_splash, "ARCHIVE_SHA256", digest):
                root = route.install_release(lambda *a: None)
            self.assertTrue((root / "engine" / "splash").is_file())
            self.assertEqual(_splash.read_install_record()["version"], _splash.VERSION)
            with mock.patch.object(route, "_download", fake_download), mock.patch.object(_splash, "ARCHIVE_SHA256", "0" * 64):
                with self.assertRaisesRegex(InstallError, "checksum"):
                    route.install_release(lambda *a: None)

    def test_status_route_shape(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from backend_service.routes.setup.splash import router

        app = FastAPI()
        app.include_router(router)
        body = TestClient(app).get("/api/setup/splash-status").json()
        self.assertEqual(body["pinnedVersion"], _splash.VERSION)
        self.assertIn("Qwen4-35B-A3B", body["families"])
        self.assertIn("installed", body)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(os.name == "posix", "process groups")
class ProcessTests(unittest.TestCase):
    """B1469: quitting the app left the Splash server and its engine running with the model in memory."""

    # A server that starts an engine, prints its pid and waits, as Splash does.
    SERVER = ("import subprocess, sys, time\n"
              "engine = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
              "print(engine.pid, flush=True)\n"
              "time.sleep(60)\n")

    def setUp(self):
        from backend_service.inference.splash_engine import SplashEngine

        self.servers: list[subprocess.Popen] = []
        real = subprocess.Popen

        def popen(_command, **kwargs):
            kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.servers.append(real([sys.executable, "-c", self.SERVER], **kwargs))
            return self.servers[-1]

        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "Qwen4-35B-A3B-Q4_K_M.gguf"
            model.write_bytes(b"x")
            self.engine = SplashEngine(mock.Mock())
            with mock.patch("backend_service.inference.splash_engine.subprocess.Popen", popen), \
                    mock.patch.object(_splash, "find_release", return_value=Path(tmp)), \
                    mock.patch.object(_splash, "device_check", return_value=None), \
                    mock.patch.object(_splash, "find_local_draft", return_value=None), \
                    mock.patch.object(_splash, "build_serve_command", return_value=["splash"]) as self.command, \
                    mock.patch.object(_splash, "data_dir", return_value=Path(tmp) / "data"), \
                    mock.patch("secrets.token_urlsafe", return_value="-begins-like-an-option"), \
                    mock.patch.object(SplashEngine, "_wait_for_server"):
                self.engine.load_model(
                    model_ref="lmstudio-community/Qwen4-35B-A3B-GGUF", model_name="Qwen4", canonical_repo=None,
                    source="library", backend="splash", path=str(model), runtime_target=None, cache_strategy="native",
                    cache_bits=0, fp16_layers=0, fused_attention=False, fit_model_in_memory=True, context_tokens=4096)
        self.child = int(self.servers[0].stdout.readline())
        self.addCleanup(self._stop)

    def _stop(self):
        for pid in (self.child, self.servers[0].pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.servers[0].wait(timeout=10)
        self.servers[0].stdout.close()

    def test_the_key_is_never_taken_for_an_option(self):
        # One start in 64 had a key that began with "-": Splash refused it, and the model ran on llama.cpp instead.
        self.assertRegex(self.command.call_args.kwargs["api_key"], "^[0-9a-f]{64}$")

    def test_the_server_stays_in_the_backends_process_group(self):
        # The app stops that group when it quits, and the backend stops it when the app is gone.
        self.assertEqual(os.getpgid(self.servers[0].pid), os.getpgrp())
        self.assertEqual(os.getpgid(self.child), os.getpgrp())

    def test_unloading_stops_the_engine_the_server_started(self):
        self.engine.unload_model()
        deadline = time.monotonic() + 5
        while psutil.pid_exists(self.child) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(psutil.pid_exists(self.child))


def test_loaded_model_without_a_path_still_counts_its_weights(tmp_path):
    # Splash models carry the GGUF in runtimeTarget; the memory bar must credit it back when it is replaced.
    from types import SimpleNamespace

    from backend_service.inference.controller import RuntimeController

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"x" * 4096)
    info = SimpleNamespace(path=None, runtimeTarget=str(gguf))
    assert RuntimeController._model_resident_bytes(info) == 4096


class SplashProfileTests(unittest.TestCase):
    """B1444: a q8_0 / q4_0 KV ask with speculative decoding is kept for llama.cpp; Splash runs its own KV, so the
    same ask on the next message must not count as a change and load Splash again."""

    def _reasons(self, engine, cache_bits):
        from backend_service.inference.base import LoadedModelInfo
        from backend_service.state.metrics import runtime_profile_change_reasons, speculative_profile

        loaded = LoadedModelInfo(
            ref="m", name="m", backend="llama.cpp", source="library", engine=engine, cacheStrategy="native",
            cacheBits=0, fp16Layers=0, fusedAttention=False, fitModelInMemory=True, contextTokens=8192,
            loadedAt="now", speculativeDecoding=True,
        )
        strategy, bits, layers = speculative_profile(
            speculative=True, cache_strategy="native", cache_bits=cache_bits, fp16_layers=0, backend="llama.cpp")
        return runtime_profile_change_reasons(
            loaded, cache_bits=bits, fp16_layers=layers, fused_attention=True, cache_strategy=strategy,
            fit_model_in_memory=True, context_tokens=8192, speculative_decoding=True, tree_budget=0)

    def test_a_kv_ask_does_not_reload_splash(self):
        self.assertEqual(self._reasons("splash", 8), [])
        self.assertEqual(self._reasons("splash", 4), [])

    def test_llama_cpp_still_reloads_for_a_kv_change(self):
        self.assertIn("cache bits 0 -> 8", self._reasons("llama.cpp", 8))


class ReadyPollTests(unittest.TestCase):
    """B1539: /ready's 503 is matched by its status code, not its text; another status fails the load at once."""

    def _engine(self):
        from backend_service.inference.splash_engine import SplashEngine

        engine = SplashEngine(mock.Mock())
        engine.port = 1
        engine.process = mock.Mock(poll=mock.Mock(return_value=None))
        return engine

    def _http_error(self, code: int):
        import urllib.error

        return urllib.error.HTTPError("http://127.0.0.1:1/ready", code, "x", {}, io.BytesIO(b"{}"))

    def test_a_503_and_a_closed_port_mean_still_loading(self):
        from backend_service.inference import splash_engine

        replies = iter([ConnectionRefusedError(), self._http_error(503), {"status": "ready"}])

        def answer(*_a, **_k):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with mock.patch.object(splash_engine, "_http_json", answer), mock.patch.object(splash_engine, "_HEALTH_POLL_SECONDS", 0):
            self._engine()._wait_for_server("Qwen4", None)

    def test_another_status_stops_the_load(self):
        from backend_service.inference import splash_engine

        engine = self._engine()
        engine._startup_failure = lambda prefix="": RuntimeError(prefix + "log")
        with mock.patch.object(splash_engine, "_http_json", side_effect=self._http_error(500)), \
                mock.patch.object(splash_engine, "_HEALTH_POLL_SECONDS", 0):
            with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                engine._wait_for_server("Qwen4", None)


class ReplyAcceptanceTests(unittest.TestCase):
    """B1427: Splash's replies carry no draft figures, so the engine reads /status around each reply."""

    def _engine(self, statuses):
        from unittest import mock

        from backend_service.inference.base import GenerationResult
        from backend_service.inference.splash_engine import SplashEngine
        from backend_service.inference.tensorfold_engine import TensorFoldEngine

        engine = SplashEngine(mock.MagicMock())
        engine.port = 1234
        replies = iter(statuses)
        patch_http = mock.patch(
            "backend_service.inference.splash_engine._http_json", side_effect=lambda *a, **k: next(replies)
        )
        result = GenerationResult(
            text="hi", finishReason="stop", promptTokens=1, completionTokens=8, totalTokens=9, tokS=1.0,
            responseSeconds=1.0,
        )
        patch_super = mock.patch.object(TensorFoldEngine, "generate", return_value=result)
        patch_http.start()
        patch_super.start()
        self.addCleanup(patch_http.stop)
        self.addCleanup(patch_super.stop)
        return engine

    @staticmethod
    def _status(accepted, rounds):
        return {"metrics": {"accepted_draft_tokens": accepted}, "scheduler": {"decode_batches": rounds}}

    def test_acceptance_is_the_difference_across_the_reply(self):
        engine = self._engine([self._status(100, 50), self._status(130, 60)])
        self.assertEqual(engine.generate(prompt="x").dflashAcceptanceRate, 3.0)

    def test_no_status_leaves_it_empty(self):
        engine = self._engine([{}, {}])
        self.assertIsNone(engine.generate(prompt="x").dflashAcceptanceRate)

    def test_no_rounds_leaves_it_empty(self):
        from backend_service.inference.splash_engine import SplashEngine

        self.assertIsNone(SplashEngine._reply_acceptance((5, 10), (5, 10)))
