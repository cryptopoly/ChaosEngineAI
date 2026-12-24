import unittest
import os
import json
import time
import subprocess
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import compute_cache_preview, create_app
from backend_service.helpers.huggingface import (
    _search_huggingface_hub,
    _find_quantized_variants,
)
from backend_service.inference import GenerationResult, LoadedModelInfo, StreamChunk, _resolve_gguf_path
from backend_service.state import ChaosEngineState, _spawn_snapshot_download
from backend_service.helpers.discovery import _discover_local_models
from tests.storyboard_fixtures import on_a_mac

TEST_API_TOKEN = "test-api-token"


def fake_system_snapshot():
    return {
        "platform": "Darwin",
        "arch": "arm64",
        "hardwareSummary": "Apple Silicon / 48 GB unified memory",
        "backendLabel": "Python sidecar",
        "appVersion": "0.5.1",
        "mlxAvailable": False,
        "mlxLmAvailable": False,
        "mlxUsable": False,
        "ggufAvailable": False,
        "converterAvailable": False,
        "nativePython": "/tmp/python",
        "llamaServerPath": None,
        "llamaCliPath": None,
        "nativeRuntimeMessage": None,
        "totalMemoryGb": 48.0,
        "availableMemoryGb": 30.0,
        "usedMemoryGb": 18.0,
        "swapUsedGb": 0.0,
        "cpuUtilizationPercent": 12.0,
        "gpuUtilizationPercent": None,
        "spareHeadroomGb": 24.0,
        "runningLlmProcesses": [],
        "uptimeMinutes": 1.0,
    }


def fake_library():
    return [
        {
            "name": "google/gemma-4-E4B-it",
            "path": "/tmp/gemma-4-e4b",
            "format": "HF cache",
            "sizeGb": 5.4,
            "lastModified": "2026-04-05 12:00",
            "actions": ["Run Chat", "Run Server", "Cache Preview", "Delete"],
        }
    ]


def fake_urlopen_json(payload):
    response = mock.MagicMock()
    response.read.return_value = json.dumps(payload).encode()
    context_manager = mock.MagicMock()
    context_manager.__enter__.return_value = response
    context_manager.__exit__.return_value = False
    return context_manager


def make_test_client(state: ChaosEngineState) -> TestClient:
    client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
    client.headers.update({"Authorization": f"Bearer {TEST_API_TOKEN}"})
    return client


class FakeRuntime:
    def __init__(self) -> None:
        self.engine = SimpleNamespace(engine_name="mock", engine_label="Idle")
        self.loaded_model = None
        self.runtime_note = None
        self.last_generate_kwargs = None
        self.stream_text_override: str | None = None
        self.stream_finish_reason = "stop"
        self.load_requests: list[dict[str, object]] = []
        self.profile_updates: list[dict[str, object]] = []
        self._warm_pool = {}
        self.clear_warm_pool_calls = 0
        self.recent_orphaned_workers = []
        self.capabilities = SimpleNamespace(
            pythonExecutable="/tmp/python",
            mlxAvailable=False,
            mlxLmAvailable=False,
            mlxUsable=False,
            ggufAvailable=False,
            llamaCliPath=None,
            llamaServerPath=None,
            converterAvailable=False,
            vllmAvailable=False,
            vllmVersion=None,
            to_dict=lambda: {
                "pythonExecutable": "/tmp/python",
                "mlxAvailable": False,
                "mlxLmAvailable": False,
                "mlxUsable": False,
                "ggufAvailable": False,
                "llamaCliPath": None,
                "llamaServerPath": None,
                "converterAvailable": False,
                "vllmAvailable": False,
                "vllmVersion": None,
            }
        )

    def warm_models(self) -> list[dict[str, object]]:
        return [
            info.to_dict() if hasattr(info, "to_dict") else {}
            for _, info in self._warm_pool.values()
        ]

    def status(self, *, active_requests: int = 0, requests_served: int = 0) -> dict[str, object]:
        return {
            "state": "loaded" if self.loaded_model is not None else "idle",
            "engine": self.engine.engine_name,
            "engineLabel": self.engine.engine_label,
            "loadedModel": self.loaded_model.to_dict() if self.loaded_model is not None else None,
            "warmModels": self.warm_models(),
            "supportsGeneration": True,
            "serverReady": self.loaded_model is not None,
            "activeRequests": active_requests,
            "requestsServed": requests_served,
            "runtimeNote": self.runtime_note,
            "nativeBackends": self.capabilities.to_dict(),
            "recentOrphanedWorkers": list(self.recent_orphaned_workers),
        }

    def load_model(
        self,
        *,
        model_ref: str,
        model_name: str | None = None,
        canonical_repo: str | None = None,
        source: str = "catalog",
        backend: str = "auto",
        path: str | None = None,
        runtime_target: str | None = None,
        cache_strategy: str = "native",
        cache_bits: int = 0,
        fp16_layers: int = 0,
        fused_attention: bool = False,
        fit_model_in_memory: bool = True,
        context_tokens: int = 32768,
        speculative_decoding: bool = False,
        tree_budget: int = 0,
        keep_warm_previous: bool = True,
        progress_callback=None,
        vision: bool = False,
    ) -> LoadedModelInfo:
        self.load_requests.append(
            {
                "model_ref": model_ref,
                "runtime_target": runtime_target,
                "keep_warm_previous": keep_warm_previous,
                "cache_strategy": cache_strategy,
            }
        )
        if callable(progress_callback):
            progress_callback({"phase": "loading", "percent": 100, "message": "Fake runtime loaded"})
        draft_model = "z-lab/Qwen3-4B-DFlash" if speculative_decoding else None
        runtime_note = (
            f"Fake runtime. DFLASH speculative decoding active (draft: {draft_model}, budget={tree_budget})."
            if speculative_decoding
            else "Fake runtime"
        )
        loaded = LoadedModelInfo(
            ref=model_ref,
            name=model_name or model_ref,
            backend=backend,
            source=source,
            engine=self.engine.engine_name,
            cacheStrategy=cache_strategy,
            cacheBits=cache_bits,
            fp16Layers=fp16_layers,
            fusedAttention=fused_attention,
            fitModelInMemory=fit_model_in_memory,
            contextTokens=context_tokens,
            loadedAt="2026-04-13 00:00:00",
            canonicalRepo=canonical_repo,
            path=path,
            runtimeTarget=runtime_target or path or model_ref,
            runtimeNote=runtime_note,
            speculativeDecoding=speculative_decoding,
            dflashDraftModel=draft_model,
            treeBudget=tree_budget if speculative_decoding else 0,
            vision=vision,
        )
        self.loaded_model = loaded
        self.runtime_note = loaded.runtimeNote
        return loaded

    def update_profile(
        self,
        *,
        canonical_repo: str | None = None,
        cache_strategy: str,
        cache_bits: int,
        fp16_layers: int,
        fused_attention: bool,
    ) -> LoadedModelInfo:
        if self.loaded_model is None:
            raise RuntimeError("No model is loaded.")
        self.profile_updates.append(
            {
                "canonical_repo": canonical_repo,
                "cache_strategy": cache_strategy,
                "cache_bits": cache_bits,
                "fp16_layers": fp16_layers,
                "fused_attention": fused_attention,
            }
        )
        self.loaded_model.cacheStrategy = cache_strategy
        self.loaded_model.cacheBits = cache_bits
        self.loaded_model.fp16Layers = fp16_layers
        self.loaded_model.fusedAttention = fused_attention
        if canonical_repo is not None:
            self.loaded_model.canonicalRepo = canonical_repo
        return self.loaded_model

    def unload_model(self) -> None:
        self.loaded_model = None
        self.runtime_note = None

    def unload_warm_model_by_ref(self, ref: str) -> bool:
        return False

    def clear_warm_pool(self) -> int:
        count = len(self._warm_pool)
        self._warm_pool = {}
        self.clear_warm_pool_calls += 1
        return count

    def generate(
        self,
        *,
        prompt: str,
        history,
        system_prompt,
        max_tokens: int,
        temperature: float,
        images=None,
        tools=None,
        engine=None,
        thinking_mode=None,
        samplers=None,
        reasoning_effort=None,
        json_schema=None,
    ) -> GenerationResult:
        self.last_generate_kwargs = {
            "prompt": prompt,
            "history": history,
            "system_prompt": system_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "images": images,
            "tools": tools,
            "thinking_mode": thinking_mode,
            "samplers": samplers,
            "reasoning_effort": reasoning_effort,
            "json_schema": json_schema,
        }
        text = (
            "Cache compression shrinks KV memory so longer contexts fit, "
            "with a small trade-off in token throughput."
        )
        prompt_tokens = max(1, len(str(prompt).split()))
        completion_tokens = max(1, len(text.split()))
        return GenerationResult(
            text=text,
            finishReason="stop",
            promptTokens=prompt_tokens,
            completionTokens=completion_tokens,
            totalTokens=prompt_tokens + completion_tokens,
            tokS=42.0,
            responseSeconds=0.1,
            runtimeNote=self.runtime_note,
        )

    def stream_generate(
        self,
        *,
        prompt: str,
        history,
        system_prompt,
        max_tokens: int,
        temperature: float,
        images=None,
        tools=None,
        engine=None,
        thinking_mode=None,
        samplers=None,
        reasoning_effort=None,
        json_schema=None,
    ):
        self.last_generate_kwargs = {
            "prompt": prompt,
            "history": history,
            "system_prompt": system_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "images": images,
            "tools": tools,
            "thinking_mode": thinking_mode,
            "samplers": samplers,
            "reasoning_effort": reasoning_effort,
            "json_schema": json_schema,
        }
        text = self.stream_text_override
        if text is None:
            text = (
                "<!doctype html><html><head><title>HTML Challenge</title></head>"
                "<body><main><h1>HTML Challenge</h1></main></body></html>"
                if "HTML Challenge" in str(system_prompt)
                else "Streaming compare output."
            )
        prompt_tokens = max(1, len(str(prompt).split()))
        completion_tokens = max(1, len(text.split()))
        yield StreamChunk(text=text)
        yield StreamChunk(
            done=True,
            finish_reason=self.stream_finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            tok_s=42.0,
            runtime_note=self.runtime_note,
            dflash_acceptance_rate=4.5 if self.loaded_model and self.loaded_model.speculativeDecoding else None,
            cache_strategy=self.loaded_model.cacheStrategy if self.loaded_model else "native",
            cache_bits=self.loaded_model.cacheBits if self.loaded_model else 0,
            fp16_layers=self.loaded_model.fp16Layers if self.loaded_model else 0,
            speculative_decoding=self.loaded_model.speculativeDecoding if self.loaded_model else False,
            tree_budget=self.loaded_model.treeBudget if self.loaded_model else 0,
        )

    def get_engine_for_request(self, model_ref: str | None):
        if self.loaded_model is None:
            raise RuntimeError("Load a model before sending prompts.")
        return self.engine, self.loaded_model


class FakeWarmEngine:
    def __init__(self) -> None:
        self.unload_calls = 0

    def unload_model(self) -> None:
        self.unload_calls += 1


class ChaosEngineBackendTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.settings_path = Path(self.tempdir.name) / "settings.json"
        self.benchmarks_path = Path(self.tempdir.name) / "benchmark-history.json"
        self.chat_sessions_path = Path(self.tempdir.name) / "chat-sessions.json"
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        state.runtime = FakeRuntime()
        self.client = make_test_client(state)
        # FU-060: tests must not depend on live host memory pressure.
        # On a busy dev box (parallel pytest + Tauri running) the real
        # psutil reading legitimately >92% and the image / video gates
        # refuse generation with 503. Patch the gate input to safe
        # headroom so every assertion exercises the actual route logic.
        from unittest import mock as _mock
        self._memory_patch = _mock.patch(
            "backend_service.helpers.memory_gate.snapshot_memory_signals",
            return_value=(64.0, 10.0),  # 64 GB available, 10% pressure
        )
        self._memory_patch.start()
        on_a_mac(self)  # what a model needs depends on the computer too

    def test_chat_generate_answers_400_when_the_conversation_exceeds_the_context(self):
        from backend_service.helpers.request_guards import RequestNotUsable

        runtime = self.client.app.state.chaosengine.runtime

        def too_long(**_kwargs):
            raise RequestNotUsable("The conversation is about 9000 tokens, but the model is loaded with a 4096-token context.")

        runtime.generate = too_long
        response = self.client.post("/api/chat/generate", json={"prompt": "Hi", "maxTokens": 16})
        self.assertEqual(response.status_code, 400)
        self.assertIn("9000", response.json()["detail"])

    def test_image_preload_is_a_no_op_for_engines_that_start_one_process_per_image(self):
        from unittest import mock as _m

        state = self.client.app.state.chaosengine
        variant = {"id": "x/klein-mflux", "name": "Klein (mflux)", "repo": "x/klein", "engine": "mflux"}
        from backend_service.image_runtime import ImageRuntimeManager

        runtime = _m.MagicMock(spec=ImageRuntimeManager)  # a plain MagicMock hid a wrong method name once
        runtime.preload.side_effect = AssertionError("diffusers preload must not run for mflux")
        runtime.capabilities.return_value = {"activeEngine": "diffusers"}
        state.image_runtime = runtime
        with _m.patch("backend_service.routes.images._find_image_variant", return_value=variant), _m.patch(
            "backend_service.routes.images._image_variant_available_locally", return_value=True
        ):
            response = self.client.post("/api/images/preload", json={"modelId": "x/klein-mflux"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"runtime": {"activeEngine": "diffusers"}})
        runtime.preload.assert_not_called()

    def test_chat_generate_still_answers_500_for_an_engine_failure(self):
        runtime = self.client.app.state.chaosengine.runtime

        def broken(**_kwargs):
            raise RuntimeError("the engine fell over")

        runtime.generate = broken
        response = self.client.post("/api/chat/generate", json={"prompt": "Hi", "maxTokens": 16})
        self.assertEqual(response.status_code, 500)

    def tearDown(self):
        self._memory_patch.stop()
        self.tempdir.cleanup()

    def test_health_reports_runtime_metadata(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertIn("appVersion", payload)
        self.assertEqual(payload["engine"], "mock")

    def test_system_gpu_status_reports_expected_keys(self):
        response = self.client.get("/api/system/gpu-status")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        for key in (
            "platform",
            "nvidiaGpuDetected",
            "torchImported",
            "torchCudaAvailable",
            "torchMpsAvailable",
            "cpuFallbackWarning",
            "recommendation",
        ):
            self.assertIn(key, payload)
        self.assertIsInstance(payload["platform"], str)
        self.assertIsInstance(payload["nvidiaGpuDetected"], bool)
        self.assertIsInstance(payload["cpuFallbackWarning"], bool)

    def test_system_gpu_status_exempt_from_auth(self):
        # The banner polls this endpoint before the token is wired up, so it
        # must stay reachable even when require_api_auth is enforced.
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        state.runtime = FakeRuntime()
        client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
        response = client.get("/api/system/gpu-status")
        self.assertEqual(response.status_code, 200)

    def test_auth_session_bootstrap_returns_local_token(self):
        response = self.client.get(
            "http://127.0.0.1/api/auth/session",
            headers={"Origin": "tauri://localhost"},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["apiToken"], TEST_API_TOKEN)
        for base in ("http://localhost:8876", "http://[::1]:8876"):
            self.assertEqual(self.client.get(f"{base}/api/auth/session").status_code, 200, base)

    def test_dev_server_origins_are_allowed_only_in_a_dev_run(self):
        # Security review 2026-12-02: in a packaged app any local server on the Vite ports could read the token.
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        dev_origin = {"Origin": "http://localhost:5174"}
        with mock.patch.dict(os.environ, {"CHAOSENGINE_DEV": ""}):
            packaged = TestClient(create_app(state=state, api_token=TEST_API_TOKEN), base_url="http://127.0.0.1")
        response = packaged.get("/api/auth/session", headers=dev_origin)
        self.assertEqual(response.status_code, 403)
        self.assertNotIn(TEST_API_TOKEN, response.text)
        with mock.patch.dict(os.environ, {"CHAOSENGINE_DEV": "1"}):
            dev = TestClient(create_app(state=state, api_token=TEST_API_TOKEN), base_url="http://127.0.0.1")
        response = dev.get("/api/auth/session", headers=dev_origin)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["apiToken"], TEST_API_TOKEN)

    def test_auth_session_refuses_a_page_that_reached_the_port_by_its_own_name(self):
        # DNS rebinding: the page's own name resolves to 127.0.0.1, so its GET is same-origin and carries no Origin.
        response = self.client.get("http://rebind.example.test:8876/api/auth/session")
        self.assertIn(response.status_code, (400, 403))
        self.assertNotIn(TEST_API_TOKEN, response.text)

    def test_every_route_refuses_a_rebinding_host_name(self):
        # D0159: the Host check covers all routes, not only the session bootstrap.
        for url in (
            "http://evil.example/api/health",
            "http://evil.example:8876/api/workspace",
            "http://evil.example:8876/v1/models",
            "http://evil.example:8876/api/auth/session",
        ):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 400, url)
            self.assertNotIn(TEST_API_TOKEN, response.text)

    def test_loopback_host_names_reach_every_route(self):
        for base in ("http://127.0.0.1:8909", "http://localhost:8910", "http://[::1]:8876", "http://127.0.0.1"):
            self.assertEqual(self.client.get(f"{base}/api/health").status_code, 200, base)
            self.assertEqual(self.client.get(f"{base}/v1/models").status_code, 200, base)

    def test_remote_access_skips_the_host_check_but_not_the_session_one(self):
        self.client.app.state.chaosengine_check_host = False
        self.assertEqual(self.client.get("http://192.168.1.20:8876/api/health").status_code, 200)
        self.assertEqual(self.client.get("http://my-pc.local:8876/v1/models").status_code, 200)
        # The token bootstrap still answers only to a loopback name.
        response = self.client.get("http://evil.example:8876/api/auth/session")
        self.assertEqual(response.status_code, 403)
        self.assertNotIn(TEST_API_TOKEN, response.text)

    def test_host_check_follows_the_bind_host(self):
        import backend_service.app as app_module

        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        with mock.patch.object(app_module, "DEFAULT_HOST", "0.0.0.0"):
            self.assertFalse(create_app(state=state, api_token=TEST_API_TOKEN).state.chaosengine_check_host)
        with mock.patch.object(app_module, "DEFAULT_HOST", "127.0.0.1"):
            self.assertTrue(create_app(state=state, api_token=TEST_API_TOKEN).state.chaosengine_check_host)

    def test_host_flag_sets_the_host_check(self):
        # Security review 2026-12-02: `--host` changed only the bind, while the Host check still read $CHAOSENGINE_HOST.
        import backend_service.app as app_module

        served = app_module.app.state
        before = getattr(served, "chaosengine_check_host", True)
        self.addCleanup(setattr, served, "chaosengine_check_host", before)
        with mock.patch.dict(os.environ, {"CHAOSENGINE_HOST": "127.0.0.1"}), \
                mock.patch.object(app_module, "DEFAULT_HOST", "127.0.0.1"):
            app_module._apply_bind_host("0.0.0.0")
            self.assertEqual(os.environ["CHAOSENGINE_HOST"], "0.0.0.0")
            self.assertEqual(app_module.DEFAULT_HOST, "0.0.0.0")
            self.assertFalse(served.chaosengine_check_host)
            app_module._apply_bind_host("127.0.0.1")
            self.assertTrue(served.chaosengine_check_host)

    def test_main_applies_the_host_flag_before_serving(self):
        import backend_service.app as app_module

        order = []
        with mock.patch("sys.argv", ["app", "--host", "0.0.0.0", "--port", "9"]), \
                mock.patch.object(app_module, "_apply_bind_host", side_effect=lambda h: order.append(("host", h))), \
                mock.patch.object(app_module, "_watch_parent_and_exit"), \
                mock.patch("backend_service.windows_job.attach_kill_on_close_job"), \
                mock.patch("backend_service.serving.serve", side_effect=lambda *a: order.append(("serve", *a))):
            app_module.main()
        self.assertEqual(order, [("host", "0.0.0.0"), ("serve", app_module.app, "0.0.0.0", 9)])

    def test_test_client_host_is_allowed_only_under_pytest(self):
        from backend_service.app import _is_allowed_host_header

        self.assertTrue(_is_allowed_host_header("testserver"))  # this run is pytest
        with mock.patch.dict(os.environ):
            os.environ.pop("PYTEST_CURRENT_TEST", None)
            self.assertFalse(_is_allowed_host_header("testserver"))
            self.assertTrue(_is_allowed_host_header("localhost"))
            self.assertTrue(_is_allowed_host_header("127.0.0.1"))

    def test_protected_route_rejects_missing_auth(self):
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        state.runtime = FakeRuntime()
        client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
        response = client.post("/api/chat/sessions", json={"title": "Blocked"})
        self.assertEqual(response.status_code, 401)

    def test_unauthorized_reply_is_readable_by_the_app_window(self):
        # FU-195: the app's window is another origin; without CORS headers it sees a network error, not the 401
        # that makes it read the token again.
        client = TestClient(create_app(state=ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
            settings_path=self.settings_path, benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path), api_token=TEST_API_TOKEN))
        allowed = client.get("/api/workspace", headers={"Origin": "tauri://localhost", "Authorization": "Bearer old"})
        self.assertEqual(allowed.status_code, 401)
        self.assertEqual(allowed.headers.get("access-control-allow-origin"), "tauri://localhost")
        stranger = client.get("/api/workspace", headers={"Origin": "https://example.com"})
        self.assertEqual(stranger.status_code, 401)
        self.assertNotIn("access-control-allow-origin", stranger.headers)

    def test_protected_route_allows_missing_auth_when_require_api_auth_disabled(self):
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        state.runtime = FakeRuntime()
        state.settings["requireApiAuth"] = False
        app = create_app(state=state, api_token=TEST_API_TOKEN)
        client = TestClient(app)
        # With the toggle off, a tokenless call from an external client
        # should succeed instead of returning 401.
        response = client.post("/api/chat/sessions", json={"title": "Allowed"})
        self.assertIn(response.status_code, (200, 201))

    def _open_client(self, **env: str) -> TestClient:
        """A client of a backend with API auth switched off, asking by its loopback address."""
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        state.runtime = FakeRuntime()
        state.settings["requireApiAuth"] = False
        with mock.patch.dict(os.environ, {"CHAOSENGINE_DEV": "", "CHAOSENGINE_ALLOWED_ORIGINS": "", **env}):
            app = create_app(state=state, api_token=TEST_API_TOKEN)
        return TestClient(app, base_url="http://127.0.0.1:8876")

    def test_with_auth_off_another_website_is_refused(self):
        # BC-26: a page the user visits could unload the model or stop the server with a POST that has no body.
        client = self._open_client()
        for origin in (
            "https://example.com",
            "http://example.com:8876",
            "http://127.0.0.1.example.com",
            "http://localhost.example.com",
            "http://192.168.1.77:3000",
            "null",  # a sandboxed frame on any website
            "http://[::1",
        ):
            for method, path in (("POST", "/api/models/unload"), ("GET", "/api/workspace"), ("GET", "/v1/models")):
                response = client.request(method, path, headers={"Origin": origin})
                self.assertEqual(response.status_code, 403, (origin, path))
                self.assertNotIn("access-control-allow-origin", response.headers)

    def test_with_auth_off_the_app_and_other_programs_still_get_in(self):
        client = self._open_client()
        for headers in (
            {},  # curl, the CLI, SDKs, a web chat front end's own server
            {"Origin": "tauri://localhost"},
            {"Origin": "http://tauri.localhost"},
            {"Origin": "http://127.0.0.1:8876"},  # the backend's own pages (/docs)
            {"Origin": "http://localhost:5174"},  # the dev server, and other pages of this computer
            {"Origin": "http://[::1]:3000"},
            {"Origin": "vscode-webview://0a1b2c"},  # a program's own page: no website has these schemes
            {"Origin": "chrome-extension://abcdef"},
        ):
            self.assertEqual(client.post("/api/models/unload", headers=headers).status_code, 200, headers)
        allowed = self._open_client(CHAOSENGINE_ALLOWED_ORIGINS="https://chat.example.com")
        response = allowed.post("/api/models/unload", headers={"Origin": "https://chat.example.com"})
        self.assertEqual(response.status_code, 200)

    def test_with_auth_off_and_remote_access_a_page_of_this_server_gets_in(self):
        client = self._open_client()
        client.app.state.chaosengine_check_host = False
        own = client.post("http://192.168.1.20:8876/api/models/unload", headers={"Origin": "http://192.168.1.20:8876"})
        self.assertEqual(own.status_code, 200)
        other = client.post("http://192.168.1.20:8876/api/models/unload", headers={"Origin": "https://example.com"})
        self.assertEqual(other.status_code, 403)

    def test_require_api_auth_hot_applies_after_settings_update(self):
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        state.runtime = FakeRuntime()
        app = create_app(state=state, api_token=TEST_API_TOKEN)
        client = TestClient(app)
        # Rejected while auth is required.
        self.assertEqual(client.get("/api/workspace").status_code, 401)
        # Toggle off via the PATCH endpoint (with the token, since auth is
        # still on at this point).
        patch_response = client.patch(
            "/api/settings",
            json={"requireApiAuth": False},
            headers={"Authorization": f"Bearer {TEST_API_TOKEN}"},
        )
        self.assertEqual(patch_response.status_code, 200)
        self.assertIs(patch_response.json()["settings"]["requireApiAuth"], False)
        # Without restarting the server, anonymous requests now succeed.
        self.assertEqual(client.get("/api/workspace").status_code, 200)

    def test_require_api_auth_env_override_disables_auth(self):
        with mock.patch.dict(os.environ, {"CHAOSENGINE_REQUIRE_AUTH": "0"}):
            state = ChaosEngineState(
                system_snapshot_provider=fake_system_snapshot,
                library_provider=fake_library,
                settings_path=self.settings_path,
                benchmarks_path=self.benchmarks_path,
                chat_sessions_path=self.chat_sessions_path,
            )
            state.runtime = FakeRuntime()
            client = TestClient(create_app(state=state, api_token=TEST_API_TOKEN))
        self.assertEqual(client.get("/api/workspace").status_code, 200)

    def test_fresh_state_starts_without_seeded_workspace_data(self):
        workspace = self.client.get("/api/workspace").json()

        self.assertEqual(workspace["chatSessions"], [])
        self.assertEqual(workspace["benchmarks"], [])

    @mock.patch("backend_service.routes.models._search_huggingface_hub", return_value=[])
    def test_model_search_matches_normalized_multi_token_queries(self, _hub_search):
        for query in ("qwen coder", "coder qwen", "qwen 3 coder", "qwen next 32b"):
            with self.subTest(query=query):
                response = self.client.get("/api/models/search", params={"q": query})
                self.assertEqual(response.status_code, 200)
                payload = response.json()
                self.assertIn("qwen3-coder", [family["id"] for family in payload["results"]])

    @mock.patch("backend_service.routes.models._search_huggingface_hub", return_value=[])
    def test_model_search_does_not_wait_for_a_check_of_the_engines(self, _hub_search):
        state, asked = self.client.app.state.chaosengine, []

        def snapshot(*, capabilities=None):
            asked.append(capabilities)
            return fake_system_snapshot()

        with mock.patch.object(state, "_system_snapshot_provider", snapshot):
            self.assertEqual(self.client.get("/api/models/search", params={"q": "qwen"}).status_code, 200)
        self.assertEqual(asked, [state.runtime.capabilities])

    @mock.patch("backend_service.routes.models._search_huggingface_hub", return_value=[])
    def test_model_search_does_not_false_positive_qwen36_against_qwen35_catalog(self, _hub_search):
        response = self.client.get("/api/models/search", params={"q": "Qwen3.6-35B-A3B"})

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["results"], [])

    @mock.patch("backend_service.helpers.huggingface.urllib.request.urlopen")
    def test_hub_search_includes_glm_and_multimodal_gemma_matches(self, urlopen_mock):
        payload = [
            {
                "id": "zai-org/glm-4.7-flash",
                "pipeline_tag": "text-generation",
                "tags": ["glm", "tool-use", "gguf"],
                "downloads": 307123,
                "likes": 94,
            },
            {
                "id": "google/gemma-4-31b",
                "pipeline_tag": "image-text-to-text",
                "tags": ["gemma", "vision-language", "mlx"],
                "downloads": 301147,
                "likes": 98,
            },
            {
                "id": "google/gemma-4-e4b-it",
                "pipeline_tag": "image-text-to-text",
                "tags": ["gemma", "vision-language", "mlx"],
                "downloads": 400000,
                "likes": 120,
            },
            {
                "id": "runwayml/stable-diffusion-v1-5",
                "pipeline_tag": "text-to-image",
                "tags": ["diffusers"],
                "downloads": 999999,
                "likes": 1000,
            },
        ]
        urlopen_mock.return_value = fake_urlopen_json(payload)

        glm_results = _search_huggingface_hub("glm", fake_library(), limit=20)
        gemma_results = _search_huggingface_hub("gemma-4-31B", fake_library(), limit=20)

        self.assertIn("zai-org/glm-4.7-flash", [model["repo"] for model in glm_results])
        self.assertIn("google/gemma-4-31b", [model["repo"] for model in gemma_results])
        self.assertNotIn("google/gemma-4-e4b-it", [model["repo"] for model in gemma_results])
        self.assertNotIn("runwayml/stable-diffusion-v1-5", [model["repo"] for model in glm_results])
        self.assertNotIn("runwayml/stable-diffusion-v1-5", [model["repo"] for model in gemma_results])

    @mock.patch("backend_service.helpers.huggingface.urllib.request.urlopen")
    def test_hub_search_orders_results_by_most_recent_update_by_default(self, urlopen_mock):
        payload = [
            {
                "id": "org/older-model-popular",
                "pipeline_tag": "text-generation",
                "tags": ["text-generation"],
                "downloads": 999999,
                "likes": 1000,
                "lastModified": "2026-04-10T10:00:00Z",
            },
            {
                "id": "org/newer-model",
                "pipeline_tag": "text-generation",
                "tags": ["text-generation"],
                "downloads": 10,
                "likes": 1,
                "lastModified": "2026-04-16T10:00:00Z",
            },
            {
                "id": "org/middle-model",
                "pipeline_tag": "text-generation",
                "tags": ["text-generation"],
                "downloads": 100,
                "likes": 5,
                "lastModified": "2026-04-14T10:00:00Z",
            },
        ]
        urlopen_mock.return_value = fake_urlopen_json(payload)

        results = _search_huggingface_hub("model", fake_library(), limit=20)

        self.assertEqual(
            [model["repo"] for model in results],
            ["org/newer-model", "org/middle-model", "org/older-model-popular"],
        )

    @mock.patch("backend_service.helpers.huggingface.urllib.request.urlopen")
    def test_quantized_variants_finds_city96_gguf_mirrors(self, urlopen_mock):
        """``_find_quantized_variants`` must pull city96 GGUF mirrors
        for a base FLUX repo and tag them with ``format=GGUF`` so the
        Discover panel can render them as alternate variants."""
        # urlopen is called once per mirror author — return the same
        # payload for all of them; only city96's contains real matches.
        def _fake_urlopen(req, timeout=8, **_kwargs):
            if "author=city96" in req.full_url:
                return fake_urlopen_json([
                    {
                        "id": "city96/FLUX.1-dev-gguf",
                        "tags": ["gguf", "text-to-image"],
                        "downloads": 50000,
                        "likes": 1200,
                        "lastModified": "2024-09-01T10:00:00Z",
                    },
                    {
                        "id": "city96/FLUX.1-dev-extra",
                        "tags": ["text-to-image"],
                        "downloads": 5,
                        "likes": 0,
                    },
                ])
            return fake_urlopen_json([])

        urlopen_mock.side_effect = _fake_urlopen
        results = _find_quantized_variants("black-forest-labs/FLUX.1-dev")

        repos = [r["repo"] for r in results]
        self.assertIn("city96/FLUX.1-dev-gguf", repos)
        # Extra repo has no quant tag and "gguf" not in its id — filtered.
        self.assertNotIn("city96/FLUX.1-dev-extra", repos)
        gguf_entry = next(r for r in results if r["repo"] == "city96/FLUX.1-dev-gguf")
        self.assertEqual(gguf_entry["format"], "GGUF")
        self.assertEqual(gguf_entry["baseRepo"], "black-forest-labs/FLUX.1-dev")

    @mock.patch("backend_service.helpers.huggingface.urllib.request.urlopen")
    def test_quantized_variants_detects_nf4_from_repo_name(self, urlopen_mock):
        """NF4 mirrors sometimes ship without a tag — fall back to
        matching ``nf4`` / ``bnb`` in the repo id so those still surface."""
        def _fake_urlopen(req, timeout=8, **_kwargs):
            if "author=QuantStack" in req.full_url:
                return fake_urlopen_json([
                    {
                        "id": "QuantStack/FLUX.1-dev-nf4",
                        "tags": [],
                        "downloads": 1000,
                        "likes": 40,
                    }
                ])
            return fake_urlopen_json([])

        urlopen_mock.side_effect = _fake_urlopen
        results = _find_quantized_variants("black-forest-labs/FLUX.1-dev")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["format"], "NF4")

    def test_quantized_variants_route_returns_wrapped_payload(self):
        with mock.patch(
            "backend_service.routes.models._find_quantized_variants",
            return_value=[{"repo": "city96/FLUX.1-dev-gguf", "format": "GGUF"}],
        ):
            response = self.client.get(
                "/api/models/quantized-variants",
                params={"repo": "black-forest-labs/FLUX.1-dev"},
            )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["repo"], "black-forest-labs/FLUX.1-dev")
        self.assertEqual(len(payload["variants"]), 1)

    @mock.patch("backend_service.helpers.huggingface.urllib.request.urlopen")
    def test_hub_search_matches_exact_qwen36_repo_name(self, urlopen_mock):
        payload = [
            {
                "id": "Qwen/Qwen3.6-35B-A3B",
                "pipeline_tag": "image-text-to-text",
                "tags": ["transformers", "safetensors", "qwen3_5_moe", "conversational"],
                "downloads": 0,
                "likes": 201,
                "lastModified": "2026-04-15T05:59:19Z",
            },
            {
                "id": "Qwen/Qwen3.5-35B-A3B",
                "pipeline_tag": "image-text-to-text",
                "tags": ["transformers", "safetensors", "qwen3_5_moe", "conversational"],
                "downloads": 1000,
                "likes": 1000,
                "lastModified": "2026-04-01T05:59:19Z",
            },
        ]
        urlopen_mock.return_value = fake_urlopen_json(payload)

        results = _search_huggingface_hub("Qwen3.6-35B-A3B", fake_library(), limit=20)

        self.assertEqual([model["repo"] for model in results], ["Qwen/Qwen3.6-35B-A3B"])

    @mock.patch("backend_service.helpers.huggingface.urllib.request.urlopen")
    def test_hub_search_accepts_huggingface_model_urls(self, urlopen_mock):
        payload = [
            {
                "id": "Qwen/Qwen3.6-35B-A3B",
                "pipeline_tag": "image-text-to-text",
                "tags": ["transformers", "safetensors", "qwen3_5_moe", "conversational"],
                "downloads": 0,
                "likes": 201,
                "lastModified": "2026-04-15T05:59:19Z",
            },
        ]
        urlopen_mock.return_value = fake_urlopen_json(payload)

        direct_results = _search_huggingface_hub("https://huggingface.co/Qwen/Qwen3.6-35B-A3B", fake_library(), limit=20)
        short_results = _search_huggingface_hub("https://hf.co/Qwen/Qwen3.6-35B-A3B", fake_library(), limit=20)

        self.assertEqual([model["repo"] for model in direct_results], ["Qwen/Qwen3.6-35B-A3B"])
        self.assertEqual([model["repo"] for model in short_results], ["Qwen/Qwen3.6-35B-A3B"])

    @mock.patch("backend_service.state.downloads.threading.Thread")
    @mock.patch("backend_service.helpers.huggingface._hf_repo_downloaded_bytes", return_value=0)
    @mock.patch("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", return_value=71.3)
    @mock.patch(
        "backend_service.helpers.huggingface._hub_repo_files",
        side_effect=lambda repo: {"repo": repo, "files": [], "allFiles": []},
    )
    def test_model_download_preflight_sets_live_size_before_starting(
        self,
        _hub_files,
        _preflight_size,
        _downloaded_bytes,
        thread_cls,
    ):
        fake_thread = mock.Mock()
        thread_cls.return_value = fake_thread

        response = self.client.post("/api/models/download", json={"repo": "Qwen/Qwen3-Coder-Next-FP8"})

        self.assertEqual(response.status_code, 200)
        payload = response.json()["download"]
        self.assertEqual(payload["state"], "downloading")
        self.assertEqual(payload["totalGb"], 71.3)
        thread_cls.assert_called_once()
        fake_thread.start.assert_called_once()

    @mock.patch("backend_service.state.downloads._spawn_snapshot_download")
    @mock.patch("backend_service.helpers.huggingface._hf_repo_downloaded_bytes", return_value=0)
    @mock.patch("backend_service.helpers.huggingface._hf_repo_preflight_size_gb", return_value=66.99)
    @mock.patch(
        "backend_service.helpers.huggingface._hub_repo_files",
        side_effect=lambda repo: {"repo": repo, "files": [], "allFiles": []},
    )
    def test_model_download_disables_hf_xet_for_snapshot_download(
        self,
        _hub_files,
        _preflight_size,
        _downloaded_bytes,
        spawn_download,
    ):
        state = self.client.app.state.chaosengine

        process = mock.Mock()
        process.poll.return_value = 0
        process.returncode = 0
        process.wait.return_value = 0
        spawn_download.return_value = process

        created_threads = []

        class ImmediateThread:
            def __init__(self, *, target=None, daemon=None):
                self.target = target
                self.daemon = daemon
                self.run_target = not created_threads
                created_threads.append(self)

            def start(self):
                if self.run_target and self.target is not None:
                    self.target()

            def join(self, timeout=None):
                return None

        with mock.patch("backend_service.state.downloads.threading.Thread", side_effect=ImmediateThread):
            payload = state.start_download("Qwen/Qwen3.6-35B-A3B")

        self.assertEqual(payload["state"], "completed")
        spawn_download.assert_called_once()
        env = spawn_download.call_args.args[1]
        self.assertEqual(env["HF_HUB_DISABLE_XET"], "1")
        self.assertEqual(env["HF_HUB_DISABLE_PROGRESS_BARS"], "1")
        self.assertEqual(env["PYTHONUNBUFFERED"], "1")

    @mock.patch("backend_service.state.downloads.threading.Thread")
    @mock.patch("backend_service.helpers.huggingface._hf_repo_downloaded_bytes", return_value=0)
    @mock.patch(
        "backend_service.helpers.huggingface._hf_repo_preflight_size_gb",
        side_effect=RuntimeError("Hugging Face repository not found: org/missing-model"),
    )
    def test_model_download_preflight_returns_failed_for_missing_repo(
        self,
        _preflight_size,
        _downloaded_bytes,
        thread_cls,
    ):
        response = self.client.post("/api/models/download", json={"repo": "org/missing-model"})

        self.assertEqual(response.status_code, 200)
        payload = response.json()["download"]
        self.assertEqual(payload["state"], "failed")
        self.assertIn("not found on Hugging Face", payload["error"])
        thread_cls.assert_not_called()

    @mock.patch("backend_service.state.downloads.threading.Thread")
    @mock.patch("backend_service.helpers.huggingface._hf_repo_downloaded_bytes", return_value=0)
    @mock.patch(
        "backend_service.helpers.huggingface._hf_repo_preflight_size_gb",
        side_effect=RuntimeError("Hugging Face refused access to org/private-model (HTTP 401). Set HF_TOKEN in Settings."),
    )
    def test_model_download_preflight_returns_failed_for_auth_errors(
        self,
        _preflight_size,
        _downloaded_bytes,
        thread_cls,
    ):
        response = self.client.post("/api/models/download", json={"repo": "org/private-model"})

        self.assertEqual(response.status_code, 200)
        payload = response.json()["download"]
        self.assertEqual(payload["state"], "failed")
        self.assertIn("HF_TOKEN", payload["error"])
        self.assertIn("refused access", payload["error"].lower())
        thread_cls.assert_not_called()

    def test_legacy_seeded_workspace_data_is_filtered_from_saved_files(self):
        self.chat_sessions_path.write_text(
            json.dumps(
                [
                    {
                        "id": "ui-direction",
                        "title": "Compact desktop layout",
                        "updatedAt": "2026-04-13 12:00:00",
                        "model": "Seeded model",
                        "cacheLabel": "Native f16",
                        "messages": [],
                    },
                    {
                        "id": "session-real",
                        "title": "Real chat",
                        "updatedAt": "2026-04-13 12:00:00",
                        "model": "Gemma",
                        "cacheLabel": "Native f16",
                        "messages": [{"role": "user", "text": "Real prompt"}],
                    },
                ]
            ),
            encoding="utf-8",
        )
        self.benchmarks_path.write_text(
            json.dumps(
                [
                    {
                        "id": "baseline",
                        "label": "Seeded baseline",
                    },
                    {
                        "id": "bench-real",
                        "label": "Real benchmark",
                    },
                ]
            ),
            encoding="utf-8",
        )

        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )

        self.assertEqual([session["id"] for session in state.chat_sessions], ["session-real"])
        self.assertEqual([run["id"] for run in state.benchmark_runs], ["bench-real"])

    def test_empty_chat_sessions_are_not_loaded_or_saved(self):
        self.chat_sessions_path.write_text(
            json.dumps(
                [
                    {
                        "id": "session-empty",
                        "title": "New chat",
                        "updatedAt": "2026-04-13 12:00:00",
                        "model": "Gemma",
                        "cacheLabel": "Native f16",
                        "messages": [],
                    },
                    {
                        "id": "session-docs",
                        "title": "Document context",
                        "updatedAt": "2026-04-13 12:01:00",
                        "model": "Gemma",
                        "cacheLabel": "Native f16",
                        "messages": [],
                        "documents": [{"id": "doc-1", "originalName": "notes.md"}],
                    },
                    {
                        "id": "session-message",
                        "title": "Real chat",
                        "updatedAt": "2026-04-13 12:02:00",
                        "model": "Gemma",
                        "cacheLabel": "Native f16",
                        "messages": [{"role": "user", "text": "Hello"}],
                    },
                ]
            ),
            encoding="utf-8",
        )

        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )

        self.assertEqual([session["id"] for session in state.chat_sessions], ["session-docs", "session-message"])
        state.create_session(title="Transient blank")
        state._persist_sessions()
        saved = json.loads(self.chat_sessions_path.read_text(encoding="utf-8"))
        self.assertEqual([session["id"] for session in saved], ["session-docs", "session-message"])

    def test_duplicate_auto_generated_session_titles_are_normalized_on_load(self):
        self.chat_sessions_path.write_text(
            json.dumps(
                [
                    {
                        "id": "session-a",
                        "title": "Explain how cache compression",
                        "updatedAt": "2026-04-13 12:00:00",
                        "model": "Gemma",
                        "cacheLabel": "Native f16",
                        "messages": [
                            {"role": "user", "text": "Explain how cache compression helps long contexts."},
                            {"role": "assistant", "text": "Answer 1"},
                        ],
                    },
                    {
                        "id": "session-b",
                        "title": "Explain how cache compression",
                        "updatedAt": "2026-04-13 11:00:00",
                        "model": "Gemma",
                        "cacheLabel": "Native f16",
                        "messages": [
                            {"role": "user", "text": "Explain how cache compression helps long contexts."},
                            {"role": "assistant", "text": "Answer 2"},
                        ],
                    },
                ]
            ),
            encoding="utf-8",
        )

        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )

        self.assertEqual(
            [session["title"] for session in state.chat_sessions],
            ["Explain how cache compression helps long", "Explain how cache compression helps long (2)"],
        )
        saved = json.loads(self.chat_sessions_path.read_text(encoding="utf-8"))
        self.assertEqual(
            [session["title"] for session in saved],
            ["Explain how cache compression helps long", "Explain how cache compression helps long (2)"],
        )

    def test_model_load_and_chat_generation(self):
        load_response = self.client.post(
            "/api/models/load",
            json={
                "modelRef": "google/gemma-4-E4B-it",
                "modelName": "Gemma 4 E4B Instruct",
                "source": "catalog",
                "backend": "mock",
                "cacheBits": 0,
                "fp16Layers": 0,
            },
        )
        self.assertEqual(load_response.status_code, 200)
        runtime = load_response.json()["runtime"]
        self.assertEqual(runtime["state"], "loaded")
        self.assertEqual(runtime["loadedModel"]["name"], "Gemma 4 E4B Instruct")

        generate_response = self.client.post(
            "/api/chat/generate",
            json={
                "prompt": "Explain how cache compression helps long contexts.",
                "temperature": 0.7,
                "maxTokens": 128,
            },
        )
        self.assertEqual(generate_response.status_code, 200)
        payload = generate_response.json()
        self.assertEqual(payload["assistant"]["role"], "assistant")
        self.assertIn("cache", payload["assistant"]["text"].lower())
        self.assertGreater(payload["assistant"]["metrics"]["completionTokens"], 0)
        self.assertEqual(len(payload["session"]["messages"]), 2)
        self.assertEqual(self.client.app.state.chaosengine.runtime.last_generate_kwargs["system_prompt"], "")

        workspace = self.client.get("/api/workspace").json()
        self.assertEqual(workspace["runtime"]["state"], "loaded")
        self.assertEqual(workspace["server"]["status"], "running")
        self.assertGreaterEqual(workspace["server"]["requestsServed"], 1)

    def test_chat_that_cannot_load_its_model_says_why(self):
        # Found on the Windows gate (2026-11-23): a chat naming an MLX model on a PC answered a bare
        # "Internal Server Error"; it must carry the load's reason, as /api/models/load does.
        runtime = self.client.app.state.chaosengine.runtime
        reason = "MLX backend requested but unavailable: MLX is not available in this environment."
        body = {"prompt": "Hi", "maxTokens": 16, "modelRef": "org/some-mlx", "modelName": "some-mlx",
                "source": "library", "backend": "mlx", "path": "/tmp/some-mlx"}
        with mock.patch.object(runtime, "load_model", side_effect=RuntimeError(reason)):
            for route in ("/api/chat/generate", "/api/chat/generate/stream"):
                response = self.client.post(route, json=body)
                self.assertEqual(response.status_code, 500, route)
                self.assertIn("MLX backend requested but unavailable", response.text, route)


    def test_a_clamped_context_records_what_was_requested(self):
        body = {"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma 4 E4B Instruct", "source": "catalog",
                "backend": "mock", "contextTokens": 2_000_000}
        loaded = self.client.post("/api/models/load", json=body).json()["runtime"]["loadedModel"]
        self.assertLess(loaded["contextTokens"], 2_000_000)
        self.assertEqual(loaded["requestedContextTokens"], 2_000_000)
        # The same request again is a no-op, not a reload.
        again = self.client.post("/api/models/load", json=body).json()["runtime"]["loadedModel"]
        self.assertEqual(again["loadedAt"], loaded["loadedAt"])
        self.assertEqual(again["requestedContextTokens"], 2_000_000)

    def test_a_row_with_a_min_context_loads_larger_and_says_so(self):
        # FU-265: Nemotron 3.5 Lightning's template renders the Studio tool list as ~9,200 tokens.
        folder = Path(self.tempdir.name) / "bartowski" / "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF"
        folder.mkdir(parents=True)
        body = {"modelRef": "bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF", "source": "catalog",
                "backend": "mock", "contextTokens": 8192, "path": str(folder)}
        loaded = self.client.post("/api/models/load", json=body).json()["runtime"]["loadedModel"]
        self.assertEqual(loaded["contextTokens"], 16384)
        self.assertEqual(loaded["requestedContextTokens"], 8192)
        self.assertIn("16,384", loaded["runtimeNote"])
        # A larger request is left alone, and an ordinary row is never raised.
        again = self.client.post("/api/models/load", json={**body, "contextTokens": 32768}).json()["runtime"]["loadedModel"]
        self.assertEqual(again["contextTokens"], 32768)
        ordinary = self.client.post("/api/models/load", json={
            "modelRef": "google/gemma-4-E4B-it", "source": "catalog", "backend": "mock", "contextTokens": 8192,
        }).json()["runtime"]["loadedModel"]
        self.assertEqual(ordinary["contextTokens"], 8192)

    def test_non_streaming_generate_passes_the_thinking_mode_to_the_runtime(self):
        # FU-608: /api/chat/generate used to drop thinkingMode before it reached the engine.
        self.client.post(
            "/api/models/load",
            json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma 4 E4B Instruct", "source": "catalog", "backend": "mock"},
        )
        runtime = self.client.app.state.chaosengine.runtime
        self.client.post("/api/chat/generate", json={"prompt": "Hi", "thinkingMode": "auto", "maxTokens": 16})
        self.assertEqual(runtime.last_generate_kwargs["thinking_mode"], "auto")
        self.client.post("/api/chat/generate", json={"prompt": "Hi", "thinkingMode": "off", "maxTokens": 16})
        self.assertEqual(runtime.last_generate_kwargs["thinking_mode"], "off")

    def test_voice_turn_does_not_save_its_thinking_mode_to_the_thread(self):
        self.client.post(
            "/api/models/load",
            json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma 4 E4B Instruct", "source": "catalog", "backend": "mock"},
        )
        first = self.client.post("/api/chat/generate", json={"prompt": "Hi", "thinkingMode": "auto", "maxTokens": 16}).json()
        session_id = first["session"]["id"]
        self.assertEqual(first["session"]["thinkingMode"], "auto")
        voice = self.client.post(
            "/api/chat/generate",
            json={"sessionId": session_id, "prompt": "Hello", "thinkingMode": "off", "voiceTurn": True, "maxTokens": 16},
        ).json()
        self.assertEqual(voice["session"]["thinkingMode"], "auto")
        plain = self.client.post(
            "/api/chat/generate", json={"sessionId": session_id, "prompt": "Again", "thinkingMode": "off", "maxTokens": 16}
        ).json()
        self.assertEqual(plain["session"]["thinkingMode"], "off")

    def test_generate_with_tools_enabled_returns_the_agent_answer(self):
        from types import SimpleNamespace
        from unittest import mock

        self.client.post(
            "/api/models/load",
            json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma 4 E4B Instruct", "source": "catalog", "backend": "mock"},
        )
        agent_result = SimpleNamespace(
            text="Das Ergebnis ist 24300.",
            iterations=2,
            total_prompt_tokens=40,
            total_completion_tokens=12,
            tool_calls=[
                SimpleNamespace(
                    tool_call_id="c1", tool_name="calculator", arguments={"expression": "2025*12"},
                    result="24300", elapsed_seconds=0.01, render_as=None, data=None,
                )
            ],
        )
        with mock.patch("backend_service.agent.run_agent_loop", return_value=agent_result):
            response = self.client.post(
                "/api/chat/generate",
                json={"prompt": "2025 mal 12?", "enableTools": True, "availableTools": ["calculator"], "maxTokens": 64},
            )
        self.assertEqual(response.status_code, 200, response.text)
        assistant = response.json()["assistant"]
        self.assertEqual(assistant["text"], "Das Ergebnis ist 24300.")
        self.assertEqual(assistant["metrics"]["completionTokens"], 12)
        self.assertEqual(assistant["metrics"]["toolCalls"][0]["name"], "calculator")

    def test_streamed_agent_reply_carries_its_token_counts(self):
        """The Context N% chip reads promptTokens and completionTokens: a tool turn must fill them in too."""
        import json as _json
        from unittest import mock

        self.client.post(
            "/api/models/load",
            json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma 4 E4B Instruct", "source": "catalog", "backend": "mock"},
        )

        def fake_loop(**kwargs):
            yield {"token": "24300"}
            yield {"done": True, "tool_calls": [], "iterations": 2, "prompt_tokens": 40, "completion_tokens": 12}

        with mock.patch("backend_service.agent.run_agent_loop_streaming", side_effect=fake_loop):
            response = self.client.post(
                "/api/chat/generate/stream",
                json={"prompt": "2025 mal 12?", "enableTools": True, "availableTools": ["calculator"], "maxTokens": 64},
            )
        self.assertEqual(response.status_code, 200, response.text)
        events = [_json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        done = [event for event in events if event.get("done")]
        self.assertTrue(done, events)
        metrics = done[-1]["assistant"]["metrics"]
        self.assertEqual(metrics["promptTokens"], 40)
        self.assertEqual(metrics["completionTokens"], 12)
        self.assertEqual(metrics["totalTokens"], 52)

    def test_model_load_rejects_models_not_on_disk(self):
        """Regression: previously a load request for a model not in the library
        would fall through to llama-server's HuggingFace auto-fetch, which on
        Windows blew up with an opaque SSL error (no CA bundle in the bundled
        llama-server.exe). The guard now raises a clear error before we ever
        get there, so users see 'download it first' instead of 'HTTPLIB failed:
        SSL server verification failed'.
        """
        response = self.client.post(
            "/api/models/load",
            json={
                # Deliberately a repo that isn't in fake_library() and has no
                # path — same shape as the phantom Nemotron load that caused
                # the user's SSL failure.
                "modelRef": "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
                "modelName": "Nemotron 3 Nano 4B GGUF",
                "source": "catalog",
                "backend": "mock",
            },
        )
        self.assertEqual(response.status_code, 409)  # the caller's problem, not a server error
        detail = response.json()["detail"]
        # FU-042: routes that adopted ``localized_detail`` return an envelope
        # ``{message, localized, locale, errorKey?}`` instead of a plain
        # string.  Old tests asserted against the raw string; accept both
        # shapes so we don't have to rewrite every assertion at once.
        detail_text = detail["message"] if isinstance(detail, dict) else detail
        # Error text must mention the model and point at the fix.
        self.assertIn("nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF", detail_text)
        self.assertIn("Chat > Models", detail_text)
        # Crucially: llama-server / the runtime should NEVER be invoked.
        self.assertEqual(self.client.app.state.chaosengine.runtime.load_requests, [])

    def test_speculative_mlx_load_clears_warm_pool_and_does_not_keep_previous_model_warm(self):
        state = self.client.app.state.chaosengine
        state.runtime.engine = SimpleNamespace(engine_name="mlx", engine_label="MLX")
        state.runtime.loaded_model = LoadedModelInfo(
            ref="Qwen3-Coder-Next-MLX-4bit",
            name="Qwen3-Coder-Next-MLX-4bit",
            backend="mlx",
            source="library",
            engine="mlx",
            cacheStrategy="native",
            cacheBits=0,
            fp16Layers=0,
            fusedAttention=False,
            fitModelInMemory=True,
            contextTokens=32768,
            loadedAt="2026-04-15 00:00:00",
            path="/tmp/qwen3-coder-next-mlx-4bit",
            runtimeTarget="/tmp/qwen3-coder-next-mlx-4bit",
            runtimeNote="Fake runtime",
            speculativeDecoding=False,
            treeBudget=0,
        )
        state.runtime._warm_pool = {
            "stale-warm-model": (
                FakeWarmEngine(),
                LoadedModelInfo(
                    ref="warm/model",
                    name="Warm model",
                    backend="mlx",
                    source="catalog",
                    engine="mlx",
                    cacheStrategy="native",
                    cacheBits=0,
                    fp16Layers=0,
                    fusedAttention=False,
                    fitModelInMemory=True,
                    contextTokens=8192,
                    loadedAt="2026-04-15 00:00:00",
                    runtimeTarget="warm/model",
                    runtimeNote="Fake runtime",
                ),
            )
        }

        response = self.client.post(
            "/api/models/load",
            json={
                "modelRef": "Qwen3-Coder-Next-MLX-4bit",
                "modelName": "Qwen3-Coder-Next-MLX-4bit",
                "source": "library",
                "backend": "mlx",
                "path": "/tmp/qwen3-coder-next-mlx-4bit",
                "cacheStrategy": "native",
                "cacheBits": 0,
                "fp16Layers": 0,
                "contextTokens": 32768,
                "speculativeDecoding": True,
                "treeBudget": 64,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(state.runtime.clear_warm_pool_calls, 1)
        self.assertEqual(state.runtime._warm_pool, {})
        self.assertFalse(state.runtime.load_requests[-1]["keep_warm_previous"])

    def test_dropped_strategy_ids_load_as_turboquant_at_the_route(self):
        state = self.client.app.state.chaosengine
        for legacy in ("chaosengine", "rotorquant"):
            response = self.client.post(
                "/api/models/load",
                json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma 4 E4B Instruct", "source": "catalog",
                      "backend": "mock", "cacheStrategy": legacy, "cacheBits": 3, "fp16Layers": 0},
            )
            self.assertEqual(response.status_code, 200, legacy)
            self.assertEqual(state.runtime.load_requests[-1]["cache_strategy"], "turboquant", legacy)

    def test_repeated_auto_generated_session_titles_get_numbered(self):
        self.client.post(
            "/api/models/load",
            json={
                "modelRef": "google/gemma-4-E4B-it",
                "modelName": "Gemma 4 E4B Instruct",
                "source": "catalog",
                "backend": "mock",
                "cacheBits": 0,
                "fp16Layers": 0,
            },
        )

        first = self.client.post(
            "/api/chat/generate",
            json={
                "prompt": "Explain how cache compression helps long contexts.",
                "temperature": 0.7,
                "maxTokens": 128,
            },
        )
        second = self.client.post(
            "/api/chat/generate",
            json={
                "prompt": "Explain how cache compression helps long contexts.",
                "temperature": 0.7,
                "maxTokens": 128,
            },
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.json()["session"]["title"], "Explain how cache compression helps long")
        self.assertEqual(second.json()["session"]["title"], "Explain how cache compression helps long (2)")

    def test_model_download_delete_clears_tracked_attempt(self):
        repo = "org/stuck-model"
        state = self.client.app.state.chaosengine
        state.image_runtime = SimpleNamespace(unload=mock.Mock(return_value={"activeEngine": "placeholder"}))
        state._downloads[repo] = {
            "repo": repo,
            "state": "cancelled",
            "progress": 0.01,
            "downloadedGb": 0.2,
            "totalGb": 12.0,
            "error": None,
        }
        state._download_cancel[repo] = True
        state._download_tokens[repo] = "tok-1"

        response = self.client.post("/api/models/download/delete", json={"repo": repo})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["state"], "deleted")
        self.assertNotIn(repo, state._downloads)
        self.assertNotIn(repo, state._download_cancel)
        self.assertNotIn(repo, state._download_tokens)

    def test_image_generate_unloads_idle_video_runtime_first(self):
        state = self.client.app.state.chaosengine
        state.video_runtime = SimpleNamespace(
            capabilities=mock.Mock(
                return_value={
                    "activeEngine": "diffusers",
                    "realGenerationAvailable": True,
                    "loadedModelRepo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                }
            ),
            unload=mock.Mock(return_value={"loadedModelRepo": None}),
        )

        with mock.patch(
            "backend_service.routes.images._generate_image_artifacts",
            return_value=([], {"activeEngine": "diffusers", "loadedModelRepo": "black-forest-labs/FLUX.1-schnell"}),
        ):
            response = self.client.post(
                "/api/images/generate",
                json={
                    "modelId": "black-forest-labs/FLUX.1-schnell",
                    "prompt": "A quiet studio product photo",
                    "width": 512,
                    "height": 512,
                    "steps": 4,
                    "guidance": 3.5,
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        state.video_runtime.unload.assert_called_once_with()

    def test_image_generate_without_a_runtime_answers_409_and_saves_nothing(self):
        """D0166: no placeholder picture lands in the Gallery when no real runtime can run."""
        from backend_service.image_runtime import ImageRuntimeUnavailableError

        with mock.patch(
            "backend_service.routes.images._generate_image_artifacts",
            side_effect=ImageRuntimeUnavailableError("Install the GPU image runtime packages."),
        ), mock.patch("backend_service.app._save_image_artifact") as save:
            response = self.client.post(
                "/api/images/generate",
                json={"modelId": "black-forest-labs/FLUX.1-schnell", "prompt": "x", "width": 512,
                      "height": 512, "steps": 4, "guidance": 3.5},
            )
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIn("Install the GPU image runtime", response.json()["detail"]["message"])
        save.assert_not_called()

    def test_image_activity_prints_the_size_the_picture_was_made_at(self):
        """FU-204: the activity feed shows the made size, not the requested one."""
        state = self.client.app.state.chaosengine
        made = [{"width": 1024, "height": 576}]
        with mock.patch(
            "backend_service.routes.images._generate_image_artifacts",
            return_value=(made, {"activeEngine": "diffusers", "loadedModelRepo": "black-forest-labs/FLUX.1-schnell"}),
        ):
            response = self.client.post(
                "/api/images/generate",
                json={"modelId": "black-forest-labs/FLUX.1-schnell", "prompt": "A pier", "width": 1000,
                      "height": 560, "steps": 4, "guidance": 3.5},
            )
        self.assertEqual(response.status_code, 200, response.text)
        latest = next(item for item in state.activity if item["title"] == "Image generated")
        self.assertIn("1024x576", latest["detail"])

    def test_image_memory_gate_runs_after_the_idle_video_model_is_unloaded(self):
        state = self.client.app.state.chaosengine
        unload = mock.Mock(return_value={"loadedModelRepo": None})
        state.video_runtime = SimpleNamespace(
            capabilities=mock.Mock(return_value={"loadedModelRepo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"}),
            unload=unload,
        )

        def signals():
            return (60.0, 20.0) if unload.called else (2.0, 97.0)

        with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", side_effect=signals), \
                mock.patch(
                    "backend_service.routes.images._generate_image_artifacts",
                    return_value=([], {"activeEngine": "diffusers"}),
                ):
            response = self.client.post(
                "/api/images/generate",
                json={"modelId": "black-forest-labs/FLUX.1-schnell", "prompt": "x", "width": 512,
                      "height": 512, "steps": 4, "guidance": 3.5},
            )
        self.assertEqual(response.status_code, 200, response.text)

    def test_image_generate_rejects_while_video_generation_active(self):
        from backend_service.progress import VIDEO_PROGRESS

        VIDEO_PROGRESS.begin(run_label="Wan test", total_steps=10, message="Diffusing")
        try:
            response = self.client.post(
                "/api/images/generate",
                json={
                    "modelId": "black-forest-labs/FLUX.1-schnell",
                    "prompt": "A quiet studio product photo",
                    "width": 512,
                    "height": 512,
                    "steps": 4,
                    "guidance": 3.5,
                },
            )
        finally:
            VIDEO_PROGRESS.finish()

        self.assertEqual(response.status_code, 409)
        # FU-042: ``localized_detail`` envelope wraps the error message.
        detail = response.json()["detail"]
        detail_text = detail["message"] if isinstance(detail, dict) else detail
        self.assertIn("video generation is still running", detail_text)

    def test_image_download_delete_removes_cache_and_unloads_matching_models(self):
        repo = "black-forest-labs/FLUX.1-dev"
        hf_cache = Path(self.tempdir.name) / "hf-cache"
        snapshot_dir = hf_cache / "models--black-forest-labs--FLUX.1-dev" / "snapshots" / "rev-1"
        snapshot_dir.mkdir(parents=True)
        (snapshot_dir / "model_index.json").write_text("{}", encoding="utf-8")
        (snapshot_dir / "diffusion_pytorch_model.safetensors").write_bytes(b"x" * 16)

        state = self.client.app.state.chaosengine
        state.image_runtime = SimpleNamespace(unload=mock.Mock(return_value={"activeEngine": "placeholder"}))
        state._downloads[repo] = {
            "repo": repo,
            "state": "failed",
            "progress": 0.01,
            "downloadedGb": 0.3,
            "totalGb": 24.0,
            "error": "stuck",
        }
        state.runtime.loaded_model = LoadedModelInfo(
            ref=repo,
            name="FLUX.1 Dev",
            backend="mlx",
            source="catalog",
            engine="mock",
            cacheStrategy="native",
            cacheBits=0,
            fp16Layers=0,
            fusedAttention=False,
            fitModelInMemory=True,
            contextTokens=8192,
            loadedAt="2026-04-13 00:00:00",
            path=str(snapshot_dir),
            runtimeTarget=repo,
            runtimeNote="Fake runtime",
        )
        warm_engine = FakeWarmEngine()
        state.runtime._warm_pool = {
            "warm-1": (
                warm_engine,
                LoadedModelInfo(
                    ref=repo,
                    name="FLUX.1 Dev",
                    backend="mlx",
                    source="catalog",
                    engine="mock",
                    cacheStrategy="native",
                    cacheBits=0,
                    fp16Layers=0,
                    fusedAttention=False,
                    fitModelInMemory=True,
                    contextTokens=8192,
                    loadedAt="2026-04-13 00:00:00",
                    path=str(snapshot_dir),
                    runtimeTarget=repo,
                    runtimeNote="Fake runtime",
                ),
            )
        }

        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hf_cache)}):
            response = self.client.post("/api/images/download/delete", json={"repo": repo})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["state"], "deleted")
        self.assertFalse((hf_cache / "models--black-forest-labs--FLUX.1-dev").exists())
        self.assertIsNone(state.runtime.loaded_model)
        self.assertEqual(state.runtime._warm_pool, {})
        self.assertEqual(warm_engine.unload_calls, 1)
        state.image_runtime.unload.assert_called_once_with(repo)

    def test_openai_compatible_completion_autoloads_model(self):
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Summarize the cache compression advantage."},
                ],
                "max_tokens": 80,
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["object"], "chat.completion")
        self.assertEqual(payload["choices"][0]["message"]["role"], "assistant")
        self.assertGreater(payload["usage"]["total_tokens"], 0)

    def test_openai_completion_for_a_model_not_on_this_machine_is_a_409_with_the_reason(self):
        # A catalogue model the library does not hold: known, so the reason is that it is not downloaded.
        response = self.client.post(
            "/v1/chat/completions",
            json={"model": "google/gemma-4-E2B-it", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(response.status_code, 409)
        self.assertIn("isn't downloaded", response.json()["detail"])

    def test_openai_completion_for_an_unknown_model_is_a_404_in_openai_shape(self):
        # D0163: a made-up name is refused, whether or not a model is loaded, and the loaded one does not answer.
        runtime = self.client.app.state.chaosengine.runtime
        for _ in range(2):
            response = self.client.post(
                "/v1/chat/completions",
                json={"model": "made-up/model-x", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(response.status_code, 404)
            error = response.json()["error"]
            self.assertEqual(error["type"], "invalid_request_error")
            self.assertEqual(error["code"], "model_not_found")
            self.assertIn("made-up/model-x", error["message"])
            # Second round with a model loaded.
            self.assertEqual(self.client.post(
                "/v1/chat/completions",
                json={"model": "google/gemma-4-E4B-it", "messages": [{"role": "user", "content": "hi"}]},
            ).status_code, 200)
            self.assertIsNotNone(runtime.loaded_model)

    def test_openai_completion_takes_current_model_as_the_loaded_model(self):
        # The Settings integration snippets write "current-model" when nothing is loaded; D0163 must not 404 it.
        body = {"model": "current-model", "messages": [{"role": "user", "content": "hi"}]}
        response = self.client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 409)
        self.assertIn("Load a model", response.json()["detail"])
        self.assertEqual(self.client.post(
            "/v1/chat/completions",
            json={"model": "google/gemma-4-E4B-it", "messages": [{"role": "user", "content": "hi"}]},
        ).status_code, 200)
        response = self.client.post("/v1/chat/completions", json={**body, "model": "Current-Model"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["choices"][0]["message"]["role"], "assistant")

    def test_openai_completion_accepts_the_loaded_model_by_any_of_its_names(self):
        self.assertEqual(self.client.post(
            "/v1/chat/completions",
            json={"model": "google/gemma-4-E4B-it", "messages": [{"role": "user", "content": "hi"}]},
        ).status_code, 200)
        loaded = self.client.app.state.chaosengine.runtime.loaded_model
        names = {"", None, loaded.ref, loaded.ref.upper(), f"{loaded.ref}:latest", loaded.name}
        names |= {value for value in (loaded.runtimeTarget, loaded.path) if value}
        for name in names:
            body = {"messages": [{"role": "user", "content": "hi"}]}
            if name is not None:
                body["model"] = name
            self.assertEqual(self.client.post("/v1/chat/completions", json=body).status_code, 200, name)
        # The models list is unchanged.
        self.assertEqual(self.client.get("/v1/models").json()["data"][0]["id"], loaded.ref)

    def test_native_chat_shim_refuses_an_unknown_model(self):
        response = self.client.post(
            "/api/chat",
            json={"model": "made-up/model-x", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        self.assertEqual(response.status_code, 404)

    def test_chat_with_a_model_not_on_this_machine_is_a_409_with_the_reason(self):
        response = self.client.post(
            "/api/chat/generate",
            json={"prompt": "hi", "sessionId": "session-new", "path": "", "modelRef": "nobody/not-downloaded", "modelName": "Not downloaded", "source": "catalog"},
        )
        self.assertEqual(response.status_code, 409)
        self.assertIn("isn't downloaded", response.json()["detail"])

    def test_openai_completion_forwards_sampler_fields(self):
        # Phase 2.13: standard OpenAI sampler fields should reach the runtime.
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [
                    {"role": "user", "content": "test"},
                ],
                "max_tokens": 32,
                "top_p": 0.85,
                "frequency_penalty": 0.5,
                "presence_penalty": -0.2,
                "seed": 1234,
                "stop": ["END"],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {"type": "object", "properties": {"out": {"type": "string"}}},
                    },
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        runtime_kwargs = self.client.app.state.chaosengine.runtime.last_generate_kwargs
        self.assertEqual(runtime_kwargs["samplers"]["top_p"], 0.85)
        self.assertEqual(runtime_kwargs["samplers"]["frequency_penalty"], 0.5)
        self.assertEqual(runtime_kwargs["samplers"]["presence_penalty"], -0.2)
        self.assertEqual(runtime_kwargs["samplers"]["seed"], 1234)
        self.assertEqual(runtime_kwargs["samplers"]["stop"], ["END"])
        self.assertIn("properties", runtime_kwargs["json_schema"])

    def test_openai_completion_forwards_extended_samplers(self):
        # Parity fix: min_p / repeat_penalty / mirostat were dropped on the
        # /v1 path. They must now reach the runtime sampler dict.
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 16,
                "min_p": 0.05,
                "repeat_penalty": 1.15,
                "mirostat": 2,
                "mirostat_tau": 5.0,
                "mirostat_eta": 0.1,
            },
        )
        self.assertEqual(response.status_code, 200)
        samplers = self.client.app.state.chaosengine.runtime.last_generate_kwargs["samplers"]
        self.assertEqual(samplers["min_p"], 0.05)
        self.assertEqual(samplers["repeat_penalty"], 1.15)
        self.assertEqual(samplers["mirostat"], 2)
        self.assertEqual(samplers["mirostat_tau"], 5.0)
        self.assertEqual(samplers["mirostat_eta"], 0.1)

    def _tool_reply(self, result: GenerationResult, tools=True):
        weather = {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
        body = {"model": "google/gemma-4-E4B-it", "messages": [{"role": "user", "content": "Weather in Paris?"}]}
        if tools:
            body["tools"] = [weather]
        runtime = self.client.app.state.chaosengine.runtime
        with mock.patch.object(runtime, "generate", return_value=result):
            response = self.client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 200)
        return response.json()["choices"][0]

    @staticmethod
    def _result(text: str, tool_calls=None, finish="stop") -> GenerationResult:
        return GenerationResult(text=text, finishReason=finish, promptTokens=5, completionTokens=5, totalTokens=10,
                                tokS=1.0, responseSeconds=0.1, tool_calls=tool_calls)

    def test_openai_completion_returns_the_engines_structured_tool_calls(self):
        # llama-server reads the call with the model's template and leaves the text empty; it was dropped.
        call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        choice = self._tool_reply(self._result("", [call], finish="tool_calls"))
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"], [call])
        self.assertIsNone(choice["message"]["content"])

    def test_openai_completion_reads_tool_calls_written_in_the_text(self):
        # The MLX path writes the call as text.
        text = 'Checking.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
        choice = self._tool_reply(self._result(text))
        self.assertEqual(choice["finish_reason"], "tool_calls")
        calls = choice["message"]["tool_calls"]
        self.assertEqual([c["function"]["name"] for c in calls], ["get_weather"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})
        self.assertEqual(choice["message"]["content"], "Checking.")

    def test_openai_completion_without_tools_keeps_the_text(self):
        text = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
        choice = self._tool_reply(self._result(text), tools=False)
        self.assertEqual(choice["message"], {"role": "assistant", "content": text})
        self.assertEqual(choice["finish_reason"], "stop")

    def _stream_deltas(self, chunks):
        weather = {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
        body = {"model": "google/gemma-4-E4B-it", "stream": True, "tools": [weather],
                "messages": [{"role": "user", "content": "Weather in Paris?"}]}
        runtime = self.client.app.state.chaosengine.runtime
        with mock.patch.object(runtime, "stream_generate", return_value=iter(chunks)):
            response = self.client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 200)
        events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        return [json.loads(e)["choices"][0] for e in events[:-1]]

    def test_openai_stream_sends_the_engines_tool_calls(self):
        call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        choices = self._stream_deltas([StreamChunk(done=True, finish_reason="tool_calls", tool_calls=[call])])
        sent = [c["delta"]["tool_calls"] for c in choices if "tool_calls" in c["delta"]]
        self.assertEqual(sent, [[{"index": 0, **call}]])
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")

    def test_openai_stream_reads_calls_written_in_the_text(self):
        text = 'Checking.\n<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
        choices = self._stream_deltas([StreamChunk(text=text), StreamChunk(done=True, finish_reason="stop")])
        self.assertEqual([c["delta"].get("content") for c in choices if "content" in c["delta"]], ["Checking."])
        sent = next(c["delta"]["tool_calls"] for c in choices if "tool_calls" in c["delta"])
        self.assertEqual(sent[0]["function"]["name"], "get_weather")
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")

    def test_openai_completion_omits_sampler_dict_when_none_set(self):
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 32,
            },
        )
        self.assertEqual(response.status_code, 200)
        runtime_kwargs = self.client.app.state.chaosengine.runtime.last_generate_kwargs
        self.assertIsNone(runtime_kwargs["samplers"])
        self.assertIsNone(runtime_kwargs["json_schema"])

    # ------------------------------------------------------------------
    # Native model-server API shim (#3) — reuses the OpenAI generation path.
    # ------------------------------------------------------------------

    def test_ollama_chat_non_stream_autoloads_and_shapes(self):
        response = self.client.post(
            "/api/chat",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [{"role": "user", "content": "Summarize cache compression."}],
                "stream": False,
            },
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["done"])
        self.assertEqual(body["message"]["role"], "assistant")
        self.assertTrue(body["message"]["content"])
        self.assertIn("model", body)

    def test_ollama_chat_stream_emits_ndjson(self):
        response = self.client.post(
            "/api/chat",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("application/x-ndjson"))
        lines = [ln for ln in response.text.strip().split("\n") if ln.strip()]
        parsed = [json.loads(ln) for ln in lines]
        # Every line is a chat object; exactly the last one is terminal.
        self.assertTrue(all("message" in p for p in parsed))
        self.assertTrue(parsed[-1]["done"])
        self.assertFalse(any(p["done"] for p in parsed[:-1]))
        streamed = "".join(p["message"]["content"] for p in parsed)
        self.assertTrue(streamed)

    def test_ollama_generate_maps_prompt_and_system(self):
        response = self.client.post(
            "/api/generate",
            json={
                "model": "google/gemma-4-E4B-it",
                "prompt": "Hello world",
                "system": "Be terse",
                "stream": False,
            },
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["done"])
        self.assertTrue(body["response"])
        kwargs = self.client.app.state.chaosengine.runtime.last_generate_kwargs
        self.assertEqual(kwargs["prompt"], "Hello world")
        self.assertEqual(kwargs["system_prompt"], "Be terse")

    def test_ollama_options_map_to_samplers(self):
        response = self.client.post(
            "/api/chat",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.5,
                    "top_k": 10,
                    "seed": 7,
                    "num_predict": 33,
                    "stop": "STOP",
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        kwargs = self.client.app.state.chaosengine.runtime.last_generate_kwargs
        self.assertEqual(kwargs["max_tokens"], 33)
        self.assertEqual(kwargs["temperature"], 0.1)
        self.assertEqual(kwargs["samplers"]["top_p"], 0.5)
        self.assertEqual(kwargs["samplers"]["top_k"], 10)
        self.assertEqual(kwargs["samplers"]["seed"], 7)
        self.assertEqual(kwargs["samplers"]["stop"], ["STOP"])

    def test_ollama_format_json_lights_up_constrained_decode(self):
        response = self.client.post(
            "/api/chat",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "format": "json",
            },
        )
        self.assertEqual(response.status_code, 200)
        kwargs = self.client.app.state.chaosengine.runtime.last_generate_kwargs
        self.assertIsNotNone(kwargs["json_schema"])

    def test_ollama_tags_lists_loaded_model(self):
        # Auto-load via a chat call, then the tag list should surface it.
        self.client.post(
            "/api/chat",
            json={
                "model": "google/gemma-4-E4B-it",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
            },
        )
        response = self.client.get("/api/tags")
        self.assertEqual(response.status_code, 200)
        names = [m["name"] for m in response.json()["models"]]
        self.assertIn("google/gemma-4-E4B-it", names)

    def test_ollama_version_returns_string(self):
        response = self.client.get("/api/version")
        self.assertEqual(response.status_code, 200)
        self.assertIsInstance(response.json()["version"], str)
        self.assertTrue(response.json()["version"])

    def test_ollama_embeddings_returns_503_when_no_client(self):
        # Parity with the /v1 path: no embedding model wired → 503.
        response = self.client.post(
            "/api/embeddings",
            json={"model": "x", "prompt": "hello"},
        )
        self.assertEqual(response.status_code, 503)

    def test_openai_embeddings_returns_503_when_no_client(self):
        # No embedding model wired in tests → expect a clean 503 with
        # actionable detail rather than a 500.
        response = self.client.post(
            "/v1/embeddings",
            json={"input": "test", "model": "any"},
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("embedding", response.json()["detail"].lower())

    def test_compare_sends_each_slots_experts_in_system_ram_to_its_load(self):
        state = self.client.app.state.chaosengine
        original = state.load_model
        seen: list[int | None] = []

        def spy(request, **kwargs):
            seen.append(request.moeCpuLayers)
            # The fake runtime has no expert offload; the count only has to reach the load request.
            return original(request.model_copy(update={"moeCpuLayers": None}), **kwargs)

        slot = {"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma", "source": "catalog", "backend": "mock"}
        with mock.patch.object(state, "load_model", side_effect=spy):
            response = self.client.post("/api/chat/compare", json={
                "prompt": "Test compare",
                "models": [
                    {**slot, "launch": {"maxTokens": 32, "moeCpuLayers": 12}},
                    {**slot, "launch": {"maxTokens": 32}},
                ],
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(seen, [12, None])

    def test_compare_stream_includes_requested_and_actual_runtime_metadata(self):
        response = self.client.post(
            "/api/chat/compare",
            json={
                "prompt": "Test compare",
                "modelA": {
                    "modelRef": "google/gemma-4-E4B-it",
                    "modelName": "Gemma 4 E4B Instruct",
                    "source": "catalog",
                    "backend": "mock",
                    "launch": {
                        "temperature": 0.7,
                        "maxTokens": 32,
                        "cacheStrategy": "native",
                        "cacheBits": 0,
                        "fp16Layers": 0,
                        "fusedAttention": False,
                        "fitModelInMemory": True,
                        "contextTokens": 8192,
                        "speculativeDecoding": True,
                        "treeBudget": 64,
                    },
                },
                "modelB": {
                    "modelRef": "google/gemma-4-E4B-it",
                    "modelName": "Gemma 4 E4B Instruct",
                    "source": "catalog",
                    "backend": "mock",
                    "launch": {
                        "temperature": 0.7,
                        "maxTokens": 32,
                        "cacheStrategy": "native",
                        "cacheBits": 0,
                        "fp16Layers": 0,
                        "fusedAttention": False,
                        "fitModelInMemory": True,
                        "contextTokens": 8192,
                        "speculativeDecoding": False,
                        "treeBudget": 0,
                    },
                },
            },
        )

        self.assertEqual(response.status_code, 200)
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]

        loaded_a = next(event for event in events if event.get("model") == "a" and event.get("loaded"))
        done_a = next(event for event in events if event.get("model") == "a" and event.get("done"))

        self.assertTrue(loaded_a["requestedSpeculativeDecoding"])
        self.assertEqual(loaded_a["requestedTreeBudget"], 64)
        self.assertTrue(loaded_a["speculativeDecoding"])
        self.assertEqual(loaded_a["dflashDraftModel"], "z-lab/Qwen3-4B-DFlash")
        self.assertEqual(loaded_a["cacheLabel"], "Native f16")

        self.assertTrue(done_a["speculativeDecoding"])
        self.assertEqual(done_a["treeBudget"], 64)
        self.assertEqual(done_a["dflashDraftModel"], "z-lab/Qwen3-4B-DFlash")
        self.assertEqual(done_a["dflashAcceptanceRate"], 4.5)

        self.assertIsNone(self.client.app.state.chaosengine.runtime.loaded_model)

    def test_compare_stream_uses_exclusive_loading_and_clears_warm_pool(self):
        state = self.client.app.state.chaosengine
        state.runtime._warm_pool = {
            "stale-warm-model": (
                FakeWarmEngine(),
                LoadedModelInfo(
                    ref="warm/model",
                    name="Warm model",
                    backend="mlx",
                    source="catalog",
                    engine="mock",
                    cacheStrategy="native",
                    cacheBits=0,
                    fp16Layers=0,
                    fusedAttention=False,
                    fitModelInMemory=True,
                    contextTokens=8192,
                    loadedAt="2026-04-15 00:00:00",
                    runtimeTarget="warm/model",
                    runtimeNote="Fake runtime",
                ),
            )
        }

        response = self.client.post(
            "/api/chat/compare",
            json={
                "prompt": "Test compare exclusive loading",
                "modelA": {
                    "modelRef": "google/gemma-4-E4B-it",
                    "modelName": "Gemma 4 E4B Instruct",
                    "source": "catalog",
                    "backend": "mock",
                },
                "modelB": {
                    "modelRef": "meta-llama/Llama-3.2-3B-Instruct",
                    "modelName": "Llama 3.2 3B Instruct",
                    "source": "catalog",
                    "backend": "mock",
                    # Path provided so the on-disk guard in ``state.load_model``
                    # lets the load through — this test isn't exercising the
                    # guard itself, just verifying warm-pool eviction behaviour.
                    "path": "/tmp/llama-3.2-3b-instruct",
                },
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertGreaterEqual(state.runtime.clear_warm_pool_calls, 3)
        self.assertEqual(state.runtime._warm_pool, {})
        self.assertEqual(len(state.runtime.load_requests), 2)
        self.assertTrue(all(not req["keep_warm_previous"] for req in state.runtime.load_requests))
        self.assertIsNone(state.runtime.loaded_model)

    def test_compare_stream_accepts_four_model_queue(self):
        models = []
        for index in range(4):
            models.append({
                "modelRef": f"local/model-{index}",
                "modelName": f"Model {index}",
                "source": "library",
                "backend": "mock",
                "path": f"/tmp/model-{index}",
            })

        response = self.client.post(
            "/api/chat/compare",
            json={"prompt": "Test four-way compare", "models": models},
        )

        self.assertEqual(response.status_code, 200)
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        done_slots = [event["model"] for event in events if event.get("done")]
        self.assertEqual(done_slots, ["a", "b", "c", "d"])
        self.assertEqual(len(self.client.app.state.chaosengine.runtime.load_requests), 4)
        self.assertIsNone(self.client.app.state.chaosengine.runtime.loaded_model)

    def test_html_challenge_persists_manifest_and_html_files(self):
        from backend_service.routes import html_challenges as html_challenge_routes

        root = Path(self.tempdir.name) / "html-challenges"
        original_root = html_challenge_routes._helpers._challenge_root
        html_challenge_routes._helpers._challenge_root = lambda: root
        # The delete route imported the name itself, so patch both or it writes into the real home (FU-647).
        package_root = html_challenge_routes._challenge_root
        html_challenge_routes._challenge_root = lambda: root
        try:
            response = self.client.post(
                "/api/chat/html-challenges",
                json={
                    "title": "Pacman Canvas Qwen3.6-27B-GGUF vs Gemma4-31B-GGUF",
                    "prompt": "Build a tiny arcade page.",
                    "models": [
                        {
                            "modelRef": "local/model-a",
                            "modelName": "Model A",
                            "displayLabel": "Qwen3.6-27B-GGUF",
                            "format": "GGUF",
                            "quantization": "Q4_K_M",
                            "sizeGb": 16.3,
                            "contextWindow": "128K",
                            "source": "library",
                            "backend": "mock",
                            "path": "/tmp/model-a",
                            "launch": {
                                "temperature": 0.7,
                                "maxTokens": 8192,
                                "cacheStrategy": "turboquant",
                                "cacheBits": 4,
                                "fp16Layers": 0,
                                "fusedAttention": False,
                                "fitModelInMemory": True,
                                "contextTokens": 262144,
                                "speculativeDecoding": False,
                                "treeBudget": 0,
                            },
                        },
                        {
                            "modelRef": "local/model-b",
                            "modelName": "Model B",
                            "displayLabel": "Gemma4-31B-GGUF",
                            "format": "GGUF",
                            "quantization": "Q4_K_M",
                            "sizeGb": 18.8,
                            "contextWindow": "128K",
                            "source": "library",
                            "backend": "mock",
                            "path": "/tmp/model-b",
                            "launch": {
                                "temperature": 0.7,
                                "maxTokens": 8192,
                                "cacheStrategy": "turboquant",
                                "cacheBits": 3,
                                "fp16Layers": 0,
                                "fusedAttention": False,
                                "fitModelInMemory": True,
                                "contextTokens": 262144,
                                "speculativeDecoding": False,
                                "treeBudget": 0,
                            },
                        },
                    ],
                },
            )

            self.assertEqual(response.status_code, 200)
            events = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            final = next(event for event in reversed(events) if event.get("challengeDone"))
            challenge = final["challenge"]
            folder = Path(challenge["folderPath"])
            self.assertEqual(challenge["title"], "Pacman Canvas")
            self.assertTrue((folder / "manifest.json").exists())
            self.assertTrue((folder / "model-settings.txt").exists())
            self.assertEqual(challenge["settingsFilename"], "model-settings.txt")
            settings_text = (folder / "model-settings.txt").read_text(encoding="utf-8")
            self.assertIn("Pacman Canvas", settings_text)
            self.assertIn("Qwen3.6-27B-GGUF", settings_text)
            self.assertIn("GGUF", settings_text)
            self.assertIn("Q4_K_M", settings_text)
            self.assertIn("16.3 GB", settings_text)
            self.assertIn("128K", settings_text)
            self.assertIn("turboquant 4-bit · 256K ctx · 8K max · temp 0.7", settings_text)
            self.assertIn("turboquant 3-bit · 256K ctx · 8K max · temp 0.7", settings_text)
            self.assertIn("Thinking off", settings_text)
            self.assertEqual([slot["status"] for slot in challenge["slots"]], ["done", "done"])
            for slot in challenge["slots"]:
                self.assertTrue((folder / slot["filename"]).exists())
                self.assertGreater(slot["fileBytes"], 0)
                self.assertTrue(slot["validHtmlDocument"])
                self.assertEqual(slot["htmlValidation"]["status"], "valid")
            self.assertIsNone(self.client.app.state.chaosengine.runtime.last_generate_kwargs["reasoning_effort"])

            second_slot = challenge["slots"][1]
            with mock.patch.object(html_challenge_routes._helpers.platform, "system", return_value="Darwin"), \
                    mock.patch.object(html_challenge_routes._helpers.subprocess, "Popen") as popen:
                open_response = self.client.post(
                    "/api/chat/html-challenges/open-file",
                    json={"path": str(folder / second_slot["filename"])},
                )
            self.assertEqual(open_response.status_code, 200)
            popen.assert_called_once()
            self.assertEqual(popen.call_args.args[0], ["open", str(folder / second_slot["filename"])])

            retry_response = self.client.post(
                f"/api/chat/html-challenges/{challenge['id']}/slots/a/retry",
                json={
                    "model": {
                        "modelRef": "local/model-retry",
                        "modelName": "Retry Model",
                        "displayLabel": "Retry Model",
                        "source": "library",
                        "backend": "mock",
                        "path": "/tmp/model-retry",
                    },
                    "thinkingMode": "auto",
                    "reasoningEffort": "high",
                },
            )
            self.assertEqual(retry_response.status_code, 200)
            retry_events = [
                json.loads(line[6:])
                for line in retry_response.text.splitlines()
                if line.startswith("data: ")
            ]
            retry_final = next(event for event in reversed(retry_events) if event.get("challengeDone"))
            challenge = retry_final["challenge"]
            first_slot = next(slot for slot in challenge["slots"] if slot["slotId"] == "a")
            self.assertEqual(len(self.client.app.state.chaosengine.runtime.load_requests), 3)
            self.assertEqual(first_slot["status"], "done")
            self.assertEqual(first_slot["modelRef"], "local/model-retry")
            self.assertEqual(first_slot["displayLabel"], "Retry Model")
            self.assertTrue((folder / first_slot["filename"]).exists())
            self.assertEqual(first_slot["htmlValidation"]["status"], "valid")
            settings_text = (folder / "model-settings.txt").read_text(encoding="utf-8")
            self.assertIn("Retry Model", settings_text)
            self.assertIn("Thinking high", settings_text)
            self.assertEqual(self.client.app.state.chaosengine.runtime.last_generate_kwargs["thinking_mode"], "auto")
            self.assertEqual(self.client.app.state.chaosengine.runtime.last_generate_kwargs["reasoning_effort"], "high")

            (folder / first_slot["filename"]).unlink()
            deleted_response = self.client.get(
                f"/api/chat/html-challenges/{challenge['id']}/files/{first_slot['slotId']}",
            )
            self.assertEqual(deleted_response.status_code, 410)

            delete_response = self.client.delete(f"/api/chat/html-challenges/{challenge['id']}")
            self.assertEqual(delete_response.status_code, 200)
            self.assertFalse(folder.exists())
            missing_response = self.client.get(f"/api/chat/html-challenges/{challenge['id']}")
            self.assertEqual(missing_response.status_code, 404)
        finally:
            html_challenge_routes._helpers._challenge_root = original_root
            html_challenge_routes._challenge_root = package_root
        self.assertIsNone(self.client.app.state.chaosengine.runtime.loaded_model)

    def test_html_challenge_validation_flags_common_failures(self):
        from backend_service.routes.html_challenges import _extract_html_document, _validate_html_document

        html, _ = _extract_html_document("Streaming compare output.")
        validation = _validate_html_document("Streaming compare output.", html)
        self.assertEqual(validation["status"], "no-html")

        partial = "<!doctype html><html><body><canvas>"
        html, _ = _extract_html_document(partial)
        validation = _validate_html_document(partial, html)
        self.assertEqual(validation["status"], "partial")
        self.assertIn("Missing </html> closing tag.", validation["issues"])

        complete = "<!doctype html><html><body><h1>Done</h1></body></html>"
        validation = _validate_html_document(
            complete,
            complete,
            SimpleNamespace(finish_reason="length"),
        )
        self.assertEqual(validation["status"], "partial")
        self.assertIn("Generation stopped at the token limit.", validation["issues"])

    def test_html_challenge_accepts_per_model_thinking_settings(self):
        from backend_service.routes import html_challenges as html_challenge_routes

        root = Path(self.tempdir.name) / "html-challenges"
        original_root = html_challenge_routes._helpers._challenge_root
        html_challenge_routes._helpers._challenge_root = lambda: root
        try:
            response = self.client.post(
                "/api/chat/html-challenges",
                json={
                    "title": "Thinking split",
                    "prompt": "Build a tiny page.",
                    "models": [
                        {
                            "modelRef": "local/model-a",
                            "modelName": "Model A",
                            "displayLabel": "Model A",
                            "source": "library",
                            "backend": "mock",
                            "path": "/tmp/model-a",
                            "thinkingMode": "off",
                            "seed": 123,
                        },
                        {
                            "modelRef": "local/model-b",
                            "modelName": "Model B",
                            "displayLabel": "Model B",
                            "source": "library",
                            "backend": "mock",
                            "path": "/tmp/model-b",
                            "thinkingMode": "auto",
                            "reasoningEffort": "low",
                            "seed": 456,
                        },
                    ],
                },
            )
            self.assertEqual(response.status_code, 200)
            events = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            challenge = next(event for event in reversed(events) if event.get("challengeDone"))["challenge"]
            first_slot = next(slot for slot in challenge["slots"] if slot["slotId"] == "a")
            second_slot = next(slot for slot in challenge["slots"] if slot["slotId"] == "b")
            self.assertEqual(first_slot["thinkingMode"], "off")
            self.assertIsNone(first_slot["reasoningEffort"])
            self.assertEqual(first_slot["seed"], 123)
            self.assertEqual(second_slot["thinkingMode"], "auto")
            self.assertEqual(second_slot["reasoningEffort"], "low")
            self.assertEqual(second_slot["seed"], 456)
            self.assertEqual(self.client.app.state.chaosengine.runtime.last_generate_kwargs["thinking_mode"], "auto")
            self.assertEqual(self.client.app.state.chaosengine.runtime.last_generate_kwargs["reasoning_effort"], "low")
            self.assertEqual(
                self.client.app.state.chaosengine.runtime.last_generate_kwargs["samplers"],
                {"seed": 456},
            )
            settings_text = (Path(challenge["folderPath"]) / "model-settings.txt").read_text(encoding="utf-8")
            self.assertIn("Thinking off", settings_text)
            self.assertIn("Thinking low", settings_text)
            self.assertIn("Seed 123", settings_text)
        finally:
            html_challenge_routes._helpers._challenge_root = original_root
        self.assertIsNone(self.client.app.state.chaosengine.runtime.loaded_model)

    def test_html_challenge_sends_each_slots_experts_in_system_ram_to_its_load(self):
        from backend_service.routes import html_challenges as html_challenge_routes

        state = self.client.app.state.chaosengine
        original = state.load_model
        seen: list[int | None] = []

        def spy(request, **kwargs):
            seen.append(request.moeCpuLayers)
            return original(request.model_copy(update={"moeCpuLayers": None}), **kwargs)

        slot = {"modelRef": "local/model-a", "modelName": "Model A", "source": "library", "backend": "mock", "path": "/tmp/model-a"}
        root = Path(self.tempdir.name) / "html-challenges"
        original_root = html_challenge_routes._helpers._challenge_root
        html_challenge_routes._helpers._challenge_root = lambda: root
        try:
            with mock.patch.object(state, "load_model", side_effect=spy):
                response = self.client.post("/api/chat/html-challenges", json={
                    "title": "Experts",
                    "prompt": "Build a tiny page.",
                    "models": [
                        {**slot, "launch": {"maxTokens": 32, "moeCpuLayers": 12}},
                        {**slot, "modelRef": "local/model-b", "launch": {"maxTokens": 32}},
                    ],
                })
        finally:
            html_challenge_routes._helpers._challenge_root = original_root
        self.assertEqual(response.status_code, 200)
        self.assertEqual(seen, [12, None])

    def test_html_challenge_repair_includes_partial_file(self):
        from backend_service.routes import html_challenges as html_challenge_routes

        root = Path(self.tempdir.name) / "html-challenges"
        original_root = html_challenge_routes._helpers._challenge_root
        html_challenge_routes._helpers._challenge_root = lambda: root
        runtime = self.client.app.state.chaosengine.runtime
        model_a = {
            "modelRef": "local/model-a",
            "modelName": "Model A",
            "displayLabel": "Model A",
            "source": "library",
            "backend": "mock",
            "path": "/tmp/model-a",
        }
        model_b = {
            "modelRef": "local/model-b",
            "modelName": "Model B",
            "displayLabel": "Model B",
            "source": "library",
            "backend": "mock",
            "path": "/tmp/model-b",
        }
        try:
            runtime.stream_text_override = "<!doctype html><html><body><h1>Pacman"
            runtime.stream_finish_reason = "length"
            response = self.client.post(
                "/api/chat/html-challenges",
                json={
                    "title": "Partial Pacman",
                    "prompt": "Build a Pacman page.",
                    "models": [model_a, model_b],
                },
            )
            self.assertEqual(response.status_code, 200)
            events = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            challenge = next(event for event in reversed(events) if event.get("challengeDone"))["challenge"]
            first_slot = next(slot for slot in challenge["slots"] if slot["slotId"] == "a")
            self.assertEqual(first_slot["htmlValidation"]["status"], "partial")

            runtime.stream_text_override = "<!doctype html><html><body><h1>Pacman fixed</h1></body></html>"
            runtime.stream_finish_reason = "stop"
            repair_response = self.client.post(
                f"/api/chat/html-challenges/{challenge['id']}/slots/a/repair",
                json={
                    "mode": "repair",
                    "model": model_a,
                },
            )
            self.assertEqual(repair_response.status_code, 200)
            prompt = runtime.last_generate_kwargs["prompt"]
            self.assertIn("Partial HTML file", prompt)
            self.assertIn("<h1>Pacman", prompt)
            repair_events = [
                json.loads(line[6:])
                for line in repair_response.text.splitlines()
                if line.startswith("data: ")
            ]
            repaired = next(event for event in reversed(repair_events) if event.get("challengeDone"))["challenge"]
            repaired_slot = next(slot for slot in repaired["slots"] if slot["slotId"] == "a")
            self.assertEqual(repaired_slot["htmlValidation"]["status"], "valid")
        finally:
            runtime.stream_text_override = None
            runtime.stream_finish_reason = "stop"
            html_challenge_routes._helpers._challenge_root = original_root
        self.assertIsNone(self.client.app.state.chaosengine.runtime.loaded_model)

    def test_mlx_vlm_kwargs_read_sampler_top_p(self):
        from backend_service.mlx_worker_multimodal import vlm_generate_kwargs

        kwargs = vlm_generate_kwargs({
            "maxTokens": 512,
            "temperature": 0.8,
            "samplers": {"top_p": 0.42},
        })

        self.assertEqual(kwargs["max_tokens"], 512)
        self.assertEqual(kwargs["temperature"], 0.8)
        self.assertEqual(kwargs["top_p"], 0.42)

    def test_workspace_surfaces_tracked_runtime_process_when_system_scan_misses_it(self):
        state = self.client.app.state.chaosengine
        state._system_snapshot_provider = lambda: {
            **fake_system_snapshot(),
            "runningLlmProcesses": [],
        }
        state.runtime.engine = SimpleNamespace(
            engine_name="mlx",
            engine_label="MLX",
            process_pid=lambda: 4242,
        )
        state.runtime.loaded_model = LoadedModelInfo(
            ref="google/gemma-4-E4B-it",
            name="Gemma 4 E4B Instruct",
            backend="mlx",
            source="catalog",
            engine="mlx",
            cacheStrategy="native",
            cacheBits=0,
            fp16Layers=0,
            fusedAttention=False,
            fitModelInMemory=True,
            contextTokens=8192,
            loadedAt="2026-04-13 00:00:00",
            canonicalRepo="google/gemma-4-E4B-it",
            runtimeTarget="google/gemma-4-E4B-it",
            runtimeNote="Fake runtime",
        )

        with mock.patch(
            "backend_service.state.payloads._describe_process",
            return_value={
                "pid": 4242,
                "name": "python",
                "owner": "ChaosEngineAI",
                "memoryGb": 14.9,
                "cpuPercent": 0.0,
                "kind": "mlx_worker",
            },
        ):
            response = self.client.get("/api/workspace")

        self.assertEqual(response.status_code, 200)
        process = response.json()["system"]["runningLlmProcesses"][0]
        self.assertEqual(process["pid"], 4242)
        self.assertEqual(process["kind"], "mlx_worker")
        self.assertEqual(process["modelName"], "Gemma 4 E4B Instruct")
        self.assertEqual(process["modelStatus"], "active")

    def test_workspace_refreshes_stale_tracked_runtime_process_details(self):
        state = self.client.app.state.chaosengine
        state._system_snapshot_provider = lambda: {
            **fake_system_snapshot(),
            "runningLlmProcesses": [
                {
                    "pid": 4242,
                    "name": "chaosengineai",
                    "owner": "ChaosEngineAI",
                    "memoryGb": 0.0,
                    "cpuPercent": 0.0,
                    "kind": "other",
                }
            ],
        }
        state.runtime.engine = SimpleNamespace(
            engine_name="mlx",
            engine_label="MLX",
            process_pid=lambda: 4242,
        )
        state.runtime.loaded_model = LoadedModelInfo(
            ref="mlx-community/Qwen3-Coder-Next-MLX-4bit",
            name="Qwen3-Coder-Next-MLX-4bit",
            backend="mlx",
            source="catalog",
            engine="mlx",
            cacheStrategy="native",
            cacheBits=0,
            fp16Layers=0,
            fusedAttention=False,
            fitModelInMemory=True,
            contextTokens=32768,
            loadedAt="2026-04-15 00:00:00",
            canonicalRepo="Qwen/Qwen3-Coder-Next",
            runtimeTarget="mlx-community/Qwen3-Coder-Next-MLX-4bit",
            runtimeNote="Fake runtime",
        )

        with mock.patch(
            "backend_service.state.payloads._describe_process",
            return_value={
                "pid": 4242,
                "name": "python",
                "owner": "ChaosEngineAI",
                "memoryGb": 54.6,
                "cpuPercent": 0.0,
                "kind": "mlx_worker",
            },
        ):
            response = self.client.get("/api/workspace")

        self.assertEqual(response.status_code, 200)
        process = response.json()["system"]["runningLlmProcesses"][0]
        self.assertEqual(process["pid"], 4242)
        self.assertEqual(process["name"], "python")
        self.assertEqual(process["kind"], "mlx_worker")
        self.assertEqual(process["memoryGb"], 54.6)
        self.assertEqual(process["modelName"], "Qwen3-Coder-Next-MLX-4bit")
        self.assertEqual(process["modelStatus"], "active")

    def test_reload_logs_launch_settings_reason(self):
        first = self.client.post(
            "/api/models/load",
            json={
                "modelRef": "google/gemma-4-E4B-it",
                "modelName": "Gemma 4 E4B Instruct",
                "source": "catalog",
                "backend": "mock",
                "contextTokens": 8192,
            },
        )
        self.assertEqual(first.status_code, 200)

        second = self.client.post(
            "/api/models/load",
            json={
                "modelRef": "google/gemma-4-E4B-it",
                "modelName": "Gemma 4 E4B Instruct",
                "source": "catalog",
                "backend": "mock",
                "contextTokens": 16384,
            },
        )
        self.assertEqual(second.status_code, 200)

        log_messages = [entry["message"] for entry in self.client.app.state.chaosengine.logs]
        self.assertTrue(
            any(
                "launch settings changed" in message and "context 8192 -> 16384" in message
                for message in log_messages
            )
        )

    def test_mlx_cache_only_change_uses_profile_update_without_weight_reload(self):
        state = self.client.app.state.chaosengine
        state.runtime.engine = SimpleNamespace(engine_name="mlx", engine_label="MLX")
        state.runtime.loaded_model = LoadedModelInfo(
            ref="google/gemma-4-E4B-it",
            name="Gemma 4 E4B Instruct",
            backend="mlx",
            source="catalog",
            engine="mlx",
            cacheStrategy="native",
            cacheBits=0,
            fp16Layers=0,
            fusedAttention=False,
            fitModelInMemory=True,
            contextTokens=8192,
            loadedAt="2026-04-13 00:00:00",
            canonicalRepo="google/gemma-4-E4B-it",
            runtimeTarget="google/gemma-4-E4B-it",
            runtimeNote="Fake runtime",
        )

        with mock.patch.object(state.runtime, "load_model", wraps=state.runtime.load_model) as load_model_spy:
            response = self.client.post(
                "/api/models/load",
                json={
                    "modelRef": "google/gemma-4-E4B-it",
                    "modelName": "Gemma 4 E4B Instruct",
                    "canonicalRepo": "google/gemma-4-E4B-it",
                    "source": "catalog",
                    "backend": "mlx",
                    "cacheStrategy": "turboquant",
                    "cacheBits": 4,
                    "fp16Layers": 2,
                    "fusedAttention": True,
                    "contextTokens": 8192,
                },
            )

        self.assertEqual(response.status_code, 200)
        load_model_spy.assert_not_called()
        self.assertEqual(len(state.runtime.profile_updates), 1)
        self.assertEqual(state.runtime.loaded_model.cacheStrategy, "turboquant")
        self.assertEqual(state.runtime.loaded_model.cacheBits, 4)
        self.assertEqual(state.runtime.loaded_model.fp16Layers, 2)
        self.assertTrue(state.runtime.loaded_model.fusedAttention)

    def test_snapshot_download_process_redirects_progress_output_to_log_file(self):
        with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as handle:
            with mock.patch("backend_service.state.downloads.subprocess.Popen") as popen:
                _spawn_snapshot_download("org/model", {"PYTHONUNBUFFERED": "1"}, handle)

        kwargs = popen.call_args.kwargs
        self.assertIs(kwargs["stdout"], handle)
        self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
        self.assertEqual(kwargs["text"], True)

    def test_snapshot_download_passes_empty_allowlist_for_standard_repos(self):
        """Non-video repos should not receive an allowlist arg (empty string)."""
        with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as handle:
            with mock.patch("backend_service.state.downloads.subprocess.Popen") as popen:
                _spawn_snapshot_download("org/model", {}, handle)

        args = popen.call_args.args[0]
        # args are [python, "-c", helper, repo, allow_patterns_json]. The
        # final slot is the empty string when no allowlist is set.
        self.assertEqual(args[3], "org/model")
        self.assertEqual(args[4], "")

    def test_snapshot_download_passes_allowlist_when_supplied(self):
        """A supplied allowlist arrives at the subprocess as JSON."""
        patterns = ["model_index.json", "transformer/**"]
        with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8") as handle:
            with mock.patch("backend_service.state.downloads.subprocess.Popen") as popen:
                _spawn_snapshot_download(
                    "org/video-model", {}, handle, allow_patterns=patterns,
                )

        args = popen.call_args.args[0]
        self.assertEqual(args[3], "org/video-model")
        self.assertEqual(json.loads(args[4]), patterns)

    def test_turboquant_preview_is_a_memory_saver_not_a_speed_up(self):
        """Measured decode is several times slower than Native (FU-066), so the
        estimate must not promise anything near Native speed."""
        common = dict(
            fp16_layers=0, num_layers=32, num_heads=32, hidden_size=4096,
            context_tokens=8192, params_b=7.0, system_stats=fake_system_snapshot(),
        )
        native = compute_cache_preview(bits=0, strategy="native", **common)
        by_bits = {
            bits: compute_cache_preview(bits=bits, strategy="turboquant", **common)
            for bits in (1, 2, 3, 4)
        }
        self.assertEqual(native["speedRatio"], 1.0)
        for preview in by_bits.values():
            self.assertLess(preview["speedRatio"], 0.3)
            self.assertLess(preview["estimatedTokS"], native["estimatedTokS"])
        # Measured decode is flat across bit widths, so no ordering is asserted.

    def test_turboquant_summary_warns_about_long_context_decode(self):
        common = dict(
            bits=3, fp16_layers=0, num_layers=32, num_heads=32, hidden_size=4096,
            params_b=7.0, system_stats=fake_system_snapshot(), strategy="turboquant",
        )
        short = compute_cache_preview(context_tokens=2048, **common)
        long = compute_cache_preview(context_tokens=16384, **common)
        self.assertNotIn("keeps slowing", short["summary"])
        self.assertIn("0.04x", long["summary"])
        native = compute_cache_preview(bits=0, strategy="native", **{k: v for k, v in common.items() if k not in ("bits", "strategy")}, context_tokens=16384)
        self.assertNotIn("keeps slowing", native["summary"])

    def test_preview_math_reduces_cache_size(self):
        preview = compute_cache_preview(
            bits=3,
            fp16_layers=4,
            num_layers=32,
            num_heads=32,
            hidden_size=4096,
            context_tokens=8192,
            params_b=7.0,
            system_stats=fake_system_snapshot(),
            strategy="turboquant",
        )
        self.assertLess(preview["optimizedCacheGb"], preview["baselineCacheGb"])
        self.assertGreater(preview["compressionRatio"], 1.0)

    def test_unknown_package_install_returns_helpful_error(self):
        """FU-030: ``chaosengine`` was a manual install candidate; the strategy
        is gone now. Installing an unknown package must surface the standard
        "not in allowed install list" 400 instead of the old ChaosEngine
        clone-and-install message."""
        response = self.client.post(
            "/api/setup/install-package",
            json={"package": "not-a-real-package"},
        )
        self.assertEqual(response.status_code, 400)
        detail = response.json()["detail"]
        detail_text = detail["message"] if isinstance(detail, dict) else detail
        self.assertIn("not in the allowed install list", detail_text)

    def test_convert_endpoint_returns_conversion_payload(self):
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        state.runtime.convert_model = lambda **kwargs: {  # type: ignore[method-assign]
            "sourceRef": kwargs["source_ref"],
            "sourcePath": kwargs["source_path"],
            "sourceLabel": "Gemma 4 E4B Instruct",
            "hfRepo": kwargs["hf_repo"],
            "outputPath": "/tmp/gemma-4-e4b-it-mlx",
            "quantize": kwargs["quantize"],
            "qBits": kwargs["q_bits"],
            "dtype": kwargs["dtype"],
            "ggufMetadata": None,
            "log": "[INFO] Quantized model with 4.5 bits per weight.",
        }
        client = make_test_client(state)

        response = client.post(
            "/api/models/convert",
            json={
                "modelRef": "google/gemma-4-E4B-it",
                "hfRepo": "google/gemma-4-E4B-it",
                "outputPath": "/tmp/gemma-4-e4b-it-mlx",
                "quantize": True,
                "qBits": 4,
                "dtype": "float16",
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["conversion"]["outputPath"], "/tmp/gemma-4-e4b-it-mlx")
        self.assertTrue(payload["conversion"]["quantize"])
        self.assertEqual(payload["conversion"]["qBits"], 4)
        self.assertIn("library", payload)

    def test_session_update_renames_and_switches_model(self):
        create_response = self.client.post("/api/chat/sessions", json={"title": "New chat"})
        self.assertEqual(create_response.status_code, 200)
        session = create_response.json()["session"]

        update_response = self.client.patch(
            f"/api/chat/sessions/{session['id']}",
            json={
                "title": "Gemma thread",
                "model": "Gemma 4 E4B Instruct",
                "modelRef": "google/gemma-4-E4B-it",
                "modelSource": "catalog",
                "modelBackend": "mlx",
                "thinkingMode": "auto",
            },
        )
        self.assertEqual(update_response.status_code, 200)
        updated = update_response.json()["session"]
        self.assertEqual(updated["title"], "Gemma thread")
        self.assertEqual(updated["modelRef"], "google/gemma-4-E4B-it")
        self.assertEqual(updated["thinkingMode"], "auto")

    def test_session_update_allows_explicit_null_to_clear_stale_model_metadata(self):
        create_response = self.client.post("/api/chat/sessions", json={"title": "New chat"})
        self.assertEqual(create_response.status_code, 200)
        session = create_response.json()["session"]

        seeded = self.client.patch(
            f"/api/chat/sessions/{session['id']}",
            json={
                "model": "Qwen3.5-9B",
                "modelRef": "mlx-community/Qwen3.5-9B-4bit",
                "canonicalRepo": "Qwen/Qwen3.5-9B",
                "modelSource": "library",
                "modelPath": "/tmp/qwen3.5-9b",
                "modelBackend": "mlx",
                "speculativeDecoding": True,
                "treeBudget": 64,
                "dflashDraftModel": "z-lab/Qwen3.5-9B-DFlash",
            },
        )
        self.assertEqual(seeded.status_code, 200)

        cleared = self.client.patch(
            f"/api/chat/sessions/{session['id']}",
            json={
                "model": "Qwen3-Coder-Next-MLX-4bit",
                "modelRef": "Qwen3-Coder-Next-MLX-4bit",
                "canonicalRepo": None,
                "modelSource": "library",
                "modelPath": None,
                "modelBackend": "mlx",
                "dflashDraftModel": None,
            },
        )
        self.assertEqual(cleared.status_code, 200)
        updated = cleared.json()["session"]
        self.assertEqual(updated["model"], "Qwen3-Coder-Next-MLX-4bit")
        self.assertEqual(updated["modelRef"], "Qwen3-Coder-Next-MLX-4bit")
        self.assertIsNone(updated["canonicalRepo"])
        self.assertIsNone(updated["modelPath"])
        self.assertIsNone(updated["dflashDraftModel"])
        self.assertTrue(updated["speculativeDecoding"])
        self.assertEqual(updated["treeBudget"], 64)

    def test_settings_endpoint_updates_model_directories_and_launch_defaults(self):
        response = self.client.patch(
            "/api/settings",
            json={
                "modelDirectories": [
                    {
                        "label": "AI Models",
                        "path": "~/AI_Models",
                        "enabled": True,
                        "source": "user",
                    }
                ],
                "preferredServerPort": 8899,
                "allowRemoteConnections": True,
                "launchPreferences": {
                    "contextTokens": 16384,
                    "maxTokens": 1024,
                    "temperature": 0.5,
                    "cacheBits": 0,
                    "fp16Layers": 0,
                    "fusedAttention": True,
                    "cacheStrategy": "native",
                    "fitModelInMemory": False,
                    "speculativeDecoding": True,
                    "treeBudget": 12,
                },
            },
        )
        self.assertEqual(response.status_code, 200)
        settings = response.json()["settings"]
        self.assertEqual(settings["preferredServerPort"], 8899)
        self.assertTrue(settings["allowRemoteConnections"])
        self.assertEqual(settings["launchPreferences"]["contextTokens"], 16384)
        self.assertEqual(settings["launchPreferences"]["maxTokens"], 1024)
        self.assertEqual(settings["launchPreferences"]["cacheStrategy"], "native")
        self.assertIs(settings["launchPreferences"]["speculativeDecoding"], True)
        self.assertEqual(settings["launchPreferences"]["treeBudget"], 12)
        self.assertEqual(settings["modelDirectories"][0]["label"], "AI Models")

    def test_only_a_model_folder_change_rescans_the_library(self):
        state = self.client.app.state.chaosengine
        state._library_provider = None
        calls: list[bool] = []
        original = state._library

        def counting(*, force: bool = False):
            calls.append(force)
            return []

        state._library = counting  # type: ignore[method-assign]
        try:
            self.client.patch("/api/settings", json={"strongControlBorders": True})
            self.assertEqual(calls, [False])
            calls.clear()
            self.client.patch("/api/settings", json={"modelDirectories": [
                {"label": "Other", "path": "~/OtherModels", "enabled": True, "source": "user"}]})
            self.assertEqual(calls, [True])
        finally:
            state._library = original  # type: ignore[method-assign]

    def test_settings_record_terms_acceptance_with_a_server_time(self):
        first = self.client.get("/api/settings").json()["settings"]
        self.assertEqual((first["termsAcceptedVersion"], first["termsAcceptedAt"]), (0, ""))
        response = self.client.patch("/api/settings", json={"termsAcceptedVersion": 1})
        self.assertEqual(response.status_code, 200)
        settings = response.json()["settings"]
        self.assertEqual(settings["termsAcceptedVersion"], 1)
        self.assertRegex(settings["termsAcceptedAt"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        # An unrelated update keeps the acceptance; a bad version is refused.
        kept = self.client.patch("/api/settings", json={"preferredServerPort": 8898}).json()["settings"]
        self.assertEqual(kept["termsAcceptedVersion"], 1)
        self.assertEqual(self.client.patch("/api/settings", json={"termsAcceptedVersion": 0}).status_code, 422)

    def test_settings_persist_locale_and_clock_format(self):
        # FU-042 / D-69: the Settings → Language pick must round-trip through
        # the backend, or it is lost on the next cold start.
        first = self.client.get("/api/settings").json()["settings"]
        self.assertEqual((first["locale"], first["clockFormat"]), ("system", "system"))
        response = self.client.patch("/api/settings", json={"locale": "tlh", "clockFormat": "24h"})
        self.assertEqual(response.status_code, 200)
        settings = response.json()["settings"]
        self.assertEqual((settings["locale"], settings["clockFormat"]), ("tlh", "24h"))
        # An unrelated update keeps both; a bad clock value is ignored, an empty locale resets.
        kept = self.client.patch("/api/settings", json={"preferredServerPort": 8898}).json()["settings"]
        self.assertEqual((kept["locale"], kept["clockFormat"]), ("tlh", "24h"))
        reset = self.client.patch("/api/settings", json={"locale": "  ", "clockFormat": "13h"}).json()["settings"]
        self.assertEqual((reset["locale"], reset["clockFormat"]), ("system", "24h"))

    def test_settings_change_of_remote_provider_base_requires_new_key(self):
        seeded = self.client.patch(
            "/api/settings",
            json={
                "remoteProviders": [
                    {
                        "id": "remote-1",
                        "label": "Primary",
                        "apiBase": "https://api.openai.com/v1",
                        "apiKey": "sk-test-secret",
                        "model": "gpt-4o-mini",
                    }
                ]
            },
        )
        self.assertEqual(seeded.status_code, 200)

        changed = self.client.patch(
            "/api/settings",
            json={
                "remoteProviders": [
                    {
                        "id": "remote-1",
                        "label": "Primary",
                        "apiBase": "https://attacker.example/v1",
                        "apiKey": "",
                        "model": "gpt-4o-mini",
                    }
                ]
            },
        )
        self.assertEqual(changed.status_code, 400)
        self.assertIn("Re-enter the API key", changed.json()["detail"])

    def test_explicit_gguf_path_wins_over_hf_cache_library_entry(self):
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=lambda: [
                {
                    "name": "ggml-org/test-model-stories260K",
                    "path": "/tmp/hf-cache-dir",
                    "format": "HF cache",
                    "sizeGb": 0.1,
                    "lastModified": "2026-04-05 12:00",
                    "actions": ["Run Chat"],
                }
            ],
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )

        runtime_target, resolved_backend = state._resolve_model_target(
            model_ref="ggml-org/test-model-stories260K",
            path="/tmp/test-model.gguf",
            backend="auto",
        )

        self.assertEqual(runtime_target, "/tmp/test-model.gguf")
        self.assertEqual(resolved_backend, "llama.cpp")

    def test_local_model_directory_wins_over_catalog_repo_id(self):
        """A catalogued model already on disk must load from its directory;
        the repo id would make the MLX worker download it again."""
        model_dir = Path(self.tempdir.name) / "AI_Models" / "prism-ml" / "Ternary-Bonsai-27B-mlx-2bit"
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=lambda: [],
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )

        runtime_target, _ = state._resolve_model_target(
            model_ref="prism-ml/Ternary-Bonsai-27B-mlx-2bit",
            path=str(model_dir),
            backend="mlx",
        )
        self.assertEqual(runtime_target, str(model_dir))

        # Without a usable directory the catalog repo id is still the target.
        runtime_target, _ = state._resolve_model_target(
            model_ref="prism-ml/Ternary-Bonsai-27B-mlx-2bit",
            path=str(model_dir / "missing"),
            backend="mlx",
        )
        self.assertEqual(runtime_target, "prism-ml/Ternary-Bonsai-27B-mlx-2bit")

        # Named without a path (an API client), but in the library: its folder, not the repo id.
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=lambda: [{
                "name": "prism-ml/Ternary-Bonsai-27B-mlx-2bit", "path": str(model_dir), "format": "MLX",
                "sourceKind": "Directory", "sizeGb": 7.0, "actions": ["Run Chat"],
            }],
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )
        runtime_target, _ = state._resolve_model_target(
            model_ref="prism-ml/Ternary-Bonsai-27B-mlx-2bit", path=None, backend="mlx",
        )
        self.assertEqual(runtime_target, str(model_dir))

    def test_downloaded_catalog_gguf_loads_from_its_cache_folder(self):
        """A catalog launch without a path still uses the downloaded GGUF, so
        the pinned quant and a drafter sidecar next to it are found."""
        repo_dir = "/cache/models--meta-models--Muse-Glimmer-30B-GGUF"
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=lambda: [{
                "name": "meta-models/Muse-Glimmer-30B-GGUF", "path": repo_dir, "format": "GGUF",
                "sourceKind": "HF cache", "sizeGb": 19.8, "actions": ["Run Chat"],
            }],
            settings_path=self.settings_path,
            benchmarks_path=self.benchmarks_path,
            chat_sessions_path=self.chat_sessions_path,
        )

        runtime_target, backend = state._resolve_model_target(
            model_ref="meta-models/Muse-Glimmer-30B-GGUF", path=None, backend="auto",
        )
        self.assertEqual(runtime_target, repo_dir)
        self.assertEqual(backend, "llama.cpp")

    def test_recursive_discovery_finds_nested_model_directories(self):
        models_root = Path(self.tempdir.name) / "AI_Models"
        nested_model = models_root / "publisher" / "family" / "variant"
        nested_model.mkdir(parents=True)
        (nested_model / "config.json").write_text("{}", encoding="utf-8")
        (nested_model / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
        (nested_model / "model-00001-of-00001.safetensors").write_bytes(b"x" * 4096)

        library = _discover_local_models(
            [
                {
                    "label": "AI Models",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], "variant")
        self.assertGreater(library[0]["sizeGb"], 0)

    def test_discovery_classifies_sharded_mlx_directory_as_mlx(self):
        models_root = Path(self.tempdir.name) / "AI_Models"
        mlx_dir = models_root / "mlx-community" / "Qwen3.5-9B-MLX-4bit"
        mlx_dir.mkdir(parents=True)
        (mlx_dir / "config.json").write_text(
            '{"quantization":{"bits":4,"group_size":64,"mode":"affine"},"dtype":"bfloat16"}',
            encoding="utf-8",
        )
        (mlx_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        (mlx_dir / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
        (mlx_dir / "model-00001-of-00002.safetensors").write_bytes(b"x" * 4096)
        (mlx_dir / "model-00002-of-00002.safetensors").write_bytes(b"y" * 4096)

        library = _discover_local_models(
            [
                {
                    "label": "AI Models",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], mlx_dir.name)
        self.assertEqual(library[0]["format"], "MLX")
        self.assertEqual(library[0]["quantization"], "4-bit")
        self.assertEqual(library[0]["backend"], "mlx")
        self.assertEqual(library[0]["sourceKind"], "Directory")
        self.assertFalse(library[0]["broken"])

    def test_discovery_classifies_hf_cache_mlx_repo_by_storage_format(self):
        models_root = Path(self.tempdir.name) / "HF"
        hf_repo = models_root / "models--mlx-community--Qwen3.5-9B-4bit" / "snapshots" / "1234"
        hf_repo.mkdir(parents=True)
        (hf_repo / "config.json").write_text(
            '{"quantization":{"bits":4,"group_size":64,"mode":"affine"},"dtype":"bfloat16"}',
            encoding="utf-8",
        )
        (hf_repo / "tokenizer.json").write_text("{}", encoding="utf-8")
        (hf_repo / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
        (hf_repo / "model-00001-of-00002.safetensors").write_bytes(b"x" * 4096)
        (hf_repo / "model-00002-of-00002.safetensors").write_bytes(b"y" * 4096)

        library = _discover_local_models(
            [
                {
                    "label": "HF",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], "mlx-community/Qwen3.5-9B-4bit")
        self.assertEqual(library[0]["format"], "MLX")
        self.assertEqual(library[0]["quantization"], "4-bit")
        self.assertEqual(library[0]["backend"], "mlx")
        self.assertEqual(library[0]["sourceKind"], "HF cache")
        self.assertFalse(library[0]["broken"])

    def test_discovery_classifies_ltx2_hf_cache_as_video(self):
        models_root = Path(self.tempdir.name) / "HF"
        hf_repo = models_root / "models--prince-canuma--LTX-2.3-dev" / "snapshots" / "1234"
        hf_repo.mkdir(parents=True)
        (hf_repo / "config.json").write_text("{}", encoding="utf-8")
        (hf_repo / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
        (hf_repo / "model-00001-of-00001.safetensors").write_bytes(b"x" * 4096)

        library = _discover_local_models(
            [
                {
                    "label": "HF",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], "prince-canuma/LTX-2.3-dev")
        self.assertEqual(library[0]["modelType"], "video")

    def test_discovery_classifies_sana_hf_cache_as_image(self):
        models_root = Path(self.tempdir.name) / "HF"
        hf_repo = models_root / "models--Efficient-Large-Model--Sana_Sprint_1.6B_1024px_diffusers" / "snapshots" / "1234"
        hf_repo.mkdir(parents=True)
        (hf_repo / "config.json").write_text("{}", encoding="utf-8")
        (hf_repo / "model_index.json").write_text("{}", encoding="utf-8")
        (hf_repo / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
        (hf_repo / "model-00001-of-00001.safetensors").write_bytes(b"x" * 4096)

        library = _discover_local_models(
            [
                {
                    "label": "HF",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers")
        self.assertEqual(library[0]["modelType"], "image")

    def test_discovery_marks_nvfp4_modelopt_repo_as_unsupported_for_mlx(self):
        models_root = Path(self.tempdir.name) / "HF"
        hf_repo = models_root / "models--LilaRest--gemma-4-31B-it-NVFP4-turbo" / "snapshots" / "1234"
        hf_repo.mkdir(parents=True)
        (hf_repo / "config.json").write_text(
            '{"quantization_config":{"bits":4,"quant_algo":"NVFP4","quant_method":"modelopt"},"torch_dtype":"bfloat16"}',
            encoding="utf-8",
        )
        (hf_repo / "tokenizer.json").write_text("{}", encoding="utf-8")
        (hf_repo / "model-00001-of-00001.safetensors").write_bytes(b"x" * 4096)

        library = _discover_local_models(
            [
                {
                    "label": "HF",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], "LilaRest/gemma-4-31B-it-NVFP4-turbo")
        self.assertEqual(library[0]["format"], "Transformers")
        self.assertEqual(library[0]["quantization"], "NVFP4")
        self.assertEqual(library[0]["backend"], "mlx")
        self.assertEqual(library[0]["sourceKind"], "HF cache")
        self.assertTrue(library[0]["broken"])
        self.assertIn("NVFP4", library[0]["brokenReason"])
        self.assertIn("not supported by the MLX runtime", library[0]["brokenReason"])

    def test_discovery_marks_partial_hf_sharded_snapshot_as_broken(self):
        models_root = Path(self.tempdir.name) / "HF"
        hf_repo = models_root / "models--Qwen--Qwen3.6-35B-A3B"
        snapshot = hf_repo / "snapshots" / "1234"
        blobs = hf_repo / "blobs"
        snapshot.mkdir(parents=True)
        blobs.mkdir(parents=True)
        (snapshot / "config.json").write_text("{}", encoding="utf-8")
        (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
        for index in range(1, 8):
            (snapshot / f"model-{index:05d}-of-00026.safetensors").write_bytes(b"x" * 4096)
        (blobs / "partial-shard.incomplete").write_bytes(b"x" * 1024)

        library = _discover_local_models(
            [
                {
                    "label": "HF",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], "Qwen/Qwen3.6-35B-A3B")
        self.assertEqual(library[0]["format"], "Transformers")
        self.assertEqual(library[0]["sourceKind"], "HF cache")
        self.assertTrue(library[0]["broken"])
        self.assertIn("incomplete", library[0]["brokenReason"].lower())

    def test_discovery_marks_partial_local_gguf_directory_as_broken(self):
        models_root = Path(self.tempdir.name) / "AI_Models"
        gguf_dir = models_root / "unsloth" / "Qwen3.6-35B-A3B-GGUF"
        gguf_dir.mkdir(parents=True)
        (gguf_dir / "mmproj-F32.gguf").write_bytes(b"x" * 4096)
        (gguf_dir / "downloading_Qwen3.6-35B-A3B-UD-Q4_K_S.gguf.part").write_bytes(b"y" * 4096)

        library = _discover_local_models(
            [
                {
                    "label": "AI Models",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], "Qwen3.6-35B-A3B-GGUF")
        self.assertEqual(library[0]["format"], "GGUF")
        self.assertEqual(library[0]["sourceKind"], "Directory")
        self.assertTrue(library[0]["broken"])
        self.assertIn("still downloading", library[0]["brokenReason"])

    def test_resolve_gguf_path_ignores_mmproj_only_directory(self):
        gguf_dir = Path(self.tempdir.name) / "Qwen3.6-35B-A3B-GGUF"
        gguf_dir.mkdir(parents=True)
        (gguf_dir / "mmproj-F32.gguf").write_bytes(b"x" * 4096)
        (gguf_dir / "downloading_Qwen3.6-35B-A3B-UD-Q4_K_S.gguf.part").write_bytes(b"y" * 4096)

        self.assertIsNone(_resolve_gguf_path(str(gguf_dir), None))
        self.assertIsNone(_resolve_gguf_path(str(gguf_dir / "mmproj-F32.gguf"), None))

    def test_discovery_prefers_gguf_for_config_plus_gguf_directory(self):
        models_root = Path(self.tempdir.name) / "AI_Models"
        gguf_dir = models_root / "Jackrong" / "Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF"
        gguf_dir.mkdir(parents=True)
        (gguf_dir / "config.json").write_text("{}", encoding="utf-8")
        (gguf_dir / "Qwen3.5-27B.Q4_K_M.gguf").write_bytes(b"GGUF" + b"x" * 4096)
        (gguf_dir / "mmproj-BF16.gguf").write_bytes(b"y" * 2048)

        library = _discover_local_models(
            [
                {
                    "label": "AI Models",
                    "path": str(models_root),
                    "enabled": True,
                    "source": "user",
                }
            ]
        )

        self.assertEqual(len(library), 1)
        self.assertEqual(library[0]["name"], gguf_dir.name)
        self.assertEqual(library[0]["format"], "GGUF")
        self.assertEqual(library[0]["quantization"], "Q4_K_M")
        self.assertEqual(library[0]["backend"], "llama.cpp")
        self.assertEqual(library[0]["sourceKind"], "Directory")
        self.assertFalse(library[0]["broken"])
        self.assertIsNone(library[0]["brokenReason"])

    def test_model_load_rejects_broken_library_entry(self):
        target = Path(self.tempdir.name) / "broken-model"
        target.mkdir(parents=True)

        self.client.app.state.chaosengine._library_provider = lambda: [
            {
                "name": "LilaRest/gemma-4-31B-it-NVFP4-turbo",
                "path": str(target),
                "format": "Transformers",
                "sourceKind": "Directory",
                "quantization": "NVFP4",
                "backend": "mlx",
                "sizeGb": 1.0,
                "lastModified": "2026-04-13 12:00",
                "actions": ["Run Chat"],
                "broken": True,
                "brokenReason": "This model uses NVFP4 quantisation (via modelopt), which is not supported by the MLX runtime.",
            }
        ]

        # No ``path`` in the request body — the load resolves purely
        # through the library lookup, so the broken-entry guard must
        # fire. Bug 2's path-trust escape hatch only applies when the
        # caller supplies a path that exists on disk.
        response = self.client.post(
            "/api/models/load",
            json={
                "modelRef": "LilaRest/gemma-4-31B-it-NVFP4-turbo",
                "modelName": "Gemma 4 31B NVFP4",
                "source": "library",
                "backend": "auto",
                "cacheBits": 0,
                "fp16Layers": 0,
            },
        )

        self.assertEqual(response.status_code, 500)
        # FU-042: ``localized_detail`` envelope wraps the error message.
        detail = response.json()["detail"]
        detail_text = detail["message"] if isinstance(detail, dict) else detail
        self.assertIn("Cannot load", detail_text)
        self.assertIn("NVFP4", detail_text)

    def test_model_load_trusts_explicit_path_when_broken_entry_exists(self):
        # Bug 2: a broken library entry should NOT block a load when the
        # caller passed an explicit ``path`` that exists on disk. The
        # broken entry typically refers to a stale HF-cache stub left
        # behind by a failed download; the user is pointing at the real
        # weights under a different ``modelDirectories`` root.
        stale = Path(self.tempdir.name) / "hf-cache" / "models--owner--name"
        stale.mkdir(parents=True)
        real = Path(self.tempdir.name) / "AI_Models" / "owner" / "name"
        real.mkdir(parents=True)

        self.client.app.state.chaosengine._library_provider = lambda: [
            {
                "name": "owner/name",
                "path": str(stale),
                "format": "Transformers",
                "sourceKind": "HF cache",
                "quantization": None,
                "backend": "mlx",
                "sizeGb": 0.01,
                "lastModified": "2026-05-14 16:33",
                "actions": ["Run Chat"],
                "broken": True,
                "brokenReason": "No .gguf, .safetensors, or pytorch weights found in HF cache entry",
            }
        ]

        response = self.client.post(
            "/api/models/load",
            json={
                "modelRef": "owner/name",
                "modelName": "Owner Name",
                "path": str(real),
                "source": "library",
                "backend": "mock",
                "cacheBits": 0,
                "fp16Layers": 0,
            },
        )

        self.assertEqual(response.status_code, 200, msg=response.text)

    def test_model_load_rechecks_a_broken_verdict_from_a_scan_mid_download(self):
        # The library scan ran while shard 2 was still downloading; it has
        # finished since, so the load must not be refused on the old verdict.
        repo = Path(self.tempdir.name) / "hf-cache" / "models--owner--sharded"
        snap = repo / "snapshots" / "abc"
        snap.mkdir(parents=True)
        for index in (1, 2):
            (snap / f"model-0000{index}-of-00002.safetensors").write_bytes(b"x")

        self.client.app.state.chaosengine._library_provider = lambda: [
            {
                "name": "owner/sharded",
                "path": str(repo),
                "format": "MLX",
                "sourceKind": "HF cache",
                "backend": "mlx",
                "sizeGb": 0.01,
                "actions": ["Run Chat"],
                "broken": True,
                "brokenReason": "Incomplete sharded safetensors checkpoint: found 1 of 2 shard files.",
            }
        ]

        response = self.client.post(
            "/api/models/load",
            json={
                "modelRef": "owner/sharded",
                "modelName": "Owner Sharded",
                "source": "library",
                "backend": "mock",
                "cacheBits": 0,
                "fp16Layers": 0,
            },
        )

        self.assertEqual(response.status_code, 200, msg=response.text)

    def test_model_load_still_rejects_broken_entry_when_path_does_not_exist(self):
        # Bug 2 negative: the path-trust escape hatch must require the
        # supplied path actually exist on disk. A request that points at
        # a non-existent path with a broken library match should still
        # fall through to the rejection.
        stale = Path(self.tempdir.name) / "hf-cache" / "models--owner--name"
        stale.mkdir(parents=True)
        missing_path = str(Path(self.tempdir.name) / "does" / "not" / "exist")

        self.client.app.state.chaosengine._library_provider = lambda: [
            {
                "name": "owner/name",
                "path": str(stale),
                "format": "Transformers",
                "sourceKind": "HF cache",
                "quantization": None,
                "backend": "mlx",
                "sizeGb": 0.01,
                "lastModified": "2026-05-14 16:33",
                "actions": ["Run Chat"],
                "broken": True,
                "brokenReason": "No .gguf, .safetensors, or pytorch weights found in HF cache entry",
            }
        ]

        response = self.client.post(
            "/api/models/load",
            json={
                "modelRef": "owner/name",
                "modelName": "Owner Name",
                "path": missing_path,
                "source": "library",
                "backend": "mock",
                "cacheBits": 0,
                "fp16Layers": 0,
            },
        )

        self.assertEqual(response.status_code, 500)
        detail = response.json()["detail"]
        detail_text = detail["message"] if isinstance(detail, dict) else detail
        self.assertIn("Cannot load", detail_text)

    def test_reveal_model_path_endpoint_returns_resolved_path(self):
        target = Path(self.tempdir.name) / "example.gguf"
        target.write_bytes(b"model")

        with mock.patch("backend_service.helpers.discovery.subprocess.Popen") as popen:
            response = self.client.post("/api/models/reveal", json={"path": str(target)})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["revealed"], str(target.resolve()))
        popen.assert_called()

    def test_open_file_endpoint_opens_only_media_inside_the_apps_folders(self):
        data_dir = Path(self.tempdir.name)
        picture = data_dir / "images" / "out.png"
        picture.parent.mkdir(parents=True)
        picture.write_bytes(b"png")
        script = data_dir / "images" / "run.sh"
        script.write_text("echo hi")
        outside = Path(tempfile.mkdtemp()) / "other.png"
        outside.write_bytes(b"png")
        self.addCleanup(lambda: shutil.rmtree(outside.parent, ignore_errors=True))
        state = self.client.app.state.chaosengine
        with mock.patch.dict(state.settings, {"dataDirectory": str(data_dir)}), \
             mock.patch("backend_service.routes.html_challenges._helpers._open_default_app") as opener:
            ok = self.client.post("/api/files/open", json={"path": str(picture)})
            no_script = self.client.post("/api/files/open", json={"path": str(script)})
            no_outside = self.client.post("/api/files/open", json={"path": str(outside)})
            missing = self.client.post("/api/files/open", json={"path": str(data_dir / "gone.png")})
        self.assertEqual(ok.status_code, 200)
        opener.assert_called_once_with(picture.resolve())
        self.assertEqual((no_script.status_code, no_outside.status_code, missing.status_code), (400, 400, 404))

    def test_data_directory_takes_a_drive_letter_path_on_windows_and_refuses_a_relative_one(self):
        target = Path(tempfile.mkdtemp()) / "moved"
        self.addCleanup(lambda: shutil.rmtree(target.parent, ignore_errors=True))
        relative = self.client.patch("/api/settings", json={"dataDirectory": "relative/data"})
        self.assertEqual(relative.status_code, 400)
        with mock.patch("backend_service.state.settings_state._migrate_data_directory",
                        return_value={"copied": []}) as migrate, \
             mock.patch("backend_service.state.settings_state._save_data_location") as pointer:
            response = self.client.patch("/api/settings", json={"dataDirectory": str(target)})
        # A temp folder is ``C:\...`` on Windows, ``/...`` elsewhere: both are taken.
        self.assertEqual(response.status_code, 200, response.text)
        migrate.assert_called_once()
        pointer.assert_called_once_with(target.resolve())

    def test_cancel_chat_endpoint_sets_flag_and_reports_active(self):
        create_response = self.client.post("/api/chat/sessions", json={"title": "Cancel test"})
        self.assertEqual(create_response.status_code, 200)
        session = create_response.json()["session"]
        session_id = session["id"]

        # Endpoint flips the in-memory flag and reports session was active
        cancel_response = self.client.post(f"/api/chat/generate/{session_id}/cancel")
        self.assertEqual(cancel_response.status_code, 200)
        payload = cancel_response.json()
        self.assertEqual(payload["sessionId"], session_id)
        self.assertTrue(payload["cancelled"])
        self.assertTrue(payload["wasActive"])

        # State exposes the flag for the streaming loop to read
        state = self.client.app.state.chaosengine
        self.assertTrue(state.is_chat_cancel_requested(session_id))
        state.clear_chat_cancel(session_id)
        self.assertFalse(state.is_chat_cancel_requested(session_id))

    def test_cancel_chat_endpoint_for_unknown_session_still_records_flag(self):
        cancel_response = self.client.post("/api/chat/generate/no-such-session/cancel")
        self.assertEqual(cancel_response.status_code, 200)
        payload = cancel_response.json()
        self.assertEqual(payload["sessionId"], "no-such-session")
        self.assertTrue(payload["cancelled"])
        self.assertFalse(payload["wasActive"])


class VideoRepoAllowPatternsTests(unittest.TestCase):
    """``_video_repo_allow_patterns`` scopes video downloads to the diffusers
    layout. Without this guard ``snapshot_download`` pulls every historical
    checkpoint sibling in repos like Lightricks/LTX-Video — turning a 2 GB
    pipeline into a 200+ GB download.
    """

    def test_returns_none_for_non_video_repos(self):
        from backend_service.helpers.video import _video_repo_allow_patterns

        self.assertIsNone(_video_repo_allow_patterns("meta-llama/Llama-2-7b-hf"))
        self.assertIsNone(_video_repo_allow_patterns("stabilityai/stable-diffusion-xl-base-1.0"))
        self.assertIsNone(_video_repo_allow_patterns(""))

    def test_returns_diffusers_layout_for_known_video_repo(self):
        from backend_service.helpers.video import _video_repo_allow_patterns

        patterns = _video_repo_allow_patterns("Lightricks/LTX-Video")
        self.assertIsNotNone(patterns)
        assert patterns is not None  # for the type-checker
        # These folders are the core of every diffusers video pipeline we
        # ship. If any of them disappears the download will start and then
        # fail to load — so they're worth asserting on explicitly.
        self.assertIn("model_index.json", patterns)
        self.assertIn("transformer/**", patterns)
        self.assertIn("vae/**", patterns)
        self.assertIn("text_encoder/**", patterns)
        self.assertIn("scheduler/**", patterns)
        self.assertIn("tokenizer/**", patterns)

    def test_gguf_base_download_omits_full_transformer_weights(self):
        from backend_service.helpers.video import _video_gguf_base_allow_patterns

        patterns = _video_gguf_base_allow_patterns()
        self.assertIn("model_index.json", patterns)
        self.assertIn("transformer/config.json", patterns)
        self.assertIn("transformer_2/config.json", patterns)
        self.assertIn("text_encoder/**", patterns)
        self.assertIn("vae/**", patterns)
        self.assertNotIn("transformer/**", patterns)
        self.assertNotIn("transformer_2/**", patterns)

    def test_returns_mlx_layout_for_ltx2_repo(self):
        from backend_service.helpers.video import _video_repo_allow_patterns

        patterns = _video_repo_allow_patterns("prince-canuma/LTX-2-distilled")
        self.assertIsNotNone(patterns)
        assert patterns is not None
        self.assertIn("transformer/**", patterns)
        self.assertIn("vae/**", patterns)
        self.assertIn("text_encoder/**", patterns)
        self.assertIn("tokenizer/**", patterns)
        self.assertIn("text_projections/**", patterns)
        self.assertIn("audio_vae/**", patterns)
        self.assertIn("vocoder/**", patterns)
        self.assertIn("*spatial-upscaler*.safetensors", patterns)
        self.assertNotIn("model_index.json", patterns)

    def test_returns_fresh_list_each_call(self):
        """Callers get their own copy so mutating the list doesn't leak
        back into the module-level constant."""
        from backend_service.helpers.video import _video_repo_allow_patterns

        first = _video_repo_allow_patterns("Lightricks/LTX-Video")
        second = _video_repo_allow_patterns("Lightricks/LTX-Video")
        self.assertEqual(first, second)
        assert first is not None  # for the type-checker
        first.append("leak-check")
        again = _video_repo_allow_patterns("Lightricks/LTX-Video")
        assert again is not None
        self.assertNotIn("leak-check", again)


if __name__ == "__main__":
    unittest.main()


class UnloadDoesNotFreezeTheBackendTests(unittest.TestCase):
    def test_a_held_state_lock_leaves_other_requests_answering(self):
        import asyncio
        import threading

        import httpx

        with tempfile.TemporaryDirectory() as tmp:
            state = ChaosEngineState(
                system_snapshot_provider=fake_system_snapshot,
                library_provider=fake_library,
                settings_path=Path(tmp) / "settings.json",
                benchmarks_path=Path(tmp) / "benchmark-history.json",
                chat_sessions_path=Path(tmp) / "chat-sessions.json",
            )
            state.runtime = FakeRuntime()
            app = create_app(state=state, api_token=TEST_API_TOKEN)
            headers = {"Authorization": f"Bearer {TEST_API_TOKEN}"}
            release = threading.Event()
            held = threading.Event()

            def hold() -> None:
                with state._lock:
                    held.set()
                    release.wait(4)

            thread = threading.Thread(target=hold)
            thread.start()
            held.wait(5)

            async def run() -> int:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1", headers=headers) as client:
                    started = time.monotonic()
                    unload = asyncio.create_task(client.post("/api/models/unload", json={}))
                    await asyncio.sleep(0.2)
                    health = await client.get("/api/health")
                    self.assertLess(time.monotonic() - started, 2.0)
                    release.set()
                    await unload
                    return health.status_code

            try:
                self.assertEqual(asyncio.run(run()), 200)
            finally:
                release.set()
                thread.join()
