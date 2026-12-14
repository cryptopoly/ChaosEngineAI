"""A chat load never downloads, can be stopped, and gives its model to a chat made while it runs (B1459, B1461)."""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend_service.inference.controller import RuntimeController
from backend_service.inference.jsonrpc import JsonRpcProcess
from backend_service.mlx_worker_loader import resolve_local_snapshot
from backend_service.routes.models import router
from backend_service.state.sessions import default_session_model


class LocalSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.hub = Path(tmp.name) / "hub"
        env = mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.hub), "HUGGINGFACE_HUB_CACHE": str(self.hub)})
        env.start()
        self.addCleanup(env.stop)
        constant = mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(self.hub))
        constant.start()
        self.addCleanup(constant.stop)
        # Any request to the Hub fails the test.
        network = mock.patch("huggingface_hub.hf_api.HfApi.repo_info", side_effect=AssertionError("went online"))
        network.start()
        self.addCleanup(network.stop)

    def _repo(self, repo: str, *files: str) -> Path:
        folder = self.hub / f"models--{repo.replace('/', '--')}"
        (folder / "refs").mkdir(parents=True)
        (folder / "refs" / "main").write_text("abc123", encoding="utf-8")
        snapshot = folder / "snapshots" / "abc123"
        for name in files:
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
        return snapshot

    def test_a_downloaded_model_opens_from_the_cache(self) -> None:
        snapshot = self._repo("org/chat", "config.json", "model.safetensors")
        self.assertEqual(Path(resolve_local_snapshot("org/chat")).resolve(), snapshot.resolve())

    def test_a_local_folder_is_returned_as_it_is(self) -> None:
        self.assertEqual(resolve_local_snapshot(str(self.hub)), str(self.hub))

    def test_a_model_that_is_not_on_disk_is_refused(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Chat Models page"):
            resolve_local_snapshot("org/missing")

    def test_one_checkpoint_of_a_media_repo_is_not_a_chat_model(self) -> None:
        # What Image Studio keeps of Iris-3B: the other 36 GB must not be fetched for a chat load.
        self._repo("speridlabs/iris-3b", "config.yaml", "turbo/model.safetensors")
        with self.assertRaisesRegex(RuntimeError, "no complete chat model"):
            resolve_local_snapshot("speridlabs/iris-3b")

    def test_missing_shards_are_named(self) -> None:
        self._repo("org/half", "config.json", "model-00001-of-00002.safetensors")
        with self.assertRaisesRegex(RuntimeError, "1 of 2 shard files"):
            resolve_local_snapshot("org/half")


# Starts a load and never finishes it, like the worker that was stuck.
_STUCK_WORKER = textwrap.dedent(
    """
    import json, sys, time
    for line in sys.stdin:
        print(json.dumps({"ok": True, "progress": {"phase": "loading", "percent": 60}}), flush=True)
        time.sleep(600)
    """
)


class CancelLoadTests(unittest.TestCase):
    def setUp(self) -> None:
        from tests.test_inference import _review_capabilities

        with mock.patch("backend_service.inference.get_backend_capabilities", return_value=_review_capabilities()):
            self.controller = RuntimeController()
        app = FastAPI()
        app.include_router(router)
        app.state.chaosengine = SimpleNamespace(runtime=self.controller)
        self.client = TestClient(app)

    def test_nothing_to_cancel(self) -> None:
        answer = self.client.post("/api/models/load/cancel")
        self.assertEqual((answer.status_code, answer.json()), (200, {"cancelled": False}))

    def test_a_stuck_worker_is_ended_and_the_load_answers(self) -> None:
        from backend_service.inference.mlx_engine import MLXWorkerEngine
        from tests.test_inference import _review_capabilities

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "stuck.py"
        script.write_text(_STUCK_WORKER, encoding="utf-8")
        engine = MLXWorkerEngine(replace(_review_capabilities(), mlxUsable=True))
        engine.worker = JsonRpcProcess([sys.executable, str(script)], timeout=60)
        self.addCleanup(lambda: engine.worker.close(force=True))
        self.controller._select_engine = mock.Mock(return_value=engine)
        loading, outcome = threading.Event(), []

        def load() -> None:
            try:
                self.controller.load_model(
                    model_ref="m", model_name="m", source="library", backend="mlx", path=None, runtime_target="m",
                    cache_strategy="native", cache_bits=0, fp16_layers=0, fused_attention=False,
                    fit_model_in_memory=True, context_tokens=8192, progress_callback=lambda _p: loading.set(),
                )
            except RuntimeError as exc:
                outcome.append(str(exc))

        thread = threading.Thread(target=load, daemon=True)
        thread.start()
        self.assertTrue(loading.wait(20), outcome)
        started = time.monotonic()
        self.assertEqual(self.client.post("/api/models/load/cancel").json(), {"cancelled": True})
        thread.join(15)
        self.assertEqual(outcome, ["Model load cancelled."])
        self.assertLess(time.monotonic() - started, 15)
        self.assertIsNone(self.controller.loaded_model)
        self.assertIsNone(engine.process_pid())


class ChatMadeDuringALoadTests(unittest.TestCase):
    def test_it_gets_the_model_that_is_loading(self) -> None:
        first_in_library = {"name": "org/first", "path": "/x", "modelType": "text", "backend": "mlx"}
        state = SimpleNamespace(
            _loading_state={"modelName": "Qwen4", "sessionModel": {"model": "Qwen4", "modelRef": "Qwen4-35B-A3B-GGUF"}},
            runtime=SimpleNamespace(loaded_model=None),
            _launch_preferences=lambda: {},
            _library=lambda: [first_in_library],
        )
        self.assertEqual(default_session_model(state)["modelRef"], "Qwen4-35B-A3B-GGUF")


if __name__ == "__main__":
    unittest.main()
