"""The Vision launch setting: a reload when it changes for a GGUF with a projector, nothing for one without, and
images refused (not dropped) for a model loaded with Vision off."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

from backend_service.models import GenerateRequest
from backend_service.state import ChaosEngineState
from backend_service.state.generation import _desired_vision, _refuse_images_without_vision
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot, make_test_client
from tests.test_chat_both_ways import PICTURE

MODEL = {"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma", "source": "catalog", "backend": "mock"}


class VisionReloadTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot,
            library_provider=fake_library,
            settings_path=root / "settings.json",
            benchmarks_path=root / "benchmark-history.json",
            chat_sessions_path=root / "chat-sessions.json",
        )
        state.runtime = FakeRuntime()
        self.runtime = state.runtime
        self.client = make_test_client(state)
        patch = mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(64.0, 10.0))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tempdir.cleanup)

    def _load(self, **extra):
        response = self.client.post("/api/models/load", json={**MODEL, **extra})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_vision_change_reloads_a_model_with_a_projector(self):
        self._load()
        self.runtime.loaded_model.visionAvailable = True
        loads = len(self.runtime.load_requests)
        self._load()  # same setting: no reload
        self.assertEqual(len(self.runtime.load_requests), loads)
        self._load(vision=True)
        self.assertEqual(len(self.runtime.load_requests), loads + 1)
        self.assertTrue(self.runtime.loaded_model.vision)

    def test_vision_change_does_not_reload_a_model_without_a_projector(self):
        self._load()
        loads = len(self.runtime.load_requests)
        self._load(vision=True)
        self.assertEqual(len(self.runtime.load_requests), loads)

    def test_images_for_a_model_loaded_with_vision_off_are_refused(self):
        self._load()
        self.runtime.loaded_model.visionAvailable = True
        response = self.client.post("/api/chat/generate", json={"prompt": "What is this?", "images": [PICTURE], "maxTokens": 8})
        self.assertEqual(response.status_code, 409)
        self.assertIn("Vision on", response.json()["detail"])

    def test_the_saved_launch_preference_defaults_vision_off(self):
        body = self.client.get("/api/settings").json()
        prefs = body.get("settings", body)["launchPreferences"]
        self.assertIs(prefs["vision"], False)
        self.assertEqual(prefs["contextTokens"], 32768)


class VisionHelperTests(unittest.TestCase):
    def _state(self, loaded):
        return SimpleNamespace(runtime=SimpleNamespace(loaded_model=loaded))

    def test_desired_vision_prefers_the_request_then_the_loaded_model_then_the_saved_setting(self):
        loaded = SimpleNamespace(visionAvailable=True, vision=True)
        self.assertFalse(_desired_vision(self._state(loaded), GenerateRequest(prompt="x", vision=False), {"vision": True}))
        self.assertTrue(_desired_vision(self._state(loaded), GenerateRequest(prompt="x"), {"vision": False}))
        self.assertTrue(_desired_vision(self._state(None), GenerateRequest(prompt="x"), {"vision": True}))

    def test_images_pass_for_a_model_with_vision_on_or_without_a_projector(self):
        request = GenerateRequest(prompt="x", images=["aGk="])
        _refuse_images_without_vision(self._state(SimpleNamespace(visionAvailable=True, visionEnabled=True)), request)
        _refuse_images_without_vision(self._state(SimpleNamespace(visionAvailable=False, visionEnabled=False)), request)
        with self.assertRaises(HTTPException):
            _refuse_images_without_vision(self._state(SimpleNamespace(visionAvailable=True, visionEnabled=False)), request)


if __name__ == "__main__":
    unittest.main()


class MemoryCheckHostTests(VisionReloadTests):
    def test_memory_check_answers_with_the_vision_switch(self):
        # _chat_host also returns the projector flag for the speed lookup; the memory check must not pass it on.
        for vision in ("false", "true"):
            response = self.client.get(
                "/api/models/memory-check", params={"weights_gb": 4.0, "context_tokens": 32768, "vision": vision}
            )
            self.assertEqual(response.status_code, 200, response.text)
