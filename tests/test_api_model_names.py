"""Which model answers, by the name a client gives, and which name it hears back (AA-03, AA-15)."""

from __future__ import annotations

import json
import unittest
from unittest import mock

from backend_service.inference import RuntimeController
from tests.test_chat_turn_ends import _Base


def _named(ref, name, target, path):
    model = mock.Mock(ref=ref, runtimeTarget=target, path=path)
    model.name = name  # a Mock takes ``name`` for itself
    return model


class NamesWithoutRegardToCaseTests(unittest.TestCase):
    def setUp(self):
        self.runtime = RuntimeController()
        self.active, self.warm = mock.Mock(), mock.Mock()
        self.runtime.engine, self.runtime.loaded_model = self.active, _named("acme/Beta-8B", "Beta", None, None)
        self.runtime._warm_pool = {"key": (self.warm, _named("acme/Gamma-VL-GGUF", "Gamma VL", "/models/Gamma.gguf", None))}
        patch = mock.patch.object(self.runtime, "prune_stale_backend_children")
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_named_model_answers(self):
        for engine, names in ((self.warm, ("acme/Gamma-VL-GGUF", "acme/gamma-vl-gguf", "GAMMA VL", "/MODELS/gamma.gguf",
                                           "acme/gamma-vl-gguf:latest")),
                              (self.active, ("acme/beta-8b", "BETA", "acme/Beta-8B:latest", "", None, "acme/other"))):
            for name in names:
                with self.subTest(name):
                    self.assertIs(self.runtime.get_engine_for_request(name)[0], engine)

    def test_a_warm_model_is_unloaded_by_its_name(self):
        self.assertFalse(self.runtime.unload_warm_model_by_ref("acme/beta-8b"))
        self.assertTrue(self.runtime.unload_warm_model_by_ref("ACME/gamma-vl-gguf"))
        self.warm.unload_model.assert_called_once()


class NamesInAnswersTests(_Base):
    def test_the_native_stream_names_the_model_that_answers(self):
        """It repeated the name asked for, whichever model answered."""
        self.runtime.words = 1
        self.state._library_provider = lambda: [{"name": "acme/other", "path": "/tmp/other"}]
        loaded = self.runtime.loaded_model
        self.runtime.get_engine_for_request = lambda _name: (None, loaded)
        for path, body in (("/api/chat", {"messages": [{"role": "user", "content": "hi"}]}), ("/api/generate", {"prompt": "hi"})):
            for name in ("acme/other", None):
                with self.subTest(path=path, name=name):
                    lines = self.client.post(path, json={**body, "model": name}).text.splitlines()
                    self.assertEqual({json.loads(line)["model"] for line in lines}, {loaded.ref})
                    whole = self.client.post(path, json={**body, "model": name, "stream": False}).json()
                    self.assertEqual(whole["model"], loaded.ref)

    def test_the_list_names_the_loaded_model_once_and_no_path(self):
        loaded = self.runtime.loaded_model
        for ref, name, target, shown in (
            ("google/gemma-4-E4B-it", "Gemma", "/Users/ada/models/gemma-4", "google/gemma-4-E4B-it"),
            ("google/gemma-4-E4B-it", "Gemma", "google/gemma-4-E4B-it", "google/gemma-4-E4B-it"),
            ("/Users/ada/models/gemma-4.gguf", "gemma-4", "/Users/ada/models/gemma-4.gguf", "gemma-4"),
            ("C:\\models\\gemma-4.gguf", "gemma-4", None, "gemma-4"),
        ):
            with self.subTest(ref=ref, target=target):
                loaded.ref, loaded.name, loaded.runtimeTarget, loaded.path = ref, name, target, target
                self.assertEqual([model["id"] for model in self.client.get("/v1/models").json()["data"]], [shown])
                self.assertEqual([model["name"] for model in self.client.get("/api/tags").json()["models"]], [shown])
                for known in (shown, ref, target or ref):  # what the list showed before still works
                    self.assertEqual(self.client.post("/v1/chat/completions", json={
                        "model": known, "messages": [{"role": "user", "content": "hi"}]}).status_code, 200)
        self.runtime.loaded_model = None
        self.assertEqual(self.client.get("/v1/models").json()["data"], [])


if __name__ == "__main__":
    unittest.main()
