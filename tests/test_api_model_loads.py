"""AA-17: a request over the API that needs a model takes its turn: it waits for a load that runs, whoever asked for it,
and never ends one. The controller is the real one, with a stand-in engine; "the newest load wins" stays its rule for
loads a person asks for.
"""

from __future__ import annotations

import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from backend_service.inference import RuntimeController
from backend_service.inference.base import BaseInferenceEngine, GenerationResult, LoadedModelInfo, StreamChunk
from tests.test_chat_turn_ends import WAIT, _Base

ALPHA, BETA, GAMMA = "acme/alpha-8b", "acme/beta-8b", "acme/gamma-8b"
# Time for a fault to show before the load is let go. No test passes because of it.
A_MOMENT = 0.5


class SlowEngine(BaseInferenceEngine):
    """Loads until it is let go or told to stop, and answers with the name of its model."""

    engine_name, engine_label = "llama.cpp", "stand-in"
    made: list["SlowEngine"] = []

    def __init__(self) -> None:
        self.started, self.go, self.info = threading.Event(), threading.Event(), None
        self.process = self.worker = None
        self.made.append(self)

    def load_model(self, *, model_ref, model_name, path, runtime_target, **_kwargs):
        self.ref = model_ref
        self.started.set()
        deadline = time.monotonic() + WAIT
        while not self.go.wait(0.01):
            if self.abort_event.is_set() or time.monotonic() > deadline:
                raise RuntimeError("the engine was ended")
        self.info = LoadedModelInfo(
            ref=model_ref, name=model_name, backend="llama.cpp", source="library", engine=self.engine_name,
            cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False, fitModelInMemory=True,
            contextTokens=8192, loadedAt="now", path=path, runtimeTarget=runtime_target)
        return self.info

    def unload_model(self):
        self.info = None

    def generate(self, **_kwargs):
        if self.info is None:
            raise RuntimeError("No model is loaded.")
        return GenerationResult(text=f"from {self.info.ref}", finishReason="stop", promptTokens=1, completionTokens=1,
                                totalTokens=2, tokS=1.0, responseSeconds=0.1)

    def stream_generate(self, **kwargs):
        yield StreamChunk(text=self.generate(**kwargs).text)
        yield StreamChunk(done=True, finish_reason="stop")


class ApiLoadTests(_Base):
    def setUp(self):
        super().setUp()
        folder = Path(self.tempdir.name)
        self.library = []
        for ref in (ALPHA, BETA, GAMMA):
            path = folder / f"{ref.split('/')[1]}.gguf"
            path.write_bytes(b"GGUF")
            self.library.append({"name": ref, "path": str(path), "format": "GGUF", "sizeGb": 0.1, "sourceKind": "file"})
        self.state._library_provider = lambda: self.library
        self.runtime = self.state.runtime = RuntimeController()
        SlowEngine.made = self.engines = []
        for patch in (mock.patch.object(self.runtime, "_select_engine", side_effect=lambda **_: SlowEngine()),
                      mock.patch.object(self.runtime, "refresh_capabilities"),
                      mock.patch.object(self.runtime, "_take_kept_answer"),
                      mock.patch.object(self.runtime, "prune_stale_backend_children"),
                      mock.patch.object(self.runtime, "_memory_budget_bytes", return_value=None)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(lambda: [engine.go.set() for engine in self.engines])

    def in_background(self, *call, **kwargs):
        answer = {}
        thread = threading.Thread(target=lambda: answer.update(got=self.client.request(*call, **kwargs)), daemon=True)
        thread.start()

        def wait():
            thread.join(WAIT)
            self.assertFalse(thread.is_alive(), f"{call} did not answer")
            return answer["got"]

        return wait

    def ask(self, model, **fields):
        """A request over the API, on its own thread; returned once it is counted."""
        before = self.state.active_requests
        answer = self.in_background("POST", "/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}], **({"model": model} if model else {}), **fields})
        self.wait_until(lambda: self.state.active_requests == before + 1, "the request to be counted")
        return answer

    def load(self, ref):
        """A load that a person starts on the page."""
        return self.in_background("POST", "/api/models/load", json={
            "modelRef": ref, "modelName": ref, "source": "library", "backend": "auto", "cacheStrategy": "native"})

    def loading(self, n=0):
        self.wait_until(lambda: len(self.engines) > n and self.engines[n].started.is_set(), f"load {n + 1} to start")
        return self.engines[n]

    def loaded(self, ref):
        before = len(self.engines)
        page = self.load(ref)
        self.loading(before).go.set()
        self.assertEqual(page().status_code, 200)

    def assertAnsweredBy(self, response, ref):
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual((response.json()["model"], response.json()["choices"][0]["message"]["content"]),
                         (ref, f"from {ref}"))

    def test_two_requests_for_two_models_do_not_end_each_others_load(self):
        first = self.ask(ALPHA)
        engine = self.loading()
        second = self.ask(BETA)
        time.sleep(A_MOMENT)
        engine.go.set()
        self.assertAnsweredBy(first(), ALPHA)
        self.assertAnsweredBy(second(), ALPHA)  # one model at a time; which one a name gets is decision D0316
        self.assertEqual([engine.ref for engine in self.engines], [ALPHA])
        self.assertEqual(self.state.active_requests, 0)

    def test_two_requests_at_the_same_moment_take_turns(self):
        """Both see that no model is loaded before either load is known to the app."""
        looked_up, both, before_the_load = self.state._resolve_canonical_repo, threading.Barrier(2), iter((1, 2))

        def together(**kwargs):
            if next(before_the_load, None):
                both.wait(WAIT)
            return looked_up(**kwargs)

        with mock.patch.object(self.state, "_resolve_canonical_repo", side_effect=together):
            answers = [self.ask(ALPHA), self.ask(BETA)]
            engine = self.loading()
            time.sleep(A_MOMENT)
            engine.go.set()
            for answer in answers:
                self.assertAnsweredBy(answer(), engine.ref)
        self.assertEqual(len(self.engines), 1)

    def test_a_load_refused_before_it_began_is_not_a_cancelled_one(self):
        """A broken file ahead in the queue told the next request that its load had been cancelled."""
        load, asked, refuse = self.state.load_model, threading.Event(), threading.Event()

        def refused_once(request):
            if request.modelRef == ALPHA:
                asked.set()
                refuse.wait(WAIT)
                raise RuntimeError("The file is broken.")
            return load(request)

        with mock.patch.object(self.state, "load_model", side_effect=refused_once):
            first = self.ask(ALPHA)
            self.assertTrue(asked.wait(WAIT))
            second = self.ask(BETA)
            time.sleep(A_MOMENT)
            refuse.set()
            self.assertEqual((first().status_code, first().json()["detail"]), (409, "The file is broken."))
            self.loading().go.set()
            self.assertAnsweredBy(second(), BETA)

    def test_a_load_that_a_person_started_is_waited_for(self):
        for name in (BETA, "current-model", None):
            for path, body in (("/v1/chat/completions", {}), ("/api/chat", {"stream": False})):
                with self.subTest(name=name, path=path):
                    self.runtime.unload_model()
                    self.engines.clear()
                    page = self.load(ALPHA)
                    engine = self.loading()
                    api = self.in_background("POST", path, json={
                        "messages": [{"role": "user", "content": "hi"}], **({"model": name} if name else {}), **body})
                    self.wait_until(lambda: self.state.active_requests == 1, "the request to be counted")
                    time.sleep(A_MOMENT)
                    engine.go.set()
                    self.assertEqual(page().status_code, 200)
                    response = api()
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertIn(f"from {ALPHA}", response.text)
                    self.assertEqual([engine.ref for engine in self.engines], [ALPHA])

    def test_a_request_during_a_change_of_model_waits_for_the_new_one(self):
        """The old model's name stands until the new one is ready, but its engine is no longer the one that answers."""
        self.loaded(ALPHA)
        page = self.load(BETA)
        engine = self.loading(1)
        current, by_name = self.ask(None), self.ask(ALPHA)
        time.sleep(A_MOMENT)
        engine.go.set()
        self.assertEqual(page().status_code, 200)
        self.assertAnsweredBy(current(), BETA)
        self.assertAnsweredBy(by_name(), ALPHA)  # it stays warm beside the new one

    def test_a_warm_model_answers_beside_a_load(self):
        self.loaded(ALPHA)
        self.loaded(BETA)
        page = self.load(GAMMA)
        engine = self.loading(2)
        self.assertAnsweredBy(self.client.post("/v1/chat/completions", json={
            "model": ALPHA, "messages": [{"role": "user", "content": "hi"}]}), ALPHA)
        engine.go.set()
        self.assertEqual(page().status_code, 200)

    def test_a_person_who_loads_another_model_gets_it_and_the_request_its_answer(self):
        api = self.ask(ALPHA)
        self.loading()
        page = self.load(BETA)  # the newest load wins, as on the page
        self.loading(1).go.set()
        self.assertEqual(page().status_code, 200)
        self.assertAnsweredBy(api(), BETA)
        self.assertEqual(self.runtime.loaded_model.ref, BETA)

    def test_stop_ends_the_load_and_those_that_wait_for_it(self):
        first = self.ask(ALPHA)
        self.loading()
        second = self.ask(BETA)
        self.assertEqual(self.client.post("/api/models/load/cancel").json(), {"cancelled": True})
        for answer in (first(), second()):
            self.assertEqual((answer.status_code, answer.json()["detail"]), (409, "Model load cancelled."))
        self.assertEqual(len(self.engines), 1)
        self.assertEqual(self.state.active_requests, 0)
        later = self.ask(BETA)  # the stop was for those only
        self.loading(1).go.set()
        self.assertAnsweredBy(later(), BETA)

    def test_an_unload_ends_the_load_too(self):
        first = self.ask(ALPHA)
        self.loading()
        self.assertEqual(self.client.post("/api/models/unload").status_code, 200)
        self.assertEqual(first().status_code, 409)
        self.assertIsNone(self.runtime.loaded_model)

    def test_a_load_that_fails_lets_the_next_one_try(self):
        first = self.ask(ALPHA)
        engine = self.loading()
        second = self.ask(BETA)
        with mock.patch.object(engine, "generate"):
            self.runtime._load_aborted.clear()
            engine.abort_event = mock.Mock(is_set=lambda: True)  # the engine gives up by itself
            answer = first()
        self.assertEqual((answer.status_code, answer.json()["detail"]), (409, "the engine was ended"))
        self.loading(1).go.set()
        self.assertAnsweredBy(second(), BETA)

    def test_nothing_loaded_and_no_name_is_still_refused_at_once(self):
        answer = self.client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((answer.status_code, answer.json()["detail"]),
                         (409, "Load a model before calling /v1/chat/completions."))


if __name__ == "__main__":
    unittest.main()
