"""BC-07: while the model loads, writes a variant or a review, or a conversion runs, the rest of the app goes on.

The state lock is held to read and write the chats, never for the slow work itself. So a rename, a new chat and Stop
answer at once meanwhile, and what the slow work comes back with goes to the right place in a thread that may have
changed since.
"""

from __future__ import annotations

import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from backend_service.inference._ended_engine import EngineLost
from tests.test_chat_turn_ends import WAIT, SlowRuntime, _Base

SOON = 10.0  # the slow work never ends by itself, so this only gives a busy computer room (2 s was too little once)
VARIANT = {"messageIndex": 1, "modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma"}
LOAD = {"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma", "source": "catalog", "backend": "mock"}


class Gate:
    """Slow work that says when it has started and goes on when it is told to."""

    def __init__(self) -> None:
        self.started, self.go = threading.Event(), threading.Event()
        self.running = self.most = 0
        self._count = threading.Lock()

    def __call__(self) -> None:
        with self._count:
            self.running += 1
            self.most = max(self.most, self.running)
        self.started.set()
        try:
            if not self.go.wait(WAIT):
                raise AssertionError("the slow work was never let go")
        finally:
            with self._count:
                self.running -= 1


class GatedRuntime(SlowRuntime):
    def __init__(self) -> None:
        super().__init__()
        self.loading = self.writing = self.converting = None
        self.one_load = threading.Lock()  # as on the real runtime: a load and an unload take turns
        self.streams = 0

    def load_model(self, **kwargs):
        with self.one_load:
            if self.loading is not None:
                self.loading()
            return super().load_model(**kwargs)

    def unload_model(self, reason="user"):
        with self.one_load:
            self.loaded_model = None

    def stream_generate(self, **kwargs):
        self.streams += 1
        return super().stream_generate(**kwargs)

    def generate(self, **kwargs):
        if self.writing is not None:
            self.writing()
        return super().generate(**kwargs)

    def convert_model(self, **kwargs):
        self.converting()
        return {"hfRepo": "google/gemma-4-E4B-it", "outputPath": kwargs["output_path"], "sourceLabel": "Gemma"}


class _Lock(_Base):
    def setUp(self):
        super().setUp()
        self.runtime = GatedRuntime()
        self.state.runtime = self.runtime
        self.client.post("/api/models/load", json=LOAD)
        self.runtime.words = 2
        self.stream("first")  # two messages: "first" and its reply
        self.gates: list[Gate] = []
        self.addCleanup(lambda: [gate.go.set() for gate in self.gates])

    def gate(self) -> Gate:
        self.gates.append(Gate())
        return self.gates[-1]

    def in_background(self, *call, **kwargs):
        """A request on its own thread; the function returned waits for its answer."""
        answer = {}
        thread = threading.Thread(target=lambda: answer.update(got=self.client.request(*call, **kwargs)), daemon=True)
        thread.start()

        def wait():
            thread.join(WAIT)
            self.assertFalse(thread.is_alive(), f"{call} did not answer")
            return answer["got"]

        return wait

    def soon(self, *call, **kwargs):
        """A request that must answer now, while the slow work goes on."""
        began = time.monotonic()
        response = self.in_background(*call, **kwargs)
        thread_answer = {}
        waiter = threading.Thread(target=lambda: thread_answer.update(got=response()), daemon=True)
        waiter.start()
        waiter.join(SOON)
        self.assertIn("got", thread_answer, f"{call} waited for the slow work ({time.monotonic() - began:.1f} s)")
        self.assertEqual(thread_answer["got"].status_code, 200, thread_answer["got"].text)
        return thread_answer["got"].json()

    def rest_of_the_app_answers(self):
        self.soon("PATCH", f"/api/chat/sessions/{self.session_id}", json={"title": "Tides"})
        self.soon("POST", "/api/chat/sessions", json={})
        self.soon("POST", f"/api/chat/generate/{self.session_id}/cancel")
        self.soon("GET", "/api/runtime")

    def title(self):
        return next(s for s in self.state.chat_sessions if s["id"] == self.session_id)["title"]


class SlowRegenerateTests(_Lock):
    def test_the_app_answers_during_a_variant_and_during_a_review(self):
        for n, call in enumerate((("POST", f"/api/chat/sessions/{self.session_id}/variants"),
                                  ("POST", f"/api/chat/sessions/{self.session_id}/delve/1"))):
            with self.subTest(call=call[1]):
                self.runtime.writing = gate = self.gate()
                answer = self.in_background(*call, json=VARIANT)
                self.assertTrue(gate.started.wait(WAIT))
                self.assertEqual(self.state.active_requests, 1)  # so no render unloads the model under it
                self.rest_of_the_app_answers()
                gate.go.set()
                session = answer().json()["session"]
                self.assertEqual((session["title"], len(session["messages"][1]["variants"])), ("Tides", n + 1))
                self.assertEqual(self.state.active_requests, 0)
        self.assertEqual(len(self.saved()[1]["variants"]), 2)

    def test_two_at_once_on_one_message_are_both_kept(self):
        self.runtime.writing = gate = self.gate()
        answers = [self.in_background("POST", f"/api/chat/sessions/{self.session_id}/variants", json=VARIANT)
                   for _ in range(2)]
        self.wait_until(lambda: gate.running == 2, "both to be written")
        gate.go.set()
        self.assertEqual([answer().status_code for answer in answers], [200, 200])
        self.assertEqual(len(self.saved()[1]["variants"]), 2)

    def test_neither_stands_in_the_way_of_a_retry(self):
        """No Stop is offered for them, so "wait for it or stop it" left the user waiting for one that hangs."""
        for path in ("variants", "delve/1"):
            with self.subTest(path):
                question, reply = (m["id"] for m in self.messages())
                self.runtime.writing = gate = self.gate()
                answer = self.in_background("POST", f"/api/chat/sessions/{self.session_id}/{path}", json=VARIANT)
                self.assertTrue(gate.started.wait(WAIT))
                self.assertTrue(self.stream("first", replaces=[question, reply])[-1].get("done"))
                gate.go.set()
                self.assertEqual((answer().status_code, "no longer in this chat" in answer().text), (400, True))
                self.assertEqual([m["role"] for m in self.saved()], ["user", "assistant"])

    def test_a_thread_that_changed_meanwhile_gets_it_on_the_same_message(self):
        self.stream("second")
        self.runtime.writing = gate = self.gate()
        answer = self.in_background("POST", f"/api/chat/sessions/{self.session_id}/variants",
                                    json={**VARIANT, "messageIndex": 3})
        self.assertTrue(gate.started.wait(WAIT))
        later = [dict(message) for message in self.messages()[2:]]  # the first two were deleted in the app
        self.soon("PATCH", f"/api/chat/sessions/{self.session_id}", json={"messages": later})
        gate.go.set()
        self.assertEqual(answer().status_code, 200)
        self.assertEqual([len(m.get("variants") or []) for m in self.messages()], [0, 1])

    def test_a_message_or_a_chat_that_is_gone_is_said_and_nothing_else_changes(self):
        gone = (("PATCH", f"/api/chat/sessions/{self.session_id}", {"messages": []}),
                ("DELETE", f"/api/chat/sessions/{self.session_id}", None))
        for method, path, body in gone:
            with self.subTest(gone=method):
                self.runtime.writing = gate = self.gate()
                self.state.chat_sessions[0]["messages"] = [{"role": "user", "text": "first"},
                                                           {"role": "assistant", "text": "word0"}]
                answer = self.in_background("POST", f"/api/chat/sessions/{self.session_id}/variants", json=VARIANT)
                self.assertTrue(gate.started.wait(WAIT))
                self.soon(method, path, json=body)
                gate.go.set()
                self.assertEqual(answer().status_code, 400)
                self.assertEqual(self.state.active_requests, 0)
        self.assertNotIn(self.session_id, [s["id"] for s in self.state.chat_sessions])

    def test_an_engine_that_died_is_said_in_one_sentence(self):
        self.runtime.fail_at, self.runtime.error = 0, EngineLost("connection lost", log="ggml_abort: trace")
        with mock.patch("backend_service.state.replies.forget_ended_engine", return_value=("Gemma", "ggml_abort")):
            for path in ("variants", "delve/1"):
                response = self.client.post(f"/api/chat/sessions/{self.session_id}/{path}", json=VARIANT)
                self.assertEqual(response.status_code, 400)
                self.assertIn("Gemma stopped working and is no longer loaded", response.text)
                self.assertNotIn("ggml_abort", response.text)
        self.assertEqual(self.state.active_requests, 0)


class SlowLoadTests(_Lock):
    """A chat message that loads its model first."""

    def setUp(self):
        super().setUp()
        self.runtime.loaded_model = None
        self.runtime.loading = self.gate()

    def send(self, prompt="second", path="/api/chat/generate/stream", **fields):
        answer = self.in_background("POST", path, json={"sessionId": self.session_id, "prompt": prompt, **fields})
        self.assertTrue(self.runtime.loading.started.wait(WAIT))
        return answer

    def test_the_app_answers_and_the_reply_comes_after_the_load(self):
        for path in ("/api/chat/generate/stream", "/api/chat/generate"):
            with self.subTest(path=path):
                self.runtime.loaded_model, self.runtime.loading = None, self.gate()
                answer = self.send(path=path)
                self.assertEqual(self.state.active_requests, 1)
                self.soon("PATCH", f"/api/chat/sessions/{self.session_id}", json={"title": "Tides"})
                self.soon("POST", "/api/chat/sessions", json={})
                self.runtime.loading.go.set()
                self.assertEqual(answer().status_code, 200)
                self.settled()
                self.assertEqual(self.title(), "Tides")
                self.assertEqual([m["role"] for m in self.saved()[-2:]], ["user", "assistant"])

    def test_stop_during_the_load_answers_at_once_and_no_reply_is_written(self):
        written = self.runtime.streams
        answer = self.send()
        self.soon("POST", f"/api/chat/generate/{self.session_id}/cancel")
        self.runtime.loading.go.set()
        self.assertIn('"cancelled": true', answer().text)
        self.settled()
        self.assertEqual(self.runtime.streams, written)
        self.assertEqual([m["text"] for m in self.saved()][2:], ["second"])  # the message stays, without a reply
        self.assertTrue(self.stream("third")[-1]["done"])  # and Stop was for that turn only
        self.assertEqual(self.messages()[-1]["role"], "assistant")

    def test_a_chat_deleted_during_the_load_stays_deleted(self):
        for path in ("/api/chat/generate/stream", "/api/chat/generate"):
            with self.subTest(path=path):
                self.session_id = self.soon("POST", "/api/chat/sessions", json={})["session"]["id"]
                self.runtime.loaded_model, self.runtime.loading = None, self.gate()
                answer = self.send(path=path, modelRef=LOAD["modelRef"])
                self.soon("DELETE", f"/api/chat/sessions/{self.session_id}")
                self.runtime.loading.go.set()
                self.assertEqual(answer().status_code, 404)
                self.assertNotIn(self.session_id, [s["id"] for s in self.state.chat_sessions])
                self.assertEqual(self.state.active_requests, 0)

    def test_a_load_that_fails_leaves_the_count_and_the_stop_as_they_were(self):
        answer = self.send()
        with mock.patch.object(SlowRuntime, "load_model", side_effect=RuntimeError("no room")):
            self.runtime.loading.go.set()
            self.assertEqual(answer().status_code, 500)
        self.assertEqual((self.state.active_requests, self.state.__dict__.get("_chat_turn_stops")), (0, {}))
        self.assertEqual(len(self.messages()), 2)

    def test_two_messages_to_one_chat_each_get_their_reply(self):
        for path in ("/api/chat/generate/stream", "/api/chat/generate"):
            with self.subTest(path=path):
                self.runtime.loaded_model, self.runtime.loading = None, self.gate()
                before = len(self.messages())
                answers = [self.send("one", path), self.send("two", path)]
                self.wait_until(lambda: self.state.active_requests == 2, "both to wait for the load")
                self.runtime.loading.go.set()
                self.assertEqual([answer().status_code for answer in answers], [200, 200])
                self.settled()
                thread = self.saved()[before:]
                self.assertEqual([m["role"] for m in thread], ["user", "assistant"] * 2)
                self.assertEqual({m["text"] for m in thread[::2]}, {"one", "two"})

    def test_the_api_loads_its_model_without_holding_up_the_app(self):
        answer = self.in_background("POST", "/v1/chat/completions", json={
            "model": LOAD["modelRef"], "messages": [{"role": "user", "content": "hi"}]})
        self.assertTrue(self.runtime.loading.started.wait(WAIT))
        self.assertEqual(self.state.active_requests, 1)
        self.rest_of_the_app_answers()
        self.runtime.loading.go.set()
        self.assertEqual(answer().status_code, 200)
        self.assertEqual(self.state.active_requests, 0)

    def test_a_load_that_gives_way_to_a_newer_one_does_not_hide_it(self):
        first, second = self.runtime.loading, self.gate()
        older = self.send()
        newer = self.in_background("POST", "/api/models/load", json={**LOAD, "modelRef": "Qwen/Qwen3-8B", "modelName": "Qwen",
                                                                       "path": "/tmp/qwen"})
        self.wait_until(lambda: self.state._loading_state["modelName"] == "Qwen", "the newer load to be shown")
        self.runtime.loading = second
        with mock.patch.object(SlowRuntime, "load_model", side_effect=RuntimeError("A newer load request replaced this one.")):
            first.go.set()
            response = older()
        self.assertEqual((response.status_code, response.json()["detail"]), (500, "A newer load request replaced this one."))
        self.assertEqual(self.state._loading_state["modelName"], "Qwen")
        second.go.set()
        self.assertEqual(newer().status_code, 200)
        self.assertIsNone(self.state._loading_state)

    def test_an_unload_during_a_load_ends_and_the_app_answers_meanwhile(self):
        """The load reports its progress under the state lock, and the unload used to hold that lock while it waited
        for the load: neither could go on."""
        load = self.in_background("POST", "/api/models/load", json=LOAD)
        self.assertTrue(self.runtime.loading.started.wait(WAIT))
        unload = self.in_background("POST", "/api/models/unload")
        self.rest_of_the_app_answers()
        self.runtime.loading.go.set()
        self.assertEqual((load().status_code, unload().status_code), (200, 200))
        self.assertIsNone(self.runtime.loaded_model)

    def test_a_render_that_unloads_the_model_never_blocks_a_load(self):
        """The render's unload keeps the state lock (so no turn starts on a model that is going away)."""
        load = self.in_background("POST", "/api/models/load", json=LOAD)
        self.assertTrue(self.runtime.loading.started.wait(WAIT))
        locked = threading.Event()

        def unload_for_a_render():
            with self.state._lock:
                locked.set()
                self.state.unload_model(reason="render")

        render = threading.Thread(target=unload_for_a_render, daemon=True)
        render.start()
        self.assertTrue(locked.wait(WAIT))
        self.runtime.loading.go.set()
        render.join(WAIT)
        self.assertFalse(render.is_alive())
        self.assertEqual(load().status_code, 200)


class SlowDocumentsTests(_Lock):
    def test_the_app_answers_while_the_documents_are_searched(self):
        gate = self.gate()

        def search(*_args, **_kwargs):
            gate()
            return "High water is at noon.", [{"docId": "d1"}]

        for path in ("/api/chat/generate/stream", "/api/chat/generate"):
            with self.subTest(path=path), mock.patch.object(type(self.state), "_retrieve_session_context", search):
                gate.started.clear()
                gate.go.clear()
                answer = self.in_background("POST", path, json={"sessionId": self.session_id, "prompt": "when?"})
                self.assertTrue(gate.started.wait(WAIT))
                self.soon("PATCH", f"/api/chat/sessions/{self.session_id}", json={"title": "Tides"})
                self.soon("POST", "/api/chat/sessions", json={})
                gate.go.set()
                self.assertEqual(answer().status_code, 200)
                self.settled()
                self.assertIn("High water", self.runtime.last_generate_kwargs["system_prompt"])
                self.assertEqual(self.saved()[-1]["citations"], [{"docId": "d1"}])


class SlowConversionTests(_Lock):
    def test_the_app_answers_and_a_second_conversion_waits_its_turn(self):
        self.runtime.converting = gate = self.gate()
        answers = [self.in_background("POST", "/api/models/convert",
                                      json={"modelRef": LOAD["modelRef"], "outputPath": f"/tmp/out-{n}"}) for n in range(2)]
        self.assertTrue(gate.started.wait(WAIT))
        self.rest_of_the_app_answers()
        self.assertTrue(self.stream("a chat meanwhile")[-1]["done"])
        gate.go.set()
        self.assertEqual([answer().status_code for answer in answers], [200, 200])
        self.assertEqual(gate.most, 1)

    def test_a_window_opened_meanwhile_learns_what_runs_and_how_it_ends(self):
        """MS-15: after a reload the page knew nothing of the conversion that went on."""
        status = lambda: self.client.get("/api/models/convert/progress").json()["job"]  # noqa: E731
        self.assertIsNone(status())
        self.runtime.converting = gate = self.gate()
        ask = {"modelRef": LOAD["modelRef"], "outputPath": "/tmp/out", "qBits": 8}
        answer = self.in_background("POST", "/api/models/convert", json=ask)
        self.assertTrue(gate.started.wait(WAIT))
        running = status()
        self.assertEqual((running["conversion"], running["error"]), (None, None))
        self.assertEqual(ask, {key: running["request"][key] for key in ask})
        gate.go.set()
        self.assertEqual(answer().status_code, 200)
        self.assertEqual(status()["conversion"]["outputPath"], "/tmp/out")

        def fails():
            raise RuntimeError("Conversion cancelled")

        self.runtime.converting = fails
        self.assertEqual(self.client.post("/api/models/convert", json=ask).status_code, 400)
        self.assertEqual((status()["conversion"], status()["error"]), (None, "Conversion cancelled"))


class SlowDeleteTests(_Lock):
    def test_the_app_answers_while_a_large_model_is_deleted(self):
        gate = self.gate()
        models = Path(self.tempdir.name) / "models"
        (models / "gemma").mkdir(parents=True)
        self.state.settings["modelDirectories"] = [{"path": str(models), "enabled": True}]
        with mock.patch("shutil.rmtree", side_effect=lambda *_a, **_k: gate()):
            answer = self.in_background("POST", "/api/models/delete", json={"path": str(models / "gemma")})
            self.assertTrue(gate.started.wait(WAIT))
            self.rest_of_the_app_answers()
            gate.go.set()
            self.assertEqual(answer().status_code, 200)


if __name__ == "__main__":
    unittest.main()
