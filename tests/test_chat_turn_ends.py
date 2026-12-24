"""BC-01: however a reply ends, its text is saved once and ``active_requests`` comes back down.

Stop (cancel, then the page drops the connection), a closed window, an engine that fails before, in the middle of or
after a tool call, a turn that never starts. The dropped connections are real ones: uvicorn on a free local port.
"""

from __future__ import annotations

import http.client
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from backend_service.app import create_app
from backend_service.helpers.chat_room import for_state, in_use, uses_chat_model
from backend_service.inference import LlamaCppEngine, LoadedModelInfo, RuntimeController, StreamChunk
from backend_service.inference._ended_engine import forget_ended_engine
from backend_service.inference._reply_stop import ReplyStopped, stop_asked
from backend_service.inference.jsonrpc import JsonRpcProcess, _Worker
from backend_service.state import ChaosEngineState
from backend_service.state.replies import STILL_WORKING_FRAME
from backend_service.tools import studio_gate
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot, make_test_client

TOKEN = "test-token"
WAIT = 60


class SlowRuntime(FakeRuntime):
    """Writes ``words`` one at a time. ``fail_at`` raises ``error`` after that many words; ``hold`` blocks before the
    first one until it is set, as a long prompt does."""

    def __init__(self) -> None:
        super().__init__()
        self.words = 60
        self.pause = 0.02
        self.fail_at: int | None = None
        self.error: Exception = RuntimeError("the engine broke")
        self.hold: threading.Event | None = None
        self.on_close = None

    @uses_chat_model  # as on the real runtime
    def stream_generate(self, **kwargs):
        self.last_generate_kwargs = kwargs
        try:
            if self.hold is not None:
                self.hold.wait(WAIT)
            for n in range(self.words):
                if n == self.fail_at:
                    raise self.error
                time.sleep(self.pause)
                yield StreamChunk(text=f"word{n} ")
            yield StreamChunk(done=True, finish_reason="stop", prompt_tokens=5, completion_tokens=self.words,
                              total_tokens=self.words + 5, tok_s=30.0)
        finally:
            if self.on_close is not None:
                self.on_close()

    def generate(self, **kwargs):
        if self.fail_at is not None:
            raise self.error
        return super().generate(**kwargs)


class _Base(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tempdir.cleanup)
        root = Path(self.tempdir.name)
        self.sessions_path = root / "chat-sessions.json"
        self.state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
            settings_path=root / "settings.json", benchmarks_path=root / "benchmark-history.json",
            chat_sessions_path=self.sessions_path,
        )
        self.runtime = SlowRuntime()
        self.state.runtime = self.runtime
        memory = mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(64.0, 10.0))
        memory.start()
        self.addCleanup(memory.stop)
        self.client = make_test_client(self.state)
        self.client.post("/api/models/load", json={"modelRef": "google/gemma-4-E4B-it", "modelName": "Gemma",
                                                   "source": "catalog", "backend": "mock"})
        self.session_id = self.client.post("/api/chat/sessions", json={}).json()["session"]["id"]

    def messages(self):
        return next(s for s in self.state.chat_sessions if s["id"] == self.session_id)["messages"]

    def saved(self):
        """The thread as the next start of the app reads it."""
        sessions = json.loads(self.sessions_path.read_text(encoding="utf-8"))
        return next(s for s in sessions if s["id"] == self.session_id)["messages"]

    def wait_until(self, ready, what):
        deadline = time.monotonic() + WAIT
        while not ready():
            self.assertLess(time.monotonic(), deadline, f"timed out waiting for {what}")
            time.sleep(0.01)

    def settled(self):
        self.wait_until(lambda: not studio_gate.turn_running(self.session_id) and self.state.active_requests == 0,
                        "the turn to end and the count to come down")

    def stream(self, prompt="hi", **fields):
        response = self.client.post("/api/chat/generate/stream",
                                    json={"sessionId": self.session_id, "prompt": prompt, **fields})
        return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]


class StillWorkingTests(_Base):
    """BC-03: while a reply says nothing yet, the page hears that the backend is still at it."""

    def test_a_long_prompt_sends_signs_of_life_and_then_the_reply(self):
        self.runtime.words = 2
        self.runtime.hold = threading.Event()
        threading.Timer(1.0, self.runtime.hold.set).start()
        with mock.patch("backend_service.state.generation.STILL_WORKING_SECONDS", 0.2):
            text = self.client.post("/api/chat/generate/stream", json={"sessionId": self.session_id, "prompt": "hi"}).text
        # Counted before the first word only: a busy machine may be silent for 0.2 s after it too, which is right.
        self.assertGreaterEqual(text[:text.index("word0")].count(STILL_WORKING_FRAME), 3)
        self.assertIn('"done": true', text)
        self.assertEqual(self.messages()[-1]["text"], "word0 word1 ")

    def test_a_very_slow_reply_is_not_cut_off(self):
        """A word every 40 s or so, by a clock that runs 2000 times too fast. It was ended for being that slow."""
        self.runtime.words = 5
        clock = mock.Mock(wraps=time, perf_counter=lambda: time.perf_counter() * 2000)
        with mock.patch("backend_service.state.generation.time", clock), \
                mock.patch("backend_service.state.chat_stream.time", clock):
            last = self.stream()[-1]
        self.assertTrue(last.get("done"))
        self.assertNotIn("cut", self.messages()[-1])
        self.assertEqual(self.messages()[-1]["text"], "word0 word1 word2 word3 word4 ")


class Served:
    """Goes before ``_Base``: a real server, since only there does a dropped connection end the response from outside."""

    def setUp(self):
        super().setUp()
        import uvicorn

        from backend_service.serving import Server

        app = create_app(state=self.state, api_token=TOKEN)
        self.server = Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
        thread = threading.Thread(target=self.server.run, daemon=True)
        thread.start()
        self.wait_until(lambda: self.server.started, "the server")
        self.port = self.server.servers[0].sockets[0].getsockname()[1]

        def stop():
            self.server.should_exit = self.server.force_exit = True
            thread.join(5)

        self.addCleanup(stop)

    def connect(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=WAIT)

    def send(self, connection, path, body):
        connection.request("POST", path, json.dumps(body),
                           {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
        return connection.getresponse()

    def start_and_drop(self, path, body, *, before_drop=None, wait_for='"token"'):
        connection = self.connect()
        response = self.send(connection, path, body)
        while wait_for not in response.fp.readline().decode():
            pass
        if before_drop is not None:
            before_drop()
        response.close()
        connection.close()


class DroppedConnectionTests(Served, _Base):
    def check_cut_reply(self):
        self.settled()
        messages = self.messages()
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertTrue(messages[1]["text"].startswith("word0 "))
        self.assertLess(len(messages[1]["text"].split()), self.runtime.words)
        self.assertEqual(messages[1]["cut"], {"reason": "stopped"})
        self.assertEqual(self.saved(), messages)
        self.assertFalse(in_use())
        self.assertFalse(for_state(self.state)._replying())

    def test_stop_saves_the_text_so_far_and_frees_the_model(self):
        def cancel():
            connection = self.connect()
            self.assertEqual(self.send(connection, f"/api/chat/generate/{self.session_id}/cancel", {}).status, 200)
            connection.close()

        self.start_and_drop("/api/chat/generate/stream", {"sessionId": self.session_id, "prompt": "hi"},
                            before_drop=cancel)
        self.check_cut_reply()

    def test_a_closed_window_saves_the_text_so_far_and_frees_the_model(self):
        self.start_and_drop("/api/chat/generate/stream", {"sessionId": self.session_id, "prompt": "hi"})
        self.check_cut_reply()

    def test_a_window_closed_while_the_prompt_is_read(self):
        self.runtime.hold = threading.Event()
        self.start_and_drop("/api/chat/generate/stream", {"sessionId": self.session_id, "prompt": "hi"},
                            wait_for="prompt_eval")
        self.assertTrue(studio_gate.turn_running(self.session_id))  # a reloaded window waits for it
        self.runtime.hold.set()
        self.settled()
        self.assertLessEqual(len(self.messages()), 2)
        self.assertLess(len("".join(m["text"] for m in self.messages()[1:]).split()), self.runtime.words)

    def test_the_backend_answers_while_a_stopped_engine_lets_go(self):
        """Closing an engine's stream can take a while. That happened in the server's event loop, so nothing else was
        answered, and the text was only saved after it."""
        closing, rest_written = threading.Event(), threading.Event()
        self.runtime.on_close = lambda: (closing.set(), rest_written.wait(WAIT))
        self.addCleanup(rest_written.set)
        self.start_and_drop("/api/chat/generate/stream", {"sessionId": self.session_id, "prompt": "hi"})
        self.assertTrue(closing.wait(WAIT))
        connection = self.connect()
        connection.request("GET", "/api/health", headers={"Authorization": f"Bearer {TOKEN}"})
        self.assertEqual(connection.getresponse().status, 200)
        connection.close()
        self.assertEqual(self.saved()[-1]["cut"], {"reason": "stopped"})
        self.assertTrue(in_use())
        rest_written.set()
        self.settled()
        self.wait_until(lambda: not in_use(), "the engine")

    def test_a_dropped_api_stream_stops_and_lowers_the_count(self):
        self.start_and_drop("/v1/chat/completions",
                            {"stream": True, "messages": [{"role": "user", "content": "hi"}]}, wait_for="word0")
        self.wait_until(lambda: self.state.active_requests == 0 and not in_use(), "the API reply to end")


class FailedReplyTests(_Base):
    def test_an_error_in_the_middle_keeps_the_text_and_marks_it(self):
        self.runtime.fail_at = 3
        for error in (RuntimeError("llama.cpp stopped"), OSError("connection reset"), ValueError("not JSON")):
            with self.subTest(type(error).__name__):
                self.runtime.error = error
                events = self.stream(f"hi {type(error).__name__}")
                self.assertEqual(self.state.active_requests, 0)
                self.assertEqual(self.messages()[-1]["text"], "word0 word1 word2 ")
                self.assertEqual(self.messages()[-1]["cut"], {"reason": "failed", "detail": str(error)})
                self.assertEqual(self.messages()[-2]["text"], f"hi {type(error).__name__}")
                self.assertEqual(self.saved(), self.messages())
                self.assertEqual(events[-1]["error"], str(error))
                self.assertEqual(events[-1]["assistant"], self.messages()[-1])  # the page shows the saved one
                self.assertNotIn("done", events[-1])

    def test_an_error_before_the_first_word_keeps_the_message(self):
        self.runtime.fail_at = 0
        self.runtime.error = OSError("connection refused")
        events = self.stream("What is a tide?")
        self.assertEqual((events[-1]["error"], events[-1]["session"]["messages"], self.state.active_requests),
                         ("connection refused", self.messages(), 0))
        self.assertNotIn("modelStopped", events[-1])
        self.assertEqual([(m["role"], m["text"]) for m in self.saved()], [("user", "What is a tide?")])

    def test_messages_without_an_answer_reach_the_model_with_the_next_one(self):
        """Many chat templates refuse two user turns in a row, so the thread would never answer again."""
        self.runtime.fail_at = 0
        self.stream("My name is Ada.")
        self.runtime.fail_at = None
        self.stream("What is my name?")
        self.assertEqual((self.runtime.last_generate_kwargs["history"], self.runtime.last_generate_kwargs["prompt"]),
                         ([], "My name is Ada.\n\nWhat is my name?"))
        self.runtime.fail_at = 0
        self.stream("And now?")
        self.runtime.fail_at = None
        self.stream("And now?")  # the same message sent again
        self.assertEqual([m["role"] for m in self.runtime.last_generate_kwargs["history"]], ["user", "assistant"])
        self.assertEqual(self.runtime.last_generate_kwargs["prompt"], "And now?")
        self.stream("Thanks")
        self.assertEqual([m["text"].split()[0] for m in self.runtime.last_generate_kwargs["history"]],
                         ["My", "word0", "And", "word0"])

    def test_a_non_streamed_call_that_fails_lowers_the_count(self):
        self.runtime.fail_at = 0
        for error, status in ((RuntimeError("broken"), 500), (OSError("connection reset"), 500), (KeyError("x"), 500)):
            self.runtime.error = error
            for path, body in (
                ("/api/chat/generate", {"sessionId": self.session_id, "prompt": "hi"}),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
            ):
                with self.subTest(path=path, error=type(error).__name__):
                    response = self.client.post(path, json=body)
                    self.assertEqual((response.status_code, response.json()["detail"]), (status, str(error)))
                    self.assertEqual((self.state.active_requests, self.messages()), (0, []))

    def test_an_api_stream_that_fails_lowers_the_count(self):
        self.runtime.fail_at = 2
        self.runtime.error = OSError("connection reset")
        self.client.post("/v1/chat/completions", json={"stream": True, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(self.state.active_requests, 0)

    def test_a_turn_that_fails_after_a_tool_call_keeps_the_call(self):
        def one_call_then_break(**kwargs):
            yield {"token": "Let me see. "}
            yield {"tool_call_result": {"id": "c1", "name": "calculator", "arguments": {}, "result": "4", "elapsed": 0}}
            raise OSError("connection reset")

        with mock.patch("backend_service.agent.run_agent_loop_streaming", one_call_then_break):
            self.stream(enableTools=True)
        reply = self.messages()[-1]
        self.assertEqual((reply["text"], reply["toolCalls"][0]["result"], reply["cut"]["reason"]),
                         ("Let me see. ", "4", "failed"))
        self.assertEqual(self.state.active_requests, 0)

    def test_a_turn_that_never_starts_lowers_the_count(self):
        for path, target, fields in (
            ("/api/chat/generate/stream", "backend_service.skills.chat.with_chat_skills", {"skills": True}),
            ("/api/chat/generate/stream", "backend_service.state.generation.on_own_thread", {}),
            ("/api/chat/generate", "backend_service.state.generation._build_sampler_overrides", {}),
        ):
            with self.subTest(target), mock.patch(target, side_effect=ValueError("cannot start")):
                try:
                    self.client.post(path, json={"sessionId": self.session_id, "prompt": "hi", **fields})
                except ValueError:
                    pass  # the test client raises what the server answers as a 500
                self.assertEqual(self.state.active_requests, 0)

    def test_a_turn_that_breaks_outside_the_engine_lowers_the_count(self):
        with mock.patch("backend_service.helpers.busy_advice.current_advice", side_effect=OSError("no such sensor")):
            self.assertEqual(self.stream()[-1]["error"], "no such sensor")
        self.settled()
        self.assertFalse(for_state(self.state)._replying())

    def test_a_reply_with_no_end_is_marked_and_a_finished_one_is_not(self):
        self.stream()
        self.assertNotIn("cut", self.messages()[-1])
        self.assertEqual(len(self.messages()[-1]["text"].split()), self.runtime.words)
        self.runtime.words, self.runtime.pause = 2000, 0
        self.stream("again", maxTokens=16)
        self.assertEqual(self.messages()[-1]["cut"], {"reason": "runaway"})


class EndedEngineTests(_Base):
    """SC-5: llama-server crashed. The real controller and engine, and a small server in its place."""

    SERVER = """
import http.server, os, socket, sys, time
socket.getfqdn = str  # no DNS question at the start (tests/fixtures/local_http.py)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        words = ["Tides ", "are "][: int(sys.argv[2])]
        if words:
            self.send_response(200)
            self.end_headers()
        for word in words:
            self.wfile.write(b'data: {"choices": [{"delta": {"content": "%s"}}]}\\n\\n' % word.encode())
        self.wfile.flush()
        if words:
            time.sleep(2)  # Windows throws away what the other side has not read yet when a process dies
        print("ggml_abort: --secret-flag /private/path", flush=True)
        os._exit(1)
    def log_message(self, *args):
        pass
server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
open(sys.argv[1], "w").write(str(server.server_port))
server.serve_forever()
"""

    def setUp(self):
        super().setUp()
        self.controller = RuntimeController()
        self.info = LoadedModelInfo(
            ref="acme/tide-8b", name="Tide 8B", backend="gguf", source="library", engine="llama.cpp",
            cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False, fitModelInMemory=True,
            contextTokens=8192, loadedAt="10:00")
        self.engine = LlamaCppEngine(self.controller.capabilities)
        self.state.runtime = self.controller
        same_settings = mock.patch.object(self.state, "_should_reload_for_profile", return_value=False)
        same_settings.start()
        self.addCleanup(same_settings.stop)

    def crash_after(self, words):
        root = Path(self.tempdir.name)
        port_file, log = root / f"port-{words}", root / f"llama-{words}.log"
        with log.open("w") as out:
            process = subprocess.Popen([sys.executable, "-c", self.SERVER, str(port_file), str(words)],
                                       stdout=out, stderr=out)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.wait_until(lambda: port_file.exists() and port_file.read_text(), "the server")
        self.engine.process, self.engine.port, self.engine.log_path = process, int(port_file.read_text()), log
        self.engine.loaded_model = self.controller.loaded_model = self.info
        self.controller.engine = self.engine

    def check(self, event):
        self.assertEqual((event["modelStopped"], event["runtime"]["loadedModel"], event["runtime"]["serverReady"]),
                         ("Tide 8B", None, False))
        self.assertEqual(event["error"], "Tide 8B stopped working and is no longer loaded. Load it again to continue.")
        self.assertNotIn("secret-flag", json.dumps(event))
        self.assertTrue(any("--secret-flag" in entry["message"] for entry in self.state.logs))
        self.assertIsNone(self.client.get("/api/runtime").json()["loadedModel"])
        self.assertEqual(self.state.active_requests, 0)

    def test_dead_before_the_first_word(self):
        self.crash_after(0)
        self.check(self.stream("What is a tide?")[-1])
        self.assertEqual([m["text"] for m in self.saved()], ["What is a tide?"])

    def test_dead_in_the_middle(self):
        self.crash_after(2)
        event = self.stream("What is a tide?")[-1]
        self.check(event)
        self.assertEqual([m["text"] for m in self.saved()], ["What is a tide?", "Tides are "])
        self.assertEqual(self.saved()[1]["cut"], {"reason": "failed", "detail": event["error"]})

    def test_loading_the_same_model_again_after_it_died_loads_it(self):
        self.crash_after(0)
        self.info.path = self.tempdir.name
        body = {"modelRef": "acme/tide-8b", "path": self.info.path, "source": "library", "backend": "gguf",
                "contextTokens": 8192, "cacheStrategy": "native", "cacheBits": 0, "fp16Layers": 0,
                "fusedAttention": False, "fitModelInMemory": True}
        with mock.patch.object(self.controller, "load_model", return_value=self.info) as load:
            self.assertEqual(self.client.post("/api/models/load", json=body).status_code, 200)
            load.assert_not_called()  # it still runs
            self.engine.process.kill()
            self.engine.process.wait()
            self.assertEqual(self.client.post("/api/models/load", json=body).status_code, 200)
        load.assert_called_once()

    def test_cancelling_a_load_twice_ends_it_at_once(self):
        """The second click took the ended process away from the load, which then waited two minutes for its server."""
        self.engine.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        self.addCleanup(self.engine.process.wait)
        self.addCleanup(self.engine.process.kill)
        self.engine.port = 9  # nothing answers there
        self.controller.engine, self.controller._inflight_load_key = self.engine, "loading"
        ended = threading.Event()

        def load():
            try:
                self.engine._wait_for_server()
            except RuntimeError:
                ended.set()

        threading.Thread(target=load, daemon=True).start()
        self.assertTrue(self.controller.cancel_load())
        self.engine.process.wait()
        self.assertTrue(self.controller.cancel_load())
        self.assertTrue(ended.wait(20))

    def test_marking_it_stopped_never_gets_in_the_way_of_a_load(self):
        """A status poll does this too, and a load that finds the lock taken for 0.2 s acts on it."""
        self.crash_after(0)
        self.assertIsNone(forget_ended_engine(self.controller))  # still running
        self.engine.process.kill()
        self.engine.process.wait()
        holding, done = threading.Event(), threading.Event()

        def load():
            with self.controller._load_lock:
                holding.set()
                done.wait(WAIT)

        loading = threading.Thread(target=load)
        loading.start()
        self.assertTrue(holding.wait(WAIT))
        started = time.monotonic()
        self.assertIsNone(forget_ended_engine(self.controller))
        self.assertLess(time.monotonic() - started, WAIT / 6)
        self.assertIs(self.controller.loaded_model, self.info)
        done.set()
        loading.join()

        self.controller._latest_load_key = "queued"  # a load that waits for the lock just now
        started = time.monotonic()
        self.assertEqual(forget_ended_engine(self.controller)[0], "Tide 8B")
        self.assertLess(time.monotonic() - started, WAIT / 6)
        self.assertEqual((self.controller.loaded_model, self.controller._latest_load_key), (None, "queued"))
        self.assertIsNone(self.engine.process)
        self.assertIsNone(forget_ended_engine(self.controller))

    def test_a_load_that_ends_during_the_look_keeps_its_model(self):
        """The load gave the lock back after the ended engine was seen and before the clean-up took it."""
        for case, loaded in (("another model", mock.Mock(name="loaded")), ("the same one, on a new engine", self.info)):
            with self.subTest(case):
                ended, new = mock.Mock(worker=None), mock.Mock(worker=None)
                ended.process.poll.return_value = -9
                self.controller.engine, self.controller.loaded_model = ended, self.info
                self.controller._loaded_key = "the new load"

                def read_the_log(_path):
                    self.controller.engine, self.controller.loaded_model = new, loaded
                    return "killed"

                with mock.patch("backend_service.inference._ended_engine._read_text_tail", read_the_log):
                    self.assertIsNone(forget_ended_engine(self.controller))
                self.assertEqual((self.controller.engine, self.controller.loaded_model, self.controller._loaded_key),
                                 (new, loaded, "the new load"))
                new.unload_model.assert_not_called()

    def test_dead_while_nobody_chats(self):
        self.crash_after(0)
        self.assertEqual(self.client.get("/api/runtime").json()["loadedModel"]["name"], "Tide 8B")
        self.engine.process.kill()
        self.engine.process.wait()
        self.assertIsNone(self.client.get("/api/runtime").json()["loadedModel"])

    def test_an_mlx_worker_that_died_is_seen_too(self):
        from backend_service.inference.mlx_engine import MLXWorkerEngine

        engine = MLXWorkerEngine(self.controller.capabilities)
        engine.worker = JsonRpcProcess([sys.executable, "-c", "import sys; sys.stdin.read()"])
        engine.worker.start()
        self.addCleanup(lambda: engine.worker.close(force=True))
        self.controller.engine, self.controller.loaded_model = engine, self.info
        self.assertIsNone(forget_ended_engine(self.controller))
        engine.worker.process.kill()
        engine.worker.process.wait()
        self.assertEqual(forget_ended_engine(self.controller), ("Tide 8B", ""))

    def test_a_worker_that_dies_while_a_chat_waits_for_it_never_locks_the_app_up(self):
        """The chat asks whether it was stopped, which takes the state lock, while the state is being read under that
        lock and finds the worker dead, which takes the worker's. With the line planned for ``status()`` in place."""
        from backend_service.inference.mlx_engine import MLXWorkerEngine

        worker = ("import json, sys\nfor line in sys.stdin:\n"
                  "    print(json.dumps({'ok': True, 'chunk': {'text': 'word '}}), flush=True)")  # never ends its answer
        read_status, ask, asked = RuntimeController.status, _Worker.ask, threading.Event()

        def status(runtime, **kwargs):
            forget_ended_engine(runtime)
            return read_status(runtime, **kwargs)

        def seen_ask(*args, **kwargs):
            asked.set()
            return ask(*args, **kwargs)

        engine = MLXWorkerEngine(self.controller.capabilities)
        self.addCleanup(lambda: engine.worker.close(force=True))
        seen = mock.patch.object(_Worker, "ask", seen_ask)
        seen.start()
        self.addCleanup(seen.stop)
        for n in range(30):
            engine.worker = JsonRpcProcess([sys.executable, "-c", worker])
            busy = engine.worker.stream_request({"op": "stream_generate"})
            next(busy)
            engine.loaded_model = self.controller.loaded_model = self.info
            self.controller.engine = engine
            events: list = []
            chat = threading.Thread(target=lambda: events.extend(self.stream(f"message {n}")), daemon=True)
            asked.clear()
            chat.start()
            self.assertTrue(asked.wait(WAIT))

            def read_the_state():
                with self.state._lock:
                    time.sleep(0.3)  # longer than the time between two of the chat's looks
                    process = engine.worker.process
                    process.kill()
                    process.wait()
                    self.state.runtime.status(active_requests=1, requests_served=0)

            with mock.patch.object(RuntimeController, "status", status):
                reader = threading.Thread(target=read_the_state, daemon=True)
                reader.start()
                for thread in (reader, chat):
                    thread.join(WAIT)
                    self.assertFalse(thread.is_alive(), f"round {n}: locked up")
            self.assertEqual(events[-1]["runtime"]["loadedModel"], None)
            self.assertIn("error", events[-1])
            self.assertEqual(self.state.active_requests, 0)

    def test_dead_before_the_message_was_sent(self):
        self.crash_after(0)
        self.engine.process.kill()
        self.engine.process.wait()
        self.engine.log_path.write_text("ggml_abort: --secret-flag")
        self.check(self.stream("What is a tide?")[-1])


class OverlappingTurnTests(_Base):
    """Stop, then a new message at once: the stopped turn may still wait for its engine."""

    def start(self, prompt):
        from backend_service.state import generation

        captured = {}
        with mock.patch.object(generation, "StreamingResponse", lambda body, **kw: captured.setdefault("body", body)):
            self.state.generate_stream(generation.GenerateRequest(sessionId=self.session_id, prompt=prompt))
        return captured["body"]

    def test_the_new_turn_does_not_call_off_the_stop_and_each_reply_follows_its_own_message(self):
        first = self.start("first")
        while '"token"' not in next(first):
            pass
        self.state.request_cancel_chat(self.session_id)
        second = self.start("second")
        "".join(second)
        "".join(first)
        self.settled()
        messages = self.messages()
        self.assertEqual([(m["role"], m["text"].split()[0]) for m in messages],
                         [("user", "first"), ("assistant", "word0"), ("user", "second"), ("assistant", "word0")])
        self.assertEqual(messages[1]["cut"], {"reason": "stopped"})
        self.assertNotIn("cut", messages[3])
        self.assertFalse(self.state.is_chat_cancel_requested(self.session_id))

    def test_stopped_before_the_first_word_leaves_the_message_without_a_reply(self):
        self.runtime.hold = threading.Event()
        body = self.start("first")
        self.state.request_cancel_chat(self.session_id)
        self.runtime.hold.set()
        events = [json.loads(frame[6:]) for frame in body]
        self.assertEqual([m["text"] for m in self.messages()], ["first"])
        self.assertTrue(events[-1]["cancelled"])
        self.settled()

    def test_a_reply_that_waits_for_the_engine_can_be_stopped(self):
        def wait_for_a_turn(**_kwargs):
            while not stop_asked():
                time.sleep(0.01)
            raise ReplyStopped("stopped while waiting")
            yield

        self.runtime.stream_generate = wait_for_a_turn
        body = self.start("first")
        self.state.request_cancel_chat(self.session_id)
        events = [json.loads(frame[6:]) for frame in body]
        self.assertTrue(events[-1]["cancelled"])
        self.assertFalse(any("error" in event for event in events))
        self.assertEqual([m["text"] for m in self.messages()], ["first"])
        self.settled()

    def test_a_chat_deleted_while_its_reply_is_written_stays_deleted(self):
        body = self.start("first")
        next(body)
        self.assertEqual(self.client.delete(f"/api/chat/sessions/{self.session_id}").status_code, 200)
        "".join(body)
        self.settled()
        self.assertFalse(any(s["id"] == self.session_id for s in self.state.chat_sessions))


if __name__ == "__main__":
    unittest.main()
