"""AA-11: an answer over the API in one piece ends when its client has gone, and a normal stop of the server does not
wait for it. Over real connections: only there does a client go away."""

from __future__ import annotations

import http.server
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from backend_service.inference._reply_stop import ReplyStopped, stop_asked, stoppable
from backend_service.inference._stoppable_request import open_stoppable
from backend_service.inference._utils import _http_json
from tests.test_api_model_loads import ALPHA, BETA, ApiLoadTests
from tests.test_chat_turn_ends import WAIT, Served, _Base

HI = {"messages": [{"role": "user", "content": "hi"}]}
WHOLE = (("/v1/chat/completions", HI), ("/api/chat", {**HI, "stream": False}), ("/api/generate", {"prompt": "hi", "stream": False}))


class ClientGoneTests(Served, _Base):
    def setUp(self):
        super().setUp()
        self.asked, self.stopped, self.end = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(self.end.set)
        self.listens = True

        def generate(**_kwargs):
            """Writes until it is stopped, as the MLX worker does; ``listens`` False: one that does not look."""
            self.asked.set()
            deadline = time.monotonic() + WAIT
            while not self.end.wait(0.01) and time.monotonic() < deadline:
                if self.listens and stop_asked():
                    self.stopped.set()
                    raise ReplyStopped("Stopped before the model had written anything more.")
            raise RuntimeError("nobody stopped it")

        self.runtime.generate = generate

    def start(self, path, body):
        self.asked.clear()
        connection = self.connect()
        connection.request("POST", path, json.dumps(body), {"Authorization": "Bearer test-token",
                                                            "Content-Type": "application/json"})
        self.assertTrue(self.asked.wait(WAIT))
        return connection

    def test_the_engine_is_told_when_the_client_leaves(self):
        for path, body in WHOLE:
            with self.subTest(path):
                self.stopped.clear()
                self.start(path, body).close()
                self.assertTrue(self.stopped.wait(WAIT))
                self.settled()
        log = [entry["message"] for entry in self.state.logs]
        self.assertFalse([line for line in log if "failed" in line], log)

    def test_a_normal_stop_of_the_server_does_not_wait_for_the_answer(self):
        self.listens = False  # the worst case
        connections = [self.start(path, body) for path, body in WHOLE]
        self.server.should_exit = True
        for connection in connections:
            response = connection.getresponse()
            self.assertEqual(response.status, 503)
            self.assertIn("stopped", json.loads(response.read())["detail"])
        running = [thread for thread in threading.enumerate() if getattr(thread, "_target", None) == self.server.run]
        self.wait_until(lambda: not any(thread.is_alive() for thread in running), "the server to end")

    def test_a_stop_is_heard_whichever_version_of_the_web_server_runs(self):
        """From uvicorn 0.58 on only the app's own server says it: a request that is open hears nothing from uvicorn."""
        def as_later_versions(protocol):
            protocol.cycle.keep_alive = False

        for protocol in {type(connection) for connection in self.open_connections()}:
            patch = mock.patch.object(protocol, "shutdown", as_later_versions)
            patch.start()
            self.addCleanup(patch.stop)
        self.test_a_normal_stop_of_the_server_does_not_wait_for_the_answer()

    def open_connections(self):
        connection = self.connect()
        connection.request("GET", "/api/health")
        connection.getresponse().read()
        found = list(self.server.server_state.connections)  # it stays open for the next request
        self.assertTrue(found)
        connection.close()
        self.wait_until(lambda: not self.server.server_state.connections, "that connection to close")
        return found

    def test_an_answer_in_time_and_an_error_are_as_before(self):
        self.end.set()
        for path, body in WHOLE:
            connection = self.connect()
            response = self.send(connection, path, body)
            self.assertEqual((response.status, json.loads(response.read())), (500, {"detail": "nobody stopped it"}))
            connection.close()
        self.settled()


class GoneWhileLoadingTests(Served, ApiLoadTests):
    """A request that waits for a model has not asked its engine yet, and must not once its client has gone."""

    def test_nothing_is_written_for_a_client_that_left_during_the_load(self):
        page = self.load(ALPHA)
        engine = self.loading()
        for path, body in (*WHOLE, ("/v1/chat/completions", {**HI, "stream": True})):
            for model in (BETA, None):
                connection = self.connect()
                connection.request("POST", path, json.dumps({**body, "model": model}), {
                    "Authorization": "Bearer test-token", "Content-Type": "application/json"})
                self.wait_until(lambda: self.state.active_requests == 1, "the request to be counted")
                connection.close()
                self.wait_until(lambda: self.state.active_requests == 0, "the request to give up")
        engine.go.set()
        self.assertEqual(page().status_code, 200)

    def test_one_that_waits_for_its_turn_gives_up_too(self):
        from backend_service.state.openai_compat import _AUTOMATIC_LOAD

        with _AUTOMATIC_LOAD:  # another request is about to load its model
            connection = self.connect()
            connection.request("POST", "/v1/chat/completions", json.dumps({**HI, "model": BETA}), {
                "Authorization": "Bearer test-token", "Content-Type": "application/json"})
            self.wait_until(lambda: self.state.active_requests == 1, "the request to be counted")
            connection.close()
            self.wait_until(lambda: self.state.active_requests == 0, "the request to give up")
        self.assertEqual(self.engines, [])

    def test_nor_for_one_whose_own_load_was_running(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                connection = self.connect()
                connection.request("POST", "/v1/chat/completions", json.dumps({**HI, "model": ALPHA, "stream": stream}), {
                    "Authorization": "Bearer test-token", "Content-Type": "application/json"})
                engine = self.loading(len(self.engines))
                engine.generate = engine.stream_generate = mock.Mock(side_effect=AssertionError("asked"))
                connection.close()
                time.sleep(0.5)  # for the server to notice; were it later, the assertion below would say so
                engine.go.set()
                self.wait_until(lambda: self.state.active_requests == 0, "the request to give up")
                self.assertEqual(self.runtime.loaded_model.ref, ALPHA)  # the load itself is of use
                engine.generate.assert_not_called()
                self.runtime.unload_model()


for inherited in [name for name in dir(ApiLoadTests) if name.startswith("test_")]:
    setattr(GoneWhileLoadingTests, inherited, None)


class _Server(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        server = self.server
        self.rfile.read(int(self.headers["Content-Length"]))
        server.asked.set()
        if self.path == "/slow":
            server.left = self.connection.recv(1)  # b"" once the other side has closed
            server.gone.set()
            return
        if self.path == "/late":
            server.go.wait(WAIT)
        self.send_response(400 if self.path == "/refused" else 200)
        self.end_headers()
        self.wfile.write(b'{"a": 1}')

    def log_message(self, *_args):
        pass


class StoppableRequestTests(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Server)
        self.server.asked, self.server.gone, self.server.go = threading.Event(), threading.Event(), threading.Event()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.go.set)

    def open(self, path, timeout=WAIT):
        return open_stoppable(urllib.request.Request(
            f"http://127.0.0.1:{self.server.server_port}{path}", data=b"{}", method="POST"), timeout=timeout)

    def test_the_connection_closes_when_nobody_wants_the_reply(self):
        with stoppable(self.server.asked.is_set), self.assertRaises(ReplyStopped):
            self.open("/slow")
        self.assertTrue(self.server.gone.wait(WAIT))
        self.assertEqual(self.server.left, b"")

    def test_a_reply_that_is_wanted_arrives_however_late(self):
        threading.Timer(0.6, self.server.go.set).start()  # longer than one look
        with stoppable(lambda: False):
            self.assertEqual(self.open("/late").read(), b'{"a": 1}')
            self.assertEqual(self.open("/now").read(), b'{"a": 1}')
            with self.assertRaises(urllib.error.HTTPError) as refused:
                self.open("/refused")
        self.assertEqual((refused.exception.code, refused.exception.read()), (400, b'{"a": 1}'))

    def test_an_engine_ends_its_reply_but_not_the_question_whether_it_is_ready(self):
        """A client that left while a model loaded must not end the load."""
        address = f"http://127.0.0.1:{self.server.server_port}"
        with stoppable(lambda: True):
            with self.assertRaises(ReplyStopped):
                _http_json(address + "/slow", payload={})
        with mock.patch("urllib.request.urlopen") as usual, stoppable(lambda: True):
            usual.return_value.__enter__.return_value.read.return_value = b'{"ready": true}'
            self.assertEqual(_http_json(address + "/ready"), {"ready": True})

    def test_the_time_limit_and_a_server_that_is_not_there(self):
        with stoppable(lambda: False):
            with self.assertRaises(TimeoutError):
                self.open("/late", timeout=0.3)
            self.server.shutdown()
            self.server.server_close()
            with self.assertRaises(urllib.error.URLError):
                self.open("/now")

    def test_without_a_way_to_stop_it_is_the_usual_call(self):
        with mock.patch("urllib.request.urlopen", return_value="reply") as usual:
            self.assertEqual(self.open("/now", timeout=7), "reply")
        self.assertEqual(usual.call_args.kwargs, {"timeout": 7})


if __name__ == "__main__":
    unittest.main()
