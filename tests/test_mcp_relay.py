import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import uvicorn

from backend_service.app import create_app
from backend_service.mcp_bridge import access
from backend_service.mcp_bridge.jobs import STORE
from backend_service.mcp_bridge.tools import TOOLS
from tests.fixtures.local_http import LocalHTTPServer

CLI = Path(__file__).resolve().parents[1] / "scripts" / "chaosengine-cli"
LINES = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "system_status", "arguments": {}}},
    # With a progress token the app answers with an event stream (AA-02).
    {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
     "params": {"name": "wait_for_job", "arguments": {"job_id": "none"}, "_meta": {"progressToken": "p"}}},
]


def relay(port: int) -> list[dict]:
    result = subprocess.run(
        [sys.executable, str(CLI), "--port", str(port), "mcp"],
        input="\n".join(json.dumps(m) for m in LINES) + "\n",
        capture_output=True, text=True, timeout=60,
    )
    return sorted((json.loads(line) for line in result.stdout.splitlines()), key=lambda reply: reply["id"])


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class McpRelayTests(unittest.TestCase):
    def test_app_not_running_says_start_it(self):
        replies = relay(free_port())
        self.assertEqual([r["id"] for r in replies], [1, 2, 3, 4])
        self.assertIn("result", replies[0])
        self.assertIn("Start ChaosEngineAI", replies[1]["error"]["message"])
        self.assertTrue(replies[2]["result"]["isError"])
        self.assertIn("Start ChaosEngineAI", replies[2]["result"]["content"][0]["text"])

    def test_forwards_to_running_app(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(access, "_path", lambda: Path(tmp.name) / "a.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(create_app(api_token="app-token"), host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(setattr, server, "should_exit", True)
        for _ in range(300):
            if server.started:
                break
            time.sleep(0.1)
        self.assertTrue(server.started)

        off = relay(port)
        self.assertEqual(len(off[1]["result"]["tools"]), len(TOOLS))
        self.assertIn("Agent access is off", off[2]["result"]["content"][0]["text"])

        access.set_enabled(True)
        on = relay(port)
        self.assertFalse(on[2]["result"]["isError"])
        self.assertIn("freeMemoryGb", on[2]["result"]["content"][0]["text"])
        self.assertIn("list_jobs", on[3]["result"]["content"][0]["text"])
        self.wait_for_a_real_job(port)

    def wait_for_a_real_job(self, port: int) -> None:
        """AA-02 end to end: the real app, the real relay, and a job that ends once its progress was read."""
        read = threading.Event()
        job = STORE.submit("storyboard", "a stand-in", lambda: (read.wait(60) and {} or {"never": "read"}, []))
        relayed = subprocess.Popen([sys.executable, str(CLI), "--port", str(port), "mcp"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE)
        self.addCleanup(relayed.wait, 60)
        self.addCleanup(relayed.stdout.close)
        self.addCleanup(relayed.kill)
        for message in (call(1, "wait_for_job", arguments={"job_id": job.id, "timeout_seconds": 60}, _meta={"progressToken": "p"}),
                        {"jsonrpc": "2.0", "id": 2, "method": "ping"}):
            relayed.stdin.write(json.dumps(message).encode() + b"\n")
        relayed.stdin.close()
        lines = [json.loads(relayed.stdout.readline())]
        while not (any("method" in line for line in lines) and any(line.get("id") == 2 for line in lines)):
            lines.append(json.loads(relayed.stdout.readline()))
        self.assertFalse(job.done.is_set())  # progress and the ping's answer came while the job was running
        read.set()
        lines += map(json.loads, relayed.stdout)
        self.assertEqual(lines[-1]["id"], 1)
        self.assertIn('"state": "done"', lines[-1]["result"]["content"][0]["text"])
        self.assertEqual([line["id"] for line in lines if "id" in line], [2, 1])


class ManyCallers(LocalHTTPServer):
    request_queue_size = 64  # with the usual 5, Windows refuses some of twelve callers at once


class App(BaseHTTPRequestHandler):
    """A stand-in for the app: ``answer`` of the test writes the reply to one /mcp message."""

    test: "OneCallBesideAnotherTests"

    def log_message(self, *_args):
        pass

    def body(self, payload, code: int = 200) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()

    def event(self, payload) -> None:
        self.wfile.write(b"event: message\ndata: " + json.dumps(payload).encode() + b"\n\n")

    def do_GET(self):
        self.body({"apiToken": self.test.key})

    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != f"Bearer {self.test.accepted}":
            self.body({"detail": "Unauthorized."}, 401)
        else:
            self.test.answer(self, message)


def result(message: dict, text: str = "") -> dict:
    return {"jsonrpc": "2.0", "id": message["id"], "result": text or message["method"]}


def progress(value: int) -> dict:
    return {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progressToken": "p", "progress": value}}


def call(rpc_id, name: str, **params) -> dict:
    return {"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call", "params": {"name": name, "arguments": {}, **params}}


class OneCallBesideAnotherTests(unittest.TestCase):
    """AA-02. Nothing here waits for a time: the stand-in answers when the test has seen what must come first."""

    key = accepted = "k1"

    def setUp(self):
        handler = type("Handler", (App,), {"test": self})
        server = ManyCallers(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        env = {k: v for k, v in os.environ.items() if k != "CHAOSENGINE_API_TOKEN"}
        self.relay = subprocess.Popen(
            [sys.executable, str(CLI), "--port", str(server.server_address[1]), "mcp"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.addCleanup(self.relay.wait, 60)
        self.addCleanup(self.relay.stdout.close)
        self.addCleanup(self.relay.kill)

    def send(self, *messages) -> None:
        for message in messages:
            self.relay.stdin.write((message if isinstance(message, bytes) else json.dumps(message).encode()) + b"\n")
        self.relay.stdin.flush()

    def read(self) -> dict:
        return json.loads(self.relay.stdout.readline())

    def rest(self) -> list[dict]:
        self.relay.stdin.close()
        return [json.loads(line) for line in self.relay.stdout]

    def test_progress_is_passed_on_as_it_arrives(self):
        seen = threading.Semaphore(0)

        def answer(app, message):
            app.start_stream()
            for value in (1, 2, 3):
                app.event(progress(value))
                self.assertTrue(seen.acquire(timeout=60))
            app.event(result(message, "done \u2028 Gr\u00fc\u00dfe"))

        self.answer = answer
        self.send(call("a", "wait_for_job", _meta={"progressToken": "p"}))
        for value in (1, 2, 3):
            self.assertEqual(self.read(), progress(value))
            seen.release()
        self.assertEqual(self.read(), {"jsonrpc": "2.0", "id": "a", "result": "done \u2028 Gr\u00fc\u00dfe"})
        self.assertEqual(self.rest(), [])

    def test_a_long_wait_holds_up_neither_a_ping_nor_the_cancel(self):
        cancelled = threading.Event()

        def answer(app, message):
            name = message.get("params", {}).get("name")
            if name == "wait_for_job":
                self.assertTrue(cancelled.wait(60))
            elif name == "cancel_job":
                cancelled.set()
            app.body(result(message, name or "pong"))

        self.answer = answer
        self.send(call(1, "wait_for_job"), {"jsonrpc": "2.0", "id": 2, "method": "ping"})
        self.assertEqual(self.read(), {"jsonrpc": "2.0", "id": 2, "result": "pong"})
        self.send(call(3, "cancel_job"))
        self.assertEqual({(r["id"], r["result"]) for r in (self.read(), self.read())}, {(3, "cancel_job"), (1, "wait_for_job")})

    def test_calls_that_change_something_keep_their_order(self):
        came = []

        def answer(app, message):
            came.append(message["id"])
            app.body(result(message))

        self.answer = answer
        self.send(*(call(n, "storyboard_shot") for n in range(20)))
        self.assertEqual([r["id"] for r in self.rest()], list(range(20)))
        self.assertEqual(came, list(range(20)))

    def test_many_calls_at_once_each_get_their_own_answer_on_a_line_of_its_own(self):
        together = threading.Barrier(12)

        def answer(app, message):
            together.wait(60)  # all twelve are open before the first is answered
            app.start_stream()
            for value in range(20):
                app.event({**progress(value), "of": message["id"]})
            app.event(result(message, f"{message['id']}:" + "x" * 50_000))

        self.answer = answer
        self.send(*(call(n, "job_status", _meta={"progressToken": "p"}) for n in range(12)))
        lines = self.rest()
        self.assertEqual(len(lines), 12 * 21)
        answers = {r["id"]: r["result"] for r in lines if "result" in r}
        self.assertEqual({k: v.split(":")[0] for k, v in answers.items()}, {n: str(n) for n in range(12)})
        for n in range(12):
            self.assertEqual([r["params"]["progress"] for r in lines if r.get("of") == n], list(range(20)))

    def test_a_progress_token_the_app_does_not_take_brings_the_plain_answer(self):
        self.answer = lambda app, message: app.body(result(message, "plain"))
        self.send(call(1, "wait_for_job", _meta={"progressToken": {"not": "a token"}}))
        self.assertEqual([r["result"] for r in self.rest()], ["plain"])

    def test_a_new_key_is_read_after_the_app_started_again(self):
        self.answer = lambda app, message: app.body(result(message, "in"))
        self.send(call(1, "job_status"))
        self.assertEqual(self.read()["result"], "in")
        self.key = self.accepted = "k2"
        self.send(*(call(n, "job_status", _meta={"progressToken": "p"}) for n in range(2, 8)))
        self.assertEqual({r["id"]: r["result"] for r in self.rest()}, dict.fromkeys(range(2, 8), "in"))

    def test_a_refused_key_is_an_answer_to_every_call(self):
        self.accepted = "another"
        self.send(call(1, "wait_for_job", _meta={"progressToken": "p"}), {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                  {"jsonrpc": "2.0", "method": "notifications/initialized"})
        replies = {r["id"]: r["error"]["message"] for r in self.rest()}
        self.assertEqual(set(replies), {1, 2})
        self.assertTrue(all("refused the token" in text for text in replies.values()), replies)

    def test_an_answer_that_breaks_off_is_an_error_with_the_id(self):
        def answer(app, message):
            app.start_stream()
            app.event(progress(1))
            app.wfile.write(b"data: {\"jsonrpc\": \"2.0\", \"id\"")

        self.answer = answer
        self.send(call(7, "wait_for_job", _meta={"progressToken": "p"}))
        first, last = self.rest()
        self.assertEqual(first, progress(1))
        self.assertEqual((last["id"], last["error"]["code"]), (7, -32000))

    def test_what_is_no_message_does_not_end_the_relay(self):
        self.answer = lambda app, message: app.body(result(message, "in"))
        self.send(b"{not json", b"[" * 100_000, b"\xff\xfe\xff", call(1, "job_status"))
        replies = self.rest()
        self.assertEqual([r["error"]["code"] for r in replies if "error" in r], [-32700] * 3)
        self.assertEqual([r["result"] for r in replies if "result" in r], ["in"])


class TwoCallsAtARestartTests(unittest.TestCase):
    def test_a_call_with_the_old_key_leaves_the_new_one_that_another_call_has_read(self):
        loader = SourceFileLoader("chaosengine_cli_relay", str(CLI))
        cli = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
        loader.exec_module(cli)
        for when in ("reading the key", "asking"):
            with self.subTest(the_other_call_comes_while=when):
                sent = []

                class Shared(dict):
                    def __getitem__(self, name):
                        value = super().__getitem__(name)
                        if when == "reading the key":
                            self[name] = "new"
                        return value

                state = Shared(token="old")

                def urlopen(request, timeout):
                    sent.append(request.get_header("Authorization"))
                    if sent[-1] == "Bearer new":
                        return "the answer"
                    if when == "asking":
                        state["token"] = "new"
                    raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

                with mock.patch.object(cli.urllib.request, "urlopen", urlopen), \
                        mock.patch.object(cli, "_mcp_token", side_effect=AssertionError("the key was read again")):
                    answer = cli._mcp_post(SimpleNamespace(host="127.0.0.1", port=1), {}, state)
                self.assertEqual((answer, sent, dict(state)), ("the answer", ["Bearer old", "Bearer new"], {"token": "new"}))


class NotRunningTests(unittest.TestCase):
    def test_odd_messages_while_the_app_is_closed(self):
        lines = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": [1]},
            [{"jsonrpc": "2.0", "id": 2, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/initialized"}],
            [{"jsonrpc": "2.0", "method": "notifications/initialized"}],
            "text",
        ]
        done = subprocess.run([sys.executable, str(CLI), "--port", str(free_port()), "mcp"],
                              input="\n".join(map(json.dumps, lines)), capture_output=True, text=True, timeout=60)
        first, second = map(json.loads, done.stdout.splitlines())
        self.assertEqual(first["result"]["protocolVersion"], "2025-03-26")
        self.assertEqual(second, [{"jsonrpc": "2.0", "id": 2, "result": {}}])
        self.assertEqual((done.returncode, done.stderr), (0, ""))


if __name__ == "__main__":
    unittest.main()
