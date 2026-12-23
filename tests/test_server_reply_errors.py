"""BC-02: a local model server that dies or reports an error, before or in the middle of a reply.

The real engines talk to a small HTTP server here, over real sockets, so the failures are the ones the app sees: a
closed connection before the headers, a stream cut in the middle, an ``error`` event, a stream that just ends.
"""

from __future__ import annotations

import http.server
import json
import socket
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from backend_service.inference.base import BackendCapabilities, LoadedModelInfo
from backend_service.inference.llama_cpp_engine import LlamaCppEngine
from backend_service.inference.mtplx_engine import MtplxEngine
from backend_service.inference.vllm_venv_engine import VllmVenvEngine
from backend_service.inference.vllm_wsl_engine import VllmWslEngine
from tests.fixtures.local_http import LocalHTTPServer

_WORDS = "one two three "


class _FakeServer(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # noqa: D102 - quiet
        pass

    def _drop(self):
        self.close_connection = True
        self.connection.shutdown(socket.SHUT_RDWR)

    def _send(self, text: str):
        body = text.encode()
        self.wfile.write(b"%x\r\n" % len(body) + body + b"\r\n")
        self.wfile.flush()

    def do_POST(self):  # noqa: N802 - http.server's name
        self.rfile.read(int(self.headers["Content-Length"]))
        mode = self.server.mode
        if mode == "dies_reading_the_prompt":
            return self._drop()
        if mode == "dies_in_the_body":  # a non-streamed reply cut short
            self.send_response(200)
            self.send_header("Content-Length", "5000")
            self.end_headers()
            self.wfile.write(b'{"choices": [')
            self.wfile.flush()
            return self._drop()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if mode.startswith("slow"):  # a role, a long read of the prompt, then the words one by one
            self._send("data: " + json.dumps({"choices": [{"delta": {"role": "assistant", "content": None}}]}) + "\n\n")
            time.sleep(2.2)
        for word in _WORDS.split():
            if mode.startswith("slow"):
                time.sleep(1.1)
            self._send("data: " + json.dumps({"choices": [{"delta": {"content": word + " "}}]}) + "\n\n")
        if mode == "slow_then_silent":
            self.server.over.wait(30)
        if mode == "slow":
            self._send("data: [DONE]\n\n")
        if mode == "dies_mid_reply":
            return self._drop()
        if mode == "error_event":
            self._send("data: " + json.dumps({"error": {"code": 500, "message": "Compute error.", "type": "server_error"}})
                       + "\n\n")
        if mode == "old_error_event":  # older llama.cpp builds name the event in the field
            self._send("error: " + json.dumps({"code": 500, "message": "Compute error.", "type": "server_error"}) + "\n\n")
        if mode == "finished_without_done":
            self._send("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "length"}]}) + "\n\n")
        if mode == "done_only":
            self._send("data: [DONE]\n\n")
        self._send("")


def _engines(port: int):
    caps = BackendCapabilities(
        pythonExecutable="", mlxAvailable=False, mlxLmAvailable=False, mlxUsable=False,
        ggufAvailable=True, llamaServerPath="llama-server",
    )
    for cls in (LlamaCppEngine, VllmVenvEngine, VllmWslEngine, MtplxEngine):
        engine = cls(caps)
        engine.port = port
        engine.process = mock.Mock(poll=mock.Mock(return_value=None))
        engine.loaded_model = LoadedModelInfo(
            ref="org/model", name="m", backend="auto", source="library", engine=cls.__name__,
            cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False,
            fitModelInMemory=True, contextTokens=4096, loadedAt="now",
        )
        yield engine


_REQUEST = {"prompt": "hi", "history": [], "system_prompt": None, "max_tokens": 50, "temperature": 0.2}


class ServerReplyErrorTests(unittest.TestCase):
    def setUp(self):
        self.server = LocalHTTPServer(("127.0.0.1", 0), _FakeServer)
        self.server.daemon_threads = True
        self.server.mode = ""
        self.server.over = threading.Event()
        self.addCleanup(self.server.over.set)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def _stream(self, engine):
        chunks, error = [], None
        try:
            for chunk in engine.stream_generate(**_REQUEST):
                chunks.append(chunk)
        except RuntimeError as exc:
            error = str(exc)
        return "".join(c.text or "" for c in chunks), [c for c in chunks if c.done], error

    def test_a_server_that_dies_before_the_first_token_is_a_readable_error(self):
        self.server.mode = "dies_reading_the_prompt"
        for engine in _engines(self.server.server_port):
            with self.subTest(type(engine).__name__):
                text, done, error = self._stream(engine)
                self.assertEqual((text, done), ("", []))
                self.assertIn("stopped before the reply was finished", error or "")

    def test_a_reply_cut_in_the_middle_is_an_error_not_a_finished_reply(self):
        for mode in ("dies_mid_reply", "ends_with_no_reason"):
            self.server.mode = mode
            for engine in _engines(self.server.server_port):
                with self.subTest(mode=mode, engine=type(engine).__name__):
                    text, done, error = self._stream(engine)
                    self.assertEqual((text, done), (_WORDS, []))
                    self.assertIn("stopped before the reply was finished", error or "")

    def test_an_error_event_is_raised_with_the_servers_words(self):
        for mode in ("error_event", "old_error_event"):
            self.server.mode = mode
            for engine in _engines(self.server.server_port):
                with self.subTest(mode=mode, engine=type(engine).__name__):
                    text, done, error = self._stream(engine)
                    self.assertEqual((text, done, error), (_WORDS, [], "Compute error."))

    def test_a_finish_reason_or_the_done_line_alone_ends_a_reply(self):
        for mode, reason in (("finished_without_done", "length"), ("done_only", "stop")):
            self.server.mode = mode
            for engine in _engines(self.server.server_port):
                with self.subTest(mode=mode, engine=type(engine).__name__):
                    text, done, error = self._stream(engine)
                    self.assertEqual((text, error), (_WORDS, None))
                    self.assertEqual([c.finish_reason for c in done], [reason])

    def test_a_non_streamed_call_gets_the_same_error(self):
        for mode in ("dies_reading_the_prompt", "dies_in_the_body"):
            self.server.mode = mode
            for engine in _engines(self.server.server_port):
                with self.subTest(mode=mode, engine=type(engine).__name__):
                    with self.assertRaisesRegex(RuntimeError, "stopped before the reply was finished"):
                        engine.generate(**_REQUEST)

    def test_silence_is_judged_from_the_last_token_and_not_while_the_prompt_is_read(self):
        """BC-03: at most 2 s of silence between two tokens. The prompt takes 2.2 s and the words come 1.1 s apart, 2.2 s
        from the first to the last, so a busy computer has 0.9 s to spare. All engines at once, to keep it short."""
        limit = mock.patch("backend_service.inference._server_reply.MID_REPLY_SILENCE_SECONDS", 2.0)
        limit.start()
        self.addCleanup(limit.stop)
        engines = list(_engines(self.server.server_port))
        with ThreadPoolExecutor(len(engines)) as pool:
            self.server.mode = "slow"
            finished = list(pool.map(self._stream, engines))
            self.server.mode = "slow_then_silent"
            silent = list(pool.map(self._stream, engines))
        for engine, (text, done, error), (text2, done2, error2) in zip(engines, finished, silent):
            with self.subTest(type(engine).__name__):
                self.assertEqual((text, len(done), error), (_WORDS, 1, None))
                self.assertEqual((text2, done2), (_WORDS, []))
                self.assertIn("stopped in the middle of the reply", error2 or "")

    def test_a_silent_server_still_times_out(self):
        for engine in _engines(self.server.server_port):
            for failure in (TimeoutError("timed out"),):
                with self.subTest(type(engine).__name__), mock.patch("urllib.request.urlopen", side_effect=failure):
                    with self.assertRaisesRegex(RuntimeError, "sent nothing for 30 minutes"):
                        list(engine.stream_generate(**_REQUEST))
                    with self.assertRaisesRegex(RuntimeError, "no reply in time"):
                        engine.generate(**_REQUEST)


if __name__ == "__main__":
    unittest.main()
