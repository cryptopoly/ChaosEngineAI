"""CHAT-07: a request longer than the model itself can read is refused by the MLX worker before its first step, as the
server engines refuse one longer than their context. One longer than the loaded context only is answered as before."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import mlx_worker, mlx_worker_generate, mlx_worker_io
from backend_service.helpers.request_guards import ContextFull
from backend_service.inference.jsonrpc import JsonRpcProcess


class _Words:
    """One token a word."""

    def encode(self, text):
        return text.split()


def worker(**config):
    state = mlx_worker.WorkerState()
    state.model, state.tokenizer, state.config, state.context_tokens = object(), _Words(), config, 10
    return state


def request(words, op="generate", **more):
    history = [{"role": "user", "text": "earlier " * 20}, {"role": "assistant", "text": "answer"}]
    return {"op": op, "prompt": "word " * words, "history": history, "systemPrompt": "Be brief.", **more}


class RefusedTests(unittest.TestCase):
    def begins(self, state, asked):
        """Whether the worker begins to answer; it gets no further here."""
        started = mock.Mock(side_effect=ZeroDivisionError)
        names = ("generate_standard", "_build_prompt_text")
        with mock.patch.multiple(mlx_worker_generate, **dict.fromkeys(names, started)), \
                mock.patch.multiple(state, _generate_multimodal=started, _stream_generate_multimodal=started,
                                    _generate_dflash=started):
            with self.assertRaises((ZeroDivisionError, ContextFull)) as raised:
                getattr(mlx_worker_generate, asked["op"])(state, asked)
        return isinstance(raised.exception, ZeroDivisionError), raised.exception

    def test_longer_than_the_model_can_read_is_refused_before_the_first_step(self):
        for config in ({"max_position_embeddings": 100}, {"text_config": {"max_position_embeddings": 100}}):
            for more in ({}, {"is_multimodal": True}, {"speculative_decoding": True, "_dflash_generator": object()}):
                for op in ("generate", "stream_generate"):
                    with self.subTest(op, config=config, state=more):
                        state = worker(**config)
                        vars(state).update(more)
                        began, why = self.begins(state, request(178, op))
                        self.assertFalse(began)
                        self.assertEqual(why.excess, 201 - 100)
                        self.assertIn("about 201 tokens, but this model can read 100", str(why))

    def test_longer_than_the_loaded_context_only_is_answered(self):
        self.assertTrue(self.begins(worker(max_position_embeddings=100), request(70))[0])
        self.assertTrue(self.begins(worker(), request(1000))[0])  # the model does not say what it can read

    def test_the_tools_count_too(self):
        tool = {"type": "function", "function": {"name": "f", "description": "does " * 100, "parameters": {}}}
        self.assertFalse(self.begins(worker(max_position_embeddings=100), request(5, tools=[tool]))[0])

    def test_a_short_request_is_not_counted(self):
        state = worker(max_position_embeddings=1000)
        state.tokenizer = SimpleNamespace(encode=mock.Mock(side_effect=AssertionError))
        self.assertTrue(self.begins(state, request(10))[0])


class ToldTests(unittest.TestCase):
    """The app gets it as what it is, so that the chat sends less of what came before (see ``SentThread``)."""

    def test_the_worker_writes_how_many_tokens_too_many(self):
        state = worker(max_position_embeddings=100)
        written = []
        lines = SimpleNamespace(buffer=io.BytesIO(json.dumps({**request(178), "id": 1}).encode() + b"\n"))
        with mock.patch.object(mlx_worker, "WorkerState", return_value=state), mock.patch.object(sys, "stdin", lines), \
                mock.patch.object(mlx_worker, "_emit", written.append), mock.patch.object(mlx_worker_io, "_emit", written.append):
            mlx_worker.serve()
        self.assertEqual([(line["ok"], line["excess"]) for line in written], [(False, 101)])

    def test_the_app_raises_it_again(self):
        script = textwrap.dedent("""
            import json, sys
            for line in sys.stdin:
                asked = json.loads(line)
                if asked["op"] != "cancel":
                    more = {"excess": 7} if asked["op"] == "long" else {}
                    print(json.dumps({"ok": False, "error": asked["op"], **more}), flush=True)
        """)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fake_worker.py"
            path.write_text(script, encoding="utf-8")
            process = JsonRpcProcess([sys.executable, str(path)], timeout=60)
            self.addCleanup(process.close, force=True)
            with self.assertRaises(ContextFull) as raised:
                process.request({"op": "long"})
            self.assertEqual((str(raised.exception), raised.exception.excess), ("long", 7))
            with self.assertRaises(RuntimeError) as raised:
                process.request({"op": "other"})
            self.assertNotIsInstance(raised.exception, ContextFull)
            process.close(force=True)
