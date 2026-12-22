"""Stop reaches the MLX worker (chat-end QA 6): it ends the reply after the token or the part of the prompt it is at, so
the next one starts at once, and the prompt cache it keeps is right or gone."""
from __future__ import annotations

import importlib.util
import inspect
import io
import json
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest import mock

from backend_service import mlx_worker, mlx_worker_cancel as cancel
from backend_service.inference._reply_stop import ReplyStopped, stoppable
from backend_service.inference.jsonrpc import JsonRpcProcess
from backend_service.inference.mlx_engine import MLXWorkerEngine
from tests.test_chat_turn_ends import _Base

ROOT = Path(__file__).resolve().parents[1]
_HAS_MLX = importlib.util.find_spec("mlx_lm") is not None

# The worker's own loop with work that only sleeps: ``read`` steps of the prompt, ``n`` tokens, 0.05 s each; ``slow`` is
# how many seconds it takes to notice a stop between two tokens. A chat's message says the same: "name n=5 slow=1" (the
# last line of the prompt; a message that got no answer comes before it).
# ``log`` gets how each request ended.
_WORKER = textwrap.dedent(
    """
    import sys, time
    from backend_service import mlx_worker, mlx_worker_cancel as cancel
    from backend_service.mlx_worker_io import _emit, _install_stdio_redirect

    class State:
        _persist_cache = "kept"

        def handle(self, request):
            if "name" not in request:
                name, *work = request["prompt"].splitlines()[-1].split()
                request.update(name=name, **{key: int(value) for key, value in (part.split("=") for part in work)})
            how = "whole"
            try:
                for _ in range(request.get("read", 0)):
                    time.sleep(0.05)
                    cancel.check()
                for i in range(request.get("n", 0)):
                    time.sleep(0.05)
                    if request["op"] == "stream_generate":
                        _emit({"ok": True, "chunk": {"text": f"{request['name']}{i} "}})
                    if cancel.asked():
                        how = "stopped"
                        time.sleep(request.get("slow", 0))
                        break
            except cancel.RequestCancelled:
                how = "stopped reading"
                raise
            finally:
                print(request["name"], how, file=log, flush=True)
            if request["op"] == "stream_generate":
                _emit({"ok": True, "done": True, "result": {"name": request["name"]}})
                return None
            return {"name": request["name"], "cache": self._persist_cache}

    log = open(sys.argv[1], "a")
    mlx_worker.WorkerState = State
    _install_stdio_redirect()
    mlx_worker.serve()
    """
)


class _WithWorker(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "worker.py"
        script.write_text(_WORKER, encoding="utf-8")
        self.log = Path(tmp.name) / "log.txt"
        path = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
        with mock.patch.dict(os.environ, {"PYTHONPATH": path}):
            self.worker = JsonRpcProcess([sys.executable, str(script), str(self.log)], timeout=20)
            self.addCleanup(lambda: self.worker.close(force=True))
            self.worker.request({"op": "generate", "name": "warm-up"})

    def ended(self) -> list[str]:
        return self.log.read_text(encoding="utf-8").splitlines()[1:]


class StoppedReplyTests(_WithWorker):
    """The app's side and the worker's loop, over a real pipe."""

    def stream(self, name: str, **work):
        return self.worker.stream_request({"op": "stream_generate", "name": name, **work})

    def assert_free(self) -> None:
        started = time.monotonic()
        self.assertEqual(self.worker.request({"op": "generate", "name": "next"})["name"], "next")
        self.assertLess(time.monotonic() - started, 2.0)

    def stopped_after(self, seconds: float, call):
        stop = threading.Event()
        threading.Timer(seconds, stop.set).start()
        with stoppable(stop.is_set):
            return call()

    def test_the_next_reply_does_not_wait_for_the_rest_of_a_stopped_one(self) -> None:
        reply = self.stream("long", n=2000)
        self.assertEqual(next(reply)["chunk"]["text"], "long0 ")
        reply.close()
        self.assert_free()
        self.assertEqual(self.ended(), ["long stopped", "next whole"])

    def test_stopped_while_the_prompt_is_read(self) -> None:
        with self.assertRaises(ReplyStopped):
            self.stopped_after(0.3, lambda: next(self.stream("long", read=2000)))
        self.assertIsNone(self.worker.request({"op": "generate", "name": "next"})["cache"])  # it held a part of the prompt
        self.assertEqual(self.ended(), ["long stopped reading", "next whole"])

    def test_a_reply_in_one_piece_stops_and_a_load_does_not(self) -> None:
        with self.assertRaises(ReplyStopped):
            self.stopped_after(0.3, lambda: self.worker.request({"op": "generate", "name": "long", "n": 2000}))
        deadline = time.monotonic() + 10.0  # a load that still waits for its turn may be stopped: nothing has begun
        while self.worker._worker._answers is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        loaded = self.stopped_after(0.1, lambda: self.worker.request_with_progress({"op": "load", "name": "load", "n": 16}))
        self.assertEqual(loaded["name"], "load")
        self.assertEqual(self.ended(), ["long stopped", "load whole"])

    def test_who_waits_behind_a_stopped_reply_hears_it_and_when_that_is_over(self) -> None:
        heard: list = []
        reply = self.stream("long", n=2000, slow=1.0)
        next(reply)
        with stoppable(lambda: False, heard.append):
            threading.Timer(0.6, reply.close).start()
            self.assertEqual(next(self.stream("next", n=1))["chunk"]["text"], "next0 ")
        self.assertEqual(heard, [True, False])
        with stoppable(lambda: False, heard.append):  # behind a whole reply there is nothing to say
            reply = self.stream("whole", n=12)
            next(reply)
            next(self.stream("next", n=1))
        self.assertEqual(heard, [True, False])

    def test_then_another_chats_reply_is_no_stopped_one(self) -> None:
        """The stopped reply ends and a third request gets the next turn: "finishing the stopped reply" is over then."""
        self.assertEqual(self.worker.request({"op": "generate", "name": "first"})["name"], "first")
        worker, heard = self.worker._worker, []

        def running(answers, left=None) -> None:
            with worker._turn:
                worker._answers, worker._left = answers, left
                worker._heard, worker._patience = time.monotonic(), 60.0

        def ask() -> None:
            with stoppable(lambda: False, heard.append):
                worker.ask({"op": "generate", "name": "next"}, first=60, after=60)

        stopped = Queue()
        running(stopped, left=stopped)
        waits = threading.Thread(target=ask, daemon=True)
        waits.start()
        for answers, expected in ((None, [True]), (Queue(), [True, False])):
            if answers is not None:
                running(answers, left=stopped)
            deadline = time.monotonic() + 5
            while heard != expected and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(heard, expected)
        self.assertTrue(waits.is_alive())
        running(None)
        waits.join(5)
        self.assertEqual((waits.is_alive(), heard), (False, [True, False]))

    def test_an_input_line_that_is_no_text_is_skipped_and_logged(self) -> None:
        """It ended the thread that reads, so the worker answered nothing any more."""
        answered: list = []
        lines = b"\xff\xfe\x80 not text\n\n" + json.dumps({"op": "generate", "id": 1}).encode() + b"\n"
        with mock.patch.object(sys, "stdin", io.TextIOWrapper(io.BytesIO(lines), encoding="utf-8")), \
                mock.patch.object(sys, "stderr", io.StringIO()) as log, \
                mock.patch.object(mlx_worker, "WorkerState", lambda: SimpleNamespace(handle=lambda request: request["id"])), \
                mock.patch.object(mlx_worker, "_emit", answered.append), \
                mock.patch.object(mlx_worker, "Thread", _RunNow):
            mlx_worker.serve()
        self.assertEqual([a.get("result") for a in answered], [1])
        self.assertIn("skipped", log.getvalue())

    def test_a_cancel_ends_the_request_it_names_and_no_other(self) -> None:
        def lines(*requests):
            return SimpleNamespace(buffer=[json.dumps(r).encode() + b"\n" for r in requests])

        self.addCleanup(cancel._asked.clear)
        stream = {"op": "stream_generate", "n": 3}
        answered: list = []
        with mock.patch.object(sys, "stdin", lines(
                {"op": "cancel", "id": 1}, {**stream, "id": 2}, {"op": "cancel", "id": 2}, {**stream, "id": 3}, stream)), \
                mock.patch.object(mlx_worker, "WorkerState", lambda: SimpleNamespace(
                    handle=lambda request: cancel.check() or {"id": request.get("id")})), \
                mock.patch.object(mlx_worker, "_emit", answered.append), \
                mock.patch.object(mlx_worker, "Thread", _RunNow):
            mlx_worker.serve()
        self.assertEqual([a["result"] for a in answered], [{"finishReason": "cancelled"}, {"id": 3}, {"id": None}])


class StoppedChatTests(_WithWorker, _Base):
    """The whole way: a chat, its engine, the pipe, the worker's loop."""

    def setUp(self) -> None:
        super().setUp()
        engine = MLXWorkerEngine(SimpleNamespace(pythonExecutable=sys.executable))
        engine.worker, engine.loaded_model = self.worker, self.runtime.loaded_model
        takes = inspect.signature(engine.stream_generate).parameters
        self.runtime.stream_generate = lambda **kwargs: engine.stream_generate(
            **{key: value for key, value in kwargs.items() if key in takes})

    def test_stop_then_send_answers_at_once_and_says_what_it_waits_for(self) -> None:
        for work, text in (("n=2000 slow=1", "long0 "), ("read=2000", None)):
            with self.subTest(work):
                self.log.write_text("warm-up whole\n", encoding="utf-8")
                thread = threading.Thread(target=self.stream, args=(f"long {work}",), daemon=True)
                before = self.asked_of_the_worker()
                thread.start()
                self.wait_until(lambda: self.asked_of_the_worker() > before, "the engine")
                time.sleep(0.4)
                self.client.post(f"/api/chat/generate/{self.session_id}/cancel")
                started = time.monotonic()
                events = self.stream("next n=2")
                self.assertLess(time.monotonic() - started, 5.0)
                thread.join(5.0)
                phases = [event["phase"] for event in events if "phase" in event]
                waited = ["prompt_eval", "finishing_stopped", "prompt_eval", "generating"]
                # A worker that lets go of the prompt at once leaves nothing to wait for; on a slow computer it may take a moment.
                self.assertIn(phases, [waited] if text else [waited, ["prompt_eval", "generating"]])
                self.assertEqual((events[-1]["done"], events[-1]["assistant"]["text"]), (True, "next0 next1 "))
                self.assertEqual([line.split()[0] for line in self.ended()], ["long", "next"])
                self.settled()
                replies = [m for m in self.saved()[-4 if text else -3:] if m["role"] == "assistant"]
                if text:
                    self.assertTrue(replies[0]["text"].startswith(text))
                    self.assertEqual(replies[0]["cut"], {"reason": "stopped"})
                self.assertEqual(replies[-1]["text"], "next0 next1 ")

    def asked_of_the_worker(self) -> int:
        return self.worker._worker._running_id


class _RunNow:
    """All of stdin is read before the first request starts."""

    def __init__(self, target, args, daemon):
        self.start = lambda: target(*args)


class _Numbers:
    """A tokenizer whose words are the token ids."""

    eos_token_id, bos_token, chat_template, clean_up_tokenization_spaces = 0, None, None, False

    def encode(self, text, **_):
        return [int(word) for word in text.split() if word.isdigit()]

    def decode(self, ids, **_):
        return "".join(f"{i} " for i in ids)

    def get_vocab(self):
        return {}

    def apply_chat_template(self, messages, **_):
        raise AssertionError("the tests give the prompt")


@unittest.skipUnless(_HAS_MLX, "mlx-lm is not installed")
class StoppedGenerationTests(unittest.TestCase):
    """Every way the worker writes a reply, on a tiny model with random weights."""

    PROMPT = [(7 * i) % 47 + 1 for i in range(300)]

    def setUp(self) -> None:
        import mlx.core as mx
        from mlx_lm.models import qwen3

        mx.random.seed(7)
        self.model = qwen3.Model(qwen3.ModelArgs(
            model_type="qwen3", hidden_size=32, num_hidden_layers=2, intermediate_size=64, num_attention_heads=2,
            rms_norm_eps=1e-6, vocab_size=48, num_key_value_heads=2, max_position_embeddings=4096, head_dim=16,
            tie_word_embeddings=True, rope_theta=10000.0))
        mx.eval(self.model.parameters())
        self.addCleanup(cancel.ended)

    def fresh_state(self):
        from mlx_lm.tokenizer_utils import TokenizerWrapper

        state = mlx_worker.WorkerState()
        state.model, state._loaded_model_ref = self.model, "tiny"
        state.tokenizer = TokenizerWrapper(_Numbers(), eos_token_ids=[0])
        return state

    def run_op(self, state, op: str, prompt: list[int], *, tokens: int = 24, stop_at: int | None = None, stop_reading=False):
        """The answer of one request. ``stop_at``: a cancel arrives while that token is written."""
        emitted: list = []
        checks = 0

        def asked():
            nonlocal checks
            checks += 1
            return stop_at is not None and checks > stop_at

        def check(*_):
            if stop_reading:
                raise cancel.RequestCancelled

        with mock.patch.object(cancel, "asked", asked), mock.patch.object(cancel, "check", check), \
                mock.patch("backend_service.mlx_worker_generate._emit", emitted.append), \
                mock.patch("backend_service.mlx_worker_generate._build_prompt_text",
                           lambda *a, **k: (" ".join(map(str, prompt)), None)):
            result = state.handle({"op": op, "maxTokens": tokens, "temperature": 0.0})
        if op == "generate":
            return result
        self.assertTrue(emitted[-1]["done"])
        return emitted[-1]["result"]

    def test_the_cache_of_a_stopped_reply_gives_the_next_one_the_same_words(self) -> None:
        for op in ("stream_generate", "generate"):
            with self.subTest(op):
                state = self.fresh_state()
                stopped = self.run_op(state, op, self.PROMPT, stop_at=5)
                self.assertEqual((stopped["finishReason"], stopped["completionTokens"]), ("cancelled", 6))
                kept = state._persist_tokens
                self.assertEqual((kept[:300], len(kept), state._persist_cache[0].offset), (self.PROMPT, 306, 306))
                follow_up = [*kept, 5, 9, 13]
                again = self.run_op(state, op, follow_up)
                self.assertEqual(len(state._persist_tokens), len(follow_up) + 24)
                fresh = self.fresh_state()
                self.assertEqual(self.run_op(fresh, op, follow_up)["completionTokens"], again["completionTokens"])
                self.assertEqual(state._persist_tokens, fresh._persist_tokens)

    def test_stopped_while_reading_nothing_is_swallowed_by_a_second_attempt(self) -> None:
        for op in ("stream_generate", "generate"):
            for hybrid in (False, True):
                with self.subTest(op, hybrid=hybrid), \
                        mock.patch("backend_service.mlx_worker_prompt_cache._snapshot_capable", return_value=hybrid), \
                        self.assertRaises(cancel.RequestCancelled):
                    self.run_op(self.fresh_state(), op, self.PROMPT, stop_reading=True)

    def test_speculative_decoding_stops_between_two_steps(self) -> None:
        reached: list = []

        def dflash(**_):
            for n in range(100):
                reached.append(n)
                if n == 3:
                    cancel.ask(1)
                yield object()  # a part of the prompt, or a cycle

        def ddtree(*, on_step, **_):
            for n in range(100):
                reached.append(n)
                if n == 3:
                    cancel.ask(1)
                on_step()

        modules = {
            "dflash_mlx": SimpleNamespace(), "dflash_mlx.engine": SimpleNamespace(),
            "dflash_mlx.engine.events": SimpleNamespace(SummaryEvent=type("S", (), {}), TokenEvent=type("T", (), {})),
            "dflash_mlx.runtime": SimpleNamespace(stream_dflash_generate=dflash),
            "dflash_mlx.runtime.context": SimpleNamespace(build_offline_runtime_context=lambda **_: None),
        }
        for budget in (0, 8):
            for op in ("stream_generate", "generate"):
                with self.subTest(op, budget=budget):
                    reached.clear()
                    state = self.fresh_state()
                    state.speculative_decoding, state.tree_budget = True, budget
                    state._dflash_generator = state._ddtree_draft = "draft"
                    cancel.started(1)
                    with mock.patch.dict(sys.modules, modules), \
                            mock.patch("backend_service.ddtree.generate_ddtree_mlx", ddtree), \
                            mock.patch("backend_service.mlx_worker_speculative._build_prompt_text",
                                       lambda *a, **k: ("1 2 3", None)), \
                            self.assertRaises(cancel.RequestCancelled):
                        state.handle({"op": op})
                    self.assertEqual(reached, [0, 1, 2, 3])
                    cancel.ended()

    def test_a_reply_about_a_picture_stops_between_two_tokens(self) -> None:
        reached: list = []

        def tokens(*_, **__):
            for n in range(100):
                reached.append(n)
                if n == 3:
                    cancel.ask(1)
                yield SimpleNamespace(text=f"{n} ", generation_tokens=n + 1, finish_reason=None)

        for op in ("stream_generate", "generate"):
            with self.subTest(op):
                reached.clear()
                emitted: list = []
                state = self.fresh_state()
                state.is_multimodal = True
                cancel.started(1)
                with mock.patch.dict(sys.modules, {"mlx_vlm": SimpleNamespace(stream_generate=tokens), "mlx_vlm.prompt_utils":
                                                   SimpleNamespace(apply_chat_template=lambda *a, **k: "p")}), \
                        mock.patch("backend_service.mlx_worker_multimodal._emit", emitted.append):
                    result = state.handle({"op": op, "prompt": "hi"}) or emitted[-1]["result"]
                self.assertEqual((reached, result["finishReason"], result["completionTokens"]), ([0, 1, 2, 3], "cancelled", 4))
                cancel.ended()

    def test_an_eval_stops_between_two_questions(self) -> None:
        from backend_service.mlx_worker_eval import CANCELLED_MESSAGE, raise_if_cancelled

        cancel.started(1)
        raise_if_cancelled({})
        cancel.ask(1)
        with self.assertRaisesRegex(RuntimeError, CANCELLED_MESSAGE):
            raise_if_cancelled({})


if __name__ == "__main__":
    unittest.main()
