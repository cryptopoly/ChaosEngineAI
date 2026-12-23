"""Stopping an engine's server: a load that waits for it ends with it, and one function ends every server.

Each wait runs here against a clock that only moves when the wait sleeps, so nothing depends on the computer's speed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types
import unittest
from unittest import mock

import psutil

from backend_service.helpers.stop_on_cancel import stop_process
from backend_service.inference import (
    _vllm_server,
    llama_cpp_engine,
    mtplx_engine,
    splash_engine,
    tensorfold_engine,
)
from backend_service.inference.controller import RuntimeController
from backend_service.inference.jsonrpc import JsonRpcProcess
from backend_service.inference.llama_cpp_engine import LlamaCppEngine
from backend_service.inference.mtplx_engine import MtplxEngine
from backend_service.inference.splash_engine import SplashEngine
from backend_service.inference.tensorfold_engine import TensorFoldEngine
from backend_service.inference.tensorfold_native_engine import TensorFoldNativeEngine
from backend_service.inference.vllm_venv_engine import VllmVenvEngine
from backend_service.inference.vllm_wsl_engine import VllmWslEngine

# engine, the module its wait lives in, what the wait is called with, the seconds a server gets to end and to be killed
ENGINES = [
    (LlamaCppEngine, llama_cpp_engine, (), [5, 5]),
    (MtplxEngine, mtplx_engine, (), [5, 5]),
    (VllmVenvEngine, _vllm_server, (), [10, 5]),
    (VllmWslEngine, _vllm_server, (), [10, 5]),
    (TensorFoldEngine, tensorfold_engine, ("Tide", None), [10, 10]),
    (TensorFoldNativeEngine, tensorfold_engine, ("Tide", None), [10, 10]),
    (SplashEngine, splash_engine, ("Tide", None), [10, 10]),
]


def running(**more) -> mock.Mock:
    return mock.Mock(pid=2 ** 22 + 1, poll=mock.Mock(return_value=None), **more)  # a pid no system gives out


class _Clock(types.SimpleNamespace):
    def __init__(self) -> None:
        super().__init__(now=0.0)

    def time(self) -> float:
        return self.now

    monotonic = time

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class LoadWaitTests(unittest.TestCase):
    """A load stood still for up to its whole limit once its server had been taken away while it waited."""

    def wait(self, engine, module, args, at_a_look=lambda: None) -> tuple[str, float]:
        """What the wait ended with and after how long; the server never answers, ``at_a_look`` runs when it is asked."""
        clock = _Clock()

        def answer(*_args, **_kwargs):
            at_a_look()
            raise ConnectionRefusedError("connection refused")

        with mock.patch.object(module, "time", clock), self.assertRaises(RuntimeError) as ended, \
                mock.patch.object(module, "_http_json", side_effect=answer), \
                mock.patch.object(sys.modules[type(engine).__module__], "_http_json", side_effect=answer, create=True):
            engine._wait_for_server(*args)
        return str(ended.exception), clock.now

    def test_it_ends_when_the_server_is_taken_away(self) -> None:
        for cls, module, args, _seconds in ENGINES:
            with self.subTest(cls.__name__):
                engine = cls(mock.Mock())
                engine.process, engine.port = running(), 9
                reason, after = self.wait(engine, module, args, engine.unload_model)
                self.assertEqual(reason, "Model load cancelled.")
                self.assertLess(after, 3)

    def test_it_ends_when_that_happened_while_the_server_was_being_started(self) -> None:
        """The cancel found no process yet and forgot the port the new server was about to use."""
        for cls, module, args, _seconds in ENGINES:
            with self.subTest(cls.__name__):
                engine = cls(mock.Mock())
                engine.port = 9
                engine.unload_model()
                engine.process = running()
                self.assertEqual(self.wait(engine, module, args), ("Model load cancelled.", 0))

    def test_a_server_that_ends_by_itself_still_says_why(self) -> None:
        for cls, module, args, _seconds in ENGINES:
            with self.subTest(cls.__name__):
                engine = cls(mock.Mock())
                engine.process, engine.port = mock.Mock(poll=mock.Mock(side_effect=[None, 1, 1, 1])), 9
                reason, after = self.wait(engine, module, args)
                self.assertNotIn("cancelled", reason)
                self.assertLess(after, 3)

    def test_a_second_cancel_that_finds_the_process_gone(self) -> None:
        """Through the whole load: the first cancel ended the server, the next one is sent before the load has looked."""
        controller = RuntimeController()
        engine = LlamaCppEngine(mock.Mock(ggufAvailable=True))
        clock, answers = _Clock(), []

        def cancel_twice(*_args, **_kwargs):
            answers.append(controller.cancel_load())
            with mock.patch.object(engine, "process_pid", return_value=engine.process.pid), \
                    mock.patch("psutil.Process", side_effect=psutil.NoSuchProcess(engine.process.pid)):
                answers.append(controller.cancel_load())
            raise ConnectionRefusedError("connection refused")

        command = [sys.executable, "-c", "import time; time.sleep(600)"]

        def build(**_kwargs):
            engine.port = 9
            return command, None, False, None

        with mock.patch.object(controller, "_select_engine", return_value=engine), \
                mock.patch.object(controller, "refresh_capabilities"), \
                mock.patch.object(engine, "_build_command", side_effect=build), \
                mock.patch.object(llama_cpp_engine, "time", clock), \
                mock.patch.object(llama_cpp_engine, "_http_json", side_effect=cancel_twice), \
                self.assertRaisesRegex(RuntimeError, "^Model load cancelled.$"):
            controller.load_model(model_ref="acme/tide-8b", backend="llama.cpp")
        self.assertEqual(answers, [True, True])
        self.assertLess(clock.now, 3)
        self.assertIsNone(controller.loaded_model)


class StopProcessTests(unittest.TestCase):
    def start(self, code: str) -> subprocess.Popen:
        process = subprocess.Popen([sys.executable, "-c", code + "\nprint('up', flush=True)\nimport time; time.sleep(600)"],
                                   stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.assertEqual(process.stdout.readline(), "up\n")
        return process

    def test_a_program_that_listens_is_asked_and_not_killed(self) -> None:
        process = self.start("")
        with mock.patch.object(process, "kill") as kill:
            stop_process(process, wait_s=60)
        kill.assert_not_called()
        self.assertIsNotNone(process.returncode)

    @unittest.skipIf(os.name == "nt", "Windows ends a program at once; there is no signal to ignore")
    def test_a_program_that_does_not_listen_is_killed(self) -> None:
        process = self.start("import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)")
        stop_process(process, wait_s=0.2, after_kill_s=60)
        self.assertEqual(process.returncode, -9)

    def test_none_or_one_that_has_ended_is_fine(self) -> None:
        stop_process(None, wait_s=5)
        ended = mock.Mock(poll=mock.Mock(return_value=0))
        stop_process(ended, wait_s=5)
        ended.terminate.assert_not_called()

    def stubborn(self) -> tuple[mock.Mock, list[float]]:
        """A process that is never seen to end, and the seconds it was waited for."""
        waits: list[float] = []

        def wait(timeout: float) -> None:
            waits.append(timeout)
            raise subprocess.TimeoutExpired("server", timeout)

        return running(wait=wait, terminate=mock.Mock(side_effect=ProcessLookupError), kill=mock.Mock(side_effect=PermissionError)), waits

    def test_how_long_each_engine_waits(self) -> None:
        for cls, _module, _args, seconds in ENGINES:
            with self.subTest(cls.__name__):
                engine = cls(mock.Mock())
                engine.process, waits = self.stubborn()
                process, engine.port = engine.process, 9
                engine.unload_model()
                self.assertEqual(waits, seconds)
                process.terminate.assert_called_once_with()
                process.kill.assert_called_once_with()
                self.assertEqual((engine.process, engine.port), (None, None))

    def test_the_mlx_worker_is_killed_at_once_on_unload(self) -> None:
        for force, calls in ((True, ["kill", "terminate", "kill"]), (False, ["terminate", "kill"])):
            with self.subTest(force=force):
                worker = JsonRpcProcess(["worker"])
                process, waits = self.stubborn()
                process.terminate.side_effect = process.kill.side_effect = None
                worker._worker = mock.Mock(process=process)
                worker.close(force=force)
                self.assertEqual(waits, [5, 1])
                self.assertEqual([call[0] for call in process.method_calls if call[0] in ("kill", "terminate")], calls)


if __name__ == "__main__":
    unittest.main()
