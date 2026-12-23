"""Stopping an engine's server: a load that waits for it ends with it, and one function ends every server.

Each wait runs here against a clock that only moves when the wait sleeps, so nothing depends on the computer's speed.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import psutil

from backend_service.helpers.stop_on_cancel import children_of, stop_process
from backend_service.inference import (
    _vllm_server,
    llama_cpp_engine,
    mtplx_engine,
    splash_engine,
    tensorfold_engine,
    vllm_venv_engine,
)
from backend_service.inference.controller import RuntimeController
from backend_service.inference.jsonrpc import JsonRpcProcess
from backend_service.inference.llama_cpp_engine import LlamaCppEngine
from backend_service.inference.mlx_engine import MLXWorkerEngine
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

    def test_a_cancel_before_the_server_exists(self) -> None:
        """A draft model may still be on its way then, or a port be looked for. The load went on until the model was ready."""
        controller = RuntimeController()
        for cls, module, args, _seconds in ENGINES:
            with self.subTest(cls.__name__):
                engine, seen = cls(mock.Mock()), []

                def load(**_kwargs):
                    self.assertTrue(controller.cancel_load())
                    engine.process, engine.port = running(), 9
                    seen.append(self.wait(engine, module, args))
                    raise RuntimeError("ended")

                with mock.patch.object(controller, "_select_engine", return_value=engine), \
                        mock.patch.object(controller, "refresh_capabilities"), \
                        mock.patch.object(engine, "load_model", side_effect=load), \
                        self.assertRaisesRegex(RuntimeError, "^Model load cancelled.$"):
                    controller.load_model(model_ref="acme/tide-8b")
                self.assertEqual(seen, [("Model load cancelled.", 0)])
                engine.process = None

    def test_a_cancel_while_the_last_model_is_put_away(self) -> None:
        controller, engine = RuntimeController(), LlamaCppEngine(mock.Mock())
        cancel = controller.cancel_load
        with mock.patch.object(controller, "_select_engine", return_value=engine), \
                mock.patch.object(controller, "refresh_capabilities"), \
                mock.patch.object(controller, "_park_active_engine_or_unload", side_effect=lambda **_: cancel()), \
                mock.patch.object(engine, "load_model") as load, \
                self.assertRaisesRegex(RuntimeError, "^Model load cancelled.$"):
            controller.load_model(model_ref="acme/tide-8b")
        load.assert_not_called()

    def test_the_engine_that_steps_in_for_another_hears_of_a_cancel_too(self) -> None:
        controller, first = RuntimeController(), SplashEngine(mock.Mock())
        with mock.patch.object(controller, "_select_engine", return_value=first), \
                mock.patch.object(controller, "refresh_capabilities"), \
                mock.patch.object(first, "load_model", side_effect=RuntimeError("broken")), \
                mock.patch.object(controller, "_startup_fallback_label", return_value="Splash"), \
                mock.patch.object(LlamaCppEngine, "load_model", side_effect=RuntimeError("broken")), \
                self.assertRaisesRegex(RuntimeError, "^broken$"):
            controller.load_model(model_ref="acme/tide-8b")
        self.assertIsInstance(controller.engine, LlamaCppEngine)
        self.assertIs(controller.engine.abort_event, controller._load_aborted)

    def test_a_cancel_while_standard_mlx_steps_in(self) -> None:
        """Its worker was killed by the cancel, and the answer said that the system had killed it for memory."""
        killed = RuntimeError("MLX worker exited unexpectedly: worker was SIGKILLed by the OS. This usually means memory pressure")
        for cls, name in ((TensorFoldEngine, "TensorFold"), (MtplxEngine, "MTPLX")):
            with self.subTest(name):
                controller, first = RuntimeController(), cls(mock.Mock())

                def cancelled(**_kwargs):
                    self.assertTrue(controller.cancel_load())
                    raise killed

                with mock.patch.object(controller, "_select_engine", return_value=first), \
                        mock.patch.object(controller, "refresh_capabilities"), \
                        mock.patch.object(first, "load_model", side_effect=RuntimeError("broken")), \
                        mock.patch.object(controller, "_startup_fallback_label", return_value=name), \
                        mock.patch.object(MLXWorkerEngine, "load_model", side_effect=cancelled), \
                        self.assertRaisesRegex(RuntimeError, "^Model load cancelled.$"):
                    controller.load_model(model_ref="acme/tide-8b")
                self.assertIsNone(controller.loaded_model)

    def test_a_cancel_just_before_the_mlx_worker_is_asked(self) -> None:
        """A cancel that found no worker to end was heard only when the model was ready."""
        engine = MLXWorkerEngine(mock.Mock(mlxUsable=True, pythonExecutable=sys.executable))
        engine.worker = JsonRpcProcess([sys.executable, "-c", "import sys; sys.stdin.read()"])
        engine.abort_event = threading.Event()
        started = []

        def start() -> None:  # the cancel comes while the worker's program is being started
            engine.abort_event.set()
            JsonRpcProcess.start(engine.worker)
            started.append(engine.worker.process)

        with mock.patch.object(engine.worker, "start", side_effect=start), \
                mock.patch.object(engine.worker, "request_with_progress") as asked, \
                self.assertRaisesRegex(RuntimeError, "^Model load cancelled.$"):
            engine.load_model(
                model_ref="acme/tide-8b", model_name="Tide", canonical_repo=None, source="library", backend="mlx", path=None,
                runtime_target=None, cache_strategy="native", cache_bits=0, fp16_layers=0, fused_attention=False,
                fit_model_in_memory=True, context_tokens=4096,
            )
        asked.assert_not_called()
        self.assertEqual([process.poll() is None for process in started], [False])
        self.assertIsNone(engine.process_pid())

    def test_a_second_cancel_that_finds_the_process_gone(self) -> None:
        """Through the whole load: the first cancel ended the server, the next one is sent before the load has looked."""
        controller = RuntimeController()
        engine = LlamaCppEngine(mock.Mock(ggufAvailable=True))
        clock, answers = _Clock(), []

        def cancel_twice(*_args, **_kwargs):
            answers.append(controller.cancel_load())
            engine.process.wait()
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


class WhatTheServerStartedTests(unittest.TestCase):
    """The program that holds the model's memory can be a child of the server. The next model is fitted to the memory that
    is free, so a load that was cancelled is over only when that child is gone too."""

    CHILD = [sys.executable, "-c", "import time; time.sleep(600)"]
    SERVER = [sys.executable, "-c", f"import subprocess, time; subprocess.Popen({CHILD!r}); time.sleep(600)"]

    def children(self, server: subprocess.Popen) -> list[psutil.Process]:
        """What the server started, once it has."""
        deadline = time.monotonic() + 60
        while not (started := children_of(server)) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(started)
        for child in started:
            self.addCleanup(lambda child=child: child.is_running() and child.kill())
        return started

    def test_two_cancels_leave_the_child_to_the_load_that_waits(self) -> None:
        """The second one took vLLM's child away and waited for it on its own, and the load ended meanwhile."""
        controller, engine = RuntimeController(), VllmVenvEngine(mock.Mock())
        children: list[psutil.Process] = []
        left_to_the_load: list[bool] = []

        def answer(*_args, **_kwargs):
            if not children:
                children.extend(self.children(engine.process))  # noted by the engine after this look
            else:
                self.assertTrue(controller.cancel_load())
                engine.process.wait()
                second = threading.Thread(target=controller.cancel_load)
                second.start()
                self.addCleanup(second.join)
                while second.is_alive() and engine._children:
                    time.sleep(0.01)
                left_to_the_load.append(bool(engine._children))
            raise ConnectionRefusedError("connection refused")

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with mock.patch.object(controller, "_select_engine", return_value=engine), \
                mock.patch.object(controller, "refresh_capabilities"), \
                mock.patch.object(vllm_venv_engine.vllm_venv, "installed_version", return_value="0.30.0"), \
                mock.patch.object(vllm_venv_engine.vllm_venv, "venv_dir", return_value=Path(folder.name)), \
                mock.patch.object(vllm_venv_engine, "memory_share", return_value=0.5), \
                mock.patch.object(vllm_venv_engine, "build_serve_command", return_value=self.SERVER), \
                mock.patch.object(_vllm_server, "time", _Clock()), \
                mock.patch.object(engine, "_request_json", side_effect=answer), \
                self.assertRaisesRegex(RuntimeError, "^Model load cancelled.$"):
            controller.load_model(model_ref="acme/tide-8b", backend="vllm")
        self.assertEqual(left_to_the_load, [True])
        self.assertEqual(psutil.wait_procs(children, timeout=60)[1], [])

    def test_a_cancel_ends_a_child_the_engine_has_not_noted(self) -> None:
        """Splash's server was killed outright, and nobody found the engine it had started afterwards."""
        controller, engine = RuntimeController(), SplashEngine(mock.Mock())
        engine.process = subprocess.Popen(self.SERVER)
        self.addCleanup(engine.process.wait)
        self.addCleanup(engine.process.kill)
        children = self.children(engine.process)
        controller.engine, controller._inflight_load_key = engine, "loading"
        self.assertTrue(controller.cancel_load())
        self.assertEqual(psutil.wait_procs(children, timeout=60)[1], [])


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
