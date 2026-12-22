"""A native-backend probe killed by a signal must not turn MLX off for the session.

The probe result is cached, so one SIGTERM at launch (seen as "probe exited with
code -15" in the v0.9.8 app) used to make every MLX model fail to load until the
app restarted.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

import psutil

from backend_service.inference import capabilities

_GOOD = {"mlxAvailable": True, "mlxLmAvailable": True, "mlxUsable": True, "message": None}


def _probe(results):
    calls = []

    def fake(command, **kwargs):
        calls.append(command)
        return results[min(len(calls), len(results)) - 1]

    with mock.patch.object(capabilities, "_json_subprocess", side_effect=fake), \
            mock.patch.object(capabilities, "_resolve_llama_server", return_value=None), \
            mock.patch.object(capabilities, "_resolve_llama_server_turbo", return_value=None), \
            mock.patch.object(capabilities, "_resolve_llama_cli", return_value=None):
        return capabilities._probe_native_backends(), calls


class ProbeRetryTests(unittest.TestCase):
    def test_a_probe_killed_by_sigterm_is_retried_once(self) -> None:
        caps, calls = _probe([(-15, None, ""), (0, _GOOD, "")])
        self.assertTrue(caps.mlxUsable)
        self.assertEqual(len(calls), 2)

    def test_a_probe_that_keeps_dying_reports_the_exit_code(self) -> None:
        caps, calls = _probe([(-15, None, "")])
        self.assertFalse(caps.mlxUsable)
        self.assertEqual(caps.mlxMessage, "probe exited with code -15")
        self.assertEqual(len(calls), 2)

    def test_a_probe_that_timed_out_is_asked_again(self) -> None:
        caps, calls = _probe([(-1, None, "timed out after 45.0 seconds"), (0, _GOOD, "")])
        self.assertTrue(caps.mlxUsable)
        self.assertEqual(len(calls), 2)

    def test_a_probe_that_never_finishes_says_so_and_stops_at_two(self) -> None:
        caps, calls = _probe([(-1, None, "Command '['python', '-m', 'x']' timed out after 45.0 seconds")])
        self.assertFalse(caps.mlxUsable)
        self.assertIn("did not finish in time", caps.mlxMessage)
        self.assertEqual(len(calls), 2)

    def test_a_probe_collected_by_something_else_is_asked_again(self) -> None:
        # A killed check whose exit code was already collected reads as code 0 with no answer (SC-3).
        caps, calls = _probe([(0, None, ""), (0, _GOOD, "")])
        self.assertTrue(caps.mlxUsable)
        self.assertEqual(len(calls), 2)

    def test_an_answer_of_no_mlx_is_not_asked_again(self) -> None:
        caps, calls = _probe([(0, {"mlxAvailable": False, "mlxLmAvailable": False, "mlxUsable": False}, "")])
        self.assertFalse(caps.mlxUsable)
        self.assertEqual(len(calls), 1)

    def test_a_working_probe_runs_once(self) -> None:
        caps, calls = _probe([(0, _GOOD, "")])
        self.assertTrue(caps.mlxUsable)
        self.assertEqual(len(calls), 1)


class SelectEngineReprobeTests(unittest.TestCase):
    """Loading an MLX model re-runs a failed probe once before refusing."""

    def _controller(self, caps):
        from backend_service.inference import RuntimeController

        with mock.patch("backend_service.inference.get_backend_capabilities", return_value=caps):
            return RuntimeController()

    @staticmethod
    def _caps(usable: bool):
        from backend_service.inference.base import BackendCapabilities

        return BackendCapabilities(
            pythonExecutable="/usr/bin/python3",
            mlxAvailable=usable,
            mlxLmAvailable=usable,
            mlxUsable=usable,
            mlxMessage=None if usable else "probe exited with code -15",
            ggufAvailable=False,
        )

    def _select(self, controller):
        return controller._select_engine(backend="mlx", runtime_target=None, path=None, model_ref="m")

    def test_a_stale_failed_probe_is_refreshed_before_refusing(self) -> None:
        from backend_service.inference import MLXWorkerEngine

        controller = self._controller(self._caps(False))
        with mock.patch("backend_service.inference.controller.get_backend_capabilities", return_value=self._caps(True)) as probe:
            engine = self._select(controller)
        self.assertIsInstance(engine, MLXWorkerEngine)
        probe.assert_called_once_with(force=True)

    def test_mlx_still_refused_when_the_second_probe_also_fails(self) -> None:
        controller = self._controller(self._caps(False))
        with mock.patch("backend_service.inference.controller.get_backend_capabilities", return_value=self._caps(False)):
            with self.assertRaisesRegex(RuntimeError, "probe exited with code -15"):
                self._select(controller)


def _child(*arguments: str) -> subprocess.Popen:
    """A real child of this process whose command line carries ``arguments``."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *arguments])


class CleanUpLeavesChecksAloneTests(unittest.TestCase):
    """The clean-up of stray workers stops servers only, never a check the app itself is waiting for (SC-3)."""

    CHECKS = (
        ("-m", "backend_service.mlx_worker", "probe"),
        ("-m", "backend_service.mlx_worker", "gguf-metadata", "/models/a.gguf"),
        ("/opt/bin/llama-server", "--help"),
        ("/opt/bin/llama-server", "--version"),
        ("/home/x/.chaosengine/bin/llama-server-turbo", "--list-devices"),
        ("/home/x/.chaosengine/tensorfold-native/v1/tensorfold", "capabilities", "--json"),
        ("/home/x/.chaosengine/splash/1.9.0/engine/splash", "device-check"),
        ("/home/x/.chaosengine/splash/1.9.0/engine/splash", "families"),
    )
    STRAYS = (
        ("mlx_worker", ("-m", "backend_service.mlx_worker", "serve")),
        ("llama_server", ("/opt/bin/llama-server", "--model", "/models/a.gguf", "--port", "9001")),
        ("tensorfold", ("/home/x/.chaosengine/tensorfold-native/v1/tensorfold", "serve", "/models/m")),
        ("splash", ("/home/x/.chaosengine/splash/1.9.0/install/launcher.py", "serve", "--port", "9002")),
        ("mtplx", ("/home/x/.chaosengine/mtplx-venv/bin/mtplx", "quickstart", "--port", "9003")),
        ("vllm", ("-m", "vllm.entrypoints.cli.main", "serve", "m", "--port", "9004")),
    )

    def _controller(self):
        from backend_service.inference import RuntimeController

        with mock.patch("backend_service.inference.get_backend_capabilities", return_value=SelectEngineReprobeTests._caps(True)):
            return RuntimeController()

    def _start(self, arguments) -> subprocess.Popen:
        process = _child(*arguments)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def test_checks_survive_and_strays_are_stopped(self) -> None:
        controller = self._controller()
        checks = [self._start(arguments) for arguments in self.CHECKS]
        strays = {self._start(arguments).pid: kind for kind, arguments in self.STRAYS}
        time.sleep(0.3)  # let every child reach its own command line
        controller.prune_stale_backend_children(grace_seconds=0.0)
        self.assertEqual([check.poll() for check in checks], [None] * len(checks))
        stopped = {record["pid"]: record["kind"] for record in controller._recent_orphaned_workers}
        self.assertEqual(stopped, strays)

    def test_the_engine_a_known_server_started_lives(self) -> None:
        """Splash's server starts the engine that holds the model: a child of it, not of the app."""
        controller = self._controller()
        engine = [sys.executable, "-c", "import os, sys; print(os.getpid(), flush=True); sys.stdin.read()",
                  "/home/x/.chaosengine/splash/1.9.0/engine/splash", "serve"]
        server = subprocess.Popen(
            [sys.executable, "-c", f"import subprocess, sys; p = subprocess.Popen({engine!r}, stdin=subprocess.PIPE); "
                                   "sys.stdin.read()", *self.STRAYS[3][1]],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

        def end() -> None:
            server.stdin.close()  # ends the server, whose engine then loses its input and ends too
            server.wait()
            server.stdout.close()

        self.addCleanup(end)
        started = psutil.Process(int(server.stdout.readline()))  # said by the engine itself, so it runs its own program
        with mock.patch.object(controller, "_tracked_process_pids", return_value={server.pid}):
            controller.prune_stale_backend_children(grace_seconds=0.0)
        self.assertEqual(controller._recent_orphaned_workers, [])
        self.assertTrue(started.is_running())
        self.assertIsNone(server.poll())

    def test_a_status_poll_during_a_load_leaves_the_worker_being_switched_to(self) -> None:
        # The load has taken the warm worker out of the pool and is still unloading the previous model.
        controller = self._controller()
        controller.ORPHAN_DETECTION_GRACE_SECONDS = 0.0
        worker = self._start(self.STRAYS[0][1])
        time.sleep(0.3)
        release, holding = threading.Event(), threading.Event()

        def load() -> None:
            with controller._load_lock:
                holding.set()
                release.wait(10)

        thread = threading.Thread(target=load)
        thread.start()
        try:
            self.assertTrue(holding.wait(5))
            self.assertEqual(controller.status()["recentOrphanedWorkers"], [])
            self.assertIsNone(worker.poll())
        finally:
            release.set()
            thread.join()
        self.assertEqual([record["pid"] for record in controller.status()["recentOrphanedWorkers"]], [worker.pid])

    def test_a_load_that_meets_a_status_poll_is_not_taken_for_a_second_load(self) -> None:
        from backend_service.inference import LoadedModelInfo

        # The poll holds the load lock for a moment. A load that waits for another load returns the model that one
        # loaded; one that only met a poll is a deliberate reload and must load.
        controller = self._controller()
        request = {"model_ref": "org/model", "model_name": "model"}
        loaded: list[str] = []
        model = LoadedModelInfo(
            ref="org/model", name="model", backend="llama.cpp", source="library", engine="llama.cpp",
            cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False, fitModelInMemory=True,
            contextTokens=4096, loadedAt="now",
        )

        def load_locked(**_kwargs):
            loaded.append("loaded")
            controller.loaded_model = model
            return model

        poll_holds, load_arrives = threading.Event(), threading.Event()
        real_lock = controller._load_lock

        class MeetingLock:
            """The real lock, with the load arriving while the poll has it."""

            def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
                if blocking:
                    load_arrives.set()
                    return real_lock.acquire(blocking, timeout)
                taken = real_lock.acquire(blocking=False)
                poll_holds.set()
                load_arrives.wait(5)
                time.sleep(0.02)  # the load is now waiting on the lock
                return taken

            def release(self) -> None:
                real_lock.release()

        with mock.patch.object(controller, "_load_model_locked", side_effect=load_locked), \
                mock.patch.object(controller, "_abort_inflight_load") as abort, \
                mock.patch.object(controller, "prune_stale_backend_children"):
            controller.load_model(**request)
            controller._load_lock = MeetingLock()
            poll = threading.Thread(target=controller.status)
            poll.start()
            self.assertTrue(poll_holds.wait(5))
            self.assertIs(controller.load_model(**request), model)
            poll.join(5)
        self.assertEqual(loaded, ["loaded", "loaded"])
        abort.assert_not_called()


if __name__ == "__main__":
    unittest.main()
