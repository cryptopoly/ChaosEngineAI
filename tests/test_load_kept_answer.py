"""A load takes what the last check of the engines found, and does not wait for a new check (B1634).

The check starts Python with MLX and takes 2 to 30 seconds. It is a stand-in here that ends when the test lets it, so
nothing depends on the computer's speed: a load that waits for it would never end.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from backend_service.inference import capabilities as checks
from backend_service.inference import controller as controller_module
from backend_service.inference import engine_selection
from backend_service.inference.base import BackendCapabilities, LoadedModelInfo
from backend_service.inference.controller import RuntimeController
from backend_service.inference.llama_cpp_engine import LlamaCppEngine
from backend_service.inference.mlx_engine import MLXWorkerEngine
from backend_service.inference.mtplx_engine import MtplxEngine
from backend_service.inference.tensorfold_engine import TensorFoldEngine

WAIT = 60  # a limit for a test that has gone wrong, never a time that is measured
OLD = controller_module.CAPABILITY_CACHE_TTL_SECONDS + 60
MLX = BackendCapabilities(pythonExecutable=sys.executable, mlxAvailable=True, mlxLmAvailable=True, mlxUsable=True)
NOTHING = replace(MLX, mlxAvailable=False, mlxLmAvailable=False, mlxUsable=False)
NO_ANSWER = replace(NOTHING, mlxMessage="The MLX check did not finish in time.")
LLAMA = replace(NOTHING, ggufAvailable=True, llamaServerPath=sys.executable)


class Check:
    """Stands in for ``_probe_native_backends``: says ``answers`` one after another, the last one from then on."""

    def __init__(self, *answers: BackendCapabilities | Exception, held: bool = False) -> None:
        self.answers, self.times, self.running, self.most_at_once = list(answers), 0, 0, 0
        self.began, self.go_on = threading.Event(), threading.Event()
        if not held:
            self.go_on.set()

    def __call__(self) -> BackendCapabilities:
        self.times += 1
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        self.began.set()
        ended = self.go_on.wait(WAIT)
        self.running -= 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        assert ended, "nothing let the check go on"
        if isinstance(answer, Exception):
            raise answer
        return replace(answer)


class KeptAnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        for patch in (
            mock.patch.object(checks, "_capability_cache", None),
            mock.patch.object(controller_module, "_MLX_PROBE_RETRY_DELAY_SECONDS", 0.0),
            mock.patch.object(controller_module, "_mlx_expected_on_this_host", lambda: True),
            mock.patch.object(engine_selection, "_mlx_expected_on_this_host", lambda: True),
            mock.patch.object(MLXWorkerEngine, "load_model", self.loads),
            mock.patch.object(LlamaCppEngine, "load_model", self.loads),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def loads(engine, **asked) -> LoadedModelInfo:
        if isinstance(engine, MLXWorkerEngine) and not engine.capabilities.mlxUsable:
            raise RuntimeError("MLX is not available.")
        wanted = ("cache_bits", "fp16_layers", "fused_attention", "fit_model_in_memory", "context_tokens")
        return LoadedModelInfo(asked["model_ref"], "Tide", engine.engine_name, "library", engine.engine_name, "native",
                               *(asked[name] for name in wanted), loadedAt="now", runtimeNote="")

    def check(self, *answers, held: bool = False) -> Check:
        check = Check(*answers, held=held)
        patch = mock.patch.object(checks, "_probe_native_backends", check)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.settle, check)
        return check

    def settle(self, check: Check) -> None:
        """No check of this test may still run when the next one begins."""
        check.go_on.set()
        for thread in threading.enumerate():
            if thread.name == "chaosengine-capability-probe":
                thread.join(WAIT)

    def controller(self, kept: BackendCapabilities | None = None, *, age: float = 0.0) -> RuntimeController:
        """The app's controller, ``age`` seconds after the check that found ``kept``."""
        with mock.patch.object(RuntimeController, "start_capability_probe"):  # the check of the start, for most tests over
            controller = RuntimeController(background_probe=True)
        if kept is not None:
            controller.capabilities = kept
            checks._capability_cache = (time.time() - age, kept)
        return controller

    def load(self, controller: RuntimeController, backend: str = "mlx", **more) -> LoadedModelInfo:
        """A load on a thread of its own: one that waits for a held check fails the test instead of hanging it."""
        ended: list = []

        def run() -> None:
            try:
                ended.append(controller.load_model(model_ref="acme/tide-8b", backend=backend, **more))
            except Exception as exc:  # noqa: BLE001 - raised again below
                ended.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(WAIT)
        self.assertTrue(ended, "the load waits for the check")
        if isinstance(ended[0], Exception):
            raise ended[0]
        return ended[0]

    def renewed(self, controller: RuntimeController) -> BackendCapabilities:
        """What the controller holds once the check behind the load is over."""
        thread = controller._capability_probe_thread
        self.assertIsNotNone(thread, "nothing renews the old answer")
        thread.join(WAIT)
        return controller.capabilities

    # -- the answer is used at once ---------------------------------------------------------------------------------

    def test_an_old_answer_is_used_at_once_and_renewed_behind_the_load(self) -> None:
        check, controller = self.check(replace(MLX, mlxVersion="new"), held=True), self.controller(MLX, age=OLD)
        self.assertEqual(self.load(controller).engine, "mlx")
        self.assertTrue(check.began.wait(WAIT))
        self.assertIsNone(controller.capabilities.mlxVersion)
        check.go_on.set()
        self.assertEqual(self.renewed(controller).mlxVersion, "new")
        self.assertEqual(check.times, 1)

    def test_the_same_for_llama_cpp_where_mlx_does_not_exist(self) -> None:
        """Windows and Linux: no MLX, but the same check asks for WSL, vLLM and what llama-server can do."""
        with mock.patch.object(controller_module, "_mlx_expected_on_this_host", lambda: False):
            check, controller = self.check(LLAMA, held=True), self.controller(LLAMA, age=OLD)
            self.assertEqual(self.load(controller, "llama.cpp").engine, "llama.cpp")
            self.assertTrue(check.began.wait(WAIT))
            check.go_on.set()
            self.renewed(controller)
        self.assertEqual(check.times, 1)

    def test_the_thread_that_loaded_reads_the_new_answer_afterwards(self) -> None:
        """A server's threads come round again: the one that loaded a model answers the next health question."""
        self.check(replace(MLX, mlxVersion="new"))
        controller = self.controller(MLX, age=OLD)
        controller.load_model(model_ref="acme/tide-8b", backend="mlx")
        self.renewed(controller)
        self.assertEqual(controller.capabilities.mlxVersion, "new")

    def test_the_renewal_begins_when_the_load_is_over(self) -> None:
        """Beside it, the two would compete for the disk and the processor."""
        check, controller = self.check(MLX), self.controller(MLX, age=OLD)
        during = []
        with mock.patch.object(MLXWorkerEngine, "load_model",
                               lambda engine, **asked: (during.append(check.times), self.loads(engine, **asked))[1]):
            self.load(controller)
        self.renewed(controller)
        self.assertEqual((during, check.times), ([0], 1))

    def test_a_load_that_failed_renews_it_too(self) -> None:
        check, controller = self.check(MLX), self.controller(MLX, age=OLD)
        with mock.patch.object(MLXWorkerEngine, "load_model", side_effect=RuntimeError("broken")), \
                self.assertRaisesRegex(RuntimeError, "^broken$"):
            self.load(controller)
        self.renewed(controller)
        self.assertEqual(check.times, 1)

    def test_a_recent_answer_is_not_renewed(self) -> None:
        check, controller = self.check(MLX), self.controller(MLX)
        self.load(controller)
        self.assertIsNone(controller._capability_probe_thread)
        self.assertEqual(check.times, 0)

    def test_two_loads_start_one_renewal(self) -> None:
        check, controller = self.check(MLX, held=True), self.controller(MLX, age=OLD)
        self.load(controller)
        self.assertTrue(check.began.wait(WAIT))
        self.load(controller, context_tokens=4096)
        check.go_on.set()
        self.renewed(controller)
        self.assertEqual((check.times, check.most_at_once), (1, 1))

    def test_a_renewal_that_breaks_leaves_what_was_known(self) -> None:
        self.check(OSError("no more processes"))
        controller = self.controller(MLX, age=OLD)
        self.load(controller)
        self.assertTrue(self.renewed(controller).mlxUsable)

    # -- a check that runs beside the load --------------------------------------------------------------------------

    def refresh_from_settings(self, controller: RuntimeController) -> threading.Thread:
        thread = threading.Thread(target=controller.refresh_capabilities, kwargs={"force": True}, daemon=True)
        thread.start()
        return thread

    def test_a_load_does_not_wait_for_the_check_settings_runs(self) -> None:
        for age in (0.0, OLD):
            with self.subTest(age=age):
                check, controller = self.check(MLX, held=True), self.controller(MLX, age=age)
                settings = self.refresh_from_settings(controller)
                self.assertTrue(check.began.wait(WAIT))
                self.assertEqual(self.load(controller).engine, "mlx")
                check.go_on.set()
                settings.join(WAIT)
                self.settle(check)
                self.assertEqual(check.most_at_once, 1)

    def test_a_check_that_ends_beside_a_load_does_not_take_its_engine_away(self) -> None:
        """On a busy computer the check may say that MLX does not work. Everybody else hears that at once."""
        self.check(NO_ANSWER)
        told: list[bool] = []

        def check_now(controller: RuntimeController) -> None:
            self.refresh_from_settings(controller).join(WAIT)
            told.append(controller._capabilities.mlxUsable)

        with self.subTest("before the engine is chosen"):
            controller = self.controller(MLX)
            with mock.patch.object(controller, "_target_resident_bytes", side_effect=lambda **_: check_now(controller) or 0):
                self.assertEqual(self.load(controller).engine, "mlx")
            self.assertFalse(controller.capabilities.mlxUsable)
        with self.subTest("before standard MLX steps in"):
            controller = self.controller(replace(MLX, tensorfoldAvailable=True))

            def breaks(_engine, **_asked):
                check_now(controller)
                raise RuntimeError("Metal exploded")

            with mock.patch.object(TensorFoldEngine, "load_model", breaks):
                loaded = self.load(controller, "tensorfold")
            self.assertIn("using standard MLX", loaded.runtimeNote)
        self.assertEqual(told, [False, False])

    # -- when it does wait ------------------------------------------------------------------------------------------

    def wait_for_the_check(self, controller: RuntimeController, check: Check, backend: str = "mlx") -> LoadedModelInfo:
        """Load, let the held check go on once it runs, and see that the engine was chosen after it."""
        select, ended_before = controller._select_engine, []

        def seen(**wanted):
            ended_before.append(check.go_on.is_set())
            return select(**wanted)

        def let_go() -> None:
            self.assertTrue(check.began.wait(WAIT))
            check.go_on.set()

        helper = threading.Thread(target=let_go, daemon=True)
        helper.start()
        with mock.patch.object(controller, "_select_engine", side_effect=seen):
            loaded = self.load(controller, backend)
        self.assertEqual(ended_before, [True])
        return loaded

    def test_the_first_load_waits_for_an_answer(self) -> None:
        check = self.check(MLX, held=True)
        self.assertEqual(self.wait_for_the_check(self.controller(), check).engine, "mlx")
        self.assertEqual(check.times, 1)

    def test_the_first_load_waits_for_the_check_of_the_start(self) -> None:
        check, controller = self.check(MLX, held=True), self.controller()
        controller.start_capability_probe()
        self.assertTrue(check.began.wait(WAIT))
        self.assertEqual(self.wait_for_the_check(controller, check).engine, "mlx")
        self.assertEqual(check.times, 1)

    def test_an_engine_removed_by_hand_is_noticed_before_the_load(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            gone = replace(LLAMA, llamaServerPath=str(Path(folder) / "llama-server"))
        self.check(NOTHING)
        with self.assertRaisesRegex(RuntimeError, "requires llama-server"):
            self.load(self.controller(gone, age=OLD), "llama.cpp")

    def test_an_engine_installed_by_hand_is_found_when_the_old_answer_refuses(self) -> None:
        check = self.check(LLAMA)
        self.assertEqual(self.load(self.controller(NOTHING, age=OLD), "llama.cpp").engine, "llama.cpp")
        self.assertEqual(check.times, 1)

    def test_an_engine_that_setup_is_just_checking_is_found_too(self) -> None:
        check, controller = self.check(LLAMA, held=True), self.controller(NOTHING)
        settings = self.refresh_from_settings(controller)
        self.assertTrue(check.began.wait(WAIT))
        select = controller._select_engine

        def refused(**wanted):
            try:
                return select(**wanted)
            finally:
                check.go_on.set()  # the first look at the kept answer is over

        with mock.patch.object(controller, "_select_engine", side_effect=refused):
            self.assertEqual(self.load(controller, "llama.cpp").engine, "llama.cpp")
        settings.join(WAIT)
        self.assertEqual(check.times, 1)

    def test_a_recent_answer_refuses_at_once(self) -> None:
        check = self.check(LLAMA, held=True)
        with self.assertRaisesRegex(RuntimeError, "requires llama-server"):
            self.load(self.controller(NOTHING), "llama.cpp")
        self.assertEqual(check.times, 0)

    # -- a kept "MLX does not work" ---------------------------------------------------------------------------------

    def test_a_no_from_a_busy_moment_is_asked_again_before_it_counts(self) -> None:
        for backend, kept in (("mlx", NO_ANSWER), ("auto", NO_ANSWER), ("auto", replace(LLAMA, mlxMessage="timed out"))):
            for age in (0.0, OLD):
                with self.subTest(backend=backend, llama=kept.ggufAvailable, age=age):
                    check = self.check(replace(kept, mlxUsable=True))
                    self.assertEqual(self.load(self.controller(kept, age=age), backend).engine, "mlx")
                    self.assertEqual(check.times, 1)

    def test_it_is_asked_again_before_tensorfold_goes_without_its_stand_in(self) -> None:
        check = self.check(MLX)
        with mock.patch.object(TensorFoldEngine, "load_model", side_effect=RuntimeError("Metal exploded")):
            loaded = self.load(self.controller(replace(NO_ANSWER, tensorfoldAvailable=True)), "tensorfold")
        self.assertEqual((loaded.engine, check.times), ("mlx", 1))

    def test_a_cancel_while_it_is_asked_again_ends_the_load_as_cancelled(self) -> None:
        """TensorFold broke, and MLX is asked once more whether it can step in. Whatever it says, the load was cancelled."""
        for answer in (NO_ANSWER, MLX):
            with self.subTest(usable=answer.mlxUsable):
                check = self.check(answer, held=True)
                controller = self.controller(replace(NO_ANSWER, tensorfoldAvailable=True))

                def cancel() -> None:
                    self.assertTrue(check.began.wait(WAIT))
                    controller.cancel_load()
                    check.go_on.set()

                threading.Thread(target=cancel, daemon=True).start()
                with mock.patch.object(TensorFoldEngine, "load_model", side_effect=RuntimeError("Metal exploded")), \
                        self.assertRaisesRegex(RuntimeError, "^Model load cancelled.$"):
                    self.load(controller, "tensorfold")

    def test_a_load_that_needs_no_mlx_does_not_ask(self) -> None:
        check = self.check(MLX, held=True)
        for backend, more in (("llama.cpp", {}), ("auto", {"runtime_target": "/models/tide.gguf"})):
            self.assertEqual(self.load(self.controller(replace(LLAMA, mlxMessage="timed out")), backend, **more).engine, "llama.cpp")
        self.assertEqual(check.times, 0)

    def test_nor_does_one_where_mlx_does_not_exist(self) -> None:
        check = self.check(MLX, held=True)
        with mock.patch.object(engine_selection, "_mlx_expected_on_this_host", lambda: False):
            self.assertEqual(self.load(self.controller(LLAMA), "auto").engine, "llama.cpp")
        self.assertEqual(check.times, 0)

    def test_the_answer_of_a_check_that_runs_will_do(self) -> None:
        check, controller = self.check(MLX, held=True), self.controller(NO_ANSWER)
        settings = self.refresh_from_settings(controller)
        self.assertTrue(check.began.wait(WAIT))
        with mock.patch.object(controller, "_target_resident_bytes", side_effect=lambda **_: check.go_on.set() or 0):
            self.assertEqual(self.load(controller).engine, "mlx")
        settings.join(WAIT)
        self.assertEqual(check.times, 1)

    def test_mtplx_is_chosen_too_once_mlx_answers(self) -> None:
        self.check(replace(MLX, mtplxAvailable=True))
        with mock.patch.object(engine_selection, "has_mtp_heads_strict", return_value=True), \
                mock.patch.object(MtplxEngine, "load_model", self.loads):
            loaded = self.load(self.controller(replace(NO_ANSWER, mtplxAvailable=True)), speculative_decoding=True)
        self.assertEqual(loaded.engine, MtplxEngine.engine_name)


if __name__ == "__main__":
    unittest.main()
