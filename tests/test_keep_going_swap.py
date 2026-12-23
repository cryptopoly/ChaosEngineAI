"""Keep going phase 2 (FU-191): free GPU memory while rendering. The swap rule and the unload, render, reload
sequence with fakes; the real CUDA path is not exercised here."""

import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.keep_going.gpu_swap import launch_fields, same_model, swap_decision
from tests.test_keep_going_controller import SID, Base, job


class SwapRuleTests(unittest.TestCase):
    def test_never_and_always(self):
        self.assertFalse(swap_decision("never", job_gb=99, free_gb=1, chat_gb=20).swap)
        self.assertTrue(swap_decision("always", job_gb=1, free_gb=99, chat_gb=1).swap)

    def test_auto_on_a_24_gb_card(self):
        # Qwen3.8-27B 4-bit holds about 16 GB; an LTX clip peaks about 18 GB; 6 GB free beside the model.
        self.assertEqual(swap_decision("auto", job_gb=18, free_gb=6, chat_gb=16).why, "swap")
        # A small image fits next to it: no swap.
        self.assertEqual(swap_decision("auto", job_gb=3, free_gb=6, chat_gb=16).why, "fits")
        # Too big even with the chat model gone: leave it to the job's own memory gate.
        self.assertEqual(swap_decision("auto", job_gb=40, free_gb=6, chat_gb=16).why, "too_big")

    def test_what_else_is_on_the_card_makes_no_render_too_big(self):
        # 24 GB: the writer's file is 16 GB, and an idle speech model or the picture model of the step before holds the
        # rest. The render's own start frees those; only the whole card is a limit.
        for free, chat in ((3.3, 16.0), (1.2, 14.0), (4.0, 14.0)):
            self.assertEqual(swap_decision("auto", job_gb=19.5, free_gb=free, chat_gb=chat, card_gb=24.0).why, "swap")
            self.assertEqual(swap_decision("auto", job_gb=24.5, free_gb=free, chat_gb=chat, card_gb=24.0).why, "too_big")
        self.assertEqual(swap_decision("auto", job_gb=2.0, free_gb=4.0, chat_gb=16.0, card_gb=24.0).why, "fits")

    def test_a_render_that_only_just_fits_the_whole_card_has_it_for_itself(self):
        # The app offers these as tight: beside the writer they would spill. No headroom is asked of an empty card.
        for need, card in ((22.5, 23.99), (14.5, 15.99), (11.5, 11.99)):
            chat = card * 0.6
            self.assertEqual(swap_decision("auto", job_gb=need, free_gb=card - chat, chat_gb=chat, card_gb=card).why, "swap")
        # Memory shared with the system has no card of its own: the headroom counts, as before.
        self.assertEqual(swap_decision("auto", job_gb=21.0, free_gb=6, chat_gb=16).why, "too_big")

    def test_auto_on_a_64_gb_mac_rarely_swaps(self):
        self.assertFalse(swap_decision("auto", job_gb=20, free_gb=38, chat_gb=16).swap)

    def test_unknown_memory_never_swaps_on_auto(self):
        self.assertEqual(swap_decision("auto", job_gb=None, free_gb=6, chat_gb=16).why, "unknown")
        self.assertEqual(swap_decision("auto", job_gb=10, free_gb=None, chat_gb=16).why, "unknown")
        self.assertTrue(swap_decision("auto", job_gb=18, free_gb=6, chat_gb=None).swap)

    def test_auto_checks_system_memory_on_a_cuda_card(self):
        # B1303: an LTX-2.3 clip (about 26 GB) fits a free 24 GB card's figure here, but 12 GB of RAM is free beside
        # a chat model whose 33 GB of files sit partly in system memory: unloading it makes the room.
        self.assertEqual(swap_decision("auto", job_gb=20, free_gb=22, chat_gb=2, free_ram_gb=12, chat_ram_gb=33).why, "ram")
        # Enough RAM, or RAM the chat model would not free in time: no swap.
        self.assertEqual(swap_decision("auto", job_gb=20, free_gb=22, chat_gb=2, free_ram_gb=40, chat_ram_gb=33).why, "fits")
        self.assertEqual(swap_decision("auto", job_gb=20, free_gb=22, chat_gb=2, free_ram_gb=4, chat_ram_gb=5).why, "fits")
        self.assertEqual(swap_decision("auto", job_gb=20, free_gb=22, chat_gb=2, free_ram_gb=None, chat_ram_gb=33).why, "fits")

    def test_app_swap_reads_system_memory_only_on_a_cuda_host(self):
        from unittest import mock

        from backend_service.keep_going.gpu_swap import AppSwap

        swap = AppSwap(SimpleNamespace(runtime=SimpleNamespace(loaded_model=None)))
        with mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", return_value=None):
            self.assertIsNone(swap.free_ram_gb())
        memory = SimpleNamespace(available=12 * 1024 ** 3)
        with mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", return_value=20.0), \
                mock.patch("psutil.virtual_memory", return_value=memory):
            self.assertAlmostEqual(swap.free_ram_gb(), 12.0)
        self.assertIsNone(swap.chat_ram_gb())

    def test_app_swap_reads_the_whole_card_only_on_a_cuda_host(self):
        from backend_service.keep_going.gpu_swap import AppSwap

        # A Mac's figure is its unified memory, and so is that of an NVIDIA computer that shares it.
        for free, unified, card in ((None, True, None), (20.0, False, 24.0), (20.0, True, None)):
            with mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", return_value=free), \
                    mock.patch("backend_service.helpers.hardware_class.host_hardware_class",
                               return_value=SimpleNamespace(unified=unified)), \
                    mock.patch("backend_service.helpers.gpu.get_device_vram_total_gb", return_value=24.0):
                self.assertEqual(AppSwap(None).card_gb(), card)

    def test_the_renders_own_gate_makes_room_only_without_a_card(self):
        """Also while no chat model is loaded: somebody may be loading one."""
        from backend_service.keep_going.gpu_swap import AppSwap

        swap = AppSwap(SimpleNamespace(runtime=SimpleNamespace(loaded_model=None)))
        for free, makes_room in ((None, True), (20.0, False)):
            with mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", return_value=free):
                self.assertIs(swap.gate_makes_room(), makes_room)

    def test_the_chat_model_counts_as_system_memory_only_when_its_weights_sit_there(self):
        from unittest import mock

        from backend_service.keep_going import gpu_swap

        def ram(moe, total):
            loaded = SimpleNamespace(path="/models/chat.gguf", moeCpuLayers=moe)
            swap = gpu_swap.AppSwap(SimpleNamespace(runtime=SimpleNamespace(loaded_model=loaded)))
            with mock.patch.object(gpu_swap, "files_gb", return_value=20.0), \
                    mock.patch("backend_service.helpers.gpu.get_device_vram_total_gb", return_value=total):
                return swap.chat_ram_gb()

        self.assertIsNone(ram(None, 24.0))  # all on the card: unloading it frees no system memory
        self.assertIsNone(ram(0, 24.0))
        self.assertEqual(ram(10, 24.0), 20.0)  # experts kept in system memory: at most its files' size
        self.assertEqual(ram(None, 16.0), 4.0)  # larger than the card: the part that spilled

    def test_launch_fields_restore_the_same_settings(self):
        loaded = SimpleNamespace(ref="q", name="Q", canonicalRepo="org/q", source="library", backend="llama.cpp",
                                 path="/m/q.gguf", cacheStrategy="turboquant", cacheBits=4, fp16Layers=2,
                                 fusedAttention=True, fitModelInMemory=False, contextTokens=32768,
                                 requestedContextTokens=65536, speculativeDecoding=True, treeBudget=8)
        fields = launch_fields(loaded)
        self.assertEqual((fields["cacheStrategy"], fields["cacheBits"], fields["contextTokens"], fields["treeBudget"]),
                         ("turboquant", 4, 65536, 8))
        self.assertTrue(same_model(loaded, fields))
        self.assertFalse(same_model(SimpleNamespace(ref="other", path=None), fields))
        self.assertIsNone(launch_fields(None))


class FakeSwap:
    def __init__(self, hooks):
        self.hooks = hooks
        self.free, self.chat, self.peak, self.card = 6.0, 16.0, 18.0, 24.0
        self.calls = []
        self.reload_error = None
        self.on_render = None
        self.model = "qwen"  # what is loaded
        self.others = False  # something heavy of somebody else runs or waits
        self.wait_for_load = lambda stopped: None  # nobody is loading a model

    def free_gb(self):
        return self.free

    def chat_gb(self):
        return self.chat

    def card_gb(self):
        return self.card

    def job_gb(self, name, args):
        return self.peak

    def loaded(self):
        return self.model is not None

    def busy(self):
        return self.others

    def fields(self):
        return {"modelRef": self.model, "modelName": "Qwen3.8-27B", "cacheBits": 4} if self.model else None

    def unload(self, stopped=lambda: False):
        self.calls.append("unload")
        fields, self.model = self.fields(), None
        return fields

    def reload(self, fields):
        if self.model is not None:
            return  # somebody loaded one meanwhile
        self.calls.append(("reload", fields["modelRef"], fields["cacheBits"]))
        if self.reload_error:
            raise RuntimeError(self.reload_error)
        self.model = fields["modelRef"]

    def start_render(self, app_request, name, args, project_id=None, thread=None):
        self.calls.append(("render", name, args.get("what")))
        if self.on_render:
            return self.on_render(name, args)
        self.hooks.jobs.append(job(f"j{len(self.hooks.jobs)}", "done", "video"))
        return self.hooks.jobs[-1].id, None


class SwapSequenceTests(Base):
    def make(self):
        from backend_service.keep_going.adapters import StoryboardAdapter
        from backend_service.keep_going.controller import KeepGoing

        self.swap = getattr(self, "swap", None) or FakeSwap(self.hooks)
        ctrl = KeepGoing(self.path, self.hooks, clock=self.clock, threaded=False, poll_seconds=0.01,
                         adapters=lambda name: StoryboardAdapter(reader=lambda pid: self.film), swap=self.swap)
        return ctrl

    def begin_swap(self, mode="auto"):
        self.ctrl.start(SID, app_request=object(), gpu_mode=mode)
        self.ctrl.on_user_turn(SID, {}, "Make the ad.", object())

    def test_a_render_that_does_not_fit_runs_after_the_turn_with_the_model_unloaded(self):
        self.begin_swap()
        self.assertTrue(self.ctrl.defer_render(SID, "storyboard_generate", {"project_id": "p1", "what": "clip"}))
        self.assertTrue(self.ctrl.defer_render(SID, "make_music", {"prompt": "warm"}))  # joins the first
        self.assertEqual(self.swap.calls, [])  # nothing happens during the turn
        self.finish(text="Queued the clips and the music.")
        self.assertEqual(self.swap.calls, ["unload", ("render", "storyboard_generate", "clip"), ("render", "make_music", None),
                                           ("reload", "qwen", 4)])
        self.assertEqual(len(self.hooks.turns), 1)
        prompt = self.hooks.turns[0].prompt
        self.assertIn("ran while the chat model was unloaded", prompt)
        self.assertIn("video job j0 done", prompt)
        self.assertEqual(self.state().swap_phase, None)

    def test_never_and_fits_do_not_defer(self):
        self.begin_swap("never")
        self.assertFalse(self.ctrl.defer_render(SID, "generate_video", {}))
        self.ctrl.forget(SID)
        self.begin_swap("auto")
        self.swap.peak = 2.0
        self.assertFalse(self.ctrl.defer_render(SID, "generate_image", {}))
        self.ctrl.forget(SID)
        self.begin_swap("always")
        self.assertTrue(self.ctrl.defer_render(SID, "generate_image", {}))

    def test_outside_a_running_turn_nothing_is_deferred(self):
        self.assertFalse(self.ctrl.defer_render(SID, "generate_video", {}))
        self.ctrl.start(SID, app_request=object(), gpu_mode="always")
        self.assertFalse(self.ctrl.defer_render(SID, "generate_video", {}))  # armed, no turn yet

    def test_a_model_that_will_not_load_again_stops_the_run_once(self):
        self.begin_swap()
        self.swap.reload_error = "out of memory"
        self.ctrl.defer_render(SID, "generate_video", {})
        self.finish()
        run = self.state()
        self.assertEqual((run.state, run.stop_code), ("stopped", "gpu_reload_failed"))
        self.assertIn("out of memory", run.stop_reason)
        self.assertEqual([c for c in self.swap.calls if c == "unload"], ["unload"])
        self.assertEqual(len([c for c in self.swap.calls if isinstance(c, tuple) and c[0] == "reload"]), 1)
        self.assertEqual(self.hooks.turns, [])

    def test_stop_while_rendering_still_reloads_and_never_nudges(self):
        self.begin_swap()

        def render(name, args):
            self.ctrl.stop(SID)  # the user pressed Stop while the clip renders
            self.hooks.jobs.append(job("j9", "running"))
            return "j9", None

        self.swap.on_render = render
        self.ctrl.defer_render(SID, "generate_video", {})
        self.finish()
        self.assertEqual(self.swap.calls[-1], ("reload", "qwen", 4))
        self.assertEqual(self.state().stop_code, "user_stopped")
        self.assertEqual(self.hooks.turns, [])

    def test_a_render_that_cannot_start_is_reported_and_the_model_comes_back(self):
        self.begin_swap()
        self.swap.on_render = lambda name, args: (None, "No video model installed.")
        self.ctrl.defer_render(SID, "generate_video", {})
        self.finish()
        self.assertEqual(self.swap.calls[-1][0], "reload")
        self.assertIn("Last error (render): generate_video: No video model installed.", self.hooks.turns[0].prompt)

    def test_an_unload_that_fails_is_reported_and_the_run_goes_on(self):
        # The run was left "running" with no turn, no kept render and nothing scheduled: only Stop got it out.
        self.begin_swap()

        def unload(stopped):
            raise RuntimeError("the engine did not stop")

        self.swap.unload = unload
        self.ctrl.defer_render(SID, "generate_video", {})
        self.finish()
        self.assertEqual(len(self.hooks.turns), 1)
        self.assertIn("Last error (render): RuntimeError: the engine did not stop", self.hooks.turns[0].prompt)
        self.assertEqual((self.state().state, self.state().swap_phase), ("running", None))

    def test_waits_for_the_render_jobs_before_reloading(self):
        self.begin_swap()
        polls = {"n": 0}
        real_jobs = self.hooks.chat_jobs

        def jobs():
            polls["n"] += 1
            if polls["n"] == 3:
                self.hooks.jobs = [job("j5", "done", "video")]
            return real_jobs()

        self.hooks.chat_jobs = jobs

        def render(name, args):
            self.hooks.jobs = [job("j5", "running", "video")]
            return "j5", None

        self.swap.on_render = render
        self.ctrl.defer_render(SID, "generate_video", {})
        self.finish()
        self.assertGreaterEqual(polls["n"], 3)
        self.assertEqual(self.swap.calls[-1][0], "reload")
        self.assertEqual(len(self.hooks.turns), 1)

    def test_a_stopped_run_drops_kept_renders(self):
        self.begin_swap()
        self.ctrl.defer_render(SID, "generate_video", {})
        self.ctrl.on_user_turn(SID, {}, "wait, change it", object())
        self.assertEqual(self.state().deferred, [])
        self.assertEqual(self.swap.calls, [])

    def test_status_shows_the_swap(self):
        self.begin_swap()
        self.state().swap_phase = "rendering"
        self.assertEqual(self.ctrl.status(SID)["phase"], "gpu_swap")
        self.assertEqual(self.ctrl.status(SID)["swapPhase"], "rendering")


class Film:
    """An adapter whose run is a list of steps: a render of the app's own (its tool), "write" for the writer, or
    "tick" for a step of the app's that renders nothing."""

    def __init__(self, calls, *steps):
        self.calls, self.steps, self.making = calls, list(steps), False
        self.act_error = None

    def renders_next(self, _project_id, picks=False):
        return bool(self.steps) and self.steps[0] not in ("write", "tick")

    def finished(self, _project_id):
        return not self.steps

    def busy(self, _project_id):
        return self.making

    def read(self, **_kwargs):
        from backend_service.keep_going.adapters import View

        if not self.steps:
            return View(project_id="p1", complete="complete_rest", before_nudge=("complete_rest", None))
        step = self.steps[0]
        if step == "write":
            return View(project_id="p1", next_step="Write the shots.")
        return View(project_id="p1", act=self.act, extra={"render": None if step == "tick" else (step, {"project_id": "p1"})})

    def act(self, _app_request):
        if self.act_error:
            raise RuntimeError(self.act_error)
        self.calls.append(self.steps.pop(0))
        self.making = self.calls[-1] != "tick"


PICTURES, CLIPS, MUSIC = "storyboard_generate", "generate_video", "make_music"
RELOAD = ("reload", "qwen", 4)


class AppRunCase(Base):
    threaded = False

    def make(self, *steps):
        from backend_service.keep_going.controller import KeepGoing

        self.swap = FakeSwap(self.hooks)
        self.film = Film(self.swap.calls, *steps)
        return KeepGoing(self.path, self.hooks, clock=self.clock, threaded=self.threaded, poll_seconds=0.01,
                         adapters=lambda name: self.film, swap=self.swap)

    def run_with(self, *steps, mode="auto", swap=None):
        self.ctrl = self.make(*steps)
        for name, value in (swap or {}).items():
            setattr(self.swap, name, value)
        self.ctrl.start(SID, app_request=object(), project_id="p1", goal="The film.", adapter="rest", gpu_mode=mode)

    def made(self):
        """The render that is being made is ready: the run looks again."""
        self.film.making = False
        self.ctrl.poll_waiting()


class AppRendersTests(AppRunCase):
    """The renders the app starts itself in "Do the rest" on a computer with a graphics card of its own: the writer
    leaves the card once, stays out from one render to the next, and comes back once."""

    def test_one_unload_pictures_clips_music_and_one_reload_before_the_writer_is_needed(self):
        self.run_with(PICTURES, CLIPS, MUSIC, "write")
        self.assertEqual(self.swap.calls, ["unload", PICTURES])
        self.ctrl.poll_waiting()  # the pictures are still being made
        self.made()
        self.made()
        self.assertEqual(self.swap.calls, ["unload", PICTURES, CLIPS, MUSIC])
        self.film.making = False
        self.ctrl._dispatch(SID)  # noqa: SLF001 - the run's own look comes before the writer's
        self.assertEqual((self.hooks.turns, self.state().state), ([], "waiting"))  # nothing is asked of a writer that is out
        self.made()
        self.assertEqual(self.swap.calls, ["unload", PICTURES, CLIPS, MUSIC, RELOAD])
        self.assertEqual((len(self.hooks.turns), self.state().state, self.ctrl.aside), (1, "running", None))

    def test_the_run_ends_at_once_and_the_writer_comes_back_after_it(self):
        self.run_with(CLIPS)
        self.film.making = False
        self.ctrl._next(SID)  # noqa: SLF001 - the run's own look comes before the writer's
        self.assertEqual((self.state().stop_code, self.swap.calls), ("complete_rest", ["unload", CLIPS]))
        self.ctrl.poll_waiting()
        self.ctrl.poll_waiting()
        self.assertEqual(self.swap.calls, ["unload", CLIPS, RELOAD])

    def test_after_stop_the_writer_comes_back_once_the_clip_being_made_is_done(self):
        self.run_with(PICTURES, CLIPS)
        self.ctrl.stop(SID)
        self.ctrl.poll_waiting()
        self.assertEqual(self.swap.calls, ["unload", PICTURES])  # the last picture is still being made
        self.film.making, self.swap.others = False, True
        self.ctrl.poll_waiting()
        self.assertEqual(self.swap.calls, ["unload", PICTURES])  # and a render of somebody else runs
        self.swap.others = False
        self.ctrl.poll_waiting()
        self.ctrl.poll_waiting()
        self.assertEqual(self.swap.calls, ["unload", PICTURES, RELOAD])
        self.assertEqual((self.state().stop_code, self.hooks.turns), ("user_stopped", []))

    def test_carry_on_before_the_writer_is_back_goes_on_without_it(self):
        self.run_with(PICTURES, CLIPS, "write")
        self.ctrl.stop(SID)
        self.film.making = False
        self.ctrl.resume(SID, app_request=object())
        self.assertEqual(self.swap.calls, ["unload", PICTURES, CLIPS])
        self.made()
        self.assertEqual(self.swap.calls, ["unload", PICTURES, CLIPS, RELOAD])

    def test_a_stop_while_the_card_is_cleared_starts_no_render(self):
        self.ctrl = self.make(PICTURES)
        unload = self.swap.unload

        def stopped_meanwhile(stopped):
            fields = unload()
            self.ctrl.stop(SID)
            self.assertTrue(stopped())
            return fields

        self.swap.unload = stopped_meanwhile
        self.ctrl.start(SID, app_request=object(), project_id="p1", goal="The film.", adapter="rest")
        self.ctrl.poll_waiting()
        self.assertEqual(self.swap.calls, ["unload", RELOAD])

    def test_a_render_that_fails_stops_the_run_and_the_writer_comes_back(self):
        self.ctrl = self.make(CLIPS)
        self.film.act_error = "No video model is installed."
        self.ctrl.start(SID, app_request=object(), project_id="p1", goal="The film.", adapter="rest")
        self.assertEqual((self.state().stop_code, self.state().stop_detail), ("step_failed", "No video model is installed."))
        self.ctrl.poll_waiting()
        self.assertEqual(self.swap.calls, ["unload", RELOAD])

    def test_a_writer_that_does_not_come_back_stops_the_run_with_the_reason(self):
        self.run_with(PICTURES, "write", swap={"reload_error": "not enough memory on the card"})
        self.made()
        self.ctrl.poll_waiting()
        run = self.state()
        self.assertEqual((run.state, run.stop_code), ("stopped", "gpu_reload_failed"))
        self.assertIn("Qwen3.8-27B: not enough memory on the card", run.stop_reason)
        self.assertEqual((self.swap.calls, self.hooks.turns, self.ctrl.aside), (["unload", PICTURES, RELOAD], [], None))

    def test_the_swap_modes_and_what_fits(self):
        for mode, swap, unloads in (("never", {}, 0), ("always", {"peak": 1.0}, 1), ("auto", {"peak": 2.0}, 0),
                                    ("auto", {"peak": 40.0}, 0), ("auto", {}, 1)):
            with self.subTest(mode=mode, swap=swap):
                self.run_with(PICTURES, CLIPS, mode=mode, swap=swap)
                self.made()
                self.assertEqual(self.swap.calls, ["unload"] * unloads + [PICTURES, CLIPS])
                self.made()
                self.ctrl.poll_waiting()
                self.assertEqual(self.swap.calls, ["unload"] * unloads + [PICTURES, CLIPS] + [RELOAD] * unloads)
                self.ctrl.forget(SID)

    def test_pictures_fit_beside_the_writer_and_the_clips_do_not(self):
        self.run_with(PICTURES, CLIPS, swap={"job_gb": lambda name, args: 2.0 if name == PICTURES else 18.0})
        self.made()
        self.assertEqual(self.swap.calls, [PICTURES, "unload", CLIPS])

    def test_a_model_still_on_the_card_from_another_step_does_not_keep_the_writer_there(self):
        """Free is what the writer and the last render leave: 24 GB and an idle speech model, then the pictures' own."""
        for card, writer, idle, clip, steps in ((24.0, 16.0, 4.7, 19.5, [CLIPS]), (24.0, 9.0, 0.0, 19.5, [PICTURES, CLIPS]),
                                                (23.99, 16.0, 0.0, 22.5, [CLIPS]), (11.99, 6.0, 0.0, 11.5, [CLIPS]),
                                                (16.0, 5.0, 0.0, 13.2, [PICTURES, CLIPS])):
            with self.subTest(card=card, writer=writer):
                prices = {PICTURES: 8.8, CLIPS: clip}

                def free():
                    warm = next((prices[c] for c in reversed(self.swap.calls) if c in prices), idle)  # noqa: B023
                    return card - warm - (writer if self.swap.loaded() else 0.0)  # noqa: B023

                self.run_with(*steps, "write", swap={"card": card, "chat": writer, "free_gb": free,
                                                     "job_gb": lambda name, _args: prices[name]})  # noqa: B023
                for _ in steps:
                    self.made()
                self.assertEqual(self.swap.calls, [*steps[:-1], "unload", CLIPS, RELOAD])
                self.ctrl.forget(SID)

    def test_nothing_changes_where_the_render_makes_room_itself_or_with_no_writer(self):
        for swap in ({"gate_makes_room": lambda: True}, {"model": None}):
            for mode in ("auto", "always"):
                with self.subTest(swap=list(swap), mode=mode):
                    self.run_with(PICTURES, CLIPS, mode=mode, swap=swap)
                    self.made()
                    self.made()
                    self.ctrl.poll_waiting()
                    self.assertEqual(self.swap.calls, [PICTURES, CLIPS])
                    self.ctrl.forget(SID)

    def test_a_step_that_renders_nothing_leaves_the_writer(self):
        self.run_with("tick", "tick", PICTURES)
        self.assertEqual(self.swap.calls, ["tick", "tick", "unload", PICTURES])

    def test_the_writer_does_not_come_back_in_the_middle_of_a_step(self):
        from backend_service.keep_going.swap_run import bring_back

        self.run_with(PICTURES, "tick", "write")
        act = self.film.act
        self.film.act = lambda request: (act(request), bring_back(self.ctrl))
        self.film.renders_next = lambda *_: self.film.steps[0] == "tick"  # the app's own move between two renders
        self.made()
        self.assertEqual(self.swap.calls, ["unload", PICTURES, "tick"])
        self.ctrl.poll_waiting()
        self.assertEqual(self.swap.calls, ["unload", PICTURES, "tick", RELOAD])

    def test_a_model_loaded_meanwhile_stays_and_the_next_render_asks_the_rule_anew(self):
        self.run_with(PICTURES, CLIPS, "write")
        self.swap.model = "gemma"  # somebody loaded another model while the pictures are made
        self.ctrl.poll_waiting()
        self.assertIsNone(self.ctrl.aside)
        self.made()
        self.assertEqual(self.swap.calls, ["unload", PICTURES, "unload", CLIPS])
        self.made()
        self.assertEqual(self.swap.calls[-1], ("reload", "gemma", 4))  # theirs is the one that comes back
        self.assertEqual((self.swap.calls.count(RELOAD), len(self.hooks.turns)), (0, 1))

    def test_a_model_somebody_is_loading_is_waited_for_before_the_next_render(self):
        """Whether it began before the app asked for the card, or while the writer was leaving it."""
        for before in ([], ["unload"]):
            with self.subTest(before=before):
                def load(_stopped, begun=before):
                    if self.swap.calls == begun:
                        self.swap.calls.append("their load")
                        self.swap.model = "gemma"

                self.run_with(PICTURES, CLIPS, "write", swap={"model": "qwen" if before else None, "wait_for_load": load})
                self.assertEqual(self.swap.calls, [*before, "their load", "unload", PICTURES])  # not beside it
                self.made()
                self.made()
                self.assertEqual(self.swap.calls, [*before, "their load", "unload", PICTURES, CLIPS, ("reload", "gemma", 4)])
                self.ctrl.forget(SID)

    def test_stop_while_somebody_loads_a_model_leaves_it_alone(self):
        def load(stopped):
            self.ctrl.stop(SID)
            self.swap.calls.append(("stopped", stopped()))
            self.swap.model = "gemma"

        self.run_with(PICTURES, swap={"model": None, "wait_for_load": load})
        self.assertEqual((self.swap.calls, self.state().stop_code, self.swap.model), ([("stopped", True)], "user_stopped", "gemma"))

    def test_the_same_model_loaded_meanwhile_is_not_loaded_twice(self):
        self.run_with(PICTURES, "write")
        self.swap.model = "qwen"
        self.made()
        self.assertEqual(self.swap.calls, ["unload", PICTURES])
        self.assertEqual((len(self.hooks.turns), self.ctrl.aside), (1, None))

    def closed_and_opened(self, *steps):
        self.ctrl = self.make(*steps)
        self.swap.model = None  # no chat model is loaded when the app opens
        self.assertEqual((self.state().stop_code, self.ctrl.aside), ("app_restart", None))

    def test_the_app_closed_while_the_writer_was_out(self):
        self.run_with(PICTURES, CLIPS, "write")
        self.closed_and_opened(CLIPS, "write")
        self.ctrl.poll_waiting()
        self.assertEqual(self.swap.calls, [])  # nothing is loaded before Carry on
        self.closed_and_opened(CLIPS, "write")  # closed and opened once more: it is not forgotten
        self.ctrl.resume(SID, app_request=object())
        self.assertEqual(self.swap.calls, [CLIPS])
        self.made()
        self.assertEqual((self.swap.calls, len(self.hooks.turns)), ([CLIPS, RELOAD], 1))
        self.closed_and_opened("write")
        self.assertIsNone(self.ctrl.saved_aside)  # it was back: the next Carry on loads nothing

    def test_the_app_closed_while_the_writer_was_leaving(self):
        """The unload takes up to 20 s: which model it was is on disk before it starts."""
        self.ctrl, saved = self.make(PICTURES, "write"), []
        unload = self.swap.unload
        self.swap.unload = lambda stopped: saved.append(self.path.read_bytes()) or unload()
        self.ctrl.start(SID, app_request=object(), project_id="p1", goal="The film.", adapter="rest")
        self.path.write_bytes(saved[0])
        self.closed_and_opened(PICTURES, "write")
        self.ctrl.resume(SID, app_request=object())
        self.made()
        self.assertEqual((self.swap.calls, len(self.hooks.turns)), ([PICTURES, RELOAD], 1))

    def test_a_writer_that_did_not_leave_is_not_remembered(self):
        self.ctrl = self.make(PICTURES)
        for unload in (mock.Mock(return_value=None), mock.Mock(side_effect=RuntimeError("the engine did not stop"))):
            self.film.steps, self.film.making, self.swap.unload = [PICTURES], False, unload
            self.ctrl.start(SID, app_request=object(), project_id="p1", goal="The film.", adapter="rest")
            self.assertEqual((unload.call_count, self.swap.calls), (1, [PICTURES]))  # rendered beside it, as before
            self.assertEqual((self.ctrl.aside, self.ctrl.saved_aside), (None, None))
            self.assertNotIn("aside", json.loads(self.path.read_text(encoding="utf-8")))
            self.ctrl.forget(SID)
            self.swap.calls.clear()

    def test_after_a_restart_another_film_starts_with_the_model_that_is_loaded(self):
        self.run_with(PICTURES, "write")
        self.closed_and_opened("write")
        self.swap.model = "gemma"
        self.ctrl.start("lead-p2", app_request=object(), project_id="p2", goal="Another.", adapter="rest")
        self.assertEqual((self.ctrl.aside, len(self.hooks.turns)), (None, 1))
        self.ctrl.poll_waiting()
        self.assertEqual((self.swap.calls, self.swap.model, self.ctrl.saved_aside), ([], "gemma", None))

    def test_a_lead_that_remakes_a_flagged_clip_goes_by_the_same_rule(self):
        from backend_service.keep_going.adapters import View

        self.ctrl = self.make("remake")
        read = self.film.read
        self.film.renders_next = lambda *_: False  # the lead's adapter has none
        self.film.read = lambda **kw: View(project_id="p1", act=self.film.act, renders=True) if self.film.steps else read(**kw)
        self.ctrl.start(SID, app_request=object(), project_id="p1", goal="The film.")
        self.assertEqual(self.swap.calls, ["unload", "remake"])
        self.made()
        self.assertEqual(self.swap.calls, ["unload", "remake", RELOAD])


class AppRendersByThemselvesTests(AppRunCase):
    """The same in the app's own threads, with nobody asking: the run looks by itself, and so does the way back."""

    threaded = True

    def setUp(self):
        self.others = set(threading.enumerate())
        super().setUp()

    def tearDown(self):
        self.ctrl.stop(SID)
        for thread in set(threading.enumerate()) - self.others:  # each may be saving the runs still
            thread.join(60)
        super().tearDown()

    def until(self, check, what):
        deadline = time.monotonic() + 60
        while not check():
            self.assertLess(time.monotonic(), deadline, f"never: {what} {self.swap.calls} {self.state().state}")
            time.sleep(0.005)

    def test_by_itself(self):
        self.run_with(PICTURES, CLIPS, "write")
        for step in (PICTURES, CLIPS):
            self.until(lambda step=step: step in self.swap.calls and self.film.making, step)
            self.film.making = False
        self.until(lambda: self.hooks.turns and not self.state().dispatching, "the writer's turn")
        self.assertEqual(self.swap.calls, ["unload", PICTURES, CLIPS, RELOAD])

    def test_by_itself_after_stop(self):
        self.run_with(PICTURES, CLIPS)
        self.until(lambda: self.film.making and self.state().state == "waiting", "the pictures")
        self.ctrl.stop(SID)
        self.film.making = False
        self.until(lambda: self.ctrl.aside is None, "the writer is back")
        self.assertEqual(self.swap.calls, ["unload", PICTURES, RELOAD])

    def test_a_render_waits_for_a_writer_that_is_on_its_way_back(self):
        """Carry on while the writer loads: the clips do not start in the middle of the load."""
        self.run_with(PICTURES)
        self.until(lambda: self.film.making and self.state().state == "waiting", "the pictures")
        loading, go_on = threading.Event(), threading.Event()  # the load ends once the run waits for it, or renders
        reload, act = self.swap.reload, self.film.act
        self.swap.reload = lambda fields: (loading.set(), go_on.wait(60), reload(fields))
        self.film.act = lambda request: (go_on.set(), act(request))
        self.ctrl.stop(SID)
        self.film.making = False
        self.until(loading.is_set, "the writer's load")
        self.film.steps = [CLIPS]
        waits = SimpleNamespace(sleep=lambda seconds: (go_on.set(), time.sleep(seconds)))
        with mock.patch("backend_service.keep_going.swap_run.time", waits):
            self.ctrl.resume(SID, app_request=object())
            self.until(lambda: CLIPS in self.swap.calls and self.film.making, "the clips")
        self.assertEqual(self.swap.calls, ["unload", PICTURES, RELOAD, "unload", CLIPS])
        self.film.making = False


class CardTests(unittest.TestCase):
    """The unload and the way back of the app itself, on a stand-in for a card with 24 GB and a PC with 8 GB of system
    memory left, less than the writer's size."""

    def setUp(self):
        from backend_service.helpers import chat_room
        from backend_service.keep_going.gpu_swap import AppSwap
        from tests.test_chat_room import FakeState

        self.state = FakeState(held_gb=16.0)
        self.card = 6.0  # free on the card, with the writer on it
        for target, value in (("backend_service.helpers.memory_gate.cuda_free_vram_gb", lambda **_: self.card),
                              ("backend_service.helpers.chat_room.free_gb", lambda: 8.0),
                              ("backend_service.helpers.chat_room.settle", lambda before, expect, read, **_: read()),
                              ("backend_service.mcp_bridge.jobs.STORE.list", lambda *_: []),
                              ("backend_service.voice_client.release_gpu_for_media", self.release_voice),
                              ("backend_service.storyboard.store.LIVE_BATCHES", {})):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        unload = self.state.unload_model
        self.state.unload_model = lambda reason: (unload(reason), setattr(self, "card", 22.0))
        self.voice_released = 0
        self.room = chat_room.for_state(self.state)
        self.addCleanup(chat_room.ROOMS.remove, self.room)
        self.room.poll_seconds = 0.01
        self.phases = []
        load = self.state.load_model
        self.state.load_model = lambda request: (self.phases.append(self.room.phase), load(request))
        self.swap = AppSwap(self.state)

    def release_voice(self):
        self.voice_released += 1
        self.card = 22.0
        return ["voice"]

    def test_the_writer_comes_back_by_the_card_not_by_the_system_memory(self):
        from backend_service.helpers import chat_room

        fields = self.swap.unload()
        self.assertEqual((self.state.unloads, self.state.unload_reason, self.swap.loaded()), (1, "render", False))
        self.assertTrue(chat_room.away(self.state))  # messages, the clip checks and the project's page read this
        self.assertFalse(self.room._watching)  # noqa: SLF001 - one way back: the run's
        self.swap.reload(fields)
        self.assertEqual(([r.modelRef for r in self.state.loads], self.phases), (["qwen"], ["reloading"]))
        self.assertEqual((self.room.phase, self.room.fields, self.voice_released), (None, None, 0))

    def test_the_memory_gate_leaves_the_writer_to_the_run(self):
        from backend_service.helpers.job_queue import HEAVY_JOBS

        with HEAVY_JOBS.slot("video", "storyboard", "clips"):
            self.assertFalse(self.room.make(lambda credit=0.0: None if credit > 0 else {"code": "x"}))
            self.swap.unload()
            self.assertTrue(self.swap.busy())
            self.assertFalse(self.room.make(lambda credit=0.0: {"code": "x"}))
        self.assertEqual((self.state.unloads, self.state.loads), (1, []))
        self.assertFalse(self.swap.busy())

    def test_a_voice_model_still_on_the_card_goes_before_the_writer_loads(self):
        fields = self.swap.unload()
        self.card = 17.0  # a speech model took its share while the lines were spoken
        self.swap.reload(fields)
        self.assertEqual((self.voice_released, len(self.state.loads)), (1, 1))

    def test_a_reply_elsewhere_ends_before_the_writer_leaves(self):
        self.state.active_requests = 1
        asked = []

        def stopped():
            asked.append(self.state.unloads)
            if len(asked) == 3:
                self.state.active_requests = 0
            return False

        self.assertIsNotNone(self.swap.unload(stopped))
        self.assertEqual((asked, self.state.unloads), ([0, 0, 0], 1))

    def test_stop_ends_the_wait_and_a_reply_without_end_leaves_the_writer(self):
        from backend_service.progress import GenerationCancelled

        self.state.active_requests = 1
        with self.assertRaises(GenerationCancelled):
            self.swap.unload(lambda: True)
        self.room.idle_wait_seconds = 0.0
        self.assertIsNone(self.swap.unload())
        self.assertEqual((self.state.unloads, self.room.phase), (0, None))

    def test_a_model_somebody_loads_meanwhile_is_waited_for_and_kept(self):
        fields = self.swap.unload()
        self.state._loading_state = {"modelName": "Other"}  # noqa: SLF001

        def loaded(_seconds):
            self.state._loading_state = None  # noqa: SLF001
            self.state.runtime.loaded_model = SimpleNamespace(ref="other", path=None)

        with mock.patch("backend_service.keep_going.gpu_swap.time.sleep", loaded):
            self.swap.reload(fields)
        self.assertEqual((self.state.loads, self.state.runtime.loaded_model.ref, self.room.phase), ([], "other", None))

    def test_the_wait_for_somebodys_load_ends_with_a_stop_or_after_its_time(self):
        self.state._loading_state = {"modelName": "Other"}  # noqa: SLF001 - a load that hangs
        asked = []
        self.swap.wait_for_load(lambda: asked.append(1) or len(asked) == 3)
        self.assertEqual(len(asked), 3)
        self.room.idle_wait_seconds = 0.0
        self.swap.wait_for_load()

    def test_a_load_that_fails_says_so_and_lets_messages_through_again(self):
        fields = self.swap.unload()
        self.state.load_errors = [RuntimeError("the card is full")]
        with self.assertRaisesRegex(RuntimeError, "the card is full"):
            self.swap.reload(fields)
        self.assertEqual(self.state.activity, [("Model not loaded again", "Qwen4: the card is full")])
        self.assertEqual((self.room.phase, len(self.state.loads)), (None, 1))


class KeptRenderRuleTests(unittest.TestCase):
    """A render kept for after the turn starts under the same rules as one in the turn (D0230)."""

    def start(self, name, handler, args, project_id="p1"):
        from backend_service.keep_going.gpu_swap import AppSwap

        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=None)))
        models = mock.patch("backend_service.lead.guard.project_models", return_value=lambda kind: ["org/stills"])
        with mock.patch.dict("backend_service.mcp_bridge.tools.HANDLERS", {name: handler}), models, \
                mock.patch("backend_service.tools.studio.running_render", return_value=None):
            return AppSwap(SimpleNamespace(runtime=None)).start_render(request, name, args, project_id)

    def test_a_kept_draft_batch_runs_as_the_leads(self):
        from backend_service.lead.guard import LEAD_PROJECT

        seen = []
        job_id, error = self.start("storyboard_generate", lambda ctx, args: seen.append(LEAD_PROJECT.get()) or {"jobId": "j1"},
                                   {"project_id": "p1", "revision": 1, "draft": True})
        self.assertEqual((job_id, error, seen), ("j1", None, ["p1"]))  # "p1" is what keeps the project's own model

    def test_a_kept_single_render_gets_no_other_model(self):
        seen = []
        job_id, error = self.start("generate_image", lambda ctx, args: seen.append(args) or {"jobId": "j1"},
                                   {"prompt": "x", "model": "org/other"})
        self.assertEqual((job_id, seen), (None, []))
        self.assertIn("org/stills", error)

    def test_a_kept_single_render_keeps_the_size_it_was_approved_at(self):
        # Final on the card is 1536 on a model that recommends 1024. The turn's tier is in the kept call already;
        # read at Standard again after the turn, the render came out at 1024.
        seen = []
        with mock.patch("backend_service.tools.studio.variant_for", return_value={"recommendedResolution": "1024x1024"}), \
                mock.patch("backend_service.mcp_bridge.tools._state", return_value=None):
            job_id, _error = self.start("generate_image", lambda ctx, args: seen.append(args) or {"jobId": "j1"},
                                        {"prompt": "x", "model": "org/stills", "width": 1536, "height": 1536, "steps": 40})
        self.assertEqual(job_id, "j1")
        self.assertEqual((seen[0]["width"], seen[0]["height"], seen[0]["steps"]), (1536, 1536, 40))


class StudioToolDeferTests(unittest.TestCase):
    def test_a_kept_render_never_reaches_the_handler(self):
        from backend_service.tools import StructuredToolOutput
        from backend_service.tools.studio import StudioTool

        seen = []
        tool = {"name": "generate_image", "description": "x",
                "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}}
        studio = StudioTool(tool, lambda ctx, args: seen.append(args) or {"jobId": "j1"}, SimpleNamespace(app=None),
                            defer=lambda name, args: StructuredToolOutput(text="Queued", render_as="studio",
                                                                         data={"deferred": True}))
        out = studio.execute_structured(prompt="rose")
        self.assertEqual((out.text, seen), ("Queued", []))


if __name__ == "__main__":
    unittest.main()
