"""B1462: the chat model steps aside for a project render that does not fit beside it, and comes back.

Fakes stand in for the app state and the memory readings; the real unload, render and reload on unified memory
is exercised by hand (see the progress file), not here.
"""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import backend_service.app  # noqa: F401 - before any route module, which imports from it (this file run on its own)
from backend_service.helpers import chat_room, render_need
from backend_service.helpers.chat_room import ChatRoom, settle
from backend_service.helpers.job_queue import HEAVY_JOBS
from backend_service.helpers.memory_gate import gate_image_generation, gate_music_generation, gate_video_generation
from backend_service.progress import GenerationCancelled
from tests.storyboard_fixtures import on_a_mac

GB = 1024 ** 3


def loaded_model(**over):
    fields = dict(ref="qwen", name="Qwen4", canonicalRepo="org/qwen", source="library", backend="splash",
                  path="/m/qwen", cacheStrategy="native", cacheBits=0, fp16Layers=0, fusedAttention=False,
                  fitModelInMemory=True, contextTokens=262144, requestedContextTokens=262144,
                  speculativeDecoding=True, treeBudget=0, requestedTreeBudget=0, vision=False,
                  requestedMoeCpuLayers=None, engine="splash")
    return SimpleNamespace(**{**fields, **over})


class FakeRuntime:
    def __init__(self, held_gb=33.0):
        self.loaded_model = loaded_model()
        self.engine = object()
        self.held_gb = held_gb

    def _held_bytes(self, engine, info):
        return int(self.held_gb * GB)

    def _at_most_in_use(self, total):
        return total


class FakeState:
    def __init__(self, held_gb=33.0):
        import threading as _t

        self.runtime = FakeRuntime(held_gb)
        self.active_requests = 0
        self._loading_state = None
        self._lock = _t.RLock()
        self.logs, self.loads, self.unloads, self.activity = [], [], 0, []
        self.load_errors: list[Exception] = []

    def unload_model(self, reason="user"):
        self.unloads += 1
        self.unload_reason = reason
        self.runtime.loaded_model = None

    def load_model(self, request):
        self.loads.append(request)
        if self.load_errors:
            raise self.load_errors.pop(0)
        self.runtime.loaded_model = loaded_model(ref=request.modelRef, path=request.path, backend=request.backend)

    def add_log(self, area, level, text):
        self.logs.append((level, text))

    def add_activity(self, title, text):
        self.activity.append((title, text))


def room_for(state, free=18.0):
    room = ChatRoom(state)
    room.threaded = False  # tests call restore() themselves
    room.poll_seconds = 0.01
    return room


def gate(need):
    """A memory gate that needs ``need`` GB with 18 GB free: refuses unless the credit covers the gap."""
    return lambda credit=0.0: None if 18.0 + credit >= need else {"code": "x", "message": "no"}


def on_the_evidence_machine(case):
    """The figures below are those of a 64 GB Apple Silicon Mac: the test reads them the same on any machine."""
    from backend_service.helpers import memory_gate
    from tests.storyboard_fixtures import on_a_mac

    on_a_mac(case)
    footprint = memory_gate.model_memory_gb
    for patcher in (mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(total=64 * GB, available=18 * GB)),
                    mock.patch.object(memory_gate, "model_memory_gb", lambda variant, **_: footprint(variant, apple_silicon=True))):
        patcher.start()
        case.addCleanup(patcher.stop)


class Patched(unittest.TestCase):
    def setUp(self):
        self.free = 18.0
        for target, value in (("backend_service.helpers.chat_room.free_gb", lambda: self.free),
                              ("backend_service.helpers.chat_room.comfort_gb", lambda: 6.0),
                              ("backend_service.helpers.memory_gate.cuda_free_vram_gb", lambda **_: None)):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch("backend_service.helpers.chat_room.settle", lambda before, expect, read, **_: read())
        patcher.start()
        self.addCleanup(patcher.stop)
        # A job another test file left behind would read as "busy" and hold the reload back.
        for patcher in (mock.patch("backend_service.mcp_bridge.jobs.STORE.list", return_value=[]),
                        mock.patch("backend_service.storyboard.store.LIVE_BATCHES", {})):
            patcher.start()
            self.addCleanup(patcher.stop)


class SettleTests(unittest.TestCase):
    def run_settle(self, readings, **kw):
        clock = [0.0]
        values = iter(readings)
        last = [readings[0]]

        def read():
            last[0] = next(values, last[0])
            return last[0]

        def sleep(seconds):
            clock[0] += seconds

        result = settle(10.0, 20.0, read, sleep=sleep, clock=lambda: clock[0], **kw)
        return result, clock[0]

    def test_returns_as_soon_as_most_of_the_memory_is_back(self):
        result, waited = self.run_settle([10.0, 14.0, 22.0, 27.0, 30.0])
        self.assertEqual(result, 27.0)  # 10 + 80 % of 20
        self.assertLess(waited, 2.0)

    def test_stops_when_the_figure_no_longer_moves(self):
        result, waited = self.run_settle([10.0, 21.0, 21.0, 21.1, 21.0, 21.0, 21.0])
        self.assertAlmostEqual(result, 21.0, delta=0.2)
        self.assertLessEqual(waited, 3.0)

    def test_the_wait_is_bounded(self):
        readings = [10.0 + i * 0.5 for i in range(200)]  # creeping up for ever
        _result, waited = self.run_settle(readings, timeout=5.0)
        self.assertLessEqual(waited, 5.5)


class NeedMatchesGateTests(unittest.TestCase):
    """One source of truth: the figure shown is the figure the gate refuses at. Beside an NVIDIA card the gate asks for two,
    the card's memory and the system's (``test_memory_gate``), so this is about a computer with one memory."""

    def setUp(self):
        on_a_mac(self)

    LTX = {"id": "ltx", "name": "LTX", "repo": "org/ltx", "runtimeFootprintMpsGb": 17.0, "runtimeFootprintGb": 17.0,
           "sizeGb": 28.7, "recommendedResolution": "768x512", "defaultDurationSeconds": 4}
    FLUX = {"id": "flux", "name": "FLUX", "repo": "org/flux", "runtimeFootprintMpsGb": 20.3, "sizeGb": 12.0,
            "recommendedResolution": "1024x1024"}

    def check(self, need, refuses):
        for tenth in range(0, 640):
            free = tenth / 10
            self.assertEqual(refuses(free) is None, free >= need, f"free {free}, need {need}")

    def test_video_at_the_size_that_renders(self):
        for size in ((768, 512, 97), (1024, 576, 193), (1920, 1088, 193)):
            terms = render_need.video_terms(self.LTX, *size)
            need = render_need.video_need_gb(self.LTX, *size)
            self.check(need, lambda free: gate_video_generation(free, 0.0, **terms))
        self.assertGreater(render_need.video_need_gb(self.LTX, 1920, 1088, 193),
                           render_need.video_need_gb(self.LTX, 1024, 576, 193))
        self.assertGreaterEqual(render_need.video_need_gb(self.LTX, 1024, 576, 97), 17.0)

    def test_image_with_and_without_a_resident_model(self):
        for resident in (False, True):
            for size in ((1024, 1024), (2048, 2048)):
                terms = render_need.image_terms(self.FLUX, *size, resident=resident)
                need = render_need.image_need_gb(self.FLUX, *size, resident=resident)
                self.check(need, lambda free: gate_image_generation(free, 0.0, **terms))

    def test_music(self):
        variant = {"name": "ACE", "estimates": {"peakGb": 22.9, "idleGb": 15.2}}
        for resident in (False, True):
            terms = render_need.music_terms(variant, lane="mlx", resident=resident)
            need = render_need.music_need_gb(variant, lane="mlx", resident=resident)
            self.check(need, lambda free: gate_music_generation(free, 0.0, **terms))
        self.assertEqual(render_need.music_need_gb(variant, lane="mlx"), 22.9)
        # B1412: a small model is asked for its own peak, not the 23 GB budget; a row without one keeps the budget.
        small = {"name": "Small", "estimates": {"peakGb": 8.4, "idleGb": 6.7}}
        self.assertEqual(render_need.music_need_gb(small, lane="mlx"), 8.4)
        self.assertEqual(render_need.music_need_gb({"name": "Bare"}, lane="mlx"), 23.0)
        self.assertEqual(render_need.music_terms({"name": "Bare", "estimates": {"peakGb": 5.0}}, lane="mlx")["idle_gb"], 5.0)

    def test_room_verdict(self):
        self.assertEqual(render_need.room_verdict(25, 18, 33), "chat-unloads")
        self.assertEqual(render_need.room_verdict(8, 18, 33), "fits")
        self.assertEqual(render_need.room_verdict(60, 18, 33), "short")
        self.assertEqual(render_need.room_verdict(25, 18, None), "short")
        self.assertEqual(render_need.room_verdict(None, 18, 33), "unknown")
        # With room to leave over, the card says what the gate will do; with no chat model there is nothing to move.
        self.assertEqual(render_need.room_verdict(13, 18, 33, 6), "chat-unloads")
        self.assertEqual(render_need.room_verdict(12, 18, 33, 6), "fits")
        self.assertEqual(render_need.room_verdict(13, 18, None, 6), "fits")

    def test_less_memory_can_be_asked_about_too(self):
        from backend_service.helpers.memory_gate import credited

        on_the_evidence_machine(self)
        self.assertEqual(credited(18.0, 50.0, 0.0), (18.0, 50.0))
        self.assertEqual(credited(18.0, 50.0, -6.0)[0], 12.0)
        self.assertGreater(credited(18.0, 50.0, -6.0)[1], credited(18.0, 50.0, 6.0)[1])
        self.assertEqual(credited(2.0, 50.0, -6.0)[0], 0.0)


class EvidenceFigureTests(unittest.TestCase):
    """The figures of the run that showed the fault: the card and the estimate now say what the gates said."""

    def setUp(self):
        on_the_evidence_machine(self)

    def test_the_catalogue_rows_give_the_gates_own_figures(self):
        from backend_service import music_runtime
        from backend_service.helpers.generation_limits import shot_clip_frames
        from backend_service.helpers.images import _find_image_variant
        from backend_service.helpers.video import _find_video_variant

        ltx = _find_video_variant("dgrauet/ltx-2.5-mlx-q4")
        frames = shot_clip_frames(ltx["repo"], 8, 24)
        full = render_need.video_need_gb(ltx, *render_need.video_render_size(ltx, 1920, 1080, frames))
        small = render_need.video_need_gb(ltx, *render_need.video_render_size(ltx, 1024, 576, frames))
        self.assertEqual((round(full), round(small)), (35, 19))
        # From a picture, as a film's clips are: 720p for 5 s measured 26 GB and 1080p 45 GB (2026-12-14); the
        # figures without it were 19 and 22, and a 64 GB Mac had 7 GB left.
        five = [round(render_need.video_need_gb(ltx, *size, 121, from_picture=True)) for size in ((1280, 704), (1920, 1088))]
        self.assertEqual(five, [27, 45])
        self.assertTrue(render_need.starts_from_picture(ltx))
        # B1497: with the warm worker holding the model, only the clip above the model's own load is asked for.
        resident = [render_need.video_need_gb(ltx, *size, 121, resident=True, from_picture=True)
                    for size in ((768, 512), (1920, 1088))]
        self.assertLess(resident[0], 19.0)
        self.assertEqual(round(resident[1]), 45 - 19)
        terms = render_need.video_terms(ltx, 1920, 1088, 121, resident=True, from_picture=True)
        for tenth in range(0, 640):
            free = tenth / 10
            refused = gate_video_generation(free, 0.0, **terms, reuse_resident=True)
            self.assertEqual(refused is None, free >= resident[1], f"free {free}")
        flux = _find_image_variant("black-forest-labs/flux-3-image-klein-mflux")
        self.assertEqual(render_need.image_need_gb(flux, 1024, 1024), 23.5)
        ace = music_runtime.resolve_variant("ACE-Step/Ace-Step1.5")
        self.assertEqual(render_need.music_need_gb(ace, lane="mlx"), 22.9)

    def test_the_project_estimate_prices_the_clip_at_the_size_it_is_made(self):
        from backend_service.helpers.video import _find_video_variant
        from backend_service.storyboard.estimate import estimate
        from tests.storyboard_fixtures import StoreCase

        class Case(StoreCase):
            def runTest(self):  # pragma: no cover - only the fixture is used
                pass

        case = Case()
        case.setUp()
        try:
            project = case.new(shots=1)
            project = case.op(project, "edit_shot", shotId=project.shots[0].id, seconds=8)
            hardware = SimpleNamespace(kind="apple", bucket="apple-64", label="x", total_gb=64.0, usable_gb=51.8, unified=True)
            ltx = _find_video_variant("dgrauet/ltx-2.5-mlx-q4")
            peaks = []
            for size in ((1920, 1080), (1024, 576)):
                project.defaults.width, project.defaults.height, project.defaults.fps = *size, 24
                out = estimate(project, case.folder(project), what="clip", shot_ids=[project.shots[0].id],
                               image_variant=None, video_variant=ltx, missing=[], hardware=hardware)
                peaks.append(round(out["peakGb"]))
            self.assertEqual(peaks, [64, 27])  # it said 17 for both; a clip from its picture needs this
        finally:
            case.tearDown()


class MakeRoomTests(Patched):
    def test_a_project_render_gets_the_chat_models_memory(self):
        state = FakeState()
        room = room_for(state)
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertTrue(room.make(gate(25.0)))
        self.assertEqual(state.unloads, 1)
        self.assertEqual(room.phase, "away")
        self.assertEqual(room.fields["modelRef"], "qwen")
        self.assertEqual(room.fields["backend"], "splash")

    def test_both_stay_loaded_only_with_room_to_spare(self):
        # 18 GB free and 6 GB to leave over: 12 GB runs beside the chat model, 13 GB passes the gate but would swap.
        for need, unloads in ((12.0, 0), (13.0, 1)):
            state = FakeState()
            with HEAVY_JOBS.slot("video", "storyboard", "clip"):
                self.assertEqual(room_for(state).make(gate(need)), bool(unloads), need)
            self.assertEqual(state.unloads, unloads, need)

    def test_the_lead_and_agents_too_but_not_a_studio_button(self):
        for source, expected in (("agent", True), ("ui", False)):
            state = FakeState()
            with HEAVY_JOBS.slot("image", source, "x"):
                self.assertEqual(room_for(state).make(gate(22.0)), expected, source)
            self.assertEqual(state.unloads, 1 if expected else 0)

    def test_a_project_render_in_a_studio_slot_names_itself(self):
        # A project's music holds a Studio slot (so the Studio's Cancel stops it) and says it is a project render.
        state = FakeState()
        with HEAVY_JOBS.slot("music", "ui", "score"):
            self.assertTrue(room_for(state).make(gate(22.0), source="storyboard"))
        self.assertEqual(state.unloads, 1)

    def test_a_warm_model_that_passes_the_gate_still_gets_the_chat_models_memory(self):
        """Run 2, item 11: the estimate said the chat model steps aside, the gate passed the warm picture model on its
        small extra need, and the 28 GB writer stayed beside it (65.9 GB on a 64 GB Mac). The render's whole peak now
        decides, as the estimate does: 18 GB free less a 6 GB margin is short of a 20 GB render."""
        state = FakeState()
        with HEAVY_JOBS.slot("image", "storyboard", "still"):
            self.assertTrue(room_for(state).make(gate(5.0), need_gb=20.0))
        self.assertEqual((state.unloads, state.unload_reason), (1, "render"))
        from backend_service.helpers.render_need import room_verdict

        self.assertEqual(room_verdict(20.0, 18.0, 33.0, 6.0), "chat-unloads")  # what the estimate says

    def test_a_render_that_fits_beside_it_with_the_margin_keeps_the_chat_model(self):
        state = FakeState()
        with HEAVY_JOBS.slot("image", "storyboard", "still"):
            self.assertFalse(room_for(state).make(gate(5.0), need_gb=10.0))
        self.assertEqual(state.unloads, 0)

    def test_a_render_too_big_even_without_the_chat_model_leaves_it_to_the_gate(self):
        state = FakeState(held_gb=4.0)
        with HEAVY_JOBS.slot("image", "storyboard", "still"):
            self.assertFalse(room_for(state).make(gate(5.0), need_gb=40.0))  # "short": the gate's pass stands
        self.assertEqual(state.unloads, 0)

    def test_outside_a_heavy_job_nothing_happens(self):
        state = FakeState()
        self.assertFalse(room_for(state).make(gate(22.0)))
        self.assertEqual(state.unloads, 0)

    def test_a_render_that_would_not_fit_even_then_keeps_its_refusal_and_the_model(self):
        state = FakeState()
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertFalse(room_for(state).make(gate(60.0)))
        self.assertEqual(state.unloads, 0)

    def test_no_chat_model_or_a_card_of_its_own_changes_nothing(self):
        state = FakeState()
        state.runtime.loaded_model = None
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertFalse(room_for(state).make(gate(25.0)))
        state = FakeState()
        with mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", lambda **_: 6.0), \
                HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertFalse(room_for(state).make(gate(25.0)))
        self.assertEqual(state.unloads, 0)

    def test_never_unloaded_while_a_reply_is_being_generated(self):
        state = FakeState()
        state.active_requests = 1
        room = room_for(state)
        seen = {}

        def end_reply():
            time.sleep(0.15)
            seen["phase"], seen["unloads"] = room.phase, state.unloads
            state.active_requests = 0

        threading.Thread(target=end_reply, daemon=True).start()
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertTrue(room.make(gate(25.0)))
        self.assertEqual(seen, {"phase": "waiting", "unloads": 0})
        self.assertEqual(state.unloads, 1)

    def test_cancel_while_waiting_for_the_reply_keeps_the_model(self):
        state = FakeState()
        state.active_requests = 1
        room = room_for(state)
        with HEAVY_JOBS.slot("video", "storyboard", "clip", batch="b1"):
            threading.Timer(0.1, lambda: HEAVY_JOBS.cancel_batch("b1")).start()
            with self.assertRaises(GenerationCancelled):
                room.make(gate(25.0))
        self.assertEqual(state.unloads, 0)
        self.assertIsNone(room.phase)

    def test_the_wait_for_a_reply_gives_up_and_the_refusal_stands(self):
        state = FakeState()
        state.active_requests = 1
        room = room_for(state)
        room.idle_wait_seconds = 0.05
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertFalse(room.make(gate(25.0)))
        self.assertEqual(state.unloads, 0)
        # The wait itself ended it: without this line the test also passed when the wait never ran out.
        self.assertIn("gave up", " ".join(text for _level, text in state.logs))

    def test_ejecting_the_model_while_the_render_waits_asks_the_gate_again(self):
        state = FakeState()
        state.active_requests = 1
        room = room_for(state)

        def eject():  # the owner's own Unload: the memory is free, and nothing is to come back afterwards
            state.runtime.loaded_model = None
            state.active_requests = 0

        threading.Timer(0.1, eject).start()
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertTrue(room.make(gate(25.0)))
        self.assertEqual(state.unloads, 0)
        self.assertEqual((room.phase, room.fields), (None, None))

    def test_make_room_never_raises_into_a_render(self):
        state = FakeState()
        state.runtime._held_bytes = mock.Mock(side_effect=RuntimeError("boom"))
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertFalse(chat_room.make_room(state, gate(25.0)))
        self.assertTrue(any("boom" in text for _level, text in state.logs))


class RestoreTests(Patched):
    def away(self):
        state = FakeState()
        room = room_for(state)
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            room.make(gate(25.0))
        self.free = 50.0
        return state, room

    def test_the_same_model_comes_back_with_the_same_launch_settings(self):
        state, room = self.away()
        self.assertTrue(room.restore())
        request = state.loads[0]
        self.assertEqual((request.modelRef, request.backend, request.path, request.contextTokens,
                          request.speculativeDecoding), ("qwen", "splash", "/m/qwen", 262144, True))
        self.assertIsNone(room.phase)
        self.assertIsNone(room.fields)

    def test_not_while_anything_heavy_runs_or_waits(self):
        state, room = self.away()
        with HEAVY_JOBS.slot("music", "agent", "song"):
            self.assertFalse(room.restore())
        self.assertEqual(state.loads, [])
        self.assertEqual(room.phase, "away")
        with mock.patch("backend_service.storyboard.store.LIVE_BATCHES", {"b1"}):
            self.assertFalse(room.restore())  # a batch between two of its steps
        self.assertTrue(room.restore())

    def test_a_studio_render_that_frees_everything_brings_the_chat_model_back_afterwards(self):
        state = FakeState()
        state.runtime.unload_model = lambda reason: setattr(state.runtime, "loaded_model", None)
        room = room_for(state)
        with mock.patch.object(chat_room, "for_state", return_value=room):
            from backend_service.routes.music import _chat_aside

            with HEAVY_JOBS.slot("music", "ui", "song"):
                _chat_aside(state)  # the Music Studio's XL model
                self.assertIsNone(state.runtime.loaded_model)
                self.assertEqual(room.phase, "away")
                self.assertFalse(room.restore())  # not while the song is made
        self.free = 50.0
        self.assertTrue(room.restore())  # then the writer is back, so Studio Projects' Start is ready
        self.assertEqual(state.loads[0].modelRef, "qwen")

    def test_not_while_a_run_goes_on_to_a_render_of_its_own(self):
        state, room = self.away()
        state._keep_going = SimpleNamespace(renders_next=lambda: True)  # the next character's pictures
        self.assertFalse(room.restore())
        self.assertEqual(state.loads, [])
        state._keep_going = SimpleNamespace(renders_next=lambda: False)  # the writer's turn next
        self.assertTrue(room.restore())
        self.assertEqual(len(state.loads), 1)

    def test_a_model_loaded_meanwhile_is_left_alone(self):
        state, room = self.away()
        state.runtime.loaded_model = loaded_model(ref="other")
        self.assertTrue(room.restore())
        self.assertEqual(state.loads, [])
        self.assertIsNone(room.fields)

    def test_a_failed_load_is_tried_once_more_with_idle_media_engines_stopped(self):
        state, room = self.away()
        state.load_errors = [RuntimeError("not enough memory")]
        with mock.patch.object(room, "_free_idle_media") as free_media:
            self.assertTrue(room.restore())
        self.assertEqual(free_media.call_count, 2)  # before the load, and again before the second try
        self.assertEqual(len(state.loads), 2)
        self.assertIsNotNone(state.runtime.loaded_model)

    def test_the_render_model_is_released_before_the_reload_even_when_memory_looks_free(self):
        """Final run: the writer started loading while the warm picture model was still in (60.5 GB on 64 GB)."""
        state, room = self.away()
        order, load = [], state.load_model

        def load_after(request):
            order.append("load")
            load(request)

        state.load_model = load_after
        with mock.patch.object(room, "_free_idle_media", side_effect=lambda name: order.append("release")):
            self.assertTrue(room.restore())
        self.assertEqual(order, ["release", "load"])

    def test_an_idle_picture_pipeline_in_this_process_is_released_too(self):
        state, room = self.away()
        state._image_runtime = mock.Mock(_diffusers=SimpleNamespace(_loaded_repo="black-forest-labs/FLUX.2-klein-4B"))
        state._video_runtime = mock.Mock(_engine=SimpleNamespace(_loaded_repo=None))
        self.assertTrue(room.restore())
        state._image_runtime.unload.assert_called_once_with()
        state._video_runtime.unload.assert_not_called()
        self.assertEqual(len(state.loads), 1)

    def test_short_of_the_margin_after_the_release_the_reload_waits_then_gives_up(self):
        state, room = self.away()
        self.free = 36.0  # the 33 GB the model held, but not the 6 GB to leave over
        with mock.patch.object(room, "_free_idle_media") as free_media:
            self.assertFalse(room.restore())  # tried again later by the watcher
            free_media.assert_called_once()
            self.assertEqual((state.loads, room.phase), ([], "away"))
            self.free = 40.0  # the margin came back
            self.assertTrue(room.restore())
        self.assertEqual(len(state.loads), 1)
        state, room = self.away()
        self.free, room.reload_wait_seconds = 36.0, 0.0
        with mock.patch.object(room, "_free_idle_media"):
            self.assertTrue(room.restore())
        self.assertEqual((state.loads, room.fields), ([], None))
        self.assertTrue(any(level == "error" and "too little free memory" in text for level, text in state.logs))

    def test_a_model_that_will_not_come_back_is_reported_once(self):
        state, room = self.away()
        state.load_errors = [RuntimeError("no"), RuntimeError("still no")]
        with mock.patch.object(room, "_free_idle_media"):
            self.assertTrue(room.restore())
        self.assertEqual(len(state.loads), 2)
        self.assertTrue(any(level == "error" and "still no" in text for level, text in state.logs))
        self.assertTrue(state.activity)
        self.assertIsNone(room.fields)

    def test_the_watcher_brings_it_back_after_a_quiet_moment(self):
        state = FakeState()
        room = ChatRoom(state)
        room.poll_seconds, room.quiet_seconds = 0.01, 0.03
        with HEAVY_JOBS.slot("video", "storyboard", "clip"):
            self.assertTrue(room.make(gate(25.0)))
            self.free = 50.0
            time.sleep(0.15)
            self.assertEqual(state.loads, [])  # the render still holds the queue
        deadline = time.time() + 2
        while not state.loads and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(state.loads), 1)


class FreeFigureTests(unittest.TestCase):
    def test_the_lower_of_the_gates_figure_and_the_systems_available(self):
        """On a Mac the gate's figure counts reclaimable pages, among them a chat model's weights mapped from disk."""
        with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(30.0, 50.0)), \
                mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(available=12 * GB, total=64 * GB)):
            self.assertEqual(chat_room.free_gb(), 12.0)
        with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(10.0, 50.0)), \
                mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(available=12 * GB, total=64 * GB)):
            self.assertEqual(chat_room.free_gb(), 10.0)


class WholeNeedTests(unittest.TestCase):
    """The image and clip routes hand the chat room the render's whole peak, the figure the estimate prices."""

    def setUp(self):
        on_a_mac(self)

    def test_images_and_clips(self):
        from backend_service.helpers.render_need import image_need_gb, video_need_gb, video_render_size
        from backend_service.models import ImageGenerationRequest, VideoGenerationRequest
        from backend_service.routes import images, video

        picture = {"id": "img", "name": "Img", "repo": "org/img", "runtimeFootprintGb": 17.0, "runtimeFootprintMpsGb": 17.0}
        body = ImageGenerationRequest(modelId="img", prompt="p", width=1280, height=720)
        width, height, _ = images._resolve_image_size(body, picture)
        self.assertEqual(images._whole_need(picture, body), image_need_gb(picture, width, height))
        self.assertGreater(images._whole_need(picture, body), 17.0 - 1e-9)
        clip = {"id": "vid", "name": "Vid", "repo": "org/ltx", "runtimeFootprintGb": 20.0, "runtimeFootprintMpsGb": 20.0}
        body = VideoGenerationRequest(modelId="vid", prompt="p", width=576, height=320, numFrames=121, fps=24,
                                      startImagePath="/x.png")
        size = video_render_size(clip, 576, 320, 121)
        self.assertEqual(video._whole_need(clip, body), video_need_gb(clip, *size, from_picture=True))
        self.assertIsNone(video._whole_need(clip, None))


class LaunchFieldsTests(unittest.TestCase):
    """The reload names the engine the model ran on, with what the load asked for."""

    def fields(self, **over):
        from backend_service.keep_going.gpu_swap import launch_fields
        from backend_service.models import LoadModelRequest

        return LoadModelRequest(**launch_fields(loaded_model(**over)))

    def test_each_engine_keeps_its_backend_and_drafting(self):
        for backend, speculative in (("splash", True), ("mlx", True), ("tensorfold", True), ("llama.cpp", True),
                                     ("mlx", False), ("mtplx", True)):
            request = self.fields(backend=backend, speculativeDecoding=speculative)
            self.assertEqual((request.backend, request.speculativeDecoding), (backend, speculative))

    def test_what_the_load_asked_for_not_what_the_engine_ended_up_with(self):
        request = self.fields(backend="llama.cpp", contextTokens=32768, requestedContextTokens=65536, treeBudget=0,
                              requestedTreeBudget=8, requestedMoeCpuLayers=20, vision=True)
        self.assertEqual((request.contextTokens, request.treeBudget, request.moeCpuLayers, request.vision),
                         (65536, 8, 20, True))
        self.assertIsNone(self.fields(backend="llama.cpp").moeCpuLayers)


class UseTests(Patched):
    """Whatever has the chat model working is counted in one place, so no render unloads it meanwhile."""

    def during(self, work):
        """Run ``work()`` while a render asks for room; what the render saw, and the count once it is over."""
        state = FakeState()
        room = room_for(state)
        out = {}

        def render():
            with HEAVY_JOBS.slot("video", "storyboard", "clip"):
                out["made"] = room.make(gate(25.0))

        thread = threading.Thread(target=render)

        def inside():
            thread.start()
            time.sleep(0.1)
            out["phase"], out["unloads"] = room.phase, state.unloads

        work(inside)
        thread.join(timeout=10)
        self.assertEqual((out["phase"], out["unloads"]), ("waiting", 0))
        self.assertTrue(out["made"])
        self.assertEqual(state.unloads, 1)
        self.assertFalse(chat_room.in_use())

    def runtime(self, inside):
        from backend_service.inference.base import StreamChunk
        from backend_service.inference.controller import RuntimeController

        def generate(**kwargs):
            inside()
            return SimpleNamespace(text='{"shots": []}', runtimeNote=None)

        def stream(**kwargs):
            inside()
            yield StreamChunk(text="hi", done=True)

        runtime = RuntimeController()
        runtime.loaded_model = SimpleNamespace(name="Qwen4", ref="qwen", engine="mock", visionEnabled=False)
        runtime.engine = SimpleNamespace(generate=generate, stream_generate=stream)
        return runtime

    def test_a_shot_list_being_written(self):
        from backend_service.storyboard import planner

        project = SimpleNamespace(name="F", references=SimpleNamespace(styles=[], characters=[], places=[]))
        self.during(lambda inside: planner.ask(SimpleNamespace(runtime=self.runtime(inside), add_log=lambda *a: None),
                                               project, None, "p", {}))

    def test_a_streamed_answer_and_one_that_is_dropped_half_way(self):
        ask = dict(prompt="p", history=[], system_prompt=None, max_tokens=8, temperature=0.0)
        self.during(lambda inside: list(self.runtime(inside).stream_generate(**ask)))
        stream = self.runtime(lambda: None).stream_generate(**ask)
        next(stream)
        self.assertTrue(chat_room.in_use())
        stream.close()
        self.assertFalse(chat_room.in_use())

    def test_a_benchmark_from_its_load_to_its_last_item(self):
        from backend_service.state import benchmarks

        def work(inside):
            request = SimpleNamespace(mode="perplexity", modelRef="x", path=None, modelName=None)
            state = FakeState()
            state._find_catalog_entry = lambda ref: inside()  # its first step: nothing is loaded or asked yet
            state._find_library_entry = mock.Mock(side_effect=RuntimeError("far enough"))
            with self.assertRaisesRegex(RuntimeError, "far enough"):
                benchmarks.run_benchmark(state, request)

        self.during(work)

    def test_compare_and_html_challenges_between_the_load_and_the_answer(self):
        from backend_service.routes import compare
        from backend_service.routes.html_challenges import _helpers

        seen = []
        fake = SimpleNamespace(
            runtime=SimpleNamespace(clear_warm_pool=lambda: seen.append(chat_room.in_use()) or 0), add_log=lambda *a: None,
            load_model=mock.Mock(side_effect=RuntimeError("no")), unload_model=lambda: None,
            _requested_runtime_metrics_fields=lambda **kw: {})
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=fake)))
        model = compare.CompareModelRequest(modelRef="a", modelName="A")
        body = compare.CompareRequest(prompt="p", models=[model, model])
        with mock.patch.object(compare, "StreamingResponse", lambda stream, **kw: stream):
            list(compare.compare_models(request, body))
        with mock.patch.object(_helpers, "_update_manifest_slot"), mock.patch.object(_helpers, "_requested_runtime_payload", return_value={}):
            list(_helpers._stream_html_challenge_slot(state=fake, manifest={}, folder=None, slot_id="a", model=model, prompt="p",
                                                      system_prompt=None, thinking_mode=None, reasoning_effort=None))
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(seen), seen)
        self.assertFalse(chat_room.in_use())


class LeadTurnTests(Patched):
    def test_wait_for_job_answers_at_once_while_the_render_waits_for_the_reply(self):
        from backend_service.tools.studio import (WAIT_AGAIN_TEXT, WAIT_ENDED_TEXT, WAITS_IN_A_TURN, StudioTool,
                                                  TurnWaits)

        state = FakeState()
        chat_room.for_state(state).phase = "waiting"
        job = SimpleNamespace(done=threading.Event(), describe=lambda: {"jobId": "job-1", "state": "running"})
        tool = StudioTool.__new__(StudioTool)
        tool._tool, tool._watch, tool._is_cancelled, tool._request = {"name": "wait_for_job"}, None, lambda: False, object()
        tool._waits = TurnWaits()
        with mock.patch("backend_service.mcp_bridge.jobs.STORE.get", return_value=job), \
                mock.patch("backend_service.mcp_bridge.tools._state", return_value=state), \
                mock.patch("backend_service.mcp_bridge.tools.make_context", return_value=None):
            started = time.monotonic()
            output = tool._wait({"job_id": "job-1"})
            self.assertLess(time.monotonic() - started, 3.0)
            self.assertEqual(output.data["next"], chat_room.WAIT_TEXT)
            self.assertTrue(output.data["afterReply"])
            self.assertNotIn("endTurn", output.data)
            # B1525 fix K: the lead waited 148 more times in the same turn. The next waits answer at once, firmly,
            # and the third ends the turn so the chat model can step aside for the render.
            started = time.monotonic()
            again = tool._wait({"job_id": "job-1"})
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertEqual(again.data["next"], WAIT_AGAIN_TEXT)
            self.assertNotIn("endTurn", again.data)
            last = tool._wait({"job_id": "job-1"})
            self.assertEqual(WAITS_IN_A_TURN, 3)
            self.assertTrue(last.data["endTurn"])
            self.assertEqual(last.data["next"], WAIT_ENDED_TEXT)

    def test_keep_going_does_not_nudge_while_the_chat_model_is_away(self):
        from tests.test_keep_going_controller import SID, Base

        class Case(Base):
            def runTest(self):  # pragma: no cover - only the fixture is used
                pass

        case = Case()
        case.setUp()
        try:
            self.assertIsNone(case.ctrl._blocked(SID))
            case.hooks.chat_away = lambda: True
            self.assertEqual(case.ctrl._blocked(SID), "job")
        finally:
            case.tearDown()

    def test_a_run_whose_next_move_is_its_own_render_goes_on_while_the_model_is_away(self):
        from backend_service.keep_going.controller import KeepGoing
        from tests.test_keep_going_controller import SID, Base

        class Case(Base):
            def runTest(self):  # pragma: no cover - only the fixture is used
                pass

        case = Case()
        case.setUp()
        try:
            adapter = SimpleNamespace(renders_next=lambda pid: True)
            ctrl = KeepGoing(case.path, case.hooks, clock=case.clock, threaded=False, adapters=lambda name: adapter)
            ctrl.start(SID, cap=5, grant_mode="manual", hours=1, app_request=object())
            case.hooks.chat_away = lambda: True
            self.assertIsNone(ctrl._blocked(SID))  # the next character's pictures: no need to wait for the writer
            ctrl.get(SID).state = "waiting"
            self.assertTrue(ctrl.renders_next())  # and the chat room keeps the writer out for it
            adapter.renders_next = lambda pid: False
            self.assertEqual(ctrl._blocked(SID), "job")
            self.assertFalse(ctrl.renders_next())
        finally:
            case.tearDown()

    def test_a_message_sent_while_the_model_is_away_is_refused_calmly(self):
        from fastapi import HTTPException

        from backend_service.state.generation import _refuse_while_chat_model_away

        state = FakeState()
        _refuse_while_chat_model_away(state)  # nothing away: no refusal
        chat_room.for_state(state).phase = "away"
        with self.assertRaises(HTTPException) as caught:
            _refuse_while_chat_model_away(state)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail, chat_room.AWAY_TEXT)


class MusicGateTests(Patched):
    VARIANT = {"name": "ACE-Step 1.5 turbo", "engineModel": "turbo", "estimates": {"peakGb": 22.9, "idleGb": 15.2}}

    def setUp(self):
        super().setUp()
        on_the_evidence_machine(self)

    def refusal(self, state, source):
        from backend_service.routes.music import _music_memory_refusal

        signals = lambda: (18.4 if state.runtime.loaded_model is not None else 51.0, 60.0)  # noqa: E731
        with mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", signals), \
                mock.patch("backend_service.music_runtime.loaded_model", return_value=None), \
                mock.patch.object(chat_room.ChatRoom, "_watch"), \
                HEAVY_JOBS.slot("music", source, "song"):
            return _music_memory_refusal(state, self.VARIANT, "mlx")

    def test_the_song_of_the_evidence_run_is_made_with_the_chat_model_out(self):
        state = FakeState()
        self.assertIsNone(self.refusal(state, "agent"))
        self.assertEqual(state.unloads, 1)

    def test_the_music_studio_keeps_its_refusal(self):
        state = FakeState()
        refusal = self.refusal(state, "ui")
        self.assertEqual(refusal["code"], "memory_gate_music_low_available")
        self.assertEqual(state.unloads, 0)


class CardTests(Patched):
    def test_the_plan_card_is_calm_when_the_chat_model_will_step_aside(self):
        from backend_service.tools.studio_gate import memory_note

        state = FakeState()
        items = [{"kind": "image", "peakGb": 22.0}]
        with mock.patch("backend_service.helpers.memory_gate.available_memory_gb", return_value=14.0), \
                mock.patch("psutil.virtual_memory", return_value=SimpleNamespace(total=64 * GB, available=14 * GB)):
            self.free = 14.0
            note = memory_note(items, state)
            self.assertTrue(note["chatUnloads"])
            self.assertEqual(note["level"], "ok")
            self.assertIsNone(note["advice"])
            state.runtime.held_gb = 3.0  # a small chat model: unloading it would not be enough
            note = memory_note(items, state)
            self.assertFalse(note["chatUnloads"])
            self.assertEqual(note["level"], "risky")


if __name__ == "__main__":
    unittest.main()


class MusicSwapTests(unittest.TestCase):
    """Music from a project or an agent leaves the chat model to the chat room, as pictures and clips do: it is
    unloaded only when the music would not fit beside it, and loaded again afterwards. The Music Studio's own
    Generate still frees everything first for a model that unloads the others."""

    def run_music(self, source, cuda=None):
        from backend_service import music_runtime
        from backend_service.routes import music

        state = FakeState()
        state.image_runtime = mock.Mock()
        state.video_runtime = mock.Mock()
        state.runtime.unload_model = mock.Mock()  # the Studio button's direct unload
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=state)))
        variant = {"id": "m", "name": "Big Music", "engineModel": "m", "unloadsOthers": True}
        body = music.MusicGenerateRequest(caption="piano", instrumental=True, seconds=30)
        gate_calls = []
        with mock.patch.object(music, "_variant_or_400", return_value=variant), \
                mock.patch.object(music_runtime, "is_sound", return_value=False), \
                mock.patch.object(music_runtime, "check_text_length", return_value=None), \
                mock.patch.object(music_runtime, "readiness_error", return_value=None), \
                mock.patch.object(music_runtime, "generate", return_value={"items": [], "seconds": 1}), \
                mock.patch.object(music, "_music_memory_refusal",
                                  side_effect=lambda *a, **kw: gate_calls.append(kw.get("source"))):
            with mock.patch("backend_service.helpers.memory_gate.cuda_free_vram_gb", lambda **_: cuda):
                music.generate_music_locked(request, body, source=source)
        return state, gate_calls

    def test_a_project_or_agent_take_leaves_the_chat_model_to_the_chat_room(self):
        for source in ("storyboard", "agent"):
            state, gate_calls = self.run_music(source)
            self.assertEqual((state.unloads, state.runtime.unload_model.call_count), (0, 0), source)
            self.assertEqual(gate_calls, [source])
            state.image_runtime.unload.assert_called_once()
            state.video_runtime.unload.assert_called_once()

    def test_the_music_studio_button_still_frees_everything(self):
        state, gate_calls = self.run_music("ui")
        self.assertEqual((state.runtime.unload_model.call_count, gate_calls), (1, [None]))

    def test_on_a_graphics_card_of_its_own_the_chat_model_is_freed_as_before(self):
        state, _ = self.run_music("storyboard", cuda=20.0)
        self.assertEqual(state.runtime.unload_model.call_count, 1)
