"""The picture check of finished clips (D0234, B1476): the chat model's verdict on eight frames recorded on the take,
advice only and fail soft, and in the lead's Keep going run one remake by the app, never two."""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.keep_going import look_remake
from backend_service.keep_going.adapters import StoryboardAdapter
from backend_service.storyboard import look_check, planner
from backend_service.storyboard.batch import Batch
from backend_service.storyboard.models import ClipLook
from tests.storyboard_fixtures import FakeGenerators, StoreCase

BAD = ClipLook(ok=False, score=2, fault="the coat turns blue in frames 4 to 8", model="Qwen4", frames=8)
GOOD = ClipLook(ok=True, score=9, model="Qwen4", frames=8)


def state_with(vision=True, reply='{"usable": false, "score": 2, "fault": "the coat turns blue in frames 4 to 8"}',
               error=None):
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        if error is not None:
            raise error
        return SimpleNamespace(text=reply)

    loaded = SimpleNamespace(name="Qwen4", ref="q4", visionEnabled=vision)
    state = SimpleNamespace(runtime=SimpleNamespace(loaded_model=loaded, generate=generate), logs=[])
    state.add_log = lambda *a: state.logs.append(a)
    return state, calls


FRAMES = lambda clip: ["Zg=="] * 8  # noqa: E731 - eight stand-in frames


class CheckTests(StoreCase):
    def setUp(self):
        super().setUp()
        p = self.new(shots=1)
        self.project, self.shot = p, p.shots[0]

    def test_a_spoiled_clip_gets_a_label_with_the_fault(self):
        state, calls = state_with()
        look = look_check.check(state, self.project, self.shot, Path("c.mp4"), frames=FRAMES)
        self.assertEqual((look.ok, look.score, look.model, look.frames), (False, 2, "Qwen4", 8))
        self.assertIn("coat turns blue", look.fault)
        self.assertEqual(len(calls[0]["images"]), 8)
        self.assertEqual(calls[0]["json_schema"], look_check.SCHEMA)
        self.assertIn("still 0", calls[0]["prompt"])  # the shot's own words
        good, _ = state_with(reply='{"usable": true, "score": 9, "fault": "none"}')
        ok = look_check.check(good, self.project, self.shot, Path("c.mp4"), frames=FRAMES)
        self.assertEqual((ok.ok, ok.fault), (True, ""))

    def test_no_check_without_a_model_that_sees_or_when_anything_fails(self):
        blind, calls = state_with(vision=False)
        self.assertIsNone(look_check.check(blind, self.project, self.shot, Path("c.mp4"), frames=FRAMES))
        self.assertEqual(calls, [])
        none = SimpleNamespace(runtime=SimpleNamespace(loaded_model=None))
        self.assertIsNone(look_check.check(none, self.project, self.shot, Path("c.mp4"), frames=FRAMES))
        broken, _ = state_with(error=RuntimeError("server gone"))
        self.assertIsNone(look_check.check(broken, self.project, self.shot, Path("c.mp4"), frames=FRAMES))
        garbled, _ = state_with(reply="I think it is fine")
        self.assertIsNone(look_check.check(garbled, self.project, self.shot, Path("c.mp4"), frames=FRAMES))
        few, calls = state_with()
        self.assertIsNone(look_check.check(few, self.project, self.shot, Path("c.mp4"), frames=lambda c: ["Zg=="]))
        self.assertEqual(calls, [])
        with mock.patch.object(look_check.media, "ffmpeg_exe", return_value=None):
            self.assertEqual(look_check.frames_of(Path("c.mp4")), [])

    def test_a_model_busy_with_a_plan_is_not_waited_for(self):
        state, calls = state_with()
        self.assertTrue(planner._BUSY.acquire(blocking=False))
        try:
            self.assertIsNone(look_check.check(state, self.project, self.shot, Path("c.mp4"), frames=FRAMES))
        finally:
            planner._BUSY.release()
        self.assertEqual(calls, [])

    def test_frames_are_taken_before_the_model_is_held_and_no_check_runs_during_a_chat_turn(self):
        state, calls = state_with()
        held = []

        def frames(clip):
            free = planner._BUSY.acquire(blocking=False)
            if free:
                planner._BUSY.release()
            held.append(not free)
            return FRAMES(clip)

        self.assertIsNotNone(look_check.check(state, self.project, self.shot, Path("c.mp4"), frames=frames))
        self.assertEqual(held, [False])  # ffmpeg never runs while the plan writer would be locked out
        state.active_requests = 1  # a chat reply is being written
        self.assertIsNone(look_check.check(state, self.project, self.shot, Path("c.mp4"), frames=FRAMES))
        self.assertEqual(len(calls), 1)

    def test_eight_frames_640_wide_from_a_real_clip(self):
        import base64
        import io
        import subprocess

        from PIL import Image

        exe = look_check.media.ffmpeg_exe()
        if not exe:
            self.skipTest("no bundled ffmpeg here")
        clip = self.src / "c.mp4"
        subprocess.run([exe, "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=832x480:rate=24:duration=2",
                        "-pix_fmt", "yuv420p", str(clip)], check=True, timeout=60)
        frames = look_check.frames_of(clip)
        self.assertEqual(len(frames), 8)
        with Image.open(io.BytesIO(base64.b64decode(frames[0]))) as img:
            self.assertEqual((img.format, img.width), ("JPEG", 640))

    def test_the_studio_wiring_gives_each_batch_the_check(self):
        from backend_service.storyboard import generators

        wiring = generators.studio_generators(SimpleNamespace(), "b1", Path("."))
        # A request with no app state: the check cannot run, so the clip is simply left unchecked.
        self.assertIsNone(wiring["look_clip"](self.shot, self.project, Path("c.mp4")))


class BatchLookTests(StoreCase):
    def run_batch(self, p, look, what="both"):
        gens = FakeGenerators(self.src)
        batch = Batch(self.store, p.id, what, gens.make_still, gens.make_clip, gens.unload, gens.last_frame)
        batch.look = look
        batch.start(p.revision)
        batch.run()
        return self.store.load(p.id)

    def test_the_take_records_the_check_of_its_clip(self):
        p = self.new(shots=2)
        seen = []

        def look(shot, project, clip):
            seen.append((shot.id, clip.suffix))
            return BAD if shot.id == p.shots[0].id else None

        p = self.run_batch(p, look)
        self.assertEqual(seen, [(p.shots[0].id, ".mp4"), (p.shots[1].id, ".mp4")])  # clips only, never a still
        first, second = (s.active() for s in p.shots)
        self.assertEqual(first.look, BAD)
        self.assertIsNone(second.look)  # not checked: no label
        self.assertEqual({s.status for s in p.shots}, {"done"})  # advice only: the shot is made all the same

    def test_stop_during_a_slow_check_ends_the_run_at_once(self):
        import threading
        import time

        p = self.new(shots=2)
        entered, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def look(shot, project, clip):
            entered.set()
            release.wait(10)  # a model that takes its time
            return GOOD

        gens = FakeGenerators(self.src)
        batch = Batch(self.store, p.id, "both", gens.make_still, gens.make_clip, gens.unload, gens.last_frame)
        batch.look = look
        batch.start(p.revision)
        runner = threading.Thread(target=batch.run, daemon=True)
        runner.start()
        self.assertTrue(entered.wait(10))
        began = time.monotonic()
        batch.cancel()
        runner.join(5)
        self.assertFalse(runner.is_alive())
        self.assertLess(time.monotonic() - began, 3)

    def test_a_broken_check_never_costs_the_clip(self):
        p = self.new(shots=1)
        p = self.run_batch(p, mock.Mock(side_effect=RuntimeError("boom")))
        take = p.shots[0].active()
        self.assertTrue(take.clip)
        self.assertIsNone(take.look)
        self.assertEqual(p.shots[0].status, "done")


class LookLaterTests(StoreCase):
    """B1476: a batch that also makes a still unloads the chat model for it, and the model comes back only after the
    batch, so the batch's clips are checked then."""

    def run_batch(self, p, look, later, cancel=False):
        gens = FakeGenerators(self.src)
        batch = Batch(self.store, p.id, "both", gens.make_still, gens.make_clip, gens.unload, gens.last_frame)
        batch.look, batch.look_later = look, later
        batch.start(p.revision)
        if cancel:
            batch.cancel_event.set()
        batch.run()
        return self.store.load(p.id)

    def test_the_batch_hands_over_its_unchecked_clips_at_its_end(self):
        p = self.new(shots=2)
        handed = []
        first = p.shots[0].id
        p = self.run_batch(p, lambda shot, project, clip: BAD if shot.id == first else None,
                           lambda store, pid, pending: handed.append((store, pid, pending)))
        second = p.shots[1]
        self.assertEqual(handed, [(self.store, p.id, [(second.id, second.activeTake)])])  # the checked one is not

    def test_no_hand_over_after_a_stop_or_without_a_check(self):
        handed = []
        later = lambda *a: handed.append(a)  # noqa: E731
        self.run_batch(self.new(shots=1), lambda *a: None, later, cancel=True)
        self.run_batch(self.new(shots=1), None, later)
        self.run_batch(self.new(shots=1), lambda *a: None, lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
        self.assertEqual(handed, [])

    def test_the_clips_are_checked_once_the_model_is_back(self):
        p = self.run_batch(self.new(shots=2), lambda *a: None, None)
        a, b = p.shots
        state, _ = state_with()
        seen = []

        def check_one(st, project, shot, clip):
            seen.append((shot.id, clip.is_file()))
            return BAD if shot.id == a.id else None

        from backend_service.helpers import chat_room

        with mock.patch.object(chat_room, "away", side_effect=[True, True, False]) as away:
            n = look_check.check_later(state, self.store, p.id, [(a.id, a.activeTake), (b.id, b.activeTake)],
                                       check_one=check_one, poll_seconds=0)
        self.assertEqual(away.call_count, 3)  # waited while the model was away
        self.assertEqual(n, 1)
        self.assertEqual(seen, [(a.id, True), (b.id, True)])
        p = self.store.load(p.id)
        self.assertEqual(p.shots[0].active().look, BAD)
        self.assertIsNone(p.shots[1].active().look)  # a check that could not run leaves it unchecked
        again = look_check.check_later(state, self.store, p.id, [(a.id, a.activeTake)], check_one=check_one,
                                       poll_seconds=0)
        self.assertEqual((again, len(seen)), (0, 2))  # already checked: not looked at again

    def test_a_model_that_does_not_come_back_or_stays_busy_checks_nothing(self):
        p = self.run_batch(self.new(shots=1), lambda *a: None, None)
        shot = p.shots[0]
        check_one = mock.Mock(return_value=GOOD)
        from backend_service.helpers import chat_room

        with mock.patch.object(chat_room, "away", return_value=True):
            self.assertEqual(look_check.check_later(SimpleNamespace(), self.store, p.id, [(shot.id, shot.activeTake)],
                                                    check_one=check_one, wait_seconds=0.05, poll_seconds=0.01), 0)
        replying = SimpleNamespace(active_requests=1)
        self.assertEqual(look_check.check_later(replying, self.store, p.id, [(shot.id, shot.activeTake)],
                                                check_one=check_one, wait_seconds=0.05, poll_seconds=0.01), 0)
        check_one.assert_not_called()
        self.assertIsNone(self.store.load(p.id).shots[0].active().look)

    def test_the_studio_wiring_waits_only_for_a_model_that_comes_back(self):
        from backend_service.helpers import chat_room

        state = SimpleNamespace()
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=state)))
        later = look_check.studio_look_later(request)
        with mock.patch.object(look_check, "check_later") as check_later, \
                mock.patch.object(chat_room, "away", return_value=False):
            later(self.store, "p1", [("s", "t")])
        check_later.assert_not_called()
        done = __import__("threading").Event()
        with mock.patch.object(look_check, "check_later", side_effect=lambda *a: done.set()) as check_later, \
                mock.patch.object(chat_room, "away", return_value=True):
            later(self.store, "p1", [("s", "t")])
            self.assertTrue(done.wait(5))
        self.assertEqual(check_later.call_args.args, (state, self.store, "p1", [("s", "t")]))
        from backend_service.storyboard import generators

        self.assertIn("look_later", generators.studio_generators(SimpleNamespace(), "b1", Path(".")))


def project_with(store_case, looks, locked=False):
    """A project whose one shot has a take per entry of ``looks`` (the last in use), each with a clip."""
    p = store_case.new(shots=1)
    gens = FakeGenerators(store_case.src)
    for _ in looks:
        batch = Batch(store_case.store, p.id, "both" if not p.shots[0].takes else "redo-clip", gens.make_still,
                      gens.make_clip, gens.unload, gens.last_frame)
        batch.start(p.revision)
        batch.run()
        p = store_case.store.load(p.id)

    def change(project, folder):
        shot = project.shots[0]
        for take, look in zip(shot.takes, looks):
            take.look = look
        shot.locked = locked

    store_case.store.mutate(p.id, None, change, "test looks", reversible=False)
    return store_case.store.load(p.id)


class RemakeTests(StoreCase):
    def setUp(self):
        super().setUp()
        look_remake._SENT.clear()
        look_remake._STARTED.clear()
        self.addCleanup(look_remake._SENT.clear)
        self.addCleanup(look_remake._STARTED.clear)

    def test_a_flagged_clip_is_remade_once(self):
        p = project_with(self, [BAD])
        sid = p.shots[0].id
        self.assertEqual(look_remake.due(p), [sid])
        started = []
        request = SimpleNamespace()
        look_remake.start(request, self.store, p.id, [sid],
                          starter=lambda *a: started.append(a) or SimpleNamespace(id="b_remake01"))
        self.assertEqual(started, [(request, p.id, None, "redo-clip", [sid], False, False)])
        self.assertEqual(look_remake.due(p), [])  # sent once: never again for that take
        self.assertEqual(look_remake._STARTED[p.id], ["b_remake01"])

    def test_no_remake_after_one_or_for_a_good_locked_or_unchecked_clip(self):
        self.assertEqual(look_remake.due(project_with(self, [BAD, BAD])), [])  # remade once and still flagged
        self.assertEqual(look_remake.due(project_with(self, [BAD, GOOD])), [])
        self.assertEqual(look_remake.due(project_with(self, [None])), [])
        self.assertEqual(look_remake.due(project_with(self, [BAD], locked=True)), [])

    def test_a_remake_that_cannot_start_is_logged_and_left(self):
        p = project_with(self, [BAD])
        logs = []
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
            chaosengine=SimpleNamespace(add_log=lambda *a: logs.append(a)))))

        def refuse(*args):
            raise RuntimeError("no video model")

        look_remake.start(request, self.store, p.id, [p.shots[0].id], starter=refuse)
        self.assertIn("no video model", logs[0][2])
        self.assertEqual(look_remake.due(p), [])  # not tried in a loop

    def test_the_leads_run_takes_the_remake_step_and_waits_for_it(self):
        p = project_with(self, [BAD])
        from backend_service.keep_going.project_state import film_state

        reader = lambda pid: film_state(self.store.load(pid), self.store.folder(pid))  # noqa: E731
        adapter = StoryboardAdapter(reader=reader, store=self.store, look_remake=True)
        manual = adapter.read(goal="a short film", project_id=p.id, outcome=None, last_reply="")
        self.assertIsNone(manual.act)  # D0281 default: no remake without a live auto grant
        view = adapter.read(goal="a short film", project_id=p.id, outcome=None, last_reply="", renders_ok=True)
        self.assertIsNotNone(view.act)
        self.assertTrue(view.renders)
        with mock.patch("backend_service.routes.storyboard.start_batch",
                        return_value=SimpleNamespace(id="b_remake02")) as start:
            view.act(SimpleNamespace())
        self.assertEqual(start.call_args.args[3:5], ("redo-clip", [p.shots[0].id]))

        def running(project, folder):
            from backend_service.storyboard.models import BatchRecord

            project.batches.append(BatchRecord.model_validate({"id": "b_remake02", "what": "redo-clip", "state": "running",
                                                               "createdAt": 1.0}))

        from backend_service.storyboard.store import LIVE_BATCHES

        LIVE_BATCHES.add("b_remake02")  # running in this process: a load leaves it running
        self.addCleanup(LIVE_BATCHES.discard, "b_remake02")
        self.store.mutate(p.id, None, running, "test batch", reversible=False)
        self.assertTrue(adapter.busy(p.id))
        self.assertFalse(StoryboardAdapter(reader=reader, store=self.store).busy(p.id))  # off for other runs
        plain = StoryboardAdapter(reader=reader, store=self.store).read(goal="a short film", project_id=p.id, outcome=None,
                                                         last_reply="")
        self.assertIsNone(plain.act)
