"""Stop and Carry on for "Do the rest for me" (ST-4): after Stop nothing new starts and the step being made is kept;
Carry on makes only what is left, by the app itself, also after the app was closed in the middle of a batch."""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.helpers.job_queue import HEAVY_JOBS
from backend_service.keep_going import rest, rest_stop
from backend_service.keep_going.controller import KeepGoing
from backend_service.keep_going.nudge import TurnOutcome
from backend_service.keep_going.rest import RestAdapter
from backend_service.storyboard import ambience, batch_turn, candidates, spoken
from backend_service.storyboard.batch import Batch
from backend_service.storyboard.models import BatchRecord, BatchResult
from backend_service.storyboard.store import ProjectStore
from tests.storyboard_fixtures import FakeGenerators, fake_mp4, png
from tests.test_do_the_rest import RestCase, can_make
from tests.test_keep_going_controller import FakeHooks


class SlowGenerators(FakeGenerators):
    """Each clip waits until the test lets it go on."""

    def __init__(self, src):
        super().__init__(src)
        self.started, self.go = threading.Semaphore(0), threading.Semaphore(0)

    def make_clip(self, shot, project, still):
        self.started.release()
        assert self.go.acquire(timeout=10)
        return super().make_clip(shot, project, still)

    def made(self):
        return [c[1] for c in self.calls if c[0] == "clip"]


class StopCase(RestCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp2 = Path(tmp.name)
        self.hooks = FakeHooks()
        self.gens = SlowGenerators(self.src)
        self.batches: list[Batch] = []
        self.starts = 0
        self.adapt = RestAdapter(jobs=lambda pid: [], starter=lambda *a: None, can_make=lambda: "none here",
                                 store=self.store, clip_starter=self.start_clips)
        self.ctrl = self.controller()
        patcher = mock.patch("backend_service.routes.storyboard_long.resume_batch", self.resume_batch)
        patcher.start()
        self.addCleanup(patcher.stop)

    def controller(self):
        return KeepGoing(self.tmp2 / "runs.json", self.hooks, threaded=False,
                         adapters=lambda name: self.adapt if name == "rest" else None)

    def batch(self, pid, what="clip", **kw):
        g = self.gens
        batch = Batch(self.store, pid, what, g.make_still, g.make_clip, g.unload, g.last_frame, **kw)
        self.batches.append(batch)
        return batch

    def start_clips(self, req, store, pid):
        self.starts += 1
        project = store.load(pid)
        ids = [s.id for s in project.shots if not s.active().clip]
        for part in (ids[:2], ids[2:]):  # two batches, as for a film whose sizes mix: the second waits its turn
            if part:
                batch = self.batch(pid, shot_ids=part)
                batch.start(None)
                batch.start_thread()
                rest._BATCHES_STARTED.setdefault(pid, []).append(batch.id)  # noqa: SLF001

    def resume_batch(self, req, pid, batch_id, revision):
        record = next(b for b in self.store.load(pid).batches if b.id == batch_id)
        batch = self.batch(pid, record.what)
        batch.resume(batch_id, revision)
        batch.start_thread()
        return batch

    def film_with_pictures(self, shots=3):
        project = self.op(self.new(shots=shots), "set_flow", styleSkipped=True, castSkipped=True)
        project = self.op(project, "edit_project", defaults={"musicModel": "none"})
        for n in range(shots):
            project, _ = self.take(project, n, created=1.0)
        self.sid = f"lead-{project.id}"
        return project

    def begin(self, project, ctrl=None):
        (ctrl or self.ctrl).start(self.sid, grant_mode="auto", hours=2, app_request=object(), project_id=project.id,
                                  goal="A keeper.", template={}, adapter="rest")

    def ended(self, *batches):
        for batch in batches or self.batches:
            self.assertTrue(batch.done.wait(10))

    def states(self, pid):
        return [b.state for b in self.store.load(pid).batches]


class StopTests(StopCase):
    def test_after_stop_the_clip_being_made_is_kept_and_nothing_new_starts(self):
        project = self.film_with_pictures()
        self.begin(project)
        self.assertTrue(self.gens.started.acquire(timeout=10))
        self.ctrl.stop(self.sid, "user_stopped")
        self.assertTrue(rest_stop.ending(project.id))  # the screen says what is still being finished
        self.gens.go.release(3)
        self.ended()
        self.assertEqual(self.gens.made(), [project.shots[0].id])
        self.assertEqual(self.states(project.id), ["paused", "paused"])
        self.assertFalse(rest_stop.ending(project.id))
        self.assertTrue(self.store.load(project.id).shots[0].active().clip)

    def test_carry_on_makes_only_the_clips_left_and_asks_no_writer(self):
        project = self.film_with_pictures()
        self.begin(project)
        self.assertTrue(self.gens.started.acquire(timeout=10))
        self.ctrl.stop(self.sid, "user_stopped")
        self.gens.go.release(3)
        self.ended()
        self.ctrl.resume(self.sid, grant_mode="auto", hours=2, app_request=object())
        for _ in range(4):
            self.ended()
            self.ctrl.poll_waiting()
        self.assertEqual(self.gens.made(), [s.id for s in project.shots])  # each once
        self.assertEqual((self.starts, self.hooks.turns), (1, []))  # the paused batches went on, no new one
        self.assertEqual(self.states(project.id), ["done", "done"])
        self.assertEqual(self.ctrl.status(self.sid)["stopCode"], "complete_rest")

    def test_carry_on_after_a_restart_does_the_same(self):
        project = self.film_with_pictures()

        def crashed(p, _folder):
            p.batches = [BatchRecord(id="b_old", what="clip", state="running", createdAt=1, results=[
                BatchResult(shotId=s.id, kind="clip", state=state)
                for s, state in zip(p.shots, ("cancelled", "running", "queued"))])]

        self.begin(project)
        self.assertTrue(self.gens.started.acquire(timeout=10))
        self.ctrl.stop(self.sid, "user_stopped")
        self.gens.go.release(3)
        self.ended()
        self.store.mutate(project.id, None, crashed, "test", reversible=False)
        self.store = self.adapt._store = ProjectStore(self.root)  # noqa: SLF001 - the app opens again
        self.assertEqual(self.store.load(project.id).batches[0].state, "paused")
        rest._BATCHES_STARTED.clear()  # noqa: SLF001 - in memory only
        ctrl = self.controller()
        ctrl.resume(self.sid, grant_mode="auto", hours=2, app_request=object())
        self.ended()
        ctrl.poll_waiting()
        self.assertEqual(self.gens.made(), [s.id for s in project.shots])
        self.assertEqual((self.starts, self.hooks.turns), (1, []))

    def test_a_batch_that_starts_while_stop_is_pressed_is_stopped_too(self):
        project = self.film_with_pictures()

        def starter(req, store, pid):
            self.ctrl.stop(self.sid, "user_stopped")  # pressed while the app starts the clips
            self.start_clips(req, store, pid)

        self.adapt._clip_starter = starter  # noqa: SLF001
        self.begin(project)
        self.gens.go.release(3)  # only now: the first clip may be in the making, no other
        self.ended()
        self.assertLessEqual(len(self.gens.made()), 1)
        self.assertEqual(self.states(project.id)[-1], "paused")

    def test_a_batch_the_writers_cancelled_turn_started_is_stopped_too(self):
        project = self.op(self.new(shots=2), "set_flow", styleSkipped=True, castSkipped=True)
        written = [s.id for s in project.shots]
        project = self.op(project, "add_shot", title="", stillPrompt="")
        self.sid = f"lead-{project.id}"
        self.begin(project)
        self.assertEqual(len(self.hooks.turns), 1)  # the third shot's words: the writer's turn
        self.hooks.running.add(self.sid)
        self.ctrl.stop(self.sid, "user_stopped")
        self.assertEqual(self.hooks.cancelled, [self.sid])
        batch = self.batch(project.id, "still", shot_ids=written)  # its tool call was already under way
        batch.start(None)
        outcome = TurnOutcome(session_id=self.sid, cancelled=True, extra={"runId": self.ctrl.get(self.sid).id})
        self.ctrl.on_turn_finished(outcome)
        batch.run()
        self.assertEqual(self.states(project.id), ["paused"])
        # Said once: a batch the owner starts later is theirs.
        own = self.batch(project.id, "still", shot_ids=written)
        own.start(None)
        self.ctrl.on_turn_finished(outcome)
        self.assertFalse(own.pause_event.is_set())
        own.run()

    def test_another_stop_leaves_the_batch_alone(self):
        project = self.film_with_pictures(1)
        self.begin(project)
        self.assertTrue(self.gens.started.acquire(timeout=10))
        self.ctrl.stop(self.sid, "job_stalled")
        self.assertFalse(self.batches[0].pause_event.is_set())
        self.gens.go.release()
        self.ended()

    def test_the_apps_other_jobs_stop_after_the_one_being_made_and_carry_on_says_no_failure(self):
        project = self.film_with_pictures(1)
        pid = project.id
        runs = []
        for module, marks in ((candidates, None), (spoken, rest._LINES_STARTED), (ambience, rest._AMBIENCE_STARTED)):  # noqa: SLF001
            run = SimpleNamespace(job=SimpleNamespace(id=f"j_{module.__name__}", projectId=pid, refId="c1", state="running"),
                                  cancel_event=threading.Event(), done=threading.Event())
            module.JOBS[run.job.id] = run
            self.addCleanup(module.JOBS.pop, run.job.id, None)
            if marks is not None:
                marks[pid] = run.job.id
            runs.append(run)
        rest._STARTED[(pid, "c1")] = runs[0].job.id  # noqa: SLF001
        rest_stop.halt(pid)
        self.assertTrue(all(run.cancel_event.is_set() for run in runs))
        self.assertTrue(rest_stop.ending(pid))
        for run in runs:
            run.job.state = "cancelled"
            run.done.set()
        self.assertFalse(rest_stop.ending(pid))
        self.assertIsNone(rest._lines_failed(pid))  # noqa: SLF001
        self.assertIsNone(rest._ambience_failed(pid))  # noqa: SLF001
        self.assertIsNone(rest._failed(pid, "c1", candidates.of_project))  # noqa: SLF001


class ServiceTests(StopCase):
    def state(self, loaded=None):
        return SimpleNamespace(runtime=SimpleNamespace(loaded_model=loaded))

    def test_the_screen_hears_what_stop_leaves_in_progress(self):
        from backend_service.lead import service

        project = self.film_with_pictures(2)
        with mock.patch.object(service, "_controller", return_value=self.ctrl):
            finishing = lambda: service._finishing(self.state(), self.sid, project.id)  # noqa: E731, SLF001
            self.assertFalse(finishing())
            self.begin(project)
            self.assertTrue(self.gens.started.acquire(timeout=10))
            self.assertFalse(finishing())  # it runs: nothing was stopped
            self.ctrl.stop(self.sid, "user_stopped")
            self.assertTrue(finishing())
            self.gens.go.release(2)
            self.ended()
            self.assertFalse(finishing())
            self.ctrl.get(self.sid).dispatching = True  # the writer's answer to the app is still on its way
            self.assertTrue(finishing())

    def test_clips_left_need_no_writer_to_carry_on(self):
        """After a restart no chat model is loaded; the app starts and resumes the clips itself."""
        from backend_service.lead import service

        project = self.film_with_pictures(1)
        ctrl = mock.MagicMock()
        ctrl.get.return_value = SimpleNamespace(state="stopped", stop_code="app_restart", adapter="rest", goal="", project_id=None)
        ctrl.working_lead.return_value = None
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=self.state())))
        with mock.patch.object(service, "_controller", return_value=ctrl), mock.patch.object(service, "ensure"), \
                mock.patch("backend_service.helpers.chat_room.away", return_value=False), \
                mock.patch("backend_service.tools.studio_gate.running_turns", return_value=[]), \
                mock.patch("backend_service.storyboard.store.default_store", return_value=self.store):
            service._start(request, project, "auto", 2, "rest")  # noqa: SLF001
        ctrl.resume.assert_called_once()


class CarryOnTests(StopCase):
    def paused(self, project, states=("done", "queued"), what="clip"):
        def change(p, _folder):
            kind = "still" if what == "still" else "clip"
            p.batches.append(BatchRecord(id=f"b_{len(p.batches)}", what=what, state="paused", createdAt=time.time(), results=[
                BatchResult(shotId=s.id, kind=kind, state=state) for s, state in zip(p.shots, states)]))

        return self.store.mutate(project.id, None, change, "test", reversible=False)

    def read(self, project):
        return self.adapt.read(goal="", project_id=project.id, since=time.time() + 60)

    def test_a_paused_batch_whose_shots_are_locked_now_is_let_go(self):
        project = self.paused(self.film_with_pictures(2), ("cancelled", "queued"))
        project = self.op(project, "lock", shotId=project.shots[1].id, locked=True)
        self.read(project).act(None)
        self.assertEqual(self.states(project.id), ["cancelled"])
        view = self.read(project)
        self.assertIsNone(view.before_nudge)  # not "The clips were stopped."
        self.assertIsNotNone(view.act)

    def test_a_batch_the_owner_stopped_for_good_is_not_a_failure(self):
        project = self.film_with_pictures(3)
        self.begin(project)
        self.assertTrue(self.gens.started.acquire(timeout=10))
        self.ctrl.stop(self.sid, "user_stopped")
        self.gens.go.release(3)
        self.ended()
        from backend_service.storyboard.batch_queue import cancel_paused

        for record in self.store.load(project.id).batches:
            cancel_paused(self.store, project.id, record.id)  # Stop the rest, on the paused bar
        self.assertIsNone(self.read(project).before_nudge)
        self.assertIsNotNone(self.read(project).act)

    def test_the_oldest_paused_batch_goes_first_and_needs_no_writer(self):
        project = self.op(self.new(shots=2), "set_flow", styleSkipped=True, castSkipped=True)
        project, _ = self.take(project, 0, created=1.0)
        project = self.paused(project, ("cancelled", "queued"), "still")
        project = self.paused(project, ("queued", "queued"), "clip")
        self.assertTrue(self.adapt.renders_next(project.id))
        with mock.patch.object(rest_stop, "resume_paused") as resume:
            self.read(project).act("req")
        resume.assert_called_once_with("req", self.store, project.id, "b_0")

    def test_a_clip_that_fails_after_carry_on_stops_the_run_once(self):
        project = self.paused(self.film_with_pictures(2), ("cancelled", "queued"))
        self.gens.make_clip = mock.Mock(side_effect=RuntimeError("no memory"))
        self.read(project).act(None)
        self.ended()
        self.assertEqual(self.read(project).before_nudge,
                         (rest.FAILED, "Some clips could not be made. Check them on the Clips step."))


class MadeMeanwhileTests(StopCase):
    """What the person adds or makes after Stop is theirs: Carry on does not make that step again and put it in the
    film over it, and it goes on with the rest."""

    def stopped(self, shots=4):
        """Clip 1 is made; clip 2 is left of its run, and clips 3 and 4 of the run behind it."""
        project = self.film_with_pictures(shots)
        self.begin(project)
        self.assertTrue(self.gens.started.acquire(timeout=10))
        self.ctrl.stop(self.sid, "user_stopped")
        self.gens.go.release(9)
        self.ended()
        return self.store.load(project.id)

    def carry_on(self, project):
        self.ctrl.resume(self.sid, grant_mode="auto", hours=2, app_request=object())
        for _ in range(4):
            self.ended()
            self.ctrl.poll_waiting()
        self.assertEqual(self.ctrl.status(self.sid)["stopCode"], "complete_rest", self.ctrl.status(self.sid))
        return self.store.load(project.id)

    def own(self, project, index, **what):
        files = {"clip": lambda: fake_mp4(self.src / f"own{time.time_ns()}.mp4"), "still": lambda: png(self.src / f"own{time.time_ns()}.png")}
        return self.op(project, "import_take", shotId=project.shots[index].id, **{k: str(files[k]()) for k in what})

    def test_an_own_clip_stays_in_the_film(self):
        project = self.stopped()
        project = self.own(project, 2, clip=True)
        own = project.shots[2].activeTake
        project = self.carry_on(project)
        self.assertEqual(self.gens.made(), [project.shots[n].id for n in (0, 1, 3)])
        self.assertEqual((project.shots[2].activeTake, len(project.shots[2].takes)), (own, 2))
        self.assertEqual([(r.state, r.error) for r in project.batches[1].results],
                         [("skipped", "made or added since the pause"), ("done", None)])

    def test_own_clips_for_all_that_was_left(self):
        project = self.stopped()
        for n in (1, 2, 3):
            project = self.own(project, n, clip=True)
        project = self.carry_on(project)
        self.assertEqual(self.gens.made(), [project.shots[0].id])

    def test_a_clip_made_on_the_row_is_not_made_again(self):
        project = self.stopped()
        batch = self.batch(project.id, "clip", shot_ids=[project.shots[2].id])  # completes the take with the picture
        batch.start(None)
        batch.run()
        project = self.store.load(project.id)
        row = project.shots[2].active().clip
        project = self.carry_on(project)
        self.assertEqual(self.gens.made(), [project.shots[n].id for n in (0, 2, 1, 3)])
        self.assertEqual((project.shots[2].active().clip, len(project.shots[2].takes)), (row, 1))

    def test_an_own_picture_gets_the_clip(self):
        """A run of pictures and clips, stopped between a shot's two: the clip is made from the picture added since."""
        project = self.op(self.new(shots=2), "set_flow", styleSkipped=True, castSkipped=True)
        batch = self.batch(project.id, "both")
        batch.start(None)
        self.gens.go.release(9)
        with mock.patch.object(self.gens, "make_clip", side_effect=lambda *a: self.fail("not yet")):
            still, seen = self.gens.make_still, []

            def make_still(shot, p):
                seen.append(shot.id)
                if len(seen) == 2:
                    batch.pause()
                return still(shot, p)

            batch.make_still = make_still
            batch.run()
        project = self.own(self.store.load(project.id), 0, still=True)
        own = project.shots[0].active()
        again = self.batch(project.id, "both")
        again.resume(batch.id, None)
        again.run()
        project = self.store.load(project.id)
        clips = [c for c in self.gens.calls if c[0] == "clip"]
        self.assertEqual(len(clips), 2)
        self.assertEqual((project.shots[0].activeTake, bool(project.shots[0].active().clip)), (own.id, True))
        self.assertEqual(project.shots[0].active().still, own.still)

    def test_an_own_picture_instead_of_the_one_left_to_make(self):
        project = self.op(self.new(shots=2), "set_flow", styleSkipped=True, castSkipped=True)
        batch = self.batch(project.id, "still")
        batch.start(None)
        batch.pause()
        batch.run()
        self.assertEqual(self.states(project.id), ["paused"])
        project = self.own(self.own(self.store.load(project.id), 0, still=True), 1, clip=True)
        from backend_service.storyboard.batch import BatchRefused
        from backend_service.storyboard.batch_queue import superseded

        self.assertTrue(superseded(project, project.batches[0]))  # the bar does not offer it either
        with self.assertRaisesRegex(BatchRefused, "Nothing left to resume"):
            self.batch(project.id, "still").resume(batch.id, None)
        self.assertEqual([c for c in self.gens.calls if c[0] == "still"], [])

    def test_a_shot_that_changed_since_is_still_made(self):
        project = self.stopped()
        sid = project.shots[2].id
        batch = self.batch(project.id, "clip", shot_ids=[sid])
        batch.start(None)
        batch.run()
        project = self.op(self.store.load(project.id), "edit_shot", shotId=sid, motionPrompt="she turns around")
        self.assertEqual(project.shots[2].status, "stale")
        again = self.batch(project.id, "clip")
        again.resume(project.batches[1].id, None)
        self.assertEqual(again.steps, [(sid, "clip"), (project.shots[3].id, "clip")])
        again.run()

    def test_a_shot_of_own_footage_does_not_hold_the_run(self):
        """Its clip is the person's to bring: neither a failed step nor a missing one is the run's to make."""
        project = self.stopped(3)
        project = self.op(self.own(project, 1, clip=True), "edit_shot", shotId=project.shots[1].id, startFrom="upload")

        def failed(p, _folder):
            p.shots[1].status = "failed"  # as the step made again left it

        project = self.store.mutate(project.id, None, failed, "test", reversible=False)
        project = self.op(project, "add_shot", title="mine", startFrom="upload")
        project = self.carry_on(project)
        self.assertEqual(self.gens.made(), [project.shots[0].id, project.shots[2].id])


class QueuedGenerators(SlowGenerators):
    """Makes its clips in the shared heavy slot, as the studio's makers do."""

    def make_clip(self, shot, project, still):
        batch = batch_turn._STEP.batch  # noqa: SLF001
        with HEAVY_JOBS.slot("video", "storyboard", batch_turn.job_label(project, shot, "clip"), batch=batch.id):
            batch_turn.slot_held()
            return super().make_clip(shot, project, still)


class WaitingStepTests(StopCase):
    """A step that only waits behind another job is taken out of the queue at once; the one being made is finished."""

    def setUp(self):
        super().setUp()
        self.gens = QueuedGenerators(self.src)
        self.gens.go.release(99)

    def waits(self, count=1, batch=None):
        for _ in range(3000):
            if len(HEAVY_JOBS.snapshot()["waiting"]) == count:
                return
            time.sleep(0.01)
        self.fail((HEAVY_JOBS.snapshot(), batch and batch.record().results))

    def test_stop_ends_at_once_and_carry_on_makes_the_clip(self):
        project = self.film_with_pictures()
        with HEAVY_JOBS.slot("video", "ui", "another film"):
            self.begin(project)
            self.waits()
            self.ctrl.stop(self.sid, "user_stopped")
            self.ended()
            self.assertFalse(rest_stop.ending(project.id))
            self.waits(0)
            self.assertFalse(HEAVY_JOBS.held().stop_asked)
        saved = self.store.load(project.id)
        self.assertEqual([[r.state for r in b.results] for b in saved.batches], [["queued", "queued"], ["queued"]])
        self.assertEqual((self.states(project.id), self.gens.made()), (["paused", "paused"], []))
        self.assertEqual({s.status for s in saved.shots}, {"done"})  # their pictures
        self.ctrl.resume(self.sid, grant_mode="auto", hours=2, app_request=object())
        for _ in range(4):
            self.ended()
            self.ctrl.poll_waiting()
        self.assertEqual(self.gens.made(), [s.id for s in project.shots])

    def test_a_step_that_was_about_to_ask_for_its_turn_does_not(self):
        project = self.film_with_pictures(1)
        batch = self.batch(project.id)
        batch.start(None)
        with HEAVY_JOBS.slot("video", "ui", "another film"), \
                mock.patch.object(batch, "_start_image", side_effect=lambda *a: batch.pause() and None):
            batch.start_thread()
            self.ended()
        self.assertEqual((self.states(project.id), self.gens.made()), (["paused"], []))

    def test_the_clip_being_made_is_not_asked_to_stop(self):
        project = self.film_with_pictures(1)
        self.gens.go = threading.Semaphore(0)
        batch = self.batch(project.id)
        batch.start(None)
        batch.start_thread()
        self.assertTrue(self.gens.started.acquire(timeout=10))
        batch.pause()
        self.assertFalse(HEAVY_JOBS._running.stop_asked)  # noqa: SLF001
        self.gens.go.release()
        self.ended()
        self.assertTrue(self.store.load(project.id).shots[0].active().clip)

    def test_a_clip_that_is_made_is_kept_when_its_check_or_its_second_try_waits(self):
        for waiting in ("check", "second try"):
            project = self.film_with_pictures(1)
            made, other = [], threading.Event()

            def make_clip(shot, p, still, made=made):
                path, info = QueuedGenerators.make_clip(self.gens, shot, p, still)
                made.append(path)
                return path, {**info, "speech": {"lines": [{"id": "l_1", "text": "Hello there my friend"}]}}

            def hear(_path, waiting=waiting):
                if waiting == "check":
                    self.other_job(other)
                    with HEAVY_JOBS.slot("voice", "storyboard", "checking", batch=batch.id):
                        self.fail("not after Stop")
                self.other_job(other)
                return {"text": "", "spans": []}

            batch = self.batch(project.id)
            batch.make_clip, batch.hear = make_clip, hear
            batch.start(None)
            batch.start_thread()
            self.waits(1, batch)
            batch.pause()
            self.ended()
            other.set()
            take = self.store.load(project.id).shots[0].active()
            self.assertEqual((len(made), bool(take.clip)), (1, True), waiting)
            self.assertEqual(take.speech.ok, None if waiting == "check" else False)

    def other_job(self, end):
        """Another job takes the slot and keeps it until ``end``."""
        got = threading.Event()

        def run():
            with HEAVY_JOBS.slot("video", "ui", "another film"):
                got.set()
                end.wait(10)

        threading.Thread(target=run, daemon=True).start()
        self.assertTrue(got.wait(10))

    def test_music_that_only_waits_is_left_for_carry_on(self):
        project = self.film_with_pictures(1)
        made = []

        def make(_request, _pid, *_a, **_kw):
            with HEAVY_JOBS.slot("music", "ui", "Score"):
                made.append(1)
            return {"project": project}

        with mock.patch("backend_service.storyboard.score.make", side_effect=make):
            with HEAVY_JOBS.slot("video", "ui", "another film"):
                rest.start_music(None, self.store, project.id)
                self.waits()
                rest_stop.halt(project.id)
                self.waits(0)
                for _ in range(3000):
                    if not rest_stop.ending(project.id):
                        break
                    time.sleep(0.01)
                self.assertFalse(rest_stop.ending(project.id))
            self.assertIsNone(rest._music_failed(project.id))  # noqa: SLF001 - Carry on makes it, with no "cancelled"
            self.assertEqual(made, [])
            rest.start_music(None, self.store, project.id)
            for _ in range(3000):
                if not rest_stop.ending(project.id):
                    break
                time.sleep(0.01)
        self.assertEqual(made, [1])


del RestCase, can_make  # not collected here again
