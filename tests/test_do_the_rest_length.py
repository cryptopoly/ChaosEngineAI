"""Do the rest and a writer that does not get the shots to the film's length (SF-13), the step a stopped run stands on
(SF-20), and whose picks the takes made while it was paused are."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from unittest import mock

from backend_service.keep_going import KeepGoing
from backend_service.keep_going import rest
from backend_service.keep_going.nudge import TurnOutcome
from backend_service.storyboard.models import BatchRecord, BatchResult
from tests.test_do_the_rest import RestCase
from tests.test_keep_going_controller import FakeHooks


class LengthTests(RestCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.hooks = FakeHooks()
        self.adapt = self.adapter()
        self.ctrl = KeepGoing(Path(tmp.name) / "runs.json", self.hooks, threaded=False, adapters=lambda _name: self.adapt)

    def begin(self, *seconds: float, target: float = 16):
        project = self.op(self.new(), "set_flow", styleSkipped=True, castSkipped=True)
        for length in seconds:
            project = self.op(project, "add_shot", title="s", stillPrompt="the sea", seconds=length)
        project = self.op(project, "set_plan", filmSeconds=target)
        self.sess = f"lead-{project.id}"
        self.ctrl.start(self.sess, grant_mode="auto", hours=2, app_request=object(), project_id=project.id, goal="x",
                        template={}, adapter="rest")
        self.pid = project.id
        return project

    def turn(self, change=lambda project: None):
        """The writer's turn: what it changes, then its end."""
        change(self.store.load(self.pid))
        self.ctrl.on_turn_finished(TurnOutcome(session_id=self.sess, assistant={"text": "I did it.", "toolCalls": []},
                                               extra={"runId": self.ctrl.get(self.sess).id}))
        return self.ctrl.status(self.sess)

    def add(self, count: int, words: str = "a gull"):
        def change(project):
            for _ in range(count):
                project = self.op(project, "add_shot", title="more", stillPrompt=words, seconds=5)
        return change

    def test_a_film_that_is_too_long_is_not_offered_more_shots(self):
        self.begin(5, 5)
        self.assertIn("storyboard_shot add for more of the story", self.hooks.turns[-1].prompt)
        self.turn(self.add(4))
        self.assertIn("The shots run 30 s and the film is 16 s", self.hooks.turns[-1].prompt)
        self.assertIn("shorten them, add none", self.hooks.turns[-1].prompt)
        self.assertNotIn("add for more", self.hooks.turns[-1].prompt)

    def test_a_writer_that_only_adds_shots_is_paused_and_the_reason_is_the_length(self):
        self.begin(5, 5)
        for expected in ("running", "running", "stopped"):
            status = self.turn(self.add(4))
            self.assertEqual(status["state"], expected)
        self.assertEqual((status["stopCode"], status["stopDetail"], status["step"]), ("length_off", "70 s instead of 16 s", "shots"))
        self.assertIn("closer to the film's length", status["stopReason"])
        self.assertTrue(status["resumable"])
        self.ctrl.resume(self.sess, grant_mode="auto", hours=2, app_request=object())
        self.assertEqual(self.turn(self.add(1))["state"], "running")  # it counts anew

    def test_shots_added_without_words_do_not_hide_it(self):
        self.begin(5, 5)

        def words(project):
            for shot in project.shots:
                if not shot.stillPrompt:
                    project = self.op(project, "edit_shot", shotId=shot.id, stillPrompt="a gull")

        turns = 0
        while self.turn(self.add(4, words="") if turns % 2 == 0 else words)["state"] == "running" and turns < 12:
            turns += 1
        self.assertEqual(self.ctrl.status(self.sess)["stopCode"], "length_off")
        self.assertLess(turns, 8)

    def test_a_writer_that_gets_closer_goes_on_and_one_that_does_nothing_is_told_by_the_length(self):
        self.begin(9, 9, 9, 9)

        def shorten(project):
            shot = max(project.shots, key=lambda s: s.seconds)
            self.op(project, "edit_shot", shotId=shot.id, seconds=shot.seconds - 3)

        for _ in range(5):
            self.assertEqual(self.turn(shorten)["state"], "running")
        for _ in range(3):
            status = self.turn()
        self.assertEqual((status["stopCode"], status["stopDetail"]), ("length_off", "21 s instead of 16 s"))

    def test_another_length_is_measured_anew(self):
        """The closest the shots came is to one length of the film: a longer film asks for more shots again."""
        self.begin(5, 5, 5)
        self.assertEqual(self.turn(self.add(1))["state"], "running")  # 20 s of 16 s: 4 off

        def longer(project):
            self.op(project, "set_plan", filmSeconds=60)

        self.turn(longer)
        for _ in range(4):  # 25, 30, 35, 40 s of 60 s
            self.assertEqual(self.turn(self.add(1))["state"], "running")

    def test_a_length_that_was_reached_is_measured_anew(self):
        self.begin(5, 5)
        self.assertEqual(self.turn(self.add(3))["state"], "running")  # 25 s of 16 s
        self.assertEqual(self.ctrl.get(self.sess).length_off, [6.0, 16.0])  # 10 s was the closest
        self.assertIn("The shots run 25 s", self.hooks.turns[-1].prompt)

        def right(project):
            for shot in project.shots[3:]:
                project = self.op(project, "remove_shot", shotId=shot.id)
            self.op(project, "edit_shot", shotId=project.shots[0].id, seconds=6)

        self.turn(right)
        self.assertIsNone(self.ctrl.get(self.sess).length_off)


class PausedWorkTests(RestCase):
    def test_a_take_started_while_the_run_was_paused_is_no_writers_pick(self):
        project = self.op(self.new(shots=3), "set_flow", styleSkipped=True, castSkipped=True)
        since = time.time() - 100
        pauses = [[since + 40, since + 80]]
        project, before = self.take(project, 0, created=since + 20)
        project, own = self.take(project, 1, created=since + 60)
        project, late = self.take(project, 2, created=since + 50)  # the run's own batch was still making it at the stop

        def change(p, _folder):
            p.batches.append(BatchRecord(id="b1", what="still", state="done", createdAt=since + 10,
                                         results=[BatchResult(shotId=p.shots[2].id, kind="still", state="done", takeId=late)]))

        self.store.mutate(project.id, None, change, "test", reversible=False)
        self.adapter().read(goal="", project_id=project.id, since=since, pauses=pauses).act(None)
        self.assertEqual(self.store.load(project.id).flow.writerPicks, [before, late])
        self.assertNotIn(own, self.store.load(project.id).flow.writerPicks)

    def test_carry_on_keeps_when_the_run_was_paused(self):
        hooks, adapt = FakeHooks(), self.adapter()
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = KeepGoing(Path(tmp) / "runs.json", hooks, threaded=False, adapters=lambda _name: adapt)
            project = self.op(self.new(), "set_flow", styleSkipped=True, castSkipped=True)
            sess = f"lead-{project.id}"
            ctrl.start(sess, grant_mode="auto", hours=2, app_request=object(), project_id=project.id, goal="x", template={}, adapter="rest")
            ctrl.stop(sess, "user_stopped")
            stopped = ctrl.get(sess).stopped_at
            self.assertEqual(ctrl.status(sess)["step"], "shots")
            with mock.patch.object(rest, "_marks", return_value=[]) as marks:
                ctrl.resume(sess, grant_mode="auto", hours=2, app_request=object())
            (stop, on), = marks.call_args.args[3]
            self.assertEqual(stop, stopped)
            self.assertGreaterEqual(on, stop)
            self.assertEqual(KeepGoing(Path(tmp) / "runs.json", hooks, threaded=False, adapters=lambda _name: adapt).get(sess).pauses, [[stop, on]])
