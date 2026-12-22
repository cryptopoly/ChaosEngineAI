"""A shot whose files are gone (ST-7): it always has a way forward, and a clip that is still there is kept."""

from __future__ import annotations

import time
from unittest import mock

import backend_service.mcp_bridge.tools  # noqa: F401 - loads storyboard_tools, which start_clips reads
from backend_service.keep_going import rest
from backend_service.keep_going.adapters import StoryboardAdapter
from backend_service.storyboard import variations
from backend_service.storyboard.batch import Batch, BatchRefused
from backend_service.storyboard.timeline import shot_ready
from tests.storyboard_fixtures import FakeGenerators, fake_mp4
from tests.test_do_the_rest import RestCase


class LostCase(RestCase):
    def setUp(self):
        super().setUp()
        self.gens = FakeGenerators(self.src)

    def make(self, project, what="both", **kw):
        g = self.gens
        batch = Batch(self.store, project.id, what, g.make_still, g.make_clip, g.unload, g.last_frame, **kw)
        batch.start(self.store.load(project.id).revision)
        batch.run()
        return self.store.load(project.id)

    def lose(self, project, *kinds, shot=0):
        take = project.shots[shot].active()
        for kind in kinds:
            (self.folder(project) / getattr(take, kind)).unlink()
        return self.store.load(project.id)

    def made(self):
        return [c[0] for c in self.gens.calls if c[0] != "unload"]


class LostFileTests(LostCase):
    def test_a_lost_picture_keeps_the_clip_that_is_there_in_the_film(self):
        project = self.make(self.new(shots=1))
        project = self.lose(project, "still")
        self.assertEqual(project.shots[0].status, "done")
        self.assertTrue(shot_ready(project.shots[0]))

    def test_a_film_saved_with_that_shot_marked_missing_gets_it_back(self):
        project = self.make(self.new(shots=1))

        def older(p, _folder):
            p.shots[0].status = "missing"

        self.store.mutate(project.id, None, older, "older", reversible=False)
        self.assertEqual(self.lose(project, "still").shots[0].status, "done")

    def test_a_lost_clip_or_a_lost_picture_with_no_clip_is_missing_and_comes_back_with_its_file(self):
        for what, kind in (("both", "clip"), ("still", "still")):
            project = self.make(self.new(shots=1), what)
            path = self.folder(project) / getattr(project.shots[0].active(), kind)
            kept = path.read_bytes()
            self.assertEqual(self.lose(project, kind).shots[0].status, "missing", kind)
            path.write_bytes(kept)
            self.assertEqual(self.store.load(project.id).shots[0].status, "done", kind)

    def test_more_pictures_of_a_shot_that_lost_its_picture(self):
        project = self.lose(self.make(self.new(shots=1), "still"), "still")
        shot = project.shots[0]
        self.assertTrue(variations.can_vary(shot, "more-stills"))
        project = self.make(project, "more-stills", shot_ids=[shot.id], count=2)
        self.assertEqual(len(project.shots[0].takes), 3)

    def test_more_clips_of_a_shot_that_lost_only_its_clip(self):
        project = self.lose(self.make(self.new(shots=1)), "clip")
        project = self.make(project, "more-clips", shot_ids=[project.shots[0].id], count=1)
        self.assertEqual(len(project.shots[0].takes), 2)

    def test_more_clips_from_a_lost_picture_say_to_make_the_picture(self):
        project = self.lose(self.make(self.new(shots=1), "still"), "still")
        with self.assertRaises(BatchRefused) as caught:
            self.make(project, "more-clips", shot_ids=[project.shots[0].id], count=1)
        self.assertEqual(str(caught.exception), "Shot 1's picture file is missing. Make its picture again first.")

    def test_a_new_picture_and_then_a_clip_bring_the_shot_back(self):
        project = self.lose(self.make(self.new(shots=1)), "still", "clip")
        ids = [project.shots[0].id]
        project = self.make(self.make(project, "still", shot_ids=ids), "clip", shot_ids=ids)
        self.assertEqual(project.shots[0].status, "done")
        self.assertTrue(shot_ready(project.shots[0]))


class LostInDoTheRest(LostCase):
    def film_of(self, project):
        return self.op(self.op(project, "set_flow", styleSkipped=True, castSkipped=True), "edit_project",
                       defaults={"musicModel": "none"})

    def states(self, project):
        return {s["id"]: s["state"] for s in self.plan(project)["steps"]}

    def start(self, project):
        with mock.patch("backend_service.routes.storyboard.start_batch") as start, \
                mock.patch("backend_service.mcp_bridge.storyboard_tools._store", return_value=self.store):
            start.return_value.id = "b"
            rest.start_clips(None, self.store, project.id)
        rest._CLIPS_STARTED.pop(project.id, None)  # noqa: SLF001
        return start.call_args.args[4]

    def read(self, project):
        return self.adapter().read(goal="", project_id=project.id, since=time.time() + 60)  # nothing made by this run

    def test_a_lost_clip_is_made_again_from_its_picture(self):
        project = self.lose(self.make(self.film_of(self.new(shots=2))), "clip")
        self.assertEqual((self.states(project)["pictures"], self.states(project)["clips"]), ("done", "todo"))
        self.assertIsNone(self.read(project).before_nudge)
        self.assertEqual(self.start(project), [project.shots[0].id])
        project = self.lose(project, "clip", shot=1)  # every clip, with the pictures there: made again too
        self.assertIsNone(self.read(project).before_nudge)
        self.assertEqual(self.start(project), [s.id for s in project.shots])

    def test_a_lost_picture_stops_the_run_and_is_never_replaced_by_it(self):
        for lost in (("still",), ("still", "clip")):
            project = self.make(self.film_of(self.new(shots=3)), "both" if "clip" in lost else "still")
            project = self.lose(project, *lost)
            view = self.read(project)
            self.assertEqual(view.before_nudge, ("step_failed", "The picture of shot 1 cannot be found. Find the file "
                                                 "or make a new picture on the Pictures step, then carry on."), lost)
            self.assertIsNone(view.act)
            project = self.lose(project, *lost, shot=1)
            self.assertIn("The picture of shots 1-2 cannot be found. Find the files or", self.read(project).before_nudge[1])

    def test_a_lost_picture_whose_clip_is_there_needs_nothing(self):
        project = self.lose(self.make(self.film_of(self.new(shots=1))), "still")
        self.assertEqual((self.states(project)["pictures"], self.states(project)["clips"]), ("done", "done"))

    def test_lost_footage_of_your_own_stops_the_run_and_is_never_made(self):
        for start_from in ("upload", "generate"):
            project = self.make(self.film_of(self.new(shots=2)))
            project = self.op(project, "edit_shot", shotId=project.shots[0].id, startFrom=start_from)
            clip = str(fake_mp4(self.src / f"own-{start_from}.mp4"))
            project = self.op(project, "import_take", shotId=project.shots[0].id, clip=clip)
            self.assertEqual(self.read(self.lose(project, "clip")).before_nudge,
                             ("step_failed", "The footage of shot 1 cannot be found. Find the file on the Clips step, then "
                                             "carry on."), start_from)

    def test_a_film_with_none_of_its_files_left_stops_the_run(self):
        project = self.make(self.film_of(self.new(shots=2)))
        project = self.lose(self.lose(project, "still", "clip"), "still", "clip", shot=1)
        self.assertTrue(self.read(project).before_nudge[1].startswith("None of the film's pictures and clips can be found."))
        words = self.new(shots=2)  # clips from words alone: no picture says that the folder is there
        for shot in words.shots:
            words = self.op(words, "edit_shot", shotId=shot.id, startFrom="text")
        words = self.make(self.film_of(words))
        words = self.lose(self.lose(words, "clip"), "clip", shot=1)
        self.assertTrue(self.read(words).before_nudge[1].startswith("None of the film's pictures and clips can be found."))

    def test_the_leads_own_run_stops_too(self):
        project = self.lose(self.make(self.film_of(self.new(shots=2)), "still"), "still")
        view = StoryboardAdapter(reader=lambda _pid: self.film(project)).read(
            goal="", project_id=project.id, outcome=None, last_reply="")
        self.assertEqual(view.before_nudge[0], "step_failed")
        self.assertIn("The picture of shot 1 cannot be found.", view.before_nudge[1])
        self.assertIn("make none of it again by yourself", self.film(project).next_step(""))
