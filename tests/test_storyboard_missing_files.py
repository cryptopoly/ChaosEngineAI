"""A shot whose files are gone (ST-7): it always has a way forward, and a clip that is still there is kept."""

from __future__ import annotations

import json
import time
from unittest import mock

import backend_service.mcp_bridge.tools  # noqa: F401 - loads storyboard_tools, which start_clips reads
from backend_service.keep_going import rest
from backend_service.keep_going.adapters import StoryboardAdapter
from backend_service.keep_going.shot_list import checks_due
from backend_service.storyboard import guide, stages
from backend_service.storyboard import store as store_module
from backend_service.storyboard import variations
from backend_service.storyboard.batch import Batch, BatchRefused
from backend_service.storyboard.batch_queue import cancel_paused, superseded
from backend_service.storyboard.models import BatchRecord, BatchResult, dump
from backend_service.storyboard.timeline import shot_ready
from tests.storyboard_fixtures import FakeGenerators, fake_mp4, png
from tests.test_do_the_rest import RestCase
from tests.test_storyboard_routes import H, StoryboardRouteCase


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

    def test_a_paused_run_whose_shots_lost_their_files_can_be_cleared(self):
        project = self.make(self.new(shots=2))
        ids = [s.id for s in project.shots]
        record = BatchRecord(id="b_lost", what="clip", state="paused",
                             results=[BatchResult(shotId=i, kind="clip", state="queued") for i in ids])
        self.store.mutate(project.id, None, lambda p, _f: p.batches.append(record), "seed", reversible=False)
        self.lose(project, "still", "clip", shot=0)
        project = self.lose(project, "still", "clip", shot=1)
        self.assertEqual([s.status for s in project.shots], ["missing", "missing"])
        self.assertTrue(superseded(project, project.batches[-1]))  # nothing to resume: its bar offers Clear
        cancel_paused(self.store, project.id, record.id)
        self.assertEqual(self.store.load(project.id).batches[-1].state, "cancelled")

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
        rest._BATCHES_STARTED.pop(project.id, None)  # noqa: SLF001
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

    def test_a_lost_clip_of_the_app_is_made_again_from_an_own_picture(self):
        """The clip completed the take of the picture that was brought in: it is no footage of the person's."""
        project = self.film_of(self.new(shots=2))
        project = self.op(project, "import_take", shotId=project.shots[0].id, still=str(png(self.src / "own.png")))
        project = self.make(project)

        def named(p, _folder):
            p.shots[0].active().settings = {"clipModel": "A clip model"}  # as the real makers record

        project = self.store.mutate(project.id, None, named, "test", reversible=False)
        self.assertEqual((len(project.shots[0].takes), project.shots[0].active().origin), (1, "upload"))
        project = self.lose(project, "clip")
        self.assertIsNone(self.read(project).before_nudge)
        self.assertEqual(self.start(project), [project.shots[0].id])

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

    def test_files_that_are_back_need_one_carry_on(self):
        """The batch that failed with its files gone is not said again once they are back."""
        project = self.film_of(self.new(shots=2))
        project = self.make(project, "still")
        rest._BATCHES_STARTED[project.id] = ["b_gone"]  # noqa: SLF001
        self.addCleanup(rest._BATCHES_STARTED.pop, project.id, None)  # noqa: SLF001

        def failed(p, _folder):
            p.batches.append(BatchRecord(id="b_gone", what="clip", state="failed", results=[
                BatchResult(shotId=s.id, kind="clip", state="failed", error="No such file") for s in p.shots]))

        self.store.mutate(project.id, None, failed, "test", reversible=False)
        media = self.folder(project) / "media"
        away = media.with_name("away")
        media.rename(away)
        self.assertIn("can be found", self.read(project).before_nudge[1])
        away.rename(media)
        view = self.read(project)
        self.assertIsNone(view.before_nudge)
        self.assertIsNotNone(view.act)

    def test_a_folder_that_is_gone_is_said_in_plain_words(self):
        project = self.film_of(self.new(shots=1))
        self.folder(project).rename(self.folder(project).with_name("moved"))
        self.assertEqual(self.read(project).before_nudge,
                         ("step_failed", "The film's folder cannot be found. Put it back where it was, then carry on."))

    def test_the_leads_own_run_stops_too(self):
        project = self.lose(self.make(self.film_of(self.new(shots=2)), "still"), "still")
        view = StoryboardAdapter(reader=lambda _pid: self.film(project)).read(
            goal="", project_id=project.id, outcome=None, last_reply="")
        self.assertEqual(view.before_nudge[0], "step_failed")
        self.assertIn("The picture of shot 1 cannot be found.", view.before_nudge[1])
        self.assertIn("make none of it again by yourself", self.film(project).next_step(""))


class StepBarAgrees(LostCase):
    """The step bar, the run and the Pictures card count a lost picture the same way (ST-7)."""

    def film_of(self, project):
        return self.op(project, "set_flow", styleSkipped=True, castSkipped=True)

    def count(self, project):
        bar = guide.build(project, folder=self.folder(project))["stages"]["stages"]
        step = next(s for s in bar if s["id"] == "pictures")
        return step["short"]["n"], step["short"]["total"], step["status"]

    def lost(self, *kinds):
        return self.lose(self.make(self.film_of(self.new(shots=2)), "both" if "clip" in kinds else "still"), *kinds)

    def test_a_lost_picture_is_not_counted_and_is_again_when_its_file_returns(self):
        for kinds in (("still",), ("still", "clip")):
            project = self.lost(*kinds)
            self.assertEqual(self.count(project), (1, 2, "in-progress"), kinds)
            self.assertEqual(self.film(project).lost_pictures, [1], kinds)
            for kind in kinds:
                (self.folder(project) / getattr(project.shots[0].active(), kind)).write_bytes(b"back")
            project = self.store.load(project.id)
            self.assertEqual(self.count(project), (2, 2, "done"), kinds)
            self.assertEqual(self.film(project).lost_pictures, [], kinds)

    def test_a_lost_clip_or_a_picture_whose_clip_is_there_changes_no_count(self):
        for kind in ("clip", "still"):
            project = self.lose(self.make(self.film_of(self.new(shots=2))), kind)
            self.assertEqual(self.count(project), (2, 2, "done"), kind)

    def test_an_edit_an_undo_and_a_redo_keep_the_count(self):
        project = self.lost("still", "clip")
        project = self.op(project, "edit_shot", shotId=project.shots[1].id, title="A new name")
        self.assertEqual((self.count(project), self.film(project).lost_pictures), ((1, 2, "in-progress"), [1]))
        project = self.store.undo(project.id, project.revision)
        self.assertEqual((self.count(project), self.film(project).lost_pictures), ((1, 2, "in-progress"), [1]))
        project = self.store.redo(project.id, project.revision)
        self.assertEqual((self.count(project), self.film(project).lost_pictures), ((1, 2, "in-progress"), [1]))

    def test_it_is_never_saved_nor_sent(self):
        project = self.lost("still", "clip")
        fields = set(dump(project.shots[0]))
        project = self.op(project, "edit_shot", shotId=project.shots[1].id, title="A new name")
        saved = json.loads((self.folder(project) / "project.json").read_text(encoding="utf-8"))
        self.assertEqual(set(saved["shots"][0]), fields)
        self.assertFalse([f for f in fields if f.startswith("_") or "gone" in f.lower()])
        self.assertNotIn("picture_gone", json.dumps(saved) + json.dumps(dump(project)) + project.model_dump_json())

    def test_a_run_leaves_the_words_and_the_cast_of_a_lost_shot_alone(self):
        project = self.new(shots=2)
        project = self.op(self.op(project, "set_flow", styleSkipped=True), "add_reference", kind="character", name="Mara",
                          description="A keeper", inEveryShot=True)
        project = self.lose(self.lose(self.make(project, "still"), "still"), "still", shot=1)
        self.assertEqual(rest._unseen(project), {})  # noqa: SLF001 - her name is not in the words; the pictures had her
        with mock.patch.object(rest, "checks_to_fix", return_value=[{"code": "equal-run"}]):
            self.assertFalse(checks_due(project, lambda: True))  # a film that was made is not a new one

    def test_the_lead_is_not_told_to_make_a_lost_picture_for_a_clip(self):
        project = self.lost("still")
        project = self.op(project, "add_reference", kind="character", name="Mara", description="A keeper", inEveryShot=True)
        self.assertFalse(stages.clip_needs_picture(project, project.shots[0]))


class ApiAnswers(StoryboardRouteCase):
    def test_every_answer_has_the_count_and_not_the_private_fact(self):
        pid, _data = self.create(shots=2)
        store = store_module.default_store()
        g = FakeGenerators(self.src)
        batch = Batch(store, pid, "both", g.make_still, g.make_clip, g.unload, g.last_frame)
        batch.start(store.load(pid).revision)
        batch.run()
        project = store.load(pid)
        take = project.shots[0].active()
        for rel in (take.still, take.clip):
            (store.folder(pid) / rel).unlink()
        url = f"/api/storyboard/projects/{pid}"
        edit = {"revision": project.revision, "op": "edit_shot", "args": {"shotId": project.shots[1].id, "title": "New"}}
        answers = [self.client.get(url, headers=H), self.client.post(f"{url}/ops", json=edit, headers=H)]
        for path in ("undo", "redo"):
            answers.append(self.client.post(f"{url}/{path}", json={"revision": answers[-1].json()["project"]["revision"]}, headers=H))
        for answer in answers:
            self.assertEqual(answer.status_code, 200, answer.text)
            self.assertNotIn("picture_gone", answer.text)
            step = next(s for s in answer.json()["guide"]["stages"]["stages"] if s["id"] == "pictures")
            self.assertEqual((step["short"]["n"], step["short"]["total"]), (1, 2))
