"""The Pictures and Clips steps (WP5): pictures at the film's size with its one picture model, clips at the shot's
Draft or Full size, labels read from the size each half recorded (``quality.py``), and a picture pick that leaves the
shot's clip behind.

No model runs: the generators record the size they were handed, as the studio's do.
"""

from __future__ import annotations

from backend_service.storyboard import guide, quality
from backend_service.storyboard.batch import Batch
from backend_service.storyboard.timeline import compute_timeline
from tests.storyboard_fixtures import FakeGenerators, StoreCase

DRAFT = {"still": (640, 384), "clip": (640, 384)}


class Sized(FakeGenerators):
    """Generators that record the size and the picture model they were given, as the batch reads them."""

    def __init__(self, src):
        super().__init__(src)
        self.still_models: list[str | None] = []

    def make_still(self, shot, project):
        self.still_models.append(project.defaults.imageModel)
        d = project.defaults
        return super().make_still(shot, project), {"settings": {"width": d.width, "height": d.height}}

    def make_clip(self, shot, project, still):
        path, info = super().make_clip(shot, project, still)
        d = project.defaults
        return path, {**info, "settings": {**info["settings"], "width": d.width, "height": d.height, "fps": 24}}


class ClipSizeCase(StoreCase):
    def setUp(self):
        super().setUp()
        self.gens = Sized(self.src)

    def run_batch(self, project, what, shot_ids, draft, **extra):
        batch = Batch(self.store, project.id, what, self.gens.make_still, self.gens.make_clip, self.gens.unload,
                      self.gens.last_frame, shot_ids=shot_ids, draft=draft, draft_sizes=DRAFT,
                      draft_image_model="fast-model", **extra)
        batch.start(self.store.load(project.id).revision)
        batch.run()
        return self.store.load(project.id)

    def label(self, project, shot_id, take_id=None):
        shot = project.shot(shot_id)
        return quality.quality(project)["takes"][shot_id][take_id or shot.activeTake]


class PictureTests(ClipSizeCase):
    def test_a_picture_is_made_at_the_film_size_with_the_film_model(self):
        project = self.new(shots=1, imageModel="film-model")
        sid = project.shots[0].id
        project = self.run_batch(project, "still", [sid], draft=False)
        self.assertEqual(self.gens.still_models, ["film-model"])  # never the fast draft model
        label = self.label(project, sid)
        self.assertEqual((label["still"], label["stillSize"], label["clipSize"]), ({"width": 1280, "height": 720}, "full", None))

    def test_more_pictures_at_the_full_size_use_the_film_model_too(self):
        project = self.new(shots=1, imageModel="film-model")
        sid = project.shots[0].id
        project = self.run_batch(project, "still", [sid], draft=False)
        project = self.run_batch(project, "more-stills", [sid], draft=False, count=2)
        self.assertEqual(self.gens.still_models, ["film-model"] * 3)
        self.assertEqual({lab["stillSize"] for lab in quality.quality(project)["takes"][sid].values()}, {"full"})


class ClipSizeTests(ClipSizeCase):
    def test_a_draft_clip_on_a_full_picture_is_a_draft_take(self):
        project = self.new(shots=1)
        sid = project.shots[0].id
        project = self.run_batch(project, "still", [sid], draft=False)
        picture = project.shot(sid).activeTake
        project = self.run_batch(project, "clip", [sid], draft=True)
        shot = project.shot(sid)
        self.assertEqual(shot.activeTake, picture)  # the clip completes the picked picture's take
        label = self.label(project, sid)
        self.assertEqual((label["stillSize"], label["clipSize"], label["pass"]), ("full", "draft", "draft"))
        self.assertEqual(label["clip"], {"width": 640, "height": 384, "fps": 24})
        q = quality.quality(project)
        self.assertEqual(q["clipSizes"], {sid: "draft"})
        self.assertEqual(q["draftClipSize"], {"width": 640, "height": 368})  # no video model: the 16 grid
        self.assertEqual(q["smallClips"], [])  # the shot asks for a draft

    def test_make_at_full_size_gives_a_full_take_in_the_film(self):
        project = self.new(shots=1)
        sid = project.shots[0].id
        project = self.run_batch(project, "still", [sid], draft=False)
        project = self.run_batch(project, "clip", [sid], draft=True)
        draft_take = project.shot(sid).activeTake
        project = self.op(project, "set_clip_size", size="full", shotIds=[sid])
        self.assertEqual(quality.quality(project)["smallClips"], [sid])  # asks for full, has a draft
        project = self.run_batch(project, "clip", [sid], draft=False)
        shot = project.shot(sid)
        self.assertNotEqual(shot.activeTake, draft_take)
        label = self.label(project, sid)
        self.assertEqual((label["stillSize"], label["clipSize"], label["pass"], label["draft"]), ("full", "full", "final", False))
        self.assertEqual(shot.active().still, shot.take(draft_take).still)  # the same picture
        q = quality.quality(project)
        self.assertEqual((q["clipSizes"], q["smallClips"], q["draftShots"]), ({sid: "full"}, [], []))

    def test_a_full_clip_variation_of_a_draft_take_is_full(self):
        project = self.new(shots=1)
        sid = project.shots[0].id
        project = self.run_batch(project, "still", [sid], draft=False)
        project = self.run_batch(project, "clip", [sid], draft=True)
        draft_take = project.shot(sid).activeTake
        project = self.run_batch(project, "more-clips", [sid], draft=False, count=1, take_id=draft_take)
        new = next(t for t in project.shot(sid).takes if t.id != draft_take)
        self.assertEqual((self.label(project, sid, new.id)["clipSize"], new.renderPass), ("full", "final"))
        self.assertEqual(project.shot(sid).activeTake, draft_take)  # a variation waits for its pick

    def test_old_takes_with_no_recorded_size_follow_their_pass(self):
        project = self.new(shots=1)
        sid = project.shots[0].id
        project = self.run_batch(project, "both", [sid], draft=True)
        shot = project.shot(sid)
        shot.active().settings = {}
        self.assertEqual(quality.take_quality(project, shot, shot.active())["clipSize"], "draft")
        self.assertEqual(quality.size_of(project, None, (640, 384), "final"), "full")

    def test_a_draft_no_smaller_than_the_film_counts_by_pass(self):
        project = self.new(shots=0, width=512, height=512)
        self.assertEqual(quality.size_of(project, {"width": 512, "height": 512}, (512, 512), "draft"), "draft")
        self.assertEqual(quality.size_of(project, {"width": 512, "height": 512}, (512, 512), "final"), "full")


class PickTests(ClipSizeCase):
    def stage(self, project, stage_id):
        g = guide.build(project, compute_timeline(project), self.folder(project))
        return next(s for s in g["stages"]["stages"] if s["id"] == stage_id)

    def test_picking_another_picture_leaves_the_clip_out_and_marks_the_chain_stale(self):
        project = self.new(shots=2)
        a, b = project.shots[0].id, project.shots[1].id
        project = self.op(project, "edit_shot", shotId=b, startFrom="previous-shot")
        project = self.run_batch(project, "both", [a, b], draft=True)
        self.assertEqual(self.stage(project, "clips")["short"], {"code": "count", "n": 2, "total": 2})
        project = self.run_batch(project, "more-stills", [a], draft=False, count=1)
        other = next(t for t in project.shot(a).takes if not t.clip)
        project = self.op(project, "pick_take", shotId=a, takeId=other.id)
        self.assertEqual(project.shot(b).status, "stale")  # its clip went on from the clip that left the film
        clips = self.stage(project, "clips")
        self.assertEqual(clips["short"], {"code": "count", "n": 1, "total": 2})
        self.assertEqual(clips["action"], "make-clips")
        self.assertEqual(self.stage(project, "pictures")["status"], "done")
        self.assertIsNone(quality.quality(project)["clipSizes"][a])
