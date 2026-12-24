"""The studio flow design review (2026-12-15): a render you leave is the current step and reads as making or paused on
its own step (M2), and a character who is in no shot does not hold the flow up (M5). No model runs."""

from backend_service.storyboard import guide
from backend_service.storyboard.timeline import compute_timeline
from tests.storyboard_fixtures import FakeGenerators, png
from tests.test_storyboard_queue import PausingGenerators, QueueCase


class Case(QueueCase):
    def stages(self, project):
        return guide.build(project, compute_timeline(project), self.folder(project))["stages"]

    def stage(self, project, stage_id):
        return next(s for s in self.stages(project)["stages"] if s["id"] == stage_id)


class LiveBatchTests(Case):
    def paused_clips(self):
        """Every shot has a picture; a clip batch paused after its first clip."""
        project = self.new(shots=3)
        for shot in project.shots:
            project = self.op(project, "import_take", shotId=shot.id, still=str(png(self.src / f"{shot.id}.png")))
        gens = PausingGenerators(self.src, 1)
        record = self.batch(project, gens, "clip")
        gens.batch = record
        record.start(project.revision)
        record.run()
        return self.store.load(project.id)

    def test_a_paused_clip_batch_is_the_current_step_and_reads_paused(self):
        project = self.paused_clips()
        stages = self.stages(project)
        self.assertEqual(stages["current"], "clips")
        clips = self.stage(project, "clips")
        self.assertEqual((clips["status"], clips["action"], clips["message"]),
                         ("in-progress", "resume-batch", "Making the clips is paused."))
        self.assertEqual(clips["short"], {"code": "paused", "n": 1, "total": 3})
        # A clip batch is not the Pictures step's: Pictures stays done.
        self.assertEqual(self.stage(project, "pictures")["status"], "done")

    def test_the_current_step_is_the_render_even_with_a_character_without_a_picture(self):
        project = self.paused_clips()
        project = self.op(project, "add_reference", kind="character", name="Skipper", inEveryShot=True)
        self.assertEqual(self.stage(project, "cast")["status"], "in-progress")
        self.assertEqual(self.stages(project)["current"], "clips")

    def test_a_paused_batch_with_pictures_left_is_the_pictures_step(self):
        project = self.new(shots=2)
        gens = PausingGenerators(self.src, 1)
        record = self.batch(project, gens, "both")
        gens.batch = record
        record.start(project.revision)
        record.run()
        project = self.store.load(project.id)
        self.assertEqual(self.stages(project)["current"], "pictures")
        # The run's own count: 1 of its 2 pictures made, not the shots with a picture.
        self.assertEqual(self.stage(project, "pictures")["short"], {"code": "paused", "n": 1, "total": 2})

    def test_a_finished_batch_leaves_the_short_line_as_a_count(self):
        project = self.new(shots=2)
        record = self.batch(project, FakeGenerators(self.src), "both")
        record.start(project.revision)
        record.run()
        project = self.store.load(project.id)
        self.assertEqual(self.stage(project, "clips")["short"], {"code": "count", "n": 2, "total": 2})
        self.assertNotEqual(self.stages(project)["current"], "clips")


class CastInNoShotTests(Case):
    def test_a_character_in_no_shot_does_not_hold_up_the_cast(self):
        project = self.new(shots=2)
        a = project.shots[0].id
        project = self.op(project, "add_reference", kind="character", name="Mara", images=[str(png(self.src / "m.png"))])
        mara = project.references.characters[0].id
        project = self.op(project, "add_reference", kind="character", name="Skipper")
        project = self.op(project, "set_shot_cast", shotId=a, characters=[mara])
        stage = self.stage(project, "cast")
        self.assertEqual((stage["status"], stage["short"]), ("done", {"code": "in-film", "n": 1, "total": 2}))
        self.assertNotEqual(self.stages(project)["current"], "cast")
        project = self.op(project, "remove_reference", refId=project.references.characters[1].id)
        self.assertEqual(self.stage(project, "cast")["short"], {"code": "picked", "n": 1, "total": 1})

    def test_before_the_shots_every_character_counts(self):
        project = self.op(self.new(), "add_reference", kind="character", name="Skipper")
        self.assertEqual(self.stage(project, "cast")["status"], "in-progress")

    def test_while_no_character_is_in_a_shot_every_character_counts(self):
        project = self.op(self.new(shots=2), "add_reference", kind="character", name="Skipper")
        self.assertEqual(self.stage(project, "cast")["short"], {"code": "count", "n": 0, "total": 1})

    def test_an_every_shot_character_is_in_the_shots(self):
        project = self.op(self.new(shots=1), "add_reference", kind="character", name="Elara", inEveryShot=True)
        self.assertEqual(self.stage(project, "cast")["short"], {"code": "count", "n": 0, "total": 1})


class AddNamedPeopleTests(Case):
    def test_add_them_ticks_each_new_character_in_the_shots_that_name_them(self):
        project = self.new(shots=3)
        a, b, c = (s.id for s in project.shots)
        project = self.op(project, "edit_shot", shotId=a, stillPrompt="Ada's hands lift the frame.")
        project = self.op(project, "edit_shot", shotId=b, stillPrompt="Felix watches Ada from the gate.")
        project = self.op(project, "add_characters", characters=[{"name": "Ada"}, {"name": "Felix"}], tickNamed=True)
        ada, felix = (r.id for r in project.references.characters)
        self.assertEqual([s.referenceImages for s in project.shots], [[ada], [ada, felix], []])
        self.assertEqual(project.shot(c).referenceImages, [])

    def test_without_the_flag_no_shot_is_ticked(self):
        project = self.new(shots=1)
        project = self.op(project, "edit_shot", shotId=project.shots[0].id, stillPrompt="Ada smiles.")
        project = self.op(project, "add_characters", characters=[{"name": "Ada"}])
        self.assertEqual(project.shots[0].referenceImages, [])
