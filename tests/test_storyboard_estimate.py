"""The batch estimate (D-65 phase 3): sums from the catalog or this project's measured takes, never invented."""

from types import SimpleNamespace

from backend_service.storyboard.estimate import estimate, plan_steps
from tests.storyboard_fixtures import StoreCase, fake_mp4, png
from tests.test_storyboard_routes import StoryboardRouteCase

IMAGE = {"id": "img", "name": "Img One", "estimatedGenerationSeconds": 5.0, "runtimeFootprintMpsGb": 9.0,
         "runtimeFootprintGb": 9.0, "sizeGb": 6.0}
VIDEO = {"id": "vid", "name": "Vid One", "estimatedGenerationSeconds": 40.0, "defaultDurationSeconds": 4.0,
         "runtimeFootprintMpsGb": 20.0, "runtimeFootprintGb": 20.0, "sizeGb": 15.0}
HW = SimpleNamespace(kind="apple", bucket="apple-64", label="Apple Silicon, 64 GB", total_gb=64.0, usable_gb=48.0)


class EstimateTests(StoreCase):
    def test_catalog_sum_peak_and_unknown_disk(self):
        p = self.new(shots=2)
        p = self.op(p, "edit_shot", shotId=p.shots[1].id, seconds=8)
        out = estimate(p, self.folder(p), image_variant=IMAGE, video_variant=VIDEO, missing=[], hardware=HW)
        # Two stills at 5 s, clips scaled from the 4 s catalog clip: 40 + 80.
        self.assertEqual((out["stills"], out["clips"], out["seconds"]), (2, 2, 130.0))
        self.assertEqual((out["peakGb"], out["totalGb"], out["basis"]), (20.0, 48.0, "estimated"))
        self.assertIsNone(out["diskMb"])  # no still or clip on disk yet to measure from

    def test_measured_takes_win_and_disk_comes_from_real_files(self):
        p = self.new(shots=2)
        a = p.shots[0].id
        p = self.op(p, "import_take", shotId=a, still=str(png(self.src / "s.png")), clip=str(fake_mp4(self.src / "c.mp4")))
        project = self.store.load(p.id)
        take = project.shot(a).active()
        take.settings = {"stillSeconds": 3.0, "stillModel": "Img One", "clipSeconds": 20.0, "clipModel": "Vid One"}
        take.measuredSeconds = 4.0
        out = estimate(project, self.folder(p), what="both", shot_ids=[project.shots[1].id],
                       image_variant=IMAGE, video_variant=VIDEO, missing=[], hardware=HW)
        self.assertEqual((out["seconds"], out["basis"]), (3.0 + 5.0 * 4.0, "measured"))
        self.assertIsNotNone(out["diskMb"])  # from the real still and clip sizes (tiny here)

    def test_still_only_shot_needs_only_its_clip_and_a_missing_model_is_unknown(self):
        p = self.new(shots=1)
        p = self.op(p, "import_take", shotId=p.shots[0].id, still=str(png(self.src / "s.png")))
        self.assertEqual([k for _, k in plan_steps(p, "both", None)], ["clip"])
        out = estimate(p, self.folder(p), image_variant=None, video_variant=None,
                       missing=["No video model is installed."], hardware=HW)
        self.assertEqual((out["clips"], out["stills"], out["seconds"], out["peakGb"]), (1, 0, None, None))
        self.assertEqual(out["missing"], ["No video model is installed."])

    def test_catalog_time_scales_with_project_size_and_shot_frames(self):
        # FU-165: a row with estimateRef is scaled to the project's size and the shot's frames.
        image = {**IMAGE, "estimateRef": {"width": 1280, "height": 720, "frames": 1, "steps": 4}}
        video = {**VIDEO, "estimateRef": {"width": 1280, "height": 720, "frames": 96, "steps": 8}}
        p = self.new(shots=1)
        p.defaults.width, p.defaults.height, p.defaults.fps = 1280, 720, 24
        at_ref = estimate(p, self.folder(p), image_variant=image, video_variant=video, missing=[], hardware=HW)
        self.assertEqual(at_ref["seconds"], 45.0)  # 4 s x 24 fps = 96 frames: the reference, so 5 + 40
        p.defaults.width, p.defaults.height = 2560, 1440
        doubled = estimate(p, self.folder(p), image_variant=image, video_variant=video, missing=[], hardware=HW)
        self.assertGreater(doubled["seconds"], at_ref["seconds"] * 2)
        p.defaults.width, p.defaults.height = 1280, 720
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, seconds=8)
        p.defaults.width, p.defaults.height, p.defaults.fps = 1280, 720, 24
        longer = estimate(p, self.folder(p), image_variant=image, video_variant=video, missing=[], hardware=HW)
        self.assertGreater(longer["seconds"], at_ref["seconds"])

    def test_the_final_pass_is_priced_from_the_drafts_scaled_by_the_rows_curve(self):
        """2026-12-15: drafts at 960x512 ran 21 % over the catalog; the final pass at 1080p ignored them and scaled the
        catalog linearly. Now the draft takes set the level and the row's curve (not linear) does the scaling."""
        from backend_service.helpers.time_estimate import variant_seconds

        ref = {"width": 768, "height": 512, "frames": 97, "steps": 8, "fixed": 0.15, "quad": 240000, "ignoresSteps": True}
        video = {**VIDEO, "repo": "dgrauet/ltx-2.5-mlx-q4", "estimatedGenerationSeconds": 136.0, "estimateRef": ref}
        p = self.new(shots=2)
        p.defaults.width, p.defaults.height, p.defaults.fps = 1920, 1080, 30
        a = p.shots[0].id
        p = self.op(p, "import_take", shotId=a, still=str(png(self.src / "s.png")), clip=str(fake_mp4(self.src / "c.mp4")))
        project = self.store.load(p.id)
        project.defaults.width, project.defaults.height, project.defaults.fps = 1920, 1080, 30
        take = project.shot(a).active()
        take.renderPass = "draft"
        took = 1.2 * variant_seconds(video, "video", 960, 512, 185)  # this computer: 20 % slower than the curve
        take.settings = {"clipSeconds": took, "clipModel": "Vid One", "clipWidth": 960, "clipHeight": 512, "frames": 185,
                         "clipClock": "slot"}
        take.measuredSeconds = 6.1667
        for shot in project.shots:
            shot.seconds = 6.0
        out = estimate(project, self.folder(p), what="clip", shot_ids=[s.id for s in project.shots], image_variant=None,
                       video_variant=video, missing=[], hardware=HW)
        full = variant_seconds(video, "video", 1920, 1088, 185)
        self.assertAlmostEqual(out["seconds"], round(2 * 1.2 * full, 1), delta=1.0)
        self.assertTrue(out["fromTakes"])
        self.assertEqual(out["basis"], "estimated")
        linear = 2 * took * (1920 * 1088) / (960 * 512)
        self.assertGreater(out["seconds"], linear * 1.5)  # the curve is steeper than size x frames up here

    def test_clips_too_long_for_memory_are_named_with_the_longest_that_fits(self):
        from unittest import mock

        p = self.new(shots=3)
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, seconds=6)
        p = self.op(p, "edit_shot", shotId=p.shots[2].id, seconds=3)
        # 12 GB per second of clip against 48 GB: 4 s fits, 6 s does not.
        with mock.patch("backend_service.helpers.render_need.video_need_gb",
                        lambda v, w, h, f, from_picture=False: 12.0 * f / p.defaults.fps), \
                mock.patch("backend_service.helpers.render_need.video_render_size", lambda v, w, h, f: (w, h, f)):
            out = estimate(p, self.folder(p), what="clip", shot_ids=[s.id for s in p.shots], image_variant=None,
                           video_variant=VIDEO, missing=[], hardware=HW)
        self.assertEqual(out["tooLong"]["shots"], [1])
        self.assertEqual(out["tooLong"]["shotIds"], [p.shots[0].id])
        self.assertEqual(out["tooLong"]["longest"], 4.0)

    def test_nothing_to_make(self):
        p = self.new()
        out = estimate(p, self.folder(p), image_variant=IMAGE, video_variant=VIDEO, missing=[], hardware=HW)
        self.assertEqual((out["shots"], out["seconds"], out["basis"]), (0, None, None))


class ReferencePictureTests(StoreCase):
    """2026-12-15 film run: 7 stills, 6 of them with 3 reference pictures, were priced at 3 min 28 s and took 14 min.
    Each reference picture now adds about one picture's time, measured or not, and candidates price the first stills."""

    def refs(self, counts):
        from unittest import mock

        return mock.patch("backend_service.storyboard.estimate.still_refs",
                          side_effect=lambda project, shot, folder, variant: counts.get(shot.id, 0))

    def test_each_reference_picture_adds_about_a_pictures_time(self):
        from backend_service.storyboard.estimate import reference_factor

        self.assertEqual([reference_factor(n) for n in (0, 1, 3)], [1.0, 2.0, 4.0])
        p = self.new(shots=2)
        with self.refs({p.shots[0].id: 3}):
            out = estimate(p, self.folder(p), what="still", image_variant=IMAGE, video_variant=None, missing=[], hardware=HW)
        self.assertEqual(out["seconds"], 5.0 * 4 + 5.0)

    def test_a_measured_still_is_brought_back_to_no_reference_picture(self):
        p = self.new(shots=2)
        a, b = p.shots[0].id, p.shots[1].id
        p = self.op(p, "import_take", shotId=a, still=str(png(self.src / "s.png")))
        project = self.store.load(p.id)
        project.shot(a).active().settings = {"stillSeconds": 40.0, "stillModel": "Img One", "stillRefs": 3}
        with self.refs({b: 1}):
            out = estimate(project, self.folder(p), what="still", shot_ids=[b], image_variant=IMAGE,
                           video_variant=None, missing=[], hardware=HW)
        self.assertEqual((out["seconds"], out["basis"]), (20.0, "measured"))  # 40 / 4 x 2
        project.shot(a).active().settings.pop("stillRefs")  # an older take: its shot's pictures now (none) count
        with self.refs({b: 1}):
            out = estimate(project, self.folder(p), what="still", shot_ids=[b], image_variant=IMAGE,
                           video_variant=None, missing=[], hardware=HW)
        self.assertEqual(out["seconds"], 80.0)

    def test_the_style_and_cast_still_to_make_count_once_they_are_made_first(self):
        """QA of 5e5062a8: four pictures cost 475 s before the shots were written and 119 s after, with the style and
        the cast still to make: Overview and Do the rest make those first."""
        from unittest import mock

        from backend_service.storyboard.estimate import coming_refs

        def refs(p, slots=4, **skipped):
            p = p.model_copy(deep=True, update={"flow": p.flow.model_copy(update=skipped)})
            with mock.patch("backend_service.storyboard.style.picture_slots", return_value=slots):
                return [coming_refs(p, shot, IMAGE) for shot in p.shots]

        p = self.new(shots=2)
        self.assertEqual(refs(p), [2, 2])  # nobody named yet: a cast of two, as before the shots are written
        self.assertEqual(refs(p, slots=1), [1, 1])
        self.assertEqual(refs(p, slots=0), [0, 0])
        self.assertEqual(refs(p, castSkipped=True), [1, 1])  # the style picture alone
        self.assertEqual(refs(p, castSkipped=True, styleSkipped=True), [0, 0])
        p = self.op(p, "add_reference", kind="character", name="Mara", inEveryShot=True)
        p = self.op(p, "add_reference", kind="character", name="Tom")
        p = self.op(p, "add_reference", kind="style", description="carved wood, amber light")
        tom = p.references.characters[1].id
        p = self.op(p, "edit_shot", shotId=p.shots[1].id, referenceImages=[tom])
        self.assertEqual(refs(p), [1, 2])  # who is in each shot; with a cast the style goes in as words
        self.assertEqual(refs(p, castSkipped=True), [1, 1])

        with mock.patch("backend_service.storyboard.style.picture_slots", return_value=4):
            now = estimate(p, self.folder(p), what="still", image_variant=IMAGE, video_variant=None, missing=[], hardware=HW)
            film = estimate(p, self.folder(p), what="still", image_variant=IMAGE, video_variant=None, missing=[],
                            hardware=HW, references_made=True)
        self.assertEqual((now["seconds"], film["seconds"]), (5.0 * 2, 5.0 * (2 + 3)))

    def test_an_older_take_is_read_with_the_pictures_there_are_now(self):
        from unittest import mock

        p = self.new(shots=2)
        a, b = p.shots[0].id, p.shots[1].id
        p = self.op(p, "import_take", shotId=a, still=str(png(self.src / "s.png")))
        project = self.store.load(p.id)
        project.shot(a).active().settings = {"stillSeconds": 40.0, "stillModel": "Img One"}  # recorded no reference count
        with mock.patch("backend_service.storyboard.style.picture_slots", return_value=1):
            out = estimate(project, self.folder(p), what="still", shot_ids=[b], image_variant=IMAGE,
                           video_variant=None, missing=[], hardware=HW, references_made=True)
        self.assertEqual((out["seconds"], out["basis"]), (80.0, "measured"))

    def test_candidates_price_the_first_stills(self):
        p = self.new(shots=1)
        p = self.op(p, "add_reference", kind="character", name="Mara")
        project = self.store.load(p.id)
        from backend_service.storyboard.models import Candidate

        project.references.characters[0].candidates.append(
            Candidate(id="c1", path="media/refs/x/c1.png", model="Img One", seconds=20.0, references=["media/a.png"]))
        with self.refs({project.shots[0].id: 3}):
            out = estimate(project, self.folder(p), what="still", image_variant=IMAGE, video_variant=None,
                           missing=[], hardware=HW)
        # 20 s with one reference is 2x the catalogue's 5 s; with three references the still is 2 x 5 x 4.
        self.assertEqual((out["seconds"], out["fromTakes"], out["basis"]), (40.0, True, "estimated"))
        # B1579: a slower candidate (the first after the model loaded) does not raise the price; the quickest counts.
        project.references.characters[0].candidates.append(
            Candidate(id="c2", path="media/refs/x/c2.png", model="Img One", seconds=90.0, references=["media/a.png"]))
        with self.refs({project.shots[0].id: 3}):
            out = estimate(project, self.folder(p), what="still", image_variant=IMAGE, video_variant=None,
                           missing=[], hardware=HW)
        self.assertEqual(out["seconds"], 40.0)


class OnePriceTests(StoreCase):
    """ST-13: the same clips read "about 44 min" on Clips and "about 2 min" on Export. One rule prices both: this
    project's own times at about that size, else its own times scaled by the row's curve, else the catalogue."""

    CURVE = {**VIDEO, "repo": "dgrauet/ltx-2.5-mlx-q4", "estimatedGenerationSeconds": 136.0, "estimateRef": {
        "width": 768, "height": 512, "frames": 97, "steps": 8, "fixed": 0.15, "quad": 240000, "ignoresSteps": True}}
    SIZES = {"still": (640, 368), "clip": (640, 352)}

    def film(self, takes):
        """Two 5 s shots with pictures at 1280 x 720; the first has one clip per (seconds, width, height, pass) in
        ``takes``."""
        p = self.new(shots=2)
        a = p.shots[0].id
        p = self.op(p, "import_take", shotId=p.shots[1].id, still=str(png(self.src / "s.png")))
        for n, _ in enumerate(takes):
            p = self.op(p, "import_take", shotId=a, still=str(png(self.src / f"s{n}.png")),
                        clip=str(fake_mp4(self.src / f"c{n}.mp4")))
        project = self.store.load(p.id)
        project.defaults.width, project.defaults.height, project.defaults.fps = 1280, 720, 24
        for shot in project.shots:
            shot.seconds = 5.0
        for take, (took, width, height, made) in zip(project.shot(a).takes, takes):
            take.renderPass, take.measuredSeconds = made, 5.0
            take.settings = {"clipSeconds": took, "clipModel": "Vid One", "clipWidth": width, "clipHeight": height,
                             "frames": 121, "clipClock": "slot"}
        return project

    def both(self, project, variant):
        from backend_service.storyboard import variations

        ids = [s.id for s in project.shots]
        export = estimate(project, self.folder(project), what="clip", shot_ids=ids, image_variant=None,
                          video_variant=variant, missing=[], hardware=HW)
        clips = variations.estimate(project, self.folder(project), what="more-clips", shot_ids=ids, count=1,
                                    take_id=None, draft=False, image=None, draft_image=None, video=variant,
                                    sizes=self.SIZES, hardware=HW)
        return export, clips

    def test_clips_and_export_price_the_same_full_size_clips_alike(self):
        from backend_service.helpers.time_estimate import variant_seconds

        made = 0.5 * variant_seconds(self.CURVE, "video", 640, 352, 121)  # this computer: half the catalogue's time
        for marked in ("draft", "final"):  # a draft-size clip on a full-size picture was once marked final
            with self.subTest(marked=marked):
                export, clips = self.both(self.film([(made, 640, 352, marked)]), self.CURVE)
                self.assertEqual(export["seconds"], clips["seconds"])
                self.assertAlmostEqual(export["seconds"], 2 * 0.5 * variant_seconds(self.CURVE, "video", 1280, 704, 121),
                                       delta=1.0)
                self.assertTrue(export["fromTakes"] and clips["fromTakes"])

    def test_a_clip_already_made_at_this_size_prices_it_whatever_its_mark(self):
        for marked in ("draft", "final"):
            with self.subTest(marked=marked):
                export, clips = self.both(self.film([(30.0, 640, 352, "draft"), (200.0, 1280, 704, marked)]), self.CURVE)
                self.assertEqual((export["seconds"], export["basis"]), (400.0, "measured"))
                self.assertEqual((clips["seconds"], clips["basis"]), (400.0, "measured"))

    def test_a_film_made_larger_is_not_priced_at_its_old_size(self):
        project = self.film([(200.0, 1280, 704, "final")])
        project.defaults.width, project.defaults.height = 1920, 1080
        export, clips = self.both(project, self.CURVE)
        self.assertGreater(export["seconds"], 2 * 200.0 * 2)
        self.assertEqual(export["seconds"], clips["seconds"])

    def test_a_picture_model_with_a_smallest_side_is_measured_at_the_size_it_really_makes(self):
        image = {**IMAGE, "minSide": 768, "estimateRef": {"width": 1024, "height": 1024, "frames": 1, "steps": 4}}
        p = self.new(shots=2)
        p = self.op(p, "import_take", shotId=p.shots[0].id, still=str(png(self.src / "s.png")))
        project = self.store.load(p.id)
        project.defaults.width, project.defaults.height = 832, 480
        project.shots[0].active().settings = {"stillSeconds": 7.0, "stillModel": "Img One", "stillWidth": 1328,
                                              "stillHeight": 768, "stillClock": "slot", "stillRefs": 0}
        out = estimate(project, self.folder(p), what="still", shot_ids=[project.shots[1].id], image_variant=image,
                       video_variant=None, missing=[], hardware=HW)
        self.assertEqual((out["seconds"], out["basis"]), (7.0, "measured"))


class StepCountTests(StoreCase):
    """A take made at another step count than a run would use now is scaled to that count, so a changed default (or a
    draft pass with fewer steps) never gives a wrong time. A take that recorded none counts as a full pass."""

    REF = {"width": 1280, "height": 720, "frames": 96, "steps": 20, "fixed": 0.2}

    @staticmethod
    def at(variant, steps):
        return {**variant, "defaultSteps": steps}

    def film(self, **settings):
        p = self.new(shots=2)
        p = self.op(p, "import_take", shotId=p.shots[0].id, still=str(png(self.src / "s.png")),
                    clip=str(fake_mp4(self.src / "c.mp4")))
        p = self.op(p, "import_take", shotId=p.shots[1].id, still=str(png(self.src / "t.png")))
        project = self.store.load(p.id)
        project.defaults.width, project.defaults.height, project.defaults.fps = 1280, 720, 24
        take = project.shots[0].active()
        take.measuredSeconds, take.settings = 4.0, settings
        return project

    def seconds(self, project, what, image=None, video=None, **more):
        return estimate(project, self.folder(project), what=what, shot_ids=[project.shots[1].id], image_variant=image,
                        video_variant=video, missing=[], hardware=HW, **more)

    def test_a_still_made_with_fewer_steps_is_brought_to_the_steps_used_now(self):
        project = self.film(stillSeconds=30.0, stillModel="Img One", stillClock="slot", stillRefs=0, steps=20)
        image = {**IMAGE, "estimateRef": {**self.REF, "frames": 1}}
        same = self.seconds(project, "still", self.at(image, 20))
        self.assertEqual((same["seconds"], same["basis"]), (30.0, "measured"))
        # The row's curve: a fifth of the time does not grow with the steps. 30 x (0.2 + 0.8 x 40/20) = 54.
        self.assertAlmostEqual(self.seconds(project, "still", self.at(image, 40))["seconds"], 54.0, delta=0.5)
        # A row with no reference uses its engine's share (0.6 here): 30 x (0.6 + 0.4 x 2) = 42.
        self.assertAlmostEqual(self.seconds(project, "still", self.at(IMAGE, 40))["seconds"], 42.0, delta=0.5)
        self.assertEqual(self.seconds(project, "still", image)["seconds"], 30.0)  # no count to go by: as it was made

    def test_a_clip_is_scaled_by_its_own_steps_never_its_pictures(self):
        video = {**VIDEO, "estimateRef": self.REF}
        clip = {"clipSeconds": 100.0, "clipModel": "Vid One", "clipClock": "slot", "steps": 4}  # steps: the still's
        self.assertEqual(self.seconds(self.film(**clip), "clip", video=self.at(video, 20))["seconds"], 100.0)
        made = self.seconds(self.film(**clip, clipSteps=10), "clip", video=self.at(video, 20))
        self.assertAlmostEqual(made["seconds"], 100.0 * 1.0 / 0.6, delta=1.0)  # 0.2 + 0.8 x 10/20 = 0.6 there

    def test_takes_at_another_size_are_scaled_by_size_and_steps(self):
        from backend_service.helpers.time_estimate import variant_seconds

        video = {**VIDEO, "estimateRef": self.REF}
        there = variant_seconds(video, "video", 640, 352, 97, 10)
        project = self.film(clipSeconds=1.5 * there, clipModel="Vid One", clipClock="slot", clipWidth=640,
                            clipHeight=352, frames=97, clipSteps=10)
        out = self.seconds(project, "clip", video=self.at(video, 40))
        catalogue = estimate(self.film(), self.folder(project), what="clip", shot_ids=None, image_variant=None,
                             video_variant=self.at(video, 40), missing=[], hardware=HW)
        self.assertAlmostEqual(out["seconds"], 1.5 * catalogue["seconds"] / catalogue["clips"], delta=1.5)
        self.assertGreater(catalogue["seconds"], 40.0)  # the catalogue price counts the 40 steps too

    def test_only_a_draft_clip_counts_the_fast_steps(self):
        from backend_service.storyboard.estimate import _steps

        row = {**self.at(VIDEO, 40), "fastSteps": 12}
        self.assertEqual([_steps(row, kind, step) for kind in ("clip", "still") for step in ("draft", "final")], [12, 40, 40, 40])
        self.assertEqual(_steps({**row, "fixedSteps": True}, "clip", "draft"), 40)  # it runs its own count whatever is asked

    def test_a_set_schedule_ignores_steps(self):
        video = {**VIDEO, "estimateRef": {**self.REF, "ignoresSteps": True}}
        project = self.film(clipSeconds=100.0, clipModel="Vid One", clipClock="slot", clipSteps=10)
        self.assertEqual(self.seconds(project, "clip", video=self.at(video, 40))["seconds"], 100.0)

    def test_every_clip_price_asks_one_place_with_its_pass(self):
        from unittest import mock

        from backend_service.storyboard import estimate as module

        video = {**VIDEO, "estimateRef": self.REF}
        fast = lambda variant, kind, render_pass: 5 if render_pass == "draft" else 20  # noqa: E731
        with mock.patch.object(module, "_steps", side_effect=fast):
            for project in (self.film(), self.film(clipSeconds=80.0, clipModel="Vid One", clipClock="slot",
                                                   clipWidth=640, clipHeight=352, frames=97, clipSteps=20)):
                with self.subTest(takes=bool(project.shots[0].active().settings)):
                    draft = self.seconds(project, "clip", video=video, render_pass="draft")
                    final = self.seconds(project, "clip", video=video)
                    self.assertAlmostEqual(draft["seconds"] / final["seconds"], 0.2 + 0.8 * 5 / 20, delta=0.02)


class EstimateRouteTests(StoryboardRouteCase):
    def test_no_model_installed_answers_with_what_is_missing(self):
        from unittest import mock

        from backend_service.mcp_bridge import models as bridge_models

        pid, data = self.create(shots=2)
        nothing = mock.patch.object(bridge_models, "_families", return_value=[])
        nothing.start()  # whatever is on the disk of the computer the tests run on
        self.addCleanup(nothing.stop)
        out = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        self.assertEqual((out["stills"], out["clips"], out["seconds"]), (2, 2, None))
        self.assertTrue(any("image model" in line for line in out["missing"]), out["missing"])
        self.assertTrue(any("video model" in line for line in out["missing"]), out["missing"])
        self.assertEqual(out["noModel"], ["image", "video"])  # the screens say these two in the app's language
        with mock.patch.object(bridge_models, "default_model", lambda state, kind: None), \
                mock.patch.object(bridge_models, "waiting_model",
                                  lambda state, kind, model=None: {"id": "v", "name": "Vid", "tooLarge": {"needGb": 60, "usableGb": 48}} if kind == "video" else None):
            out = self.post(f"/projects/{pid}/estimate", {"what": "both"})
            pictures = self.post(f"/projects/{pid}/estimate", {"what": "still"})
        self.assertEqual((out["noModel"], list(out["waiting"])), (["image", None], ["video"]))
        self.assertEqual((len(pictures["missing"]), pictures["noModel"]), (1, ["image"]))
        # A film that names a model which cannot be used, for whatever reason: that is not "none is installed".
        self.op(pid, data["project"]["revision"], "edit_project", {"defaults": {"imageModel": "org/named"}})
        with mock.patch.object(bridge_models, "default_model", lambda state, kind: None), \
                mock.patch.object(bridge_models, "waiting_model", lambda state, kind, model=None: None):
            out = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        self.assertEqual((len(out["missing"]), out["noModel"]), (2, [None, "video"]))

    def test_the_catalogue_is_read_once_for_each_kind(self):
        from unittest import mock

        from backend_service.helpers import images, video

        pid, _data = self.create(shots=2)
        for named in ({}, {"imageModel": "black-forest-labs/FLUX.1-dev", "videoModel": "Lightricks/LTX-Video"}):
            self.op(pid, self.get(f"/projects/{pid}")["project"]["revision"], "edit_project", {"defaults": named})
            with mock.patch.object(images, "_image_model_payloads", wraps=images._image_model_payloads) as pictures, \
                    mock.patch.object(video, "_video_model_payloads", wraps=video._video_model_payloads) as clips:
                self.post(f"/projects/{pid}/estimate", {"what": "both"})
                self.assertEqual((pictures.call_count, clips.call_count), (1, 1))
                self.post(f"/projects/{pid}/estimate", {"what": "both"})  # each estimate reads it anew
                self.assertEqual((pictures.call_count, clips.call_count), (2, 2))

    def test_shots_not_written_yet_are_priced_with_their_reference_pictures(self):
        """Run 2, film B: Do the rest's dialog read "about 9 s" for 8 minutes, as the shots were not written yet."""
        from unittest import mock

        from backend_service.routes import storyboard as routes

        pid, _data = self.create(shots=0)
        variants = {"image": (IMAGE, None), "video": (VIDEO, None)}
        with mock.patch.object(routes, "_project_variant", lambda request, kind, model: variants[kind]), \
                mock.patch("backend_service.storyboard.style.picture_slots", return_value=2):
            plain = self.post(f"/projects/{pid}/estimate", {"what": "still"})
            stills = self.post(f"/projects/{pid}/estimate",
                               {"what": "still", "planned": {"shots": 3, "seconds": 5, "refs": 3}})
            clips = self.post(f"/projects/{pid}/estimate",
                              {"what": "clip", "draft": True, "planned": {"shots": 3, "seconds": 4}})
        self.assertIsNone(plain["seconds"] or None)  # no shots: nothing to price
        # 3 pictures at the catalogue's 5 s, each with 2 reference pictures (the model takes 2 of the 3): 5 x 3 x 3.
        self.assertEqual((stills["stills"], stills["seconds"]), (3, 45.0))
        self.assertEqual((clips["clips"], clips["seconds"]), (3, 120.0))  # 3 clips of 4 s at the catalogue's 40 s
        self.assertEqual(self.get(f"/projects/{pid}")["project"]["shots"], [])  # the project itself is not changed

    def test_the_pictures_cost_the_same_before_and_after_the_shots_are_written(self):
        from unittest import mock

        from backend_service.routes import storyboard as routes

        pid, _data = self.create(shots=4)
        variants = {"image": (IMAGE, None), "video": (VIDEO, None)}
        with mock.patch.object(routes, "_project_variant", lambda request, kind, model: variants[kind]), \
                mock.patch("backend_service.storyboard.style.picture_slots", return_value=4):
            before = self.post(f"/projects/{pid}/estimate", {"what": "still", "planned": {"shots": 4, "seconds": 5, "refs": 2}})
            after = self.post(f"/projects/{pid}/estimate", {"what": "still", "referencesMade": True})
            now = self.post(f"/projects/{pid}/estimate", {"what": "still"})
        self.assertEqual((before["seconds"], after["seconds"], now["seconds"]), (60.0, 60.0, 20.0))
