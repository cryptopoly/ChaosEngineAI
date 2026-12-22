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


class EstimateRouteTests(StoryboardRouteCase):
    def test_no_model_installed_answers_with_what_is_missing(self):
        from unittest import mock

        from backend_service.mcp_bridge import models as bridge_models

        pid, data = self.create(shots=2)
        with mock.patch.object(bridge_models, "default_model", lambda state, kind: None):
            out = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        self.assertEqual((out["stills"], out["clips"], out["seconds"]), (2, 2, None))
        self.assertTrue(any("image model" in line for line in out["missing"]), out["missing"])
        self.assertTrue(any("video model" in line for line in out["missing"]), out["missing"])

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
