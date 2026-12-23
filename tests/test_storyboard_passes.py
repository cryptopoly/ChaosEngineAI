"""Draft and final passes (S6) and the fast default still model (S2)."""

from types import SimpleNamespace
from unittest import mock

from backend_service.storyboard.batch import Batch, BatchRefused, draft_size
from backend_service.storyboard.estimate import estimate, plan_steps
from backend_service.storyboard.models import Project, Take
from backend_service.storyboard.store import RevisionConflict
from tests.storyboard_fixtures import FakeGenerators, StoreCase, on_computer
from tests.test_storyboard_routes import StoryboardRouteCase, fake_wiring

HW = SimpleNamespace(kind="apple", bucket="apple-64", label="Apple Silicon, 64 GB", total_gb=64.0, usable_gb=48.0)
FAST = {"id": "fast", "name": "Fast One", "estimatedGenerationSeconds": 10.0,
        "estimateRef": {"width": 1280, "height": 720, "frames": 1, "steps": 4}}
SLOW = {"id": "slow", "name": "Slow One", "estimatedGenerationSeconds": 400.0,
        "estimateRef": {"width": 1280, "height": 720, "frames": 1, "steps": 40}}
VIDEO = {"id": "vid", "name": "Vid One", "estimatedGenerationSeconds": 40.0, "defaultDurationSeconds": 4.0}


class RecordingGenerators(FakeGenerators):
    """Also records the project each call was given (the run's model and size)."""

    def __init__(self, src):
        super().__init__(src)
        self.seen = []

    def make_still(self, shot, project):
        self.seen.append(("still", shot.id, project.defaults.imageModel, project.defaults.width, project.defaults.height))
        return super().make_still(shot, project)

    def make_clip(self, shot, project, still):
        self.seen.append(("clip", shot.id, project.defaults.videoModel, project.defaults.width, project.defaults.height))
        return super().make_clip(shot, project, still)


class ModelTests(StoreCase):
    def test_old_takes_read_as_final_and_shots_as_not_kept(self):
        self.assertEqual(Take(id="t_1").renderPass, "final")
        p = self.new(shots=1)
        raw = p.model_dump(mode="json")
        for shot in raw["shots"]:
            shot.pop("kept")
        self.assertFalse(Project.model_validate(raw).shots[0].kept)

    def test_draft_size_halves_on_the_model_grid_and_respects_a_minimum_side(self):
        self.assertEqual(draft_size(1280, 720), (640, 368))  # pictures: multiples of 16
        self.assertEqual(draft_size(720, 1280), (368, 640))
        self.assertEqual(draft_size(1280, 720, multiple=32), (640, 352))  # LTX
        self.assertEqual(draft_size(1280, 720, multiple=64), (576, 320))  # ltx-2-mlx rounds to 64 itself
        self.assertEqual(draft_size(1024, 1024, multiple=64), (512, 512))
        self.assertEqual(draft_size(854, 480), (448, 256))  # never under 256
        # A model that needs 768 px on the short side: a draft never goes below it, nor above the project size.
        self.assertEqual(draft_size(1280, 720, 768), (1280, 720))
        self.assertEqual(draft_size(2560, 1440, 768, 64), (1344, 768))

    def test_h3_drafts_at_its_480_line_floor(self):
        """D0266: MiniMax H3 drafts no smaller than the author's 864 x 480 example (848 x 480 for a 720p film)."""
        from backend_service.routes.storyboard import _draft_sizes
        from backend_service.storyboard.quality import _size_rules
        from backend_service.helpers.video import _find_video_variant

        h3 = _find_video_variant("leejet/MiniMax-H3-GGUF~fl2va-pruned-q4km")
        self.assertEqual(h3["draftMinSide"], 480)
        project = self.new(shots=1)
        project.defaults.width, project.defaults.height = 1280, 720
        project.defaults.videoModel = "leejet/MiniMax-H3-GGUF~fl2va-pruned-q4km"
        self.assertEqual(_draft_sizes(project, None, h3)["clip"], (848, 480))
        self.assertEqual(_size_rules(project)["clip"][0], 480)

    def test_a_draft_keeps_the_film_shape_within_the_export_fill_tolerance(self):
        """A draft clip fills the film's frame in the preview and the export (no black bars at the sides)."""
        from backend_service.storyboard.assemble_graphs import FILL_TOLERANCE

        for width, height in ((1280, 720), (720, 1280), (1920, 1080), (1080, 1350), (1440, 1080), (1024, 1024)):
            for grid in (16, 32, 64):
                w, h = draft_size(width, height, multiple=grid)
                self.assertEqual((w % grid, h % grid), (0, 0), (width, height, grid))
                self.assertLess(abs((w / h) / (width / height) - 1), FILL_TOLERANCE, (width, height, grid, w, h))


class KeptOpTests(StoreCase):
    def test_set_kept_is_revision_checked_and_undoable(self):
        p = self.new(shots=2)
        a = p.shots[0].id
        kept = self.op(p, "set_kept", shotId=a, kept=True)
        self.assertTrue(kept.shot(a).kept)
        with self.assertRaises(RevisionConflict):
            self.op(p, "set_kept", shotId=a, kept=False)  # p is the stale revision
        undone = self.store.undo(p.id, kept.revision)
        self.assertFalse(undone.shot(a).kept)


class PassBatchTests(StoreCase):
    def _run(self, p, gens, **kwargs):
        batch = Batch(self.store, p.id, kwargs.pop("what", "both"), gens.make_still, gens.make_clip, gens.unload,
                      gens.last_frame, **kwargs)
        batch.start(p.revision)
        batch.run()
        return batch, self.store.load(p.id)

    def test_drafts_are_marked_and_made_at_the_draft_size(self):
        p = self.new(shots=2)
        gens = RecordingGenerators(self.src)
        batch, p = self._run(p, gens, what="still", draft=True, draft_sizes={"still": (640, 384)})
        self.assertTrue(batch.record().draft)
        self.assertEqual([s[3:] for s in gens.seen], [(640, 384), (640, 384)])
        self.assertEqual((p.defaults.width, p.defaults.height), (1280, 720))  # the project itself is unchanged
        self.assertEqual({s.active().renderPass for s in p.shots}, {"draft"})
        self.assertEqual({s.status for s in p.shots}, {"done"})

    def test_a_still_larger_than_asked_is_shrunk_to_that_size_and_records_it(self):
        """B1508: a picture model with its own smallest side made 1328 x 768 for an 832 x 480 film."""
        from PIL import Image

        p = self.new(shots=1, width=832, height=480)
        made = []

        def make_still(shot, project):
            path = self.src / f"big-{len(made)}.png"
            Image.new("RGB", (1328, 768), (40, 90, 160)).save(path)
            made.append(path)
            return path, {"settings": {"model": "Big", "width": 1328, "height": 768}}

        gens = FakeGenerators(self.src)
        batch = Batch(self.store, p.id, "still", make_still, gens.make_clip, gens.unload, gens.last_frame)
        batch.start(p.revision)
        batch.run()
        p = self.store.load(p.id)
        take = p.shots[0].active()
        folder = self.store.folder(p.id)
        with Image.open(folder / take.still) as img:
            self.assertEqual(img.size, (832, 480))
        self.assertEqual((take.settings["stillWidth"], take.settings["stillHeight"]), (832, 480))
        self.assertEqual((take.settings["width"], take.settings["height"]), (832, 480))
        with Image.open(made[0]) as img:
            self.assertEqual(img.size, (1328, 768))  # the gallery's own file is left as it was
        self.assertEqual(list((folder / "cache" / "incoming").iterdir()), [])  # nothing left staged
        # A still at or under the asked size is stored as made.
        gens2 = RecordingGenerators(self.src)
        _, p = self._run(p, gens2, what="redo-still")
        with Image.open(folder / p.shots[0].active().still) as img:
            self.assertEqual(img.size, (16, 16))

    def test_final_pass_redoes_only_kept_shots_with_the_quality_model_then_clips_from_the_final_still(self):
        p = self.new(shots=2)
        a, b = p.shots[0].id, p.shots[1].id
        _, p = self._run(p, RecordingGenerators(self.src), what="still", draft=True, draft_sizes={"still": (640, 384)})
        p = self.op(p, "set_kept", shotId=a, kept=True)
        self.assertEqual([(s.id, k) for s, k in plan_steps(p, "final", None)], [(a, "still"), (a, "clip")])
        gens = RecordingGenerators(self.src)
        batch, p = self._run(p, gens, what="final", final_image_model="slow")
        self.assertEqual(batch.record().what, "final")
        self.assertEqual([s[:3] for s in gens.seen], [("still", a, "slow"), ("clip", a, None)])
        self.assertEqual(gens.seen[0][3:], (1280, 720))
        take = p.shot(a).active()
        self.assertEqual((take.renderPass, bool(take.still), bool(take.clip)), ("final", True, True))
        clip_call = next(c for c in gens.calls if c[0] == "clip")
        self.assertIn(take.id, str(clip_call[2]))  # the clip started from the new final still
        self.assertEqual(p.shot(b).active().renderPass, "draft")  # the shot not kept is untouched
        self.assertEqual(gens.unloads, ["image"])
        # Done: the kept shot now has a final take with a clip, so a second final pass has nothing to do.
        self.assertEqual(plan_steps(p, "final", None), [])
        with self.assertRaises(BatchRefused):
            Batch(self.store, p.id, "final", gens.make_still, gens.make_clip).start(p.revision)

    def test_final_pass_with_nothing_kept_is_refused(self):
        p = self.new(shots=1)
        with self.assertRaises(BatchRefused):
            Batch(self.store, p.id, "final", lambda s, q: None, lambda s, q, i: None).start(p.revision)

    def test_a_final_clip_never_completes_a_draft_still_only_take(self):
        p = self.new(shots=1)
        a = p.shots[0].id
        p = self.op(p, "edit_shot", shotId=a, startFrom="text")
        _, p = self._run(p, RecordingGenerators(self.src), what="clip", draft=True)
        draft_take = p.shot(a).active()
        self.assertEqual(draft_take.renderPass, "draft")
        p = self.op(p, "set_kept", shotId=a, kept=True)
        _, p = self._run(p, RecordingGenerators(self.src), what="final")
        self.assertNotEqual(p.shot(a).active().id, draft_take.id)
        self.assertEqual(p.shot(a).active().renderPass, "final")


    def test_drafts_use_the_fast_still_model_when_one_is_given(self):
        p = self.new(shots=2)
        gens = RecordingGenerators(self.src)
        _, p = self._run(p, gens, what="still", draft=True, draft_sizes={"still": (640, 384)}, draft_image_model="fast")
        self.assertEqual({s[2] for s in gens.seen}, {"fast"})
        self.assertNotEqual(p.defaults.imageModel, "fast")  # the stored project keeps its own model
        gens = RecordingGenerators(self.src)
        _, p = self._run(self.new(shots=1), gens, what="still", draft=True, draft_sizes={"still": (640, 384)})
        self.assertNotEqual({s[2] for s in gens.seen}, {"fast"})  # no draft model given: the project's own

    def test_a_clip_made_after_drafts_keeps_the_draft_still_and_its_pass(self):
        """Make after "Make drafts" used to start a "final" take with no still: no Draft warning, no Redo clip."""
        p = self.new(shots=1)
        a = p.shots[0].id
        _, p = self._run(p, RecordingGenerators(self.src), what="still", draft=True, draft_sizes={"still": (640, 384)})
        draft_take = p.shot(a).active()
        _, p = self._run(p, RecordingGenerators(self.src), what="clip")
        take = p.shot(a).active()
        self.assertEqual((take.id, take.renderPass, bool(take.still), bool(take.clip)), (draft_take.id, "draft", True, True))
        # A later clip batch that needs a new take (the shot already has a clip) copies the still and its pass.
        _, p = self._run(p, RecordingGenerators(self.src), what="redo-clip")
        take = p.shot(a).active()
        self.assertEqual((take.renderPass, bool(take.still), bool(take.clip)), ("draft", True, True))


class PassEstimateTests(StoreCase):
    def test_measured_times_count_only_for_their_own_pass(self):
        p = self.new(shots=2)
        _, p = PassBatchTests._run(self, p, RecordingGenerators(self.src), what="still", draft=True,
                                   draft_sizes={"still": (640, 384)})
        project = self.store.load(p.id)
        for shot in project.shots:
            shot.active().settings = {"stillSeconds": 2.0, "stillModel": "Fast One"}
        full = estimate(project, self.folder(p), what="still", shot_ids=[s.id for s in project.shots],
                        image_variant=FAST, video_variant=None, missing=[], hardware=HW)
        self.assertEqual((full["seconds"], full["basis"]), (20.0, "estimated"))  # draft takes do not price a full still
        drafts = estimate(project, self.folder(p), what="still", shot_ids=[s.id for s in project.shots],
                          image_variant=FAST, video_variant=None, missing=[], hardware=HW, render_pass="draft")
        self.assertEqual((drafts["seconds"], drafts["basis"]), (4.0, "measured"))

    def test_passes_price_drafts_small_and_fast_and_the_final_with_the_quality_model(self):
        from backend_service.storyboard.estimate import passes

        p = self.new(shots=2)
        out = passes(p, self.folder(p), shot_ids=None, draft_variant=FAST, final_variant=SLOW, video_variant=VIDEO,
                     draft_sizes={"still": (640, 384), "clip": (640, 384)})
        draft, final = out["draft"], out["final"]
        self.assertEqual((draft["stills"], draft["imageModel"], draft["width"], draft["height"]), (2, "Fast One", 640, 384))
        self.assertLess(draft["stillSeconds"], 20.0)  # smaller than the 10 s reference, twice
        self.assertEqual((final["stills"], final["clips"], final["imageModel"]), (2, 2, "Slow One"))
        self.assertEqual(final["stillSeconds"], 800.0)
        self.assertEqual(final["clipSeconds"], 80.0)
        self.assertTrue(final["assumedAllKept"])  # nothing kept yet: the final is priced for every shot
        self.assertEqual(final["seconds"], 880.0)
        # A shot with a still and no clip: Make drafts (stills) makes a new draft still, so it is priced.
        _, p = PassBatchTests._run(self, p, RecordingGenerators(self.src), what="still", draft=True,
                                   draft_sizes={"still": (640, 384)})
        p = self.store.load(p.id)
        out = passes(p, self.folder(p), shot_ids=[s.id for s in p.shots], draft_variant=FAST, final_variant=SLOW,
                     video_variant=VIDEO, draft_sizes={"still": (640, 384), "clip": (640, 384)})
        self.assertEqual((out["draft"]["stills"], out["draft"]["clips"]), (2, 2))
        self.assertIsNotNone(out["draft"]["seconds"])
        p = self.op(p, "set_kept", shotId=p.shots[0].id, kept=True)
        out = passes(p, self.folder(p), shot_ids=None, draft_variant=FAST, final_variant=SLOW, video_variant=VIDEO,
                     draft_sizes={"still": (640, 384), "clip": (640, 384)})
        self.assertEqual((out["final"]["stills"], out["final"]["assumedAllKept"]), (1, False))


class DefaultStillModelTests(StoreCase):
    def _rows(self):
        return [
            {"id": "qwen", "name": "Qwen", "fit": "fits", "secondsPerStill": 450.0},
            {"id": "gated", "name": "Gated", "fit": "fits", "secondsPerStill": 5.0, "territoryRestricted": True},
            {"id": "iris", "name": "Iris", "fit": "fits", "secondsPerStill": 15.0},
            {"id": "huge", "name": "Huge", "fit": "tight", "secondsPerStill": 1.0},
            {"id": "unknown", "name": "No figure", "fit": "fits", "secondsPerStill": None},
        ]

    def test_image_default_is_the_fastest_fitting_open_model_and_the_quality_pick_keeps_the_catalog_order(self):
        from backend_service.mcp_bridge import models as bridge_models

        with mock.patch.object(bridge_models, "installed_models", return_value=self._rows()):
            self.assertEqual(bridge_models.default_model(mock.Mock(), "image")["id"], "iris")
            self.assertEqual(bridge_models.quality_model(mock.Mock(), "image")["id"], "qwen")
            # Video keeps the catalogue's best-fit order.
            video = [{"id": "v1", "fit": "fits", "secondsPerStill": None}, {"id": "v2", "fit": "fits"}]
        with mock.patch.object(bridge_models, "installed_models", return_value=video):
            self.assertEqual(bridge_models.default_model(mock.Mock(), "video")["id"], "v1")

    def test_no_figure_at_all_falls_back_to_the_catalog_order(self):
        from backend_service.mcp_bridge import models as bridge_models

        rows = [{"id": "a", "fit": "fits", "secondsPerStill": None}, {"id": "b", "fit": "fits", "secondsPerStill": None}]
        with mock.patch.object(bridge_models, "installed_models", return_value=rows):
            self.assertEqual(bridge_models.default_model(mock.Mock(), "image")["id"], "a")


class PassRouteTests(StoryboardRouteCase):
    def _variants(self, request, kind, model):
        if kind == "video":
            return {**VIDEO}, None
        return ({**SLOW} if model == "slow" else {**FAST, "minSide": 768 if model == "tall" else None}), None

    def test_drafts_then_a_final_pass_through_the_routes(self):
        from backend_service.mcp_bridge import models as bridge_models

        pid, data = self.create(shots=2)
        gens = RecordingGenerators(self.src)
        quality = {"id": "slow", "name": "Slow One"}
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens)), \
                mock.patch("backend_service.routes.storyboard._project_variant", side_effect=self._variants), \
                mock.patch.object(bridge_models, "quality_model", lambda state, kind: quality):
            bid = self.post(f"/projects/{pid}/batches", {"revision": data["project"]["revision"], "what": "still",
                                                         "draft": True})["batchId"]
            done = self.wait(lambda: (b := self.get(f"/projects/{pid}/batches/{bid}"))["batch"]["state"] == "done" and b)
            self.assertTrue(done["batch"]["draft"])
            self.assertEqual({s[3:] for s in gens.seen}, {(640, 368)})
            project = self.get(f"/projects/{pid}")["project"]
            self.assertEqual({s["takes"][0]["renderPass"] for s in project["shots"]}, {"draft"})
            shot = project["shots"][0]["id"]
            data = self.op(pid, project["revision"], "set_kept", {"shotId": shot, "kept": True})
            estimate = self.post(f"/projects/{pid}/estimate", {"what": "final"})
            self.assertEqual((estimate["stills"], estimate["clips"], estimate["imageModel"]), (1, 1, "Slow One"))
            self.assertEqual(estimate["passes"]["final"]["imageModel"], "Slow One")
            self.assertEqual(estimate["passes"]["draft"]["imageModel"], "Fast One")
            gens.seen.clear()
            bid = self.post(f"/projects/{pid}/batches", {"revision": data["project"]["revision"], "what": "final"})["batchId"]
            self.wait(lambda: self.get(f"/projects/{pid}/batches/{bid}")["batch"]["state"] == "done")
        self.assertEqual([s[:3] for s in gens.seen], [("still", shot, "slow"), ("clip", shot, None)])
        project = self.get(f"/projects/{pid}")["project"]
        self.assertEqual(project["shots"][0]["takes"][-1]["renderPass"], "final")

    def test_a_draft_never_goes_under_the_models_smallest_side(self):
        pid, data = self.create(shots=1)
        data = self.op(pid, data["project"]["revision"], "edit_project", {"defaults": {"imageModel": "tall"}})
        gens = RecordingGenerators(self.src)
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens)), \
                mock.patch("backend_service.routes.storyboard._project_variant", side_effect=self._variants):
            bid = self.post(f"/projects/{pid}/batches", {"revision": data["project"]["revision"], "what": "still",
                                                         "draft": True})["batchId"]
            self.wait(lambda: self.get(f"/projects/{pid}/batches/{bid}")["batch"]["state"] == "done")
        self.assertEqual(gens.seen[0][3:], (1280, 720))

    def test_a_draft_still_takes_the_quicker_model_where_no_time_is_known(self):
        """A computer without a card shows no time, and the times taken elsewhere still say which model is quicker."""
        from backend_service.mcp_bridge import models as bridge_models
        from backend_service.routes import storyboard as routes

        on_computer(self, platform="linux", arch="x86_64", totalMemoryGb=64)
        pid, data = self.create(shots=1)
        project = Project.model_validate(self.op(pid, data["project"]["revision"], "edit_project", {"defaults": {"imageModel": "slow"}})["project"])
        with mock.patch.object(routes, "_project_variant", side_effect=self._variants), \
                mock.patch.object(bridge_models, "default_model", lambda state, kind: {"id": "fast"}):
            self.assertEqual(routes._draft_variant(SimpleNamespace(app=self.client.app), project, {**SLOW})["id"], FAST["id"])
        with mock.patch.object(bridge_models, "installed_models", return_value=[{"id": "qwen", "name": "Qwen", "fit": "fits"}]), \
                mock.patch("backend_service.helpers.images._find_image_variant", return_value=SLOW):
            self.assertIsNone(self.get("/still-models")["models"][0]["secondsPerStill"])

    def test_estimate_keeps_its_old_fields_and_adds_the_passes(self):
        pid, _ = self.create(shots=2)
        with mock.patch("backend_service.routes.storyboard._project_variant", side_effect=self._variants):
            out = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        for key in ("what", "shots", "stills", "clips", "seconds", "peakGb", "totalGb", "diskMb", "basis", "missing",
                    "imageModel", "videoModel"):
            self.assertIn(key, out)
        self.assertEqual(out["passes"]["final"]["assumedAllKept"], True)
        self.assertEqual(out["passes"]["draft"]["stills"], 2)
        # "Make all unlocked" says what it makes: every unlocked shot at the film's size, with its time.
        every = out["passes"]["all"]
        self.assertEqual((every["shots"], every["stills"], every["clips"]), (2, 2, 2))
        self.assertIn("clipWidth", out["passes"]["draft"])

    def test_the_screens_get_the_draft_clip_size_of_the_model_the_film_uses(self):
        """A model chosen for the film: the guide's size is the run's. On Automatic the draft estimate over the film's
        shots tells it, also before any of them has a picture (Overview and Clips ask for that one)."""
        from backend_service.catalog import VIDEO_MODEL_FAMILIES
        from backend_service.mcp_bridge import models as bridge_models
        from backend_service.routes import storyboard as routes
        from backend_service.storyboard.quality import draft_sizes

        pid, data = self.create(shots=2)
        project = Project.model_validate(data["project"])
        rows = [row for family in VIDEO_MODEL_FAMILIES for row in family["variants"]]
        for row in rows:
            for width, height in ((1280, 720), (1080, 1920), (720, 720)):
                named = project.model_copy(update={"defaults": project.defaults.model_copy(
                    update={"width": width, "height": height, "videoModel": row["id"]})})
                self.assertEqual(draft_sizes(named)["clip"], routes._draft_sizes(named, None, row)["clip"], (row["id"], width))
        row = next(row for row in rows if routes._draft_sizes(project, None, row)["clip"] == (576, 320))
        ready = [{"name": "F", "variants": [{**row, "availableLocally": True, "engineMissing": None, "fit": {"status": "fits"}}]}]
        with mock.patch.object(bridge_models, "_families", side_effect=lambda _state, kind: ready if kind == "video" else []), \
                mock.patch("backend_service.helpers.engine_presence.installed", return_value=True):
            out = self.post(f"/projects/{pid}/estimate", {"what": "clip", "shotIds": [s.id for s in project.shots], "draft": True})
        self.assertEqual(out["missing"], [])
        self.assertEqual((out["passes"]["draft"]["clipWidth"], out["passes"]["draft"]["clipHeight"]), (576, 320))

    def test_still_models_reads_the_catalogue_once(self):
        from backend_service.mcp_bridge import models as bridge_models

        with mock.patch.object(bridge_models, "_build_families", wraps=bridge_models._build_families) as built:
            self.get("/still-models", width=640, height=360)
        self.assertEqual([call.args[1] for call in built.call_args_list], ["image"])

    def test_still_models_names_the_fast_and_the_quality_pick(self):
        from backend_service.mcp_bridge import models as bridge_models

        rows = [{"id": "qwen", "name": "Qwen", "fit": "fits"}, {"id": "iris", "name": "Iris", "fit": "fits"}]
        variants = {"qwen": SLOW, "iris": FAST}
        with mock.patch.object(bridge_models, "installed_models", return_value=rows), \
                mock.patch.object(bridge_models, "default_model", lambda state, kind: rows[1]), \
                mock.patch.object(bridge_models, "film_model", lambda state, kind, cast=False: None), \
                mock.patch("backend_service.helpers.images._find_image_variant", lambda vid: variants.get(vid)):
            out = self.get("/still-models", width=640, height=360)
        self.assertEqual((out["fast"], out["quality"]), ("iris", "qwen"))
        self.assertFalse(out["fastKeepsLook"])
        # A film's Automatic is the installed model that keeps a character's look, when the advice has one; the
        # final pass follows once the film has a cast.
        look = {"id": "klein", "name": "Klein", "pictureUse": "look"}
        with mock.patch.object(bridge_models, "installed_models", return_value=rows), \
                mock.patch.object(bridge_models, "default_model", lambda state, kind: rows[1]), \
                mock.patch.object(bridge_models, "film_model", lambda state, kind, cast=False: look), \
                mock.patch("backend_service.helpers.images._find_image_variant", lambda vid: variants.get(vid)):
            plain = self.get("/still-models", width=640, height=360)
            cast = self.get("/still-models", width=640, height=360, cast="true")
        self.assertEqual((plain["fast"], plain["quality"], plain["fastKeepsLook"]), ("klein", "qwen", True))
        self.assertEqual((cast["fast"], cast["quality"]), ("klein", "klein"))
        seconds = {m["id"]: m["secondsPerStill"] for m in out["models"]}
        self.assertLess(seconds["iris"], 10.0)  # smaller than the 1280x720 reference
