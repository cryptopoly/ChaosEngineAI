"""ST-1: Do the rest names the models Automatic picked, and nothing already made turns stale because of it.

A take's fingerprint holds the model setting, so writing the name over Automatic made every finished shot stale: the
run then made every clip again, and put draft clips in the film over full-size ones. Real batches make the takes here
(fake makers, no model runs), and the real start route names the models.
"""

import json
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.keep_going.project_state import film_state
from backend_service.keep_going.rest import _clips_left, plan, tie_cast
from backend_service.routes import storyboard_lead
from backend_service.storyboard import deps, guide, quality
from backend_service.storyboard.store import PROJECT_FILE
from backend_service.storyboard.timeline import compute_timeline
from tests.storyboard_fixtures import png
from tests.test_storyboard_variations import Makers, VariationCase

DRAFT = {"still": (640, 384), "clip": (640, 384)}
MODELS = {"image": {"id": "org/stills", "name": "Maker still"}, "video": {"id": "org/clips", "name": "Maker clip"}}


class FreshCase(VariationCase):
    def setUp(self):
        super().setUp()
        for target, value in (
            ("backend_service.routes.storyboard_lead.get_store", lambda: self.store),
            ("backend_service.lead.service.start", mock.Mock()),
            ("backend_service.lead.service.snapshot", mock.Mock(return_value={})),
            ("backend_service.storyboard.automatic.film_model_id", lambda request, project, kind: None),
            ("backend_service.routes.storyboard._project_variant", lambda request, kind, model: (MODELS[kind], None)),
        ):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def press_start(self, p):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        storyboard_lead.lead_start(request, p.id, storyboard_lead.LeadStart(grant="auto", job="rest"))
        return self.store.load(p.id)

    def stale(self, p):
        return [n for n, s in enumerate(p.shots, start=1) if s.id in deps.stale_shots(p)]

    def left(self, p):
        """(picture shots, clip shots) a run would make now."""
        film = film_state(p, self.folder(p))
        return film.needs_still, _clips_left(film)

    def assert_named(self, p):
        self.assertEqual((p.defaults.imageModel, p.defaults.finalImageModel, p.defaults.videoModel),
                         ("org/stills", "org/stills", "org/clips"))


class StartKeepsWorkTests(FreshCase):
    def check(self, p):
        """Start: named, nothing stale, nothing to make again, and the same takes in the film."""
        before = [(s.id, s.activeTake, s.status) for s in p.shots]
        p = self.press_start(p)
        self.assert_named(p)
        self.assertEqual([(s.id, s.activeTake, s.status) for s in p.shots], before)
        self.assertEqual((self.stale(p), self.left(p)[1]), ([], []))
        return p

    def test_finished_clips_draft_and_full_size(self):
        self.check(self.made(shots=3))
        self.check(self.made(shots=3, draft=True, draft_sizes=DRAFT))

    def test_pictures_with_no_clip_yet(self):
        p = self.press_start(self.made(shots=2, what="still"))
        self.assert_named(p)
        self.assertEqual((self.stale(p), self.left(p)), ([], ([], [1, 2])))  # the clips are still to make, the pictures not

    def test_every_variation_stays_fresh_when_it_is_picked_later(self):
        p = self.made(shots=1)
        sid = p.shots[0].id
        _, p = self.run_batch(p, Makers(self.src), "more-stills", shot_ids=[sid], count=2)
        _, p = self.run_batch(p, Makers(self.src), "more-clips", shot_ids=[sid], count=2)
        p = self.check(p)
        self.assertEqual(len(p.shots[0].takes), 5)
        for take in p.shots[0].takes:
            p = self.op(p, "pick_take", shotId=sid, takeId=take.id)
            self.assertEqual(self.stale(p), [], take.id)

    def test_a_shot_that_was_stale_stays_stale(self):
        p = self.made(shots=3)
        p = self.op(p, "edit_shot", shotId=p.shots[1].id, stillPrompt="a new picture")
        self.assertEqual(self.stale(p), [2])
        p = self.press_start(p)
        self.assert_named(p)
        self.assertEqual((self.stale(p), self.left(p)), ([2], ([2], [])))  # its picture first, then the clip

    def test_a_film_saved_by_an_older_version(self):
        """An older file: takes that record no model for each half, and the older schema."""
        p = self.made(shots=2)
        path = self.folder(p) / PROJECT_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        data["schemaVersion"] = 3
        data.pop("flow", None)
        for shot in data["shots"]:
            shot.pop("clipSize", None)
            for take in shot["takes"]:
                take["settings"] = {k: v for k, v in take["settings"].items() if k not in ("stillModel", "clipModel")}
        path.write_text(json.dumps(data), encoding="utf-8")
        self.check(self.store.load(p.id))

    def test_a_change_saved_while_the_models_are_looked_up_is_not_lost_nor_a_reason_to_skip(self):
        p = self.made(shots=2)
        from backend_service.lead import ready

        looked = ready.pin_models

        def slow(request, project):
            named = looked(request, project)
            self.op(self.store.load(project.id), "edit_project", name="Renamed meanwhile")
            return named

        with mock.patch("backend_service.lead.ready.pin_models", slow):
            p = self.check(p)
        self.assertEqual(p.name, "Renamed meanwhile")

    def test_undo_after_start_takes_back_the_owners_own_change_and_keeps_the_names(self):
        p = self.op(self.made(shots=2), "edit_project", defaults={"musicModel": "none"})
        p = self.press_start(p)
        p = self.store.undo(p.id, p.revision)
        self.assertIsNone(p.defaults.musicModel)
        self.assert_named(p)
        self.assertEqual(self.stale(p), [])
        p = self.store.redo(p.id, p.revision)
        self.assertEqual(p.defaults.musicModel, "none")
        self.assert_named(p)
        self.assertEqual(self.stale(p), [])

    def test_a_character_named_in_the_words_of_a_finished_shot_does_not_remake_it(self):
        p = self.made(shots=2)
        p = self.op(p, "add_reference", kind="character", name="Mara", description="a keeper")
        p = self.op(p, "add_shot", title="new", stillPrompt="Mara at the door")
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, title="Mara climbs")
        self.assertEqual(self.stale(p), [])
        tie_cast(self.store, p.id)
        p = self.store.load(p.id)
        self.assertEqual([bool(s.referenceImages) for s in p.shots], [False, False, True])
        self.assertEqual(self.stale(p), [])
        self.assertNotEqual({s["id"]: s["state"] for s in plan(p, film_state(p, self.folder(p)))["steps"]}["shots"], "todo")


class NamedByHandTests(FreshCase):
    """The same model picked by hand on Overview, or by an agent, is no change either; another model is."""

    def setUp(self):
        super().setUp()
        names = {"org/stills": "Maker still", "org/other": "Other still", "org/clips": "Maker clip", "org/slow": "Slow clip",
                 "org/fast": "Fast clip"}
        find = lambda model: {"id": model, "name": names[model]} if model in names else None  # noqa: E731
        for target in ("backend_service.helpers.images._find_image_variant", "backend_service.helpers.video._find_video_variant"):
            patcher = mock.patch(target, find)
            patcher.start()
            self.addCleanup(patcher.stop)

    def named(self, p, **defaults):
        return self.op(self.store.load(p.id), "edit_project", defaults=defaults)

    def test_the_model_the_takes_were_made_with(self):
        p = self.named(self.made(shots=2), imageModel="org/stills", finalImageModel="org/stills")
        self.assertEqual(self.stale(p), [])
        p = self.named(p, videoModel="org/clips")
        self.assertEqual(self.stale(p), [])
        p = self.store.undo(p.id, p.revision)
        self.assertEqual((p.defaults.videoModel, self.stale(p)), (None, []))
        p = self.store.redo(p.id, p.revision)
        self.assertEqual((p.defaults.videoModel, self.stale(p)), ("org/clips", []))

    def test_another_model_still_makes_the_shots_stale(self):
        p = self.made(shots=2)
        self.assertEqual(self.stale(self.named(p, imageModel="org/other")), [1, 2])
        p = self.made(shots=2)
        self.assertEqual(self.stale(self.named(p, videoModel="org/slow")), [1, 2])
        p = self.press_start(self.made(shots=2))
        self.assertEqual(self.stale(self.named(p, videoModel="org/slow")), [1, 2])
        p = self.made(shots=2)
        self.assertEqual(self.stale(self.named(p, imageModel="org/unknown")), [1, 2])

    def test_back_to_automatic_changes_nothing(self):
        """What a take was made with is still fine once the app picks again, whoever had named the model."""
        automatic = {"imageModel": None, "finalImageModel": None, "videoModel": None}
        for named in (lambda p: self.named(p, imageModel="org/stills", videoModel="org/clips"), self.press_start):
            p = self.named(named(self.made(shots=2)), **automatic)
            self.assertEqual((p.defaults.imageModel, p.defaults.videoModel, self.stale(p)), (None, None, []))
        p = self.named(self.new(shots=2), imageModel="org/stills", videoModel="org/clips")  # named before they were made
        p = self.run_batch(p, Makers(self.src), "both")[1]
        self.assertEqual(self.stale(self.named(p, **automatic)), [])

    def test_another_model_and_back(self):
        for first in ({}, {"imageModel": "org/stills", "videoModel": "org/clips"}):
            p = self.run_batch(self.named(self.new(shots=2), **first), Makers(self.src), "both")[1]
            p = self.named(p, videoModel="org/slow")
            self.assertEqual(self.stale(p), [1, 2])
            p = self.named(p, videoModel="org/clips")
            self.assertEqual(self.stale(p), [], first)
            p = self.named(self.named(p, imageModel="org/other"), imageModel="org/stills")
            self.assertEqual(self.stale(p), [], first)

    def test_a_start_that_named_another_model_and_then_automatic_again(self):
        """Automatic may pick another model than the one the takes were made with; its name is no change (ST-1), and
        neither is taking it away again."""
        with mock.patch.dict(MODELS, {"video": {"id": "org/slow", "name": "Slow clip"}}):
            p = self.press_start(self.made(shots=2))
        self.assertEqual((p.defaults.videoModel, self.stale(p)), ("org/slow", []))
        self.assertEqual(self.stale(self.named(p, videoModel="org/clips")), [])  # their own
        self.assertEqual(self.stale(self.named(p, videoModel=None)), [])
        self.assertEqual(self.stale(self.named(p, videoModel="org/slow")), [])
        self.assertEqual(self.stale(self.named(p, videoModel="org/fast")), [1, 2])

    def own_picture_with_a_clip(self):
        p = self.new(shots=1)
        p = self.op(p, "import_take", shotId=p.shots[0].id, still=str(png(self.src / "own.png", (9, 9, 9))))
        return self.run_batch(p, Makers(self.src), "clip")[1]

    def test_an_own_picture_has_no_model_that_could_differ(self):
        p = self.own_picture_with_a_clip()
        self.assertEqual(p.shots[0].active().settings.get("clipModel"), "Maker clip")
        p = self.named(p, imageModel="org/other")
        self.assertEqual(self.stale(p), [])
        self.assertEqual(self.stale(self.named(p, videoModel="org/clips")), [])
        self.assertEqual(self.stale(self.named(p, videoModel="org/slow")), [1])  # the clip has one
        _, p = self.run_batch(self.own_picture_with_a_clip(), Makers(self.src), "redo-clip")  # a take of its own
        self.assertEqual(self.stale(self.named(p, imageModel="org/other")), [])

    def test_takes_of_an_older_version(self):
        """Their fingerprint holds the raw setting (none, or the id), and nothing beside it says which."""
        def older(p, **extra):
            def change(q, _folder):
                for take in (t for s in q.shots for t in s.takes):
                    take.settings = {k: v for k, v in take.settings.items() if k not in ("imageModel", "videoModel", *extra)}
            return self.store.mutate(p.id, None, change, "older", reversible=False)

        ids = lambda half, name: {"Maker still": "org/stills", "Maker clip": "org/clips"}.get(name)  # noqa: E731
        with mock.patch.object(deps, "_model_id", ids):
            p = older(self.made(shots=2))
            p = self.named(p, imageModel="org/stills", videoModel="org/clips")
            self.assertEqual(self.stale(p), [])
            p = self.named(older(p), imageModel=None, videoModel=None)
            self.assertEqual(self.stale(p), [])
            p = self.named(self.new(shots=2), imageModel="org/stills", videoModel="org/clips")
            p = older(self.run_batch(p, Makers(self.src), "both")[1])
            self.assertEqual(self.stale(self.named(p, videoModel=None)), [])
            self.assertEqual(self.stale(self.named(p, videoModel="org/slow")), [1, 2])

    def test_the_same_model_with_a_new_size_is_stale(self):
        p = self.named(self.made(shots=2), imageModel="org/stills", videoModel="org/clips", fps=30)
        self.assertEqual(self.stale(p), [1, 2])


WAN, LTX = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "Lightricks/LTX-Video"


class WanMakers(Makers):
    """Clips at the size Wan 2.1 makes for a 480p film (848 x 480; LTX-Video makes 864 x 480), stills at the film's."""

    def make_clip(self, shot, project, still):
        path, info = super().make_clip(shot, project, still)
        if project.defaults.width == 854:
            info["settings"].update(width=848, height=480)
        return path, info


class SizeRuleTests(FreshCase):
    """The guide's own "changed since it was made", by the size a take recorded (``quality``), never disagrees with the
    fingerprint: a take made for this film's size and models is not called changed because the model now named makes
    another size."""

    def film(self, **kwargs):
        p = self.op(self.new(shots=2), "edit_project", defaults={"width": 854, "height": 480, "fps": 24})
        return self.run_batch(p, WanMakers(self.src), kwargs.pop("what", "both"), **kwargs)[1]

    def start_with(self, p, video):
        with mock.patch.dict(MODELS, {"video": {"id": video, "name": video}}):
            return self.press_start(p)

    def both(self, p):
        """(changed by the fingerprint, changed by the size), and the clips step's own words."""
        numbers = {s.id: n for n, s in enumerate(p.shots, start=1)}
        clips = next(s for s in guide.build(p, compute_timeline(p), self.folder(p))["stages"]["stages"] if s["id"] == "clips")
        return self.stale(p), [numbers[i] for i in quality.quality(p)["staleShots"]], clips["action"]

    def test_automatic_picks_another_model_than_the_one_that_made_the_clips(self):
        p = self.film()
        self.assertEqual(self.both(p), ([], [], None))
        p = self.start_with(p, LTX)
        self.assertEqual(p.defaults.videoModel, LTX)
        self.assertEqual(self.both(p), ([], [], None))

    def test_a_variation_in_use(self):
        p = self.film()
        sid = p.shots[0].id
        _, p = self.run_batch(p, WanMakers(self.src), "more-clips", shot_ids=[sid], count=2)
        p = self.start_with(p, LTX)
        for take in p.shots[0].takes:
            p = self.op(p, "pick_take", shotId=sid, takeId=take.id)
            self.assertEqual(self.both(p), ([], [], None), take.id)
        self.assertFalse(any(t["clipStale"] for t in quality.quality(p)["takes"][sid].values()))

    def test_another_size_of_the_same_shape_keeps_the_clips_and_says_their_size(self):
        """D0306. 854 x 480 and 1280 x 720 are both 16:9."""
        for named in (None, WAN, LTX):
            p = self.film()
            p = self.start_with(p, named) if named else p
            p = self.op(p, "edit_project", defaults={"width": 1280, "height": 720})
            self.assertEqual(self.both(p), ([], [], None), named)
            self.assertEqual([(c["width"], c["height"]) for c in quality.quality(p)["smallerClips"]],
                             [(848, 480)] * 2, named)

    def test_a_real_change_of_shape_is_still_a_change_for_drafts(self):
        p = self.film(draft=True, draft_sizes={"still": (448, 256), "clip": (448, 256)})
        self.assertEqual(self.both(p)[:2], ([], []))
        p = self.op(self.start_with(p, LTX), "edit_project", defaults={"exportPreset": "9:16"})
        self.assertEqual(self.both(p), ([1, 2], [1, 2], "remake-stale"))

    def test_another_model_named_by_hand_is_still_a_change(self):
        p = self.op(self.film(), "edit_project", defaults={"videoModel": LTX})
        self.assertEqual(self.both(p), ([1, 2], [], "remake-stale"))  # another model, not another size

    def test_an_older_take_with_no_fingerprint_goes_by_its_shape(self):
        p = self.start_with(self.film(), LTX)
        path = self.folder(p) / PROJECT_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        for shot in data["shots"]:
            for take in shot["takes"]:
                take["basis"] = None
        path.write_text(json.dumps(data), encoding="utf-8")
        p = self.store.load(p.id)
        self.assertEqual(self.both(p), ([], [], None))
        self.assertEqual(self.both(self.op(p, "edit_project", defaults={"exportPreset": "9:16"})), ([], [1, 2], "remake-stale"))


if __name__ == "__main__":
    unittest.main()
