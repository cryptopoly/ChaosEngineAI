"""Shot variations: more pictures of a shot and more clips from one picture, as takes to pick from.

A variation batch holds several steps for one shot and kind, never changes the take in use or the shot's status,
and waits its turn behind another batch of the same project. Fake makers only; no model runs."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.routes import storyboard as routes
from backend_service.storyboard import batch_turn, variations
from backend_service.storyboard.batch import Batch, BatchRefused
from backend_service.storyboard.batch_queue import superseded
from backend_service.storyboard.estimate import estimate, plan_steps
from backend_service.storyboard.models import MAX_TAKES
from backend_service.storyboard.store import StoreError
from tests.storyboard_fixtures import FakeGenerators, StoreCase, fake_mp4
from tests.test_storyboard_routes import StoryboardRouteCase, fake_wiring
from tests import test_storyboard_tools as tool_tests

HW = SimpleNamespace(kind="apple", bucket="apple-64", label="Apple Silicon, 64 GB", total_gb=64.0, usable_gb=48.0)
IMAGE = {"id": "img", "name": "Img One", "estimatedGenerationSeconds": 10.0,
         "estimateRef": {"width": 1280, "height": 720, "frames": 1, "steps": 4}}
VIDEO = {"id": "vid", "name": "Vid One", "estimatedGenerationSeconds": 40.0, "defaultDurationSeconds": 4.0}
DRAFT = {"still": (640, 384), "clip": (640, 384)}


class Makers(FakeGenerators):
    """Records the seed and size each call was given, and reports a seed and the size back like the real makers."""

    def __init__(self, src, after=None):
        super().__init__(src)
        self.seen, self.next_seed, self.after = [], 100, after or (lambda n: None)

    def _info(self, kind, shot, project):
        self.seen.append((kind, shot.id, shot.seed, project.defaults.width, project.defaults.height))
        self.next_seed += 1
        return {"model": f"Maker {kind}", "seed": self.next_seed,
                "width": project.defaults.width, "height": project.defaults.height}

    def make_still(self, shot, project):
        info = self._info("still", shot, project)
        path = super().make_still(shot, project)
        self.after(len(self.seen))
        return path, {"settings": info}

    def make_clip(self, shot, project, still):
        info = self._info("clip", shot, project)
        path, base = super().make_clip(shot, project, still)
        self.after(len(self.seen))
        return path, {**base, "settings": {**info, "fps": 24}}


class VariationCase(StoreCase):
    def batch(self, p, gens, what, **kwargs):
        return Batch(self.store, p.id, what, gens.make_still, gens.make_clip, gens.unload, gens.last_frame, **kwargs)

    def run_batch(self, p, gens, what, **kwargs):
        batch = self.batch(p, gens, what, **kwargs)
        batch.start(p.revision)
        batch.run()
        return batch, self.store.load(p.id)

    def made(self, shots=1, what="both", **kwargs):
        p = self.new(shots=shots)
        return self.run_batch(p, Makers(self.src), what, **kwargs)[1]

    def refused(self, p, what, **kwargs):
        with self.assertRaises(BatchRefused) as caught:
            self.batch(p, Makers(self.src), what, **kwargs).start(p.revision)
        return str(caught.exception)


class PlanTests(VariationCase):
    def test_count_steps_per_shot_all_of_one_kind_and_no_model_swap(self):
        p = self.made(shots=2)
        ids = [s.id for s in p.shots]
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "more-stills", count=2)
        self.assertEqual(batch.steps, [(ids[0], "still"), (ids[0], "still"), (ids[1], "still"), (ids[1], "still")])
        record = batch.record()
        self.assertEqual((record.what, record.state), ("more-stills", "done"))
        self.assertEqual([(r.shotId, r.kind, r.variation, r.state) for r in record.results],
                         [(ids[0], "still", 1, "done"), (ids[0], "still", 2, "done"),
                          (ids[1], "still", 1, "done"), (ids[1], "still", 2, "done")])
        self.assertEqual(len({r.takeId for r in record.results}), 4)
        self.assertEqual(gens.unloads, [])  # one kind only: nothing is unloaded between steps
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "more-clips", count=4, shot_ids=[ids[1]])
        self.assertEqual([c[0] for c in gens.calls], ["clip"] * 4)
        self.assertEqual([r.variation for r in batch.record().results], [1, 2, 3, 4])

    def test_a_request_that_makes_no_sense_is_refused_in_a_plain_sentence(self):
        p = self.made(shots=2)
        ids = [s.id for s in p.shots]
        gens = Makers(self.src)
        for kwargs, text in (
            (dict(what="more-clips", count=3), variations.BAD_COUNT),
            (dict(what="more-clips", count=0), variations.BAD_COUNT),
            (dict(what="more-clips", count=True), variations.BAD_COUNT),
            (dict(what="both", count=2), variations.NOT_A_VARIATION),
            (dict(what="redo-clip", take_id="t_1"), variations.NOT_A_VARIATION),
            (dict(what="more-stills", take_id="t_1", shot_ids=[ids[0]]), variations.TAKE_NEEDS_CLIPS),
            (dict(what="more-clips", take_id="t_1", shot_ids=ids), variations.TAKE_NEEDS_ONE_SHOT),
            (dict(what="more-clips", take_id="t_1"), variations.TAKE_NEEDS_ONE_SHOT),
        ):
            with self.assertRaises(BatchRefused) as caught:
                Batch(self.store, p.id, kwargs.pop("what"), gens.make_still, gens.make_clip, **kwargs)
            self.assertEqual(str(caught.exception), text)
        self.assertIn(f"Shot 2 has no take 't_nope'. Its takes: {p.shots[1].takes[0].id}.",
                      self.refused(p, "more-clips", take_id="t_nope", shot_ids=[ids[1]]))
        self.assertEqual(self.store.load(p.id).batches[-1].what, "both")  # nothing was recorded by the refusals

    def test_a_shot_that_cannot_get_the_variation_is_refused_by_name(self):
        p = self.new(shots=3)
        ids = [s.id for s in p.shots]
        self.assertEqual(self.refused(p, "more-clips", shot_ids=[ids[1]]),
                         "Shot 2 has no picture yet. Make its picture first, then ask for more clips.")
        p = self.op(p, "edit_shot", shotId=ids[0], startFrom="upload")
        self.assertEqual(self.refused(p, "more-clips", shot_ids=[ids[0]]),
                         "Shot 1 is an upload. Import another clip for it instead.")
        self.assertEqual(self.refused(p, "more-stills", shot_ids=[ids[0]]),
                         "Shot 1 is an upload. Import another clip for it instead.")
        p = self.op(p, "edit_shot", shotId=ids[2], startFrom="text")
        self.assertEqual(self.refused(p, "more-stills", shot_ids=[ids[2]]),
                         "Shot 3 does not start from a picture it makes, so there is no picture to make again.")
        p = self.op(p, "edit_shot", shotId=ids[1], startFrom="previous-shot")
        self.assertIn("does not start from a picture", self.refused(p, "more-stills", shot_ids=[ids[1]]))
        # With no shot named: the general sentence, and the batch is not recorded.
        self.assertEqual(self.refused(p, "more-stills"), variations.NOTHING["more-stills"])
        self.assertEqual(self.store.load(p.id).batches, [])

    def test_a_take_with_no_picture_cannot_be_the_source(self):
        p = self.new(shots=1)
        sid = p.shots[0].id
        p = self.op(p, "import_take", shotId=sid, clip=str(fake_mp4(self.src / "in.mp4")))
        self.assertEqual(self.refused(p, "more-clips", shot_ids=[sid], take_id=p.shots[0].takes[0].id),
                         "That take of shot 1 has no picture. Pick a take that has one.")

    def test_several_shots_at_once_skip_the_ones_that_cannot_and_make_the_rest(self):
        p = self.made(shots=3)
        ids = [s.id for s in p.shots]
        p = self.op(p, "edit_shot", shotId=ids[1], startFrom="upload")
        p = self.op(p, "lock", shotId=ids[2], locked=True)
        before = {s.id: (s.activeTake, s.status) for s in p.shots}
        batch, p = self.run_batch(p, Makers(self.src), "more-stills", count=2)  # no ids: every unlocked shot it works on
        self.assertEqual([(r.shotId, r.state) for r in batch.record().results], [(ids[0], "done"), (ids[0], "done")])
        batch, p = self.run_batch(p, Makers(self.src), "more-stills", count=1, shot_ids=ids[:2])
        results = batch.record().results
        self.assertEqual([(r.shotId, r.state, r.variation) for r in results], [(ids[0], "done", 1), (ids[1], "skipped", None)])
        self.assertIn("Shot 2 is an upload", results[1].error)
        self.assertIn("locked", self.refused(p, "more-stills", shot_ids=[ids[2]]))
        self.assertEqual({s.id: (s.activeTake, s.status) for s in p.shots}, before)

    def test_a_request_that_would_pass_fifty_takes_is_refused_before_anything_is_made(self):
        p = self.new(shots=2)
        ids = [s.id for s in p.shots]
        for index in range(MAX_TAKES - 2):
            p = self.op(p, "import_take", shotId=ids[0], clip=str(fake_mp4(self.src / f"in-{index}.mp4")))
        gens = Makers(self.src)
        with self.assertRaises(BatchRefused) as caught:
            self.batch(p, gens, "more-stills", count=4, shot_ids=ids).start(p.revision)
        self.assertEqual(str(caught.exception), "Shot 1 has 48 takes. A shot holds 50. Discard some first.")
        self.assertEqual(gens.calls, [])
        estimated = variations.estimate(p, self.folder(p), what="more-stills", shot_ids=ids, count=4, take_id=None,
                                        draft=None, image=IMAGE, draft_image=IMAGE, video=VIDEO, sizes=DRAFT, hardware=HW)
        self.assertEqual(estimated["refusal"], "Shot 1 has 48 takes. A shot holds 50. Discard some first.")
        _, p = self.run_batch(p, gens, "more-stills", count=2, shot_ids=ids)  # two fit exactly
        self.assertEqual(len(p.shot(ids[0]).takes), MAX_TAKES)

    def test_a_shot_another_run_filled_meanwhile_fails_before_its_render_not_after(self):
        p = self.new(shots=1)
        sid = p.shots[0].id
        for index in range(MAX_TAKES - 1):
            p = self.op(p, "import_take", shotId=sid, clip=str(fake_mp4(self.src / f"in-{index}.mp4")))
        gens = Makers(self.src)
        batch = self.batch(p, gens, "more-stills", count=1)
        batch.start(p.revision)  # 49 and 1 fit; it waits behind another run, which adds a take meanwhile
        p = self.op(self.store.load(p.id), "import_take", shotId=sid, clip=str(fake_mp4(self.src / "last.mp4")))
        batch.run()
        self.assertEqual(gens.calls, [])  # no minutes spent on a picture that cannot be kept
        result = batch.record().results[0]
        self.assertEqual((result.state, result.error), ("failed", "Shot 1 has 50 takes. A shot holds 50. Discard some first."))

    def test_an_ordinary_batch_skips_a_full_shot_and_is_refused_when_nothing_else_is_left(self):
        p = self.new(shots=2)
        ids = [s.id for s in p.shots]
        for index in range(MAX_TAKES):
            p = self.op(p, "import_take", shotId=ids[0], clip=str(fake_mp4(self.src / f"in-{index}.mp4")))
        text = "Shot 1 has 50 takes. A shot holds 50. Discard some first."
        self.assertEqual(self.refused(p, "still", shot_ids=[ids[0]]), text)
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "still", shot_ids=ids)
        self.assertEqual([(r.shotId, r.state, r.error) for r in batch.record().results],
                         [(ids[0], "skipped", text), (ids[1], "done", None)])
        self.assertEqual([c[1] for c in gens.calls], [ids[1]])
        self.assertEqual(len(p.shot(ids[0]).takes), MAX_TAKES)


class OutputTests(VariationCase):
    def test_more_pictures_are_new_takes_and_the_film_does_not_change(self):
        p = self.made()
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, seed=7)
        shot = p.shots[0]
        before = (shot.activeTake, shot.status, shot.redo, shot.seed)
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "more-stills", count=4)
        shot = p.shots[0]
        self.assertEqual((shot.activeTake, shot.status, shot.redo, shot.seed), before)
        new = shot.takes[1:]
        self.assertEqual(len(new), 4)
        self.assertEqual([r.takeId for r in batch.record().results], [t.id for t in new])
        self.assertTrue(all(t.still and not t.clip and t.origin == "batch" and t.basis for t in new))
        self.assertEqual(len({t.hashes["still"] for t in shot.takes}), 5)
        # Seeds: the maker is asked for a new one each time, and every take records the one it got.
        self.assertEqual([s[2] for s in gens.seen], [None] * 4)
        self.assertEqual([t.settings["stillSeed"] for t in new], [101, 102, 103, 104])

    def test_a_shot_with_no_take_in_use_gets_the_first_variation(self):
        p = self.new(shots=1)
        _, p = self.run_batch(p, Makers(self.src), "more-stills", count=2)
        shot = p.shots[0]
        self.assertEqual(len(shot.takes), 2)
        self.assertEqual(shot.activeTake, shot.takes[0].id)
        self.assertEqual(shot.status, "done")

    def test_a_shot_whose_make_failed_is_done_once_its_first_variation_is_the_take_in_use(self):
        p = self.new(shots=1)

        class Failing(Makers):
            def make_still(self, shot, project):
                raise RuntimeError("out of memory")

        _, p = self.run_batch(p, Failing(self.src), "still")
        self.assertEqual((p.shots[0].status, p.shots[0].activeTake), ("failed", None))
        _, p = self.run_batch(p, Makers(self.src), "more-stills", count=2)
        shot = p.shots[0]
        self.assertEqual((shot.activeTake, shot.status), (shot.takes[0].id, "done"))  # not a failed shot with a picture

    def test_more_clips_start_from_the_named_take_even_when_it_is_not_in_use(self):
        p = self.made()
        sid = p.shots[0].id
        first = p.shots[0].active()
        _, p = self.run_batch(p, Makers(self.src), "redo-still", shot_ids=[sid])  # a second picture, now in use
        in_use = p.shots[0].activeTake
        self.assertNotEqual(in_use, first.id)
        status = p.shots[0].status
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "more-clips", count=2, shot_ids=[sid], take_id=first.id)
        shot = p.shots[0]
        self.assertEqual((shot.activeTake, shot.status), (in_use, status))
        new = shot.takes[-2:]
        for take in new:
            self.assertEqual((take.still, take.hashes["still"]), (first.still, first.hashes["still"]))
            self.assertEqual(take.settings["clipStill"], first.hashes["still"])
            self.assertEqual(take.settings["stillSeed"], first.settings["stillSeed"])
            self.assertTrue(take.clip and take.measuredSeconds)
        self.assertEqual(len({t.hashes["clip"] for t in new}), 2)
        self.assertEqual([r.fromTake for r in batch.record().results], [first.id, first.id])
        self.assertTrue(all(first.still.split("/")[-2] in str(call[2]) for call in gens.calls))  # started from that still
        self.assertEqual([t.settings["clipSeed"] for t in new], [101, 102])

    def test_more_clips_without_a_take_start_from_the_take_in_use(self):
        p = self.made(shots=2)
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "more-clips", count=2)
        for shot in p.shots:
            self.assertEqual(shot.activeTake, shot.takes[0].id)
            self.assertEqual([t.hashes["still"] for t in shot.takes[1:]], [shot.takes[0].hashes["still"]] * 2)
        self.assertEqual([r.fromTake for r in batch.record().results],
                         [p.shots[0].takes[0].id] * 2 + [p.shots[1].takes[0].id] * 2)

    def test_a_shot_that_starts_from_text_gets_clips_with_no_picture(self):
        p = self.new(shots=1)
        sid = p.shots[0].id
        p = self.op(p, "edit_shot", shotId=sid, startFrom="text")
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "more-clips", count=2)
        self.assertEqual([call[2] for call in gens.calls], [None, None])
        self.assertEqual([(t.still, bool(t.clip)) for t in p.shots[0].takes], [(None, True), (None, True)])
        self.assertEqual([r.fromTake for r in batch.record().results], [None, None])

    def test_a_failed_variation_is_on_the_batch_record_and_not_on_the_shot(self):
        p = self.made()
        before = (p.shots[0].activeTake, p.shots[0].status)

        class Failing(Makers):
            def make_clip(self, shot, project, still):
                if len(self.seen) == 1:
                    self.seen.append(("clip", shot.id, None, 0, 0))
                    raise RuntimeError("out of memory")
                return super().make_clip(shot, project, still)

        batch, p = self.run_batch(p, Failing(self.src), "more-clips", count=4)
        record = batch.record()
        self.assertEqual([r.state for r in record.results], ["done", "failed", "done", "done"])
        self.assertEqual(record.state, "failed")
        self.assertEqual((p.shots[0].activeTake, p.shots[0].status), before)
        self.assertEqual(len(p.shots[0].takes), 4)
        # The lead's notes count tries at the take in use: four variations are not "four tries", nor a failed shot.
        from backend_service.lead import ready

        with mock.patch("backend_service.keep_going.project_state.no_music_model", lambda: False):
            self.assertEqual([n for n in ready.notes(p) if n["code"] in ("tries", "failed")], [])

    def test_a_stale_shot_stays_stale_through_a_cancelled_variation_batch(self):
        p = self.made()
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, stillPrompt="a new idea")
        self.assertEqual(p.shots[0].status, "stale")
        holder = {}
        gens = Makers(self.src, after=lambda n: n == 1 and holder["batch"].cancel_event.set())
        holder["batch"] = self.batch(p, gens, "more-stills", count=2)
        holder["batch"].start(p.revision)
        self.assertEqual(self.store.load(p.id).shots[0].status, "stale")  # not "queued"
        holder["batch"].run()
        self.assertEqual(self.store.load(p.id).shots[0].status, "stale")

    def test_a_source_take_discarded_while_the_batch_runs_fails_the_steps_left(self):
        p = self.made()
        sid = p.shots[0].id
        first = p.shots[0].active()
        _, p = self.run_batch(p, Makers(self.src), "redo-still", shot_ids=[sid])
        store, pid = self.store, p.id

        def discard(n):
            if n == 1:
                now = store.load(pid)
                self.op(now, "remove_takes", shotId=sid, takeIds=[first.id])

        batch, p = self.run_batch(p, Makers(self.src, after=discard), "more-clips", count=2, shot_ids=[sid], take_id=first.id)
        results = batch.record().results
        self.assertEqual([r.state for r in results], ["failed", "failed"])  # the first clip had no picture to keep either
        self.assertEqual(results[1].error, variations.SOURCE_GONE)


class StyledMakers(Makers):
    """Stills made with the project's style as words and the cast as words, as the studio's still maker reports."""

    def make_still(self, shot, project):
        path, info = super().make_still(shot, project)
        return path, {"settings": {**info["settings"], "style": "words", "cast": "words", "castNote": "Ann"}}


class StyledPickTests(VariationCase):
    """B1512: a picked variation is not stale at once in a film with a style."""

    def styled(self, p):
        return self.op(p, "add_reference", kind="style", name="Shop", description="warm wood")

    def pick(self, p, take_id):
        return self.op(p, "pick_take", shotId=p.shots[0].id, takeId=take_id)

    def test_a_picked_picture_made_with_the_style_stays_done(self):
        p = self.made()  # its take used no style (the style came later), so it is not stale
        p = self.styled(p)
        self.assertEqual(p.shots[0].status, "done")
        _, p = self.run_batch(p, StyledMakers(self.src), "more-stills", count=1)
        p = self.pick(p, p.shots[0].takes[-1].id)
        self.assertEqual(p.shots[0].status, "done")
        p = self.op(p, "edit_reference", refId=p.references.styles[0].id, description="cold steel")
        self.assertEqual(p.shots[0].status, "stale")  # it did use the style

    def test_the_first_variation_of_a_shot_with_no_take_is_not_stale(self):
        p = self.styled(self.new(shots=1))
        _, p = self.run_batch(p, StyledMakers(self.src), "more-stills", count=2)
        self.assertEqual((p.shots[0].activeTake, p.shots[0].status), (p.shots[0].takes[0].id, "done"))
        p = self.pick(p, p.shots[0].takes[1].id)
        self.assertEqual(p.shots[0].status, "done")

    def test_a_picked_clip_keeps_the_style_and_cast_of_its_picture(self):
        p = self.styled(self.new(shots=1))
        _, p = self.run_batch(p, StyledMakers(self.src), "both")
        source = p.shots[0].active()
        _, p = self.run_batch(p, StyledMakers(self.src), "more-clips", count=1)
        new = p.shots[0].takes[-1]
        self.assertEqual({k: new.settings.get(k) for k in ("style", "cast", "castNote")},
                         {k: source.settings.get(k) for k in ("style", "cast", "castNote")})
        p = self.pick(p, new.id)
        self.assertEqual(p.shots[0].status, "done")
        p = self.op(p, "edit_reference", refId=p.references.styles[0].id, description="cold steel")
        self.assertEqual(p.shots[0].status, "stale")

    def test_clips_from_a_take_made_by_make_the_clip_again_keep_the_style(self):
        p = self.styled(self.new(shots=1))
        _, p = self.run_batch(p, StyledMakers(self.src), "both")
        sid = p.shots[0].id
        _, p = self.run_batch(p, StyledMakers(self.src), "redo-clip", shot_ids=[sid])
        again = p.shots[0].active()
        self.assertEqual((again.settings.get("style"), p.shots[0].status), ("words", "done"))
        _, p = self.run_batch(p, StyledMakers(self.src), "more-clips", count=1, shot_ids=[sid], take_id=again.id)
        p = self.pick(p, p.shots[0].takes[-1].id)
        self.assertEqual((p.shots[0].takes[-1].settings.get("style"), p.shots[0].status), ("words", "done"))


class SizeRuleTests(VariationCase):
    def _final_still_with_a_draft_size_clip(self):
        """The owner's case: a full-size still whose clip was made at the draft size; the take reads ``final``.

        A clip made at the draft size now makes its take a draft (WP5), so the older record is set by hand."""
        p = self.made(what="still")
        _, p = self.run_batch(p, Makers(self.src), "clip", draft=True, draft_sizes=DRAFT)
        self.assertEqual(p.shots[0].active().renderPass, "draft")
        p = self.store.mutate(p.id, None, lambda q, f: setattr(q.shots[0].active(), "renderPass", "final"), "older record")
        take = p.shots[0].active()
        self.assertEqual((take.renderPass, take.settings["stillWidth"], take.settings["clipWidth"]), ("final", 1280, 640))
        return p

    def test_more_clips_follow_the_size_the_clip_was_really_made_at(self):
        p = self._final_still_with_a_draft_size_clip()
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "more-clips", count=2, draft=None, draft_sizes=DRAFT)
        self.assertEqual([s[3:] for s in gens.seen], [(640, 384)] * 2)
        self.assertEqual([t.renderPass for t in p.shots[0].takes[1:]], ["draft", "draft"])  # either half at the draft size
        self.assertEqual([r.draft for r in batch.record().results], [True, True])
        self.assertTrue(batch.record().draft)

    def test_the_request_can_ask_for_the_other_size(self):
        p = self._final_still_with_a_draft_size_clip()
        gens = Makers(self.src)
        batch, p = self.run_batch(p, gens, "more-clips", count=1, draft=False, draft_sizes=DRAFT)
        self.assertEqual(gens.seen[0][3:], (1280, 720))
        self.assertEqual(p.shots[0].takes[-1].renderPass, "final")
        self.assertEqual(batch.record().results[0].draft, False)
        gens = Makers(self.src)
        _, p = self.run_batch(p, gens, "more-stills", count=1, draft=True, draft_sizes=DRAFT)
        self.assertEqual(gens.seen[0][3:], (640, 384))
        self.assertEqual(p.shots[0].takes[-1].renderPass, "draft")

    def test_more_pictures_follow_the_size_of_the_picture_in_use(self):
        p = self._final_still_with_a_draft_size_clip()
        gens = Makers(self.src)
        _, p = self.run_batch(p, gens, "more-stills", count=1, draft=None, draft_sizes=DRAFT)
        self.assertEqual(gens.seen[0][3:], (1280, 720))  # the still in use is full size, whatever its clip is
        self.assertEqual(p.shots[0].takes[-1].renderPass, "final")

    def test_a_full_size_clip_from_a_draft_picture_is_still_a_draft_take(self):
        p = self.made(draft=True, draft_sizes=DRAFT)
        self.assertEqual(p.shots[0].active().renderPass, "draft")
        gens = Makers(self.src)
        _, p = self.run_batch(p, gens, "more-clips", count=1, draft=False, draft_sizes=DRAFT)
        self.assertEqual(gens.seen[0][3:], (1280, 720))
        self.assertEqual(p.shots[0].takes[-1].renderPass, "draft")

    def test_a_take_with_no_recorded_size_is_read_from_its_pass_and_a_shot_with_no_take_is_a_draft(self):
        p = self.new(shots=2)
        ids = [s.id for s in p.shots]
        from tests.storyboard_fixtures import png

        p = self.op(p, "import_take", shotId=ids[0], still=str(png(self.src / "in.png")))
        gens = Makers(self.src)
        _, p = self.run_batch(p, gens, "more-clips", count=1, shot_ids=[ids[0]], draft_sizes=DRAFT)
        self.assertEqual(gens.seen[0][3:], (1280, 720))  # an upload is a final take
        _, p = self.run_batch(p, gens, "more-stills", count=1, shot_ids=[ids[1]], draft_sizes=DRAFT)
        self.assertEqual(gens.seen[1][3:], (640, 384))
        self.assertEqual(p.shot(ids[1]).active().renderPass, "draft")


class CancelPauseResumeTests(VariationCase):
    def _stopped(self, event, what="more-clips", count=4, **kwargs):
        p = self.made()
        holder = {}
        gens = Makers(self.src, after=lambda n: n == 2 and getattr(holder["batch"], event).set())
        holder["batch"] = self.batch(p, gens, what, count=count, **kwargs)
        holder["batch"].start(p.revision)
        holder["batch"].run()
        return holder["batch"], self.store.load(p.id)

    def test_cancel_after_two_of_four_keeps_the_two(self):
        batch, p = self._stopped("cancel_event")
        record = batch.record()
        self.assertEqual(record.state, "cancelled")
        self.assertEqual([r.state for r in record.results], ["done", "done", "cancelled", "cancelled"])
        shot = p.shots[0]
        self.assertEqual(len(shot.takes), 3)
        self.assertEqual((shot.activeTake, shot.status), (shot.takes[0].id, "done"))

    def test_pause_then_resume_makes_the_remaining_two(self):
        batch, p = self._stopped("pause_event")
        record = batch.record()
        self.assertEqual(record.state, "paused")
        self.assertEqual([(r.state, r.variation) for r in record.results],
                         [("done", 1), ("done", 2), ("queued", 3), ("queued", 4)])
        self.assertEqual(len(p.shots[0].takes), 3)
        self.assertFalse(superseded(p, record))  # the take in use has a clip, and the steps left are still work
        source = p.shots[0].takes[0]
        # The owner picks one of the new takes while the batch is paused: the clips left still start from the first picture.
        p = self.op(p, "pick_take", shotId=p.shots[0].id, takeId=p.shots[0].takes[1].id)
        picked = p.shots[0].activeTake
        gens = Makers(self.src)
        resumed = self.batch(p, gens, "more-clips")
        resumed.resume(batch.id, p.revision)
        self.assertEqual(resumed.id, batch.id)
        self.assertEqual(resumed.steps, [(p.shots[0].id, "clip")] * 2)
        self.assertEqual(resumed.progress()["totalSteps"], 4)
        resumed.run()
        p = self.store.load(p.id)
        record = resumed.record()
        self.assertEqual(record.state, "done")
        self.assertEqual([(r.state, r.variation) for r in record.results], [("done", n) for n in (1, 2, 3, 4)])
        self.assertEqual(len({r.takeId for r in record.results}), 4)
        shot = p.shots[0]
        self.assertEqual(len(shot.takes), 5)
        self.assertEqual((shot.activeTake, shot.status), (picked, "done"))
        self.assertEqual({t.hashes["still"] for t in shot.takes}, {source.hashes["still"]})
        self.assertEqual(len(gens.calls), 2)
        self.assertTrue(superseded(p, record))  # nothing is left waiting

    def test_a_resume_keeps_the_size_each_step_was_planned_at(self):
        p = self.made(what="still")
        _, p = self.run_batch(p, Makers(self.src), "clip", draft=True, draft_sizes=DRAFT)
        holder = {}
        gens = Makers(self.src, after=lambda n: n == 1 and holder["batch"].pause_event.set())
        holder["batch"] = self.batch(p, gens, "more-clips", count=2, draft_sizes=DRAFT)
        holder["batch"].start(p.revision)
        holder["batch"].run()
        p = self.store.load(p.id)
        gens = Makers(self.src)
        resumed = self.batch(p, gens, "more-clips", draft=False, draft_sizes=DRAFT)  # as the resume route builds it
        resumed.resume(holder["batch"].id, p.revision)
        resumed.run()
        self.assertEqual(gens.seen[0][3:], (640, 384))
        self.assertEqual(self.store.load(p.id).shots[0].takes[-1].renderPass, "draft")

    def test_a_resume_cancels_a_step_whose_source_take_was_discarded(self):
        p = self.made()
        sid, first = p.shots[0].id, p.shots[0].active()
        _, p = self.run_batch(p, Makers(self.src), "redo-still", shot_ids=[sid])
        holder = {}
        gens = Makers(self.src, after=lambda n: n == 1 and holder["batch"].pause_event.set())
        holder["batch"] = self.batch(p, gens, "more-clips", count=2, shot_ids=[sid], take_id=first.id)
        holder["batch"].start(p.revision)
        holder["batch"].run()
        p = self.op(self.store.load(p.id), "remove_takes", shotId=sid, takeIds=[first.id])
        paused = next(b for b in p.batches if b.id == holder["batch"].id)
        self.assertTrue(superseded(p, paused))  # B1505: not offered as resumable once its source picture is gone
        with self.assertRaises(StoreError) as caught:
            self.batch(p, Makers(self.src), "more-clips").resume(holder["batch"].id, p.revision)
        self.assertIn("Nothing left to resume", str(caught.exception))

    def test_a_resume_of_more_pictures_rechecks_that_the_shot_still_makes_its_picture(self):
        p = self.made()
        sid = p.shots[0].id
        holder = {}
        gens = Makers(self.src, after=lambda n: n == 1 and holder["batch"].pause_event.set())
        holder["batch"] = self.batch(p, gens, "more-stills", count=2, shot_ids=[sid])
        holder["batch"].start(p.revision)
        holder["batch"].run()
        p = self.store.load(p.id)
        paused = next(b for b in p.batches if b.id == holder["batch"].id)
        self.assertFalse(superseded(p, paused))
        p = self.op(p, "edit_shot", shotId=sid, startFrom="previous-shot")  # B1506: no fresh picture any more
        paused = next(b for b in p.batches if b.id == holder["batch"].id)
        self.assertTrue(superseded(p, paused))
        with self.assertRaises(StoreError) as caught:
            self.batch(p, Makers(self.src), "more-stills").resume(holder["batch"].id, p.revision)
        self.assertIn("Nothing left to resume", str(caught.exception))

    def test_a_variation_another_batch_made_does_not_cover_an_ordinary_paused_step(self):
        p = self.made(shots=2)
        ids = [s.id for s in p.shots]
        p = self.op(p, "mark_redo", shotId=ids[1], redo=True)
        holder = {}
        gens = Makers(self.src, after=lambda n: n == 1 and holder["batch"].pause_event.set())
        holder["batch"] = self.batch(p, gens, "still", shot_ids=ids)
        holder["batch"].start(p.revision)
        holder["batch"].run()
        p = self.store.load(p.id)
        paused = holder["batch"].record()
        self.assertEqual([r.state for r in paused.results], ["done", "queued"])
        self.assertFalse(superseded(p, paused))
        p = self.op(p, "mark_redo", shotId=ids[1], redo=True)
        _, p = self.run_batch(p, Makers(self.src), "more-stills", count=1, shot_ids=[ids[1]])
        paused = next(b for b in p.batches if b.id == paused.id)
        self.assertFalse(superseded(p, paused))  # a variation is not the still that batch owed the shot


class EstimateTests(VariationCase):
    def test_count_four_is_four_times_count_one_in_time_and_disk(self):
        p = self.made(shots=2)
        ids = [s.id for s in p.shots]
        folder = self.folder(p)
        for what in ("more-clips", "more-stills"):
            one, four = (estimate(p, folder, what=what, shot_ids=[ids[0]], count=n, image_variant=IMAGE,
                                  video_variant=VIDEO, missing=[], hardware=HW) for n in (1, 4))
            self.assertGreater(one["seconds"], 0)
            self.assertAlmostEqual(four["seconds"], one["seconds"] * 4, delta=0.25)
            self.assertAlmostEqual(four["diskMb"], one["diskMb"] * 4, delta=0.03)
            self.assertEqual((one["shots"], four["shots"]), (1, 1))
            kind = "clips" if what == "more-clips" else "stills"
            self.assertEqual((one[kind], four[kind]), (1, 4))
        self.assertEqual(len(plan_steps(p, "more-clips", None, 2)), 4)  # every unlocked shot it works on
        self.assertEqual(len(plan_steps(p, "more-clips", ids, 4, None)), 8)

    def test_the_variation_estimate_prices_each_shot_at_the_size_the_rule_picks(self):
        p = self.made(shots=1, what="still")
        _, p = self.run_batch(p, Makers(self.src), "clip", draft=True, draft_sizes=DRAFT)  # a draft-size clip, take final
        folder = self.folder(p)
        args = dict(what="more-clips", shot_ids=None, take_id=None, image=IMAGE, draft_image=IMAGE, video=VIDEO,
                    sizes=DRAFT, hardware=HW)
        ruled = variations.estimate(p, folder, count=2, draft=None, **args)
        self.assertEqual((ruled["count"], ruled["draft"], ruled["width"], ruled["height"]), (2, True, 640, 384))
        self.assertEqual((ruled["clips"], ruled["refusal"], ruled["missing"]), (2, None, []))
        full = variations.estimate(p, folder, count=2, draft=False, **args)
        self.assertEqual((full["draft"], full["width"], full["height"]), (False, 1280, 720))
        self.assertGreaterEqual(full["seconds"], ruled["seconds"])
        missing = variations.estimate(p, folder, count=1, draft=None, **{**args, "video": None},
                                      why_video="No video model is installed.")
        self.assertEqual((missing["seconds"], missing["missing"]), (None, ["No video model is installed."]))
        with self.assertRaises(BatchRefused):
            variations.estimate(p, folder, count=3, draft=None, **args)

    def _owner_like(self, clip_seconds=(83, 83, 160, 241, 326, 414)):
        """The owner's project: takes marked final whose clips were made at the draft size, after the full size failed,
        each clip queued behind the one before, so its recorded time includes that wait (about 83 s is real). A clip made
        at the draft size now makes its take a draft (WP5), so the older ``final`` record is set by hand."""
        p = self.made(what="still")
        for _ in clip_seconds:
            _, p = self.run_batch(p, Makers(self.src), "clip", shot_ids=[p.shots[0].id], draft=True, draft_sizes=DRAFT)

        def times(project, folder):
            shot = project.shots[0]
            for take, seconds in zip(shot.takes, clip_seconds):
                take.renderPass = "final"
                take.measuredSeconds = shot.seconds
                take.settings = {**take.settings, "clipSeconds": float(seconds), "clipModel": VIDEO["name"]}
                take.settings.pop("clipClock", None)

        p = self.store.mutate(p.id, None, times, "test", reversible=False)
        shot = p.shots[0]
        self.assertEqual({(t.renderPass, t.settings["clipWidth"], t.settings["stillWidth"]) for t in shot.takes},
                         {("final", 640, 1280)})
        return p

    def _priced(self, p, **kwargs):
        args = dict(what="more-clips", shot_ids=None, count=1, take_id=None, draft=None, image=IMAGE, draft_image=IMAGE,
                    video=VIDEO, sizes=DRAFT, hardware=HW)
        return variations.estimate(p, self.folder(p), **{**args, **kwargs})

    def test_the_owners_draft_size_clips_marked_final_price_more_clips_at_their_real_time(self):
        p = self._owner_like()
        one, four = self._priced(p), self._priced(p, count=4)
        self.assertEqual((one["draft"], one["basis"]), (True, "measured"))  # priced from the takes, by their clip size
        # The older times include the wait in the queue, which only adds time: the shortest is the closest to real.
        self.assertAlmostEqual(one["seconds"], 83.0, delta=0.1)
        self.assertAlmostEqual(four["seconds"], 4 * 83.0, delta=0.5)

    def test_times_taken_once_the_slot_was_held_win_over_the_older_ones(self):
        p = self._owner_like()

        def timed(project, folder):
            take = project.shots[0].takes[-1]
            take.settings = {**take.settings, "clipSeconds": 90.0, "clipClock": "slot"}

        p = self.store.mutate(p.id, None, timed, "test", reversible=False)
        self.assertAlmostEqual(self._priced(p)["seconds"], 90.0, delta=0.1)

    def test_draft_size_clips_do_not_price_a_full_size_clip(self):
        p = self._owner_like()
        full = self._priced(p, draft=False)
        self.assertEqual((full["draft"], full["basis"]), (False, "estimated"))  # the catalogue at the full size
        self.assertAlmostEqual(full["seconds"], 40.0 * p.shots[0].seconds / 4.0, delta=0.1)

    def test_an_estimate_for_a_shot_that_cannot_get_it_says_why(self):
        p = self.new(shots=1)
        out = variations.estimate(p, self.folder(p), what="more-clips", shot_ids=[p.shots[0].id], count=4, take_id=None,
                                  draft=None, image=IMAGE, draft_image=IMAGE, video=VIDEO, sizes=DRAFT, hardware=HW)
        self.assertEqual((out["clips"], out["seconds"]), (0, None))
        self.assertEqual(out["refusal"], "Shot 1 has no picture yet. Make its picture first, then ask for more clips.")


class RemoveTakesTests(VariationCase):
    def test_discard_removes_refuses_the_take_in_use_and_undo_brings_them_back_in_order(self):
        p = self.made()
        sid = p.shots[0].id
        _, p = self.run_batch(p, Makers(self.src), "more-clips", count=4)
        takes = [t.id for t in p.shots[0].takes]
        files = [t.clip for t in p.shots[0].takes]
        from backend_service.storyboard.ops import OpError

        with self.assertRaises(OpError) as caught:
            self.op(p, "remove_takes", shotId=sid, takeIds=[takes[0]])
        self.assertEqual(str(caught.exception), "The film uses that take. Pick another take first, then discard this one.")
        with self.assertRaises(OpError) as caught:
            self.op(p, "remove_takes", shotId=sid, takeIds=["t_nope"])
        self.assertEqual(str(caught.exception), "Shot 1 has no take 't_nope'.")
        with self.assertRaises(OpError):
            self.op(p, "remove_takes", shotId=sid, takeIds=[])
        p = self.op(p, "remove_takes", shotId=sid, takeIds=[takes[1], takes[3]])
        self.assertEqual([t.id for t in p.shots[0].takes], [takes[0], takes[2], takes[4]])
        self.assertEqual(p.shots[0].activeTake, takes[0])
        self.assertTrue(all((self.folder(p) / rel).is_file() for rel in files))  # the files stay, so Undo works
        p = self.store.undo(p.id, p.revision)
        self.assertEqual([t.id for t in p.shots[0].takes], takes)
        p = self.store.redo(p.id, p.revision)
        self.assertEqual([t.id for t in p.shots[0].takes], [takes[0], takes[2], takes[4]])
        p = self.store.undo(p.id, p.revision)
        self.assertEqual([t.id for t in p.shots[0].takes], takes)

    def test_discard_the_others_then_undo_keeps_a_take_made_in_between(self):
        p = self.made()
        sid = p.shots[0].id
        _, p = self.run_batch(p, Makers(self.src), "more-stills", count=2)
        takes = [t.id for t in p.shots[0].takes]
        p = self.op(p, "remove_takes", shotId=sid, takeIds=takes[1:])
        _, p = self.run_batch(p, Makers(self.src), "more-stills", count=1)
        newest = p.shots[0].takes[-1].id
        p = self.store.undo(p.id, p.revision)
        self.assertEqual([t.id for t in p.shots[0].takes], [*takes, newest])


    def test_undo_of_a_discard_into_a_full_shot_is_refused_with_the_shots_own_sentence(self):
        from backend_service.storyboard.models import new_id

        p = self.made()
        sid = p.shots[0].id
        _, p = self.run_batch(p, Makers(self.src), "more-stills", count=2)
        p = self.op(p, "remove_takes", shotId=sid, takeIds=[t.id for t in p.shots[0].takes[1:]])

        def refill(project, folder):
            shot = project.shot(sid)
            shot.takes += [shot.takes[0].model_copy(update={"id": new_id("t")}) for _ in range(MAX_TAKES - 1)]

        p = self.store.mutate(p.id, p.revision, refill, "test", reversible=False)
        with self.assertRaises(StoreError) as caught:
            self.store.undo(p.id, p.revision)
        self.assertEqual(str(caught.exception), variations.limit_text(p, p.shots[0]))


class TurnTests(VariationCase):
    def test_a_second_batch_of_the_project_waits_its_turn_as_a_whole(self):
        p = self.made(shots=2)
        ids = [s.id for s in p.shots]
        order, entered, gate = [], threading.Event(), threading.Event()

        class Gated(Makers):
            def __init__(self, src, name, hold=False):
                super().__init__(src)
                self.name, self.hold = name, hold

            def make_still(self, shot, project):
                order.append(self.name)
                if self.hold and len(order) == 1:
                    entered.set()
                    gate.wait(10)
                return super().make_still(shot, project)

            def make_clip(self, shot, project, still):
                order.append(self.name)
                return super().make_clip(shot, project, still)

        first = self.batch(p, Gated(self.src, "pictures", hold=True), "more-stills", count=2, shot_ids=[ids[0]])
        first.start(p.revision)
        self.assertEqual(first.record().state, "running")
        one = threading.Thread(target=first.run)
        one.start()
        self.assertTrue(entered.wait(10))
        second = self.batch(self.store.load(p.id), Gated(self.src, "clips"), "more-clips", count=2, shot_ids=[ids[1]])
        second.start(None)
        self.assertEqual(second.record().state, "queued")  # read at once, before its thread starts
        two = threading.Thread(target=second.run)
        two.start()
        deadline = time.time() + 5
        while not second.progress().get("waiting") and time.time() < deadline:
            time.sleep(0.01)
        self.assertTrue(second.progress()["waiting"])
        self.assertEqual((second.record().state, order), ("queued", ["pictures"]))
        self.assertTrue(batch_turn.busy(p.id))
        gate.set()
        one.join(10)
        two.join(10)
        self.assertEqual(order, ["pictures", "pictures", "clips", "clips"])  # never step by step in turns
        self.assertEqual((first.record().state, second.record().state), ("done", "done"))
        self.assertNotIn("waiting", second.progress())
        self.assertFalse(batch_turn.busy(p.id))

    def test_cancel_and_pause_reach_a_batch_that_is_still_waiting(self):
        p = self.made(shots=1)
        entered, gate = threading.Event(), threading.Event()

        def hold(n):
            entered.set()
            gate.wait(10)

        first = self.batch(p, Makers(self.src, after=hold), "more-stills", count=1)
        first.start(p.revision)
        one = threading.Thread(target=first.run)
        one.start()
        self.assertTrue(entered.wait(10))
        waiting = []
        for event in ("cancel_event", "pause_event"):
            gens = Makers(self.src)
            batch = self.batch(p, gens, "more-clips", count=2)
            batch.start(None)
            thread = threading.Thread(target=batch.run)
            thread.start()
            getattr(batch, event).set()
            thread.join(10)
            waiting.append((batch, gens))
        gate.set()
        one.join(10)
        (cancelled, gens_a), (paused, gens_b) = waiting
        self.assertEqual(gens_a.calls + gens_b.calls, [])
        self.assertEqual(cancelled.record().state, "cancelled")
        self.assertEqual([r.state for r in cancelled.record().results], ["cancelled", "cancelled"])
        self.assertEqual(paused.record().state, "paused")
        self.assertEqual([r.state for r in paused.record().results], ["queued", "queued"])
        self.assertFalse(batch_turn.busy(p.id))
        self.assertEqual(self.store.load(p.id).shots[0].status, "done")

    def test_another_project_does_not_wait(self):
        p, other = self.made(), self.made()
        entered, gate = threading.Event(), threading.Event()

        def hold(n):
            entered.set()
            gate.wait(10)

        first = self.batch(p, Makers(self.src, after=hold), "more-stills", count=1)
        first.start(p.revision)
        one = threading.Thread(target=first.run)
        one.start()
        self.assertTrue(entered.wait(10))
        batch, _ = self.run_batch(other, Makers(self.src), "more-stills", count=1)
        self.assertEqual(batch.record().state, "done")
        gate.set()
        one.join(10)


class ClockAndLabelTests(VariationCase):
    def test_the_first_draft_picture_of_a_run_that_mixes_sizes_is_priced_with_the_draft_model(self):
        """No size asked: each shot at the size of what it varies, and a draft-size picture is made with the fast
        draft model. The bar's time left for the first one priced the project's own (slow) model."""
        p = self.new(shots=1)  # no take yet: its variations are drafts
        slow = {**IMAGE, "name": "Slow One", "estimatedGenerationSeconds": 600.0}
        fast = {**IMAGE, "name": "Fast One", "estimatedGenerationSeconds": 2.0}
        batch = self.batch(p, Makers(self.src), "more-stills", count=1, draft_sizes=DRAFT)
        batch.start(p.revision)
        self.addCleanup(batch._finish, "cancelled")  # nothing runs it, so it would stay a run in progress
        batch.use_models(slow, VIDEO, fast)
        info = batch.progress()
        self.assertEqual(info["etaBasis"], "catalog")
        self.assertLess(info["etaSeconds"], 10)

    def test_measured_seconds_start_when_the_heavy_slot_is_held(self):
        p = self.new(shots=1)
        gens = Makers(self.src)
        make = gens.make_still

        def make_still(shot, project):
            time.sleep(2.0)  # waiting in the heavy queue behind another job
            batch_turn.slot_held()
            time.sleep(0.05)  # making it
            return make(shot, project)

        batch = Batch(self.store, p.id, "still", make_still, gens.make_clip)
        batch.start(p.revision)
        batch.run()
        settings = self.store.load(p.id).shots[0].active().settings
        took = settings["stillSeconds"]
        self.assertEqual(settings["stillClock"], "slot")  # the estimate prefers times taken with this clock
        self.assertGreaterEqual(took, 0.05)
        self.assertLess(took, 1.8)
        self.assertLess(batch._finished_steps[0][1], 1.8)  # the time left of the next steps reads the same clock

    def test_a_maker_that_never_reports_the_slot_is_timed_from_its_start(self):
        p = self.new(shots=1)
        gens = Makers(self.src, after=lambda n: time.sleep(0.2))
        _, p = self.run_batch(p, gens, "still")
        self.assertGreaterEqual(p.shots[0].active().settings["stillSeconds"], 0.15)  # Windows' clock ticks every 16 ms
        self.assertNotIn("stillClock", p.shots[0].active().settings)  # may include a wait: not marked
        batch_turn.slot_held()  # outside a step: nothing to time, and no error

    def test_the_job_queue_line_names_the_shot_by_number_and_the_variation(self):
        p = self.made(shots=2)
        ids = [s.id for s in p.shots]
        labels = []

        class Labelled(Makers):
            def make_still(self, shot, project):
                labels.append(batch_turn.job_label(project, shot, "still"))
                return super().make_still(shot, project)

            def make_clip(self, shot, project, still):
                labels.append(batch_turn.job_label(project, shot, "clip"))
                return super().make_clip(shot, project, still)

        self.run_batch(p, Labelled(self.src), "more-clips", count=2, shot_ids=[ids[1]])
        p = self.store.load(p.id)
        self.run_batch(p, Labelled(self.src), "more-stills", count=1, shot_ids=[ids[0]])
        p = self.store.load(p.id)
        self.run_batch(p, Labelled(self.src), "redo-clip", shot_ids=[ids[1]])
        self.assertEqual(labels, ["Lighthouse: shot 2, clip 1 of 2", "Lighthouse: shot 2, clip 2 of 2",
                                  "Lighthouse: shot 1, picture 1 of 1", "Lighthouse: shot 2, clip"])
        self.assertFalse(any(shot_id in label for label in labels for shot_id in ids))

    def test_the_studio_makers_label_their_job_and_report_the_slot(self):
        import inspect

        from backend_service.storyboard import generators

        source = inspect.getsource(generators.studio_generators)
        self.assertEqual(source.count("batch_turn.job_label(project, shot,"), 2)
        self.assertEqual(source.count("batch_turn.slot_held()"), 2)
        self.assertNotIn("{shot.id} still", source)


class RouteTests(StoryboardRouteCase):
    def _made(self, shots=1):
        pid, data = self.create(shots=shots)
        gens = FakeGenerators(self.src)
        patcher = mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens))
        patcher.start()
        self.addCleanup(patcher.stop)
        started = self.post(f"/projects/{pid}/batches", {"revision": data["project"]["revision"], "what": "both"})
        self.finished(pid, started["batchId"])
        return pid, gens

    def finished(self, pid, bid):
        return self.wait(lambda: (b := self.get(f"/projects/{pid}/batches/{bid}"))["batch"]["state"]
                         in ("done", "failed", "cancelled") and b)

    def project(self, pid):
        return self.get(f"/projects/{pid}")["project"]

    def test_more_clips_from_a_take_through_the_route(self):
        pid, gens = self._made()
        project = self.project(pid)
        shot = project["shots"][0]
        started = self.post(f"/projects/{pid}/batches", {"revision": project["revision"], "what": "more-clips",
                                                        "shotIds": [shot["id"]], "count": 2, "takeId": shot["activeTake"]})
        self.assertEqual(started["batch"]["what"], "more-clips")
        self.assertEqual([(r["variation"], r["fromTake"]) for r in started["batch"]["results"]],
                         [(1, shot["activeTake"]), (2, shot["activeTake"])])
        done = self.finished(pid, started["batchId"])
        self.assertEqual([r["state"] for r in done["batch"]["results"]], ["done", "done"])
        after = self.project(pid)["shots"][0]
        self.assertEqual((len(after["takes"]), after["activeTake"], after["status"]), (3, shot["activeTake"], "done"))

    def test_the_route_refuses_in_plain_sentences_with_a_400(self):
        pid, _ = self._made()
        project = self.project(pid)
        sid, rev = project["shots"][0]["id"], project["revision"]
        for body, text in (
            ({"what": "more-clips", "count": 3}, variations.BAD_COUNT),
            ({"what": "more-stills", "count": 2, "takeId": "t_1", "shotIds": [sid]}, variations.TAKE_NEEDS_CLIPS),
            ({"what": "both", "count": 2}, variations.NOT_A_VARIATION),
            ({"what": "more-clips", "shotIds": [sid], "takeId": "t_nope"}, "Shot 1 has no take 't_nope'."),
        ):
            answer = self.client.post(f"/api/storyboard/projects/{pid}/batches", json={"revision": rev, **body},
                                      headers={"Authorization": "Bearer app-token"})
            self.assertEqual(answer.status_code, 400, answer.text)
            self.assertIn(text, answer.json()["detail"])
            answer = self.client.post(f"/api/storyboard/projects/{pid}/estimate", json=body,
                                      headers={"Authorization": "Bearer app-token"})
            if body["what"] != "both":
                self.assertEqual(answer.status_code, 400, answer.text)
                self.assertIn(text, answer.json()["detail"])
        self.assertEqual(self.project(pid)["revision"], rev)
        self.post(f"/projects/{pid}/batches", {"revision": rev, "what": "more-everything"}, code=422)

    def test_a_run_with_no_size_asked_knows_the_draft_model_for_its_time_left(self):
        pid, data = self.create(shots=1)
        gens = FakeGenerators(self.src)
        image, video, fast = {"id": "img"}, {"id": "vid"}, {"id": "fast"}
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens)), \
                mock.patch("backend_service.routes.storyboard._project_variant",
                           lambda request, kind, model: ((image if kind == "image" else video), None)), \
                mock.patch("backend_service.routes.storyboard._draft_variant", lambda request, project, img: fast), \
                mock.patch("backend_service.storyboard.batch.Batch.use_models") as use_models:
            bid = self.post(f"/projects/{pid}/batches", {"revision": data["project"]["revision"], "what": "more-stills",
                                                        "count": 1})["batchId"]
            self.finished(pid, bid)
        use_models.assert_called_once_with(image, video, fast)

    def test_the_estimate_route_multiplies_by_the_count_and_answers_without_a_model(self):
        pid, _ = self._made()
        sid = self.project(pid)["shots"][0]["id"]
        image = {"id": "img", "name": "Img One", "estimatedGenerationSeconds": 10.0}
        video = {"id": "vid", "name": "Vid One", "estimatedGenerationSeconds": 40.0, "defaultDurationSeconds": 4.0}
        with mock.patch("backend_service.routes.storyboard._project_variant",
                        lambda request, kind, model: ((image if kind == "image" else video), None)):
            one, four = (self.post(f"/projects/{pid}/estimate", {"what": "more-clips", "shotIds": [sid], "count": n})
                         for n in (1, 4))
            self.assertEqual((one["clips"], four["clips"], four["count"]), (1, 4, 4))
            self.assertAlmostEqual(four["seconds"], one["seconds"] * 4, delta=0.25)
            self.assertAlmostEqual(four["diskMb"], one["diskMb"] * 4, delta=0.03)
            self.assertEqual((four["draft"], four["refusal"]), (False, None))
            self.assertIn("passes", four)
            self.assertIn("room", four)
        bare = self.post(f"/projects/{pid}/estimate", {"what": "more-stills", "shotIds": [sid], "count": 2, "draft": True})
        self.assertEqual((bare["stills"], bare["draft"]), (2, True))

    def test_a_resumed_batch_is_wired_under_its_own_id_so_cancel_reaches_its_queue_tickets(self):
        """The makers tag their heavy-queue tickets with the id they were wired with, and Cancel looks the tickets up
        by the batch's id. A resume used to wire them with a new batch's id before taking over the record's, so a
        Cancel of a resumed batch missed its waiting ticket and could not stop its running one."""
        pid, data = self.create(shots=1)
        release, wired = threading.Event(), []

        class Slow(FakeGenerators):
            def make_still(inner, shot, project):  # noqa: N805
                release.wait(5)
                return super().make_still(shot, project)

        gens = Slow(self.src)

        def wiring(request, batch_id, folder):
            wired.append(batch_id)
            return fake_wiring(gens)(request, batch_id, folder)

        with mock.patch("backend_service.storyboard.generators.studio_generators", wiring):
            started = self.post(f"/projects/{pid}/batches", {"revision": data["project"]["revision"],
                                                            "what": "more-stills", "count": 2})
            bid = started["batchId"]
            self.post(f"/projects/{pid}/batches/{bid}/pause")
            release.set()
            self.wait(lambda: self.get(f"/projects/{pid}/batches/{bid}")["batch"]["state"] == "paused")
            resumed = self.post(f"/projects/{pid}/batches/{bid}/resume", {"revision": self.project(pid)["revision"]})
            self.assertEqual(resumed["batchId"], bid)
            done = self.finished(pid, bid)
        self.assertEqual([r["state"] for r in done["batch"]["results"]], ["done", "done"])
        self.assertEqual(wired, [bid, bid])

    def test_remove_takes_and_undo_through_the_ops_route(self):
        pid, _ = self._made()
        project = self.project(pid)
        shot = project["shots"][0]
        started = self.post(f"/projects/{pid}/batches", {"revision": project["revision"], "what": "more-stills", "count": 2})
        self.finished(pid, started["batchId"])
        project = self.project(pid)
        takes = [t["id"] for t in project["shots"][0]["takes"]]
        refused = self.op(pid, project["revision"], "remove_takes", {"shotId": shot["id"], "takeIds": [takes[0]]}, code=400)
        self.assertIn("The film uses that take", refused["detail"])
        data = self.op(pid, project["revision"], "remove_takes", {"shotId": shot["id"], "takeIds": takes[1:]})
        self.assertEqual([t["id"] for t in data["project"]["shots"][0]["takes"]], takes[:1])
        data = self.post(f"/projects/{pid}/undo", {"revision": data["project"]["revision"]})
        self.assertEqual([t["id"] for t in data["project"]["shots"][0]["takes"]], takes)


class ToolTests(unittest.TestCase):
    setUp, _inbox = tool_tests.StoryboardToolTests.setUp, tool_tests.StoryboardToolTests._inbox
    call, project = tool_tests.StoryboardToolTests.call, tool_tests.StoryboardToolTests.project

    def test_generate_takes_count_and_take_id_through_the_same_helper(self):
        info = self.project(shots=1)
        pid = info["projectId"]
        gens = FakeGenerators(self.src)
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(gens)):
            job = self.call("storyboard_generate", {"project_id": pid, "revision": info["revision"], "what": "both"})
            self.assertEqual(self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})["state"], "done")
            project = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]
            shot = project["shots"][0]
            text = self.call("storyboard_generate", {"project_id": pid, "revision": project["revision"],
                                                     "what": "more-clips", "count": 3}, error=True)
            self.assertIn(variations.BAD_COUNT, text)
            text = self.call("storyboard_generate", {"project_id": pid, "revision": project["revision"],
                                                     "what": "clip", "count": 2}, error=True)
            self.assertIn(variations.NOT_A_VARIATION, text)
            with mock.patch("backend_service.routes.storyboard.start_batch", wraps=routes.start_batch) as helper:
                job = self.call("storyboard_generate", {"project_id": pid, "revision": project["revision"],
                                                        "what": "more-clips", "count": 2, "shot_ids": [shot["id"]],
                                                        "take_id": shot["activeTake"]})
                self.assertEqual(helper.call_args.args[3:], ("more-clips", [shot["id"]], False, None, 2, shot["activeTake"]))
            done = self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 10})
            self.assertEqual(done["state"], "done", done)
            after = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"][0]
            self.assertEqual((len(after["takes"]), after["activeTake"]), (3, shot["activeTake"]))
            # The lead picks with the existing verb; nothing else about its tools changed.
            schema = next(t for t in self.client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                                                      headers=self.headers).json()["result"]["tools"]
                          if t["name"] == "storyboard_generate")["inputSchema"]["properties"]
            self.assertEqual(schema["what"]["enum"][-2:], ["more-stills", "more-clips"])
            self.assertEqual(set(schema) >= {"count", "take_id"}, True)
