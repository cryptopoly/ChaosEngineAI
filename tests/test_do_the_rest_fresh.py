"""D0303: what Do the rest makes or fills in by itself never makes a finished shot stale, and it never puts a draft in
the place of a finished full-size clip.

Real batches make the takes (fake makers, no model runs); the run is driven move by move as its controller does.
"""

from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.keep_going import rest
from backend_service.keep_going.project_state import film_state
from backend_service.keep_going.rest import RestAdapter
from backend_service.lead.guard import LEAD_PROJECT, LeadGuard
from backend_service.storyboard import deps, guide, quality
from backend_service.storyboard.batch import Batch
from backend_service.storyboard.models import BatchRecord, BatchResult
from backend_service.storyboard.quality import half_size
from backend_service.storyboard.timeline import compute_timeline
from tests.storyboard_fixtures import png
from tests.test_lead_start_fresh import DRAFT, FreshCase
from tests.test_storyboard_variations import Makers

SMALL = {"width": 1280, "height": 720}
LARGE = {"width": 1920, "height": 1080}
NEWER_NOTES = ("stillFrom", "stillPicked", "stillUnsure", "film", "imageModel", "videoModel")  # not in a film saved before


class RunCase(FreshCase):
    def setUp(self):
        super().setUp()
        self.starts: list[tuple[str, list[int], bool]] = []  # what the run started: kind, shot numbers, draft
        for target, value in ((rest, "_cached_sound_model"), (rest, "_cached_no_speech")):
            found = (lambda project: (None, "No sound model is installed.")) if value.endswith("model") else (lambda: "No voice is ready.")
            patcher = mock.patch.object(target, value, found)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch("backend_service.routes.storyboard.start_batch", self.start_batch)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch("backend_service.mcp_bridge.storyboard_tools._store", lambda: self.store)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(rest._BATCHES_STARTED.clear)  # noqa: SLF001
        self.adapt = RestAdapter(jobs=lambda pid: [], starter=self.make_candidate, can_make=lambda: "none here",
                                 store=self.store)

    def make_candidate(self, _req, project, ref_id):
        path = png(self.src / f"c-{time.time_ns()}.png", (20, 40, 60))
        self.op(self.store.load(project.id), "add_own_candidate", refId=ref_id, source=str(path))

    def start_batch(self, _request, pid, revision, what, shot_ids, force, draft=None, count=None, take_id=None):
        p = self.store.load(pid)
        numbers = {s.id: n for n, s in enumerate(p.shots, start=1)}
        self.starts.append((what, sorted(numbers[i] for i in shot_ids), bool(draft)))
        return self.run_batch(p, Makers(self.src), what, shot_ids=shot_ids, draft=draft,
                              draft_sizes=DRAFT if draft else None)[0]

    def film_of(self, shots=3, **kwargs):
        """A finished film: its style skipped, no music asked for, every shot with its picture and its clip."""
        p = self.op(self.new(shots=shots), "set_flow", styleSkipped=True)
        p = self.op(p, "edit_project", defaults={"musicModel": "none"})
        return self.run_batch(p, Makers(self.src), "both", **kwargs)[1]

    def run_on(self, p, moves=20):
        """The app's own moves until the run stops or asks its writer; what it asked or said last."""
        for _ in range(moves):
            view = self.adapt.read(goal="", project_id=p.id, since=time.time() + 60)
            if view.act is None:
                return self.store.load(p.id), view
            view.act(SimpleNamespace())
        self.fail("the run does not end")

    def takes(self, p):
        return [s.activeTake for s in p.shots]

    def sizes(self, p):
        return [half_size(p, s, s.active(), "clip") for s in p.shots]

    def assert_untouched(self, p, before):
        self.assertEqual((self.starts, self.takes(p), self.stale(p), {s.status for s in p.shots}),
                         ([], before, [], {"done"}))

    def on(self, p):
        """The run to its end: the app makes the pictures and the clips itself, and no writer is asked for anything."""
        self.assertFalse([s["id"] for s in rest.plan(p, film_state(p, self.folder(p)))["steps"] if s.get("writes")])
        p, view = self.run_on(p)
        self.assertEqual(view.before_nudge, (rest.COMPLETE, None), view.next_step)
        return p

    def older(self, p, change=lambda q: None, **settings):
        """The film's takes as they were saved before a picture was noted, with ``change`` made then too."""
        def strip(q, _folder):
            for shot in q.shots:
                take = shot.active()
                take.settings = {**{k: v for k, v in take.settings.items() if k not in NEWER_NOTES}, **settings}
            change(q)

        return self.store.mutate(p.id, None, strip, "test", reversible=False)

    def changed(self, p, index=1, **fields):
        return self.op(p, "edit_shot", shotId=p.shots[index].id, **fields)

    def unsure(self, p):
        """The shots whose row says that the picture may not match the words."""
        listed = guide.build(p, compute_timeline(p), self.folder(p))["unsurePictures"]
        return [n for n, s in enumerate(p.shots, start=1) if s.id in listed]


class FillsInTests(RunCase):
    def test_a_cast_picture_the_run_makes_leaves_the_finished_shots(self):
        p = self.film_of()
        p = self.op(p, "add_reference", kind="character", name="Mara", description="a keeper", inEveryShot=True)
        p = self.run_batch(p, Makers(self.src), "both", force=True, shot_ids=[s.id for s in p.shots])[1]
        self.assertEqual(self.stale(p), [])
        before = self.takes(p)
        p, view = self.run_on(p)
        self.assertTrue(p.references.characters[0].has_picture())
        self.assertEqual(view.before_nudge, (rest.COMPLETE, None))
        self.assert_untouched(p, before)
        p = self.store.undo(p.id, p.revision)  # the pick is one Undo, and the shots are what they were
        self.assertFalse(p.references.characters[0].has_picture())
        self.assertEqual(self.stale(p), [])
        p = self.store.redo(p.id, p.revision)
        self.assertEqual(self.stale(p), [])

    def test_the_persons_own_pick_is_still_a_change(self):
        p = self.film_of()
        p = self.op(p, "add_reference", kind="character", name="Mara", description="a keeper", inEveryShot=True)
        self.assertEqual(self.stale(p), [1, 2, 3])
        p = self.run_batch(p, Makers(self.src), "both", force=True, shot_ids=[s.id for s in p.shots])[1]
        self.make_candidate(None, p, p.references.characters[0].id)
        p = self.store.load(p.id)
        ref = p.references.characters[0]
        self.assertEqual(self.stale(p), [])
        self.assertEqual(self.stale(self.op(p, "pick_candidate", refId=ref.id, candidateId=ref.candidates[0].id)), [1, 2, 3])

    def test_a_cast_the_writer_makes_up_leaves_the_finished_shots(self):
        p = self.film_of()
        self.adapt._can_write = lambda: True  # noqa: SLF001
        self.adapt._writer = lambda *_a: [{"name": "Mara", "description": "a keeper", "inEveryShot": True}]  # noqa: SLF001
        self.addCleanup(rest._CAST_ASKED.discard, p.id)  # noqa: SLF001
        before = self.takes(p)
        p, _view = self.run_on(p)
        self.assertEqual([r.name for r in p.references.characters], ["Mara"])
        self.assert_untouched(p, before)

    def test_the_words_the_lead_writes_for_a_character_leave_the_finished_shots(self):
        """A character with a name only: the lead describes them, in a tool call of the run."""
        p = self.film_of()
        p = self.op(p, "add_reference", kind="character", name="Mara", inEveryShot=True)
        p = self.run_batch(p, Makers(self.src), "both", force=True, shot_ids=[s.id for s in p.shots])[1]
        ref = p.references.characters[0]

        def lead(step, q, op, **args):
            guard = LeadGuard(p.id, rest_step=lambda: step)
            self.assertIsNone(guard.check("storyboard_project", {"action": "edit_ref", "project_id": p.id}))
            token = LEAD_PROJECT.set(p.id)
            try:
                return self.op(q, op, **args)
            finally:
                LEAD_PROJECT.reset(token)

        p = lead("cast", p, "edit_reference", refId=ref.id, description="a keeper in a yellow coat")
        self.assertEqual(self.stale(p), [])
        q = lead(None, p, "edit_reference", refId=ref.id, description="a keeper in red")  # asked for in the chat
        self.assertEqual(self.stale(q), [1, 2, 3])

    def test_the_shot_list_checks_are_fixed_only_where_nothing_is_made(self):
        """Three made shots of one length and two new ones: only the new ones get other lengths."""
        p = self.film_of()
        for n in (4, 5):
            p = self.op(p, "add_shot", title=f"Shot {n}", stillPrompt=f"another place {n}", seconds=p.shots[0].seconds)
        before = [(s.seconds, s.stillPrompt, s.activeTake) for s in p.shots[:3]]
        self.assertTrue(rest.checks_to_fix(p, None))
        rest.fix_checks(None, self.store, p.id, None)
        self.addCleanup(rest._CHECKS_FIXED.discard, p.id)  # noqa: SLF001
        p = self.store.load(p.id)
        self.assertEqual([(s.seconds, s.stillPrompt, s.activeTake) for s in p.shots[:3]], before)
        self.assertEqual(self.stale(p), [])
        self.assertNotEqual(p.shots[3].seconds, p.shots[0].seconds)

    def test_a_finished_film_that_is_not_its_length_or_has_a_shot_with_no_words_is_left(self):
        p = self.film_of()
        p = self.op(p, "set_plan", filmSeconds=60)
        before = self.takes(p)
        p, view = self.run_on(p)
        self.assertEqual(view.before_nudge, (rest.COMPLETE, None), view.next_step)
        self.assert_untouched(p, before)

    def test_with_a_shot_left_to_write_only_that_one_is_asked_for(self):
        p = self.film_of(2)

        def blank(q, _folder):
            q.shots[0].stillPrompt = ""
        p = self.store.mutate(p.id, None, blank, "test", reversible=False)
        p = self.run_batch(p, Makers(self.src), "both", force=True, shot_ids=[p.shots[0].id])[1]
        p = self.op(p, "add_shot", title="New", stillPrompt="")
        _p, view = self.run_on(p)
        self.assertIn("shot 3", view.next_step)
        self.assertNotIn(p.shots[0].id, view.next_step)

    def test_the_lead_may_not_write_a_finished_shot_again_in_the_run(self):
        p = self.film_of(2)
        p = self.op(p, "add_shot", title="New", stillPrompt="")
        made, new = p.shots[0].id, p.shots[2].id
        with mock.patch("backend_service.storyboard.store.default_store", return_value=self.store):
            check = lambda step, sid, **fields: LeadGuard(p.id, rest_step=lambda: step).check(  # noqa: E731
                "storyboard_shot", {"action": "edit", "project_id": p.id, "shot_id": sid, "fields": fields})
            self.assertIn("shot 1 is made", check("shots", made, seconds=3).text)
            self.assertIn("shot 1 is made", check("shots", made, stillPrompt="another").text)
            self.assertIsNone(check("shots", new, stillPrompt="another"))
            self.assertIsNone(check("shots", made, title="A better name"))
            self.assertIsNone(check(None, made, stillPrompt="another"))  # no run: the owner asked for it
            stale = self.op(self.store.load(p.id), "edit_shot", shotId=made, stillPrompt="changed by the owner")
            self.assertEqual(self.stale(stale), [1])
            self.assertIsNone(check("shots", made, stillPrompt="another"))


class FullSizeTests(RunCase):
    """``clipSize`` starts as draft, so a full-size clip made on the row must not come back as a draft."""

    def test_a_full_size_clip_to_make_again_is_made_at_full_size(self):
        p = self.film_of()
        self.assertEqual((self.sizes(p), {s.clipSize for s in p.shots}), (["full"] * 3, {"draft"}))
        p = self.op(p, "edit_shot", shotId=p.shots[1].id, motionPrompt="she turns around")
        p, _view = self.run_on(p)
        self.assertEqual((self.starts, self.sizes(p), self.stale(p)), ([("clip", [2], False)], ["full"] * 3, []))

    def test_a_draft_and_a_first_clip_keep_the_size_of_their_row(self):
        p = self.film_of(2, draft=True, draft_sizes=DRAFT)
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, motionPrompt="she turns around")
        p, _view = self.run_on(p)
        self.assertEqual((self.starts, self.sizes(p)), ([("clip", [1], True)], ["draft"] * 2))

    def test_both_sizes_in_one_go(self):
        p = self.film_of(1)
        p = self.op(p, "add_shot", title="New", stillPrompt="a new place")
        p = self.run_batch(p, Makers(self.src), "still", shot_ids=[p.shots[1].id])[1]
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, motionPrompt="she turns around")
        p, _view = self.run_on(p)
        self.assertEqual((self.starts, self.sizes(p)), ([("clip", [2], True), ("clip", [1], False)], ["full", "draft"]))

    def test_a_lost_full_size_clip_is_made_at_full_size(self):
        p = self.film_of(2)
        (self.folder(p) / p.shots[0].active().clip).unlink()
        p = self.store.load(p.id)
        self.assertEqual(p.shots[0].status, "missing")
        p, _view = self.run_on(p)
        self.assertEqual((self.starts, self.sizes(p)), ([("clip", [1], False)], ["full"] * 2))


class FilmSizeTests(RunCase):
    """QA 2 A: a film raised from 720p to 1080p. Its finished clips count, and none is replaced by a smaller one."""

    def resized(self, p, **size):
        return self.op(p, "edit_project", defaults=size)

    def smaller(self, p):
        return [(c["width"], c["height"]) for c in quality.quality(p)["smallerClips"]]

    def test_another_size_of_the_same_shape_makes_nothing_again(self):
        for size in (LARGE, {"width": 854, "height": 480}):
            p, self.starts = self.film_of(2), []
            before = self.takes(p)
            p = self.resized(p, **size)
            p, view = self.run_on(p)
            self.assertEqual(view.before_nudge, (rest.COMPLETE, None))
            self.assert_untouched(p, before)
            self.assertEqual(self.smaller(p), [(1280, 720)] * 2 if size == LARGE else [])
            self.assertEqual(self.smaller(self.resized(p, **SMALL)), [])

    def test_a_film_raised_before_the_update(self):
        p = self.film_of(2)
        def raised(q, _folder):
            for shot in q.shots:
                shot.active().settings = {k: v for k, v in shot.active().settings.items() if k not in NEWER_NOTES}
            q.defaults = q.defaults.model_copy(update={**LARGE, "resolution": "1080p"})
        p = self.store.mutate(p.id, None, raised, "test", reversible=False)
        before = self.takes(p)
        self.assertEqual(self.smaller(p), [(1280, 720)] * 2)
        p, _view = self.run_on(p)
        self.assert_untouched(p, before)

    def test_a_size_of_the_persons_own_is_noted_too(self):
        p = self.resized(self.op(self.new(shots=1), "set_flow", styleSkipped=True), width=1000, height=562)
        p = self.run_batch(self.resized(p, musicModel="none"), Makers(self.src), "both")[1]
        def strip(q, _folder):
            q.shots[0].active().settings = {k: v for k, v in q.shots[0].active().settings.items() if k not in NEWER_NOTES}
        p = self.resized(self.store.mutate(p.id, None, strip, "test", reversible=False), **LARGE)
        self.assertEqual((self.stale(p), self.smaller(p)), ([], [(1000, 562)]))

    def test_what_changed_in_a_raised_film_is_made_at_full_size(self):
        """1280 x 720 is nearer the 1080p film's draft than its size, but the draft is smaller than the clip there is."""
        p = self.resized(self.film_of(2), **LARGE)
        self.assertEqual(self.sizes(p), ["full"] * 2)
        p = self.op(p, "edit_shot", shotId=p.shots[1].id, motionPrompt="she turns around")
        p, _view = self.run_on(p)
        self.assertEqual((self.starts, self.stale(p)), ([("clip", [2], False)], []))
        self.assertEqual(self.smaller(p), [(1280, 720)])  # the other one

    def test_another_shape_or_rate_is_still_a_change(self):
        p = self.film_of(2)
        for change in ({"exportPreset": "9:16"}, {"fps": 30}):
            self.assertEqual(self.stale(self.op(self.store.load(p.id), "edit_project", defaults=change)), [1, 2])
            p = self.store.load(p.id)
            p = self.store.undo(p.id, p.revision)
            self.assertEqual(self.stale(p), [])

    def test_a_draft_goes_on_as_a_draft(self):
        p = self.resized(self.film_of(1, draft=True, draft_sizes=DRAFT), **LARGE)
        self.assertEqual((self.stale(p), self.smaller(p)), ([], []))  # Export's line for drafts names it
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, motionPrompt="she turns around")
        self.run_on(p)
        self.assertEqual(self.starts, [("clip", [1], True)])

    def test_the_models_the_run_names_do_not_hide_the_size(self):
        p = self.press_start(self.resized(self.film_of(2), **LARGE))
        self.assertEqual((self.stale(p), self.smaller(p)), ([], [(1280, 720)] * 2))


class PictureFirstTests(RunCase):
    """A shot whose picture would be another one now gets its picture first and then the clip made from it."""

    def test_new_words_for_the_picture(self):
        p = self.film_of()
        before = [s.active() for s in p.shots]
        p = self.changed(p, stillPrompt="a lighthouse in the snow")
        self.assertEqual(self.left(p)[0], [2])  # the lead's own run makes the picture first too
        p = self.on(p)
        self.assertEqual(self.starts, [("still", [2], False), ("clip", [2], False)])
        take = p.shots[1].active()
        self.assertNotEqual(take.hashes["still"], before[1].hashes["still"])
        self.assertEqual(take.settings["clipStill"], take.hashes["still"])
        self.assertEqual((self.stale(p), self.sizes(p)), ([], ["full"] * 3))
        self.assertEqual([p.shots[n].activeTake for n in (0, 2)], [before[n].id for n in (0, 2)])

    def test_another_picture_model(self):
        p = self.film_of(2)
        p = self.op(p, "edit_project", defaults={"imageModel": "org/another"})
        self.assertEqual(self.stale(p), [1, 2])
        p = self.on(p)
        self.assertEqual(self.starts, [("still", [1, 2], False), ("clip", [1, 2], False)])
        self.assertEqual(self.stale(p), [])

    def test_new_words_for_the_movement_another_length_or_video_model_keep_the_picture(self):
        for change in ({"motionPrompt": "she turns around"}, {"seconds": 5.5}, None):
            p, self.starts = self.film_of(2), []
            stills = [s.active().hashes["still"] for s in p.shots]
            if change is None:
                p = self.op(p, "edit_project", defaults={"videoModel": "org/another"})
            else:
                p = self.changed(p, 1, **change)
            p = self.on(p)
            self.assertEqual({what for what, _ids, _draft in self.starts}, {"clip"}, change)
            self.assertEqual([s.active().hashes["still"] for s in p.shots], stills)

    def test_a_clip_made_again_does_not_forget_what_its_picture_came_from(self):
        p = self.changed(self.film_of(2), motionPrompt="she turns around")
        p = self.on(p)
        p = self.changed(p, motionPrompt="she sits down")
        self.starts = []
        p = self.on(p)
        self.assertEqual(self.starts, [("clip", [2], False)])
        p, self.starts = self.changed(p, stillPrompt="a lighthouse in the snow"), []
        self.on(p)
        self.assertEqual(self.starts, [("still", [2], False), ("clip", [2], False)])

    def test_a_picture_with_no_clip_yet_whose_words_changed(self):
        p = self.op(self.new(shots=2), "set_flow", styleSkipped=True)
        p = self.op(p, "edit_project", defaults={"musicModel": "none"})
        p = self.run_batch(p, Makers(self.src), "still")[1]
        p = self.changed(p, 0, stillPrompt="a lighthouse in the snow")
        p = self.on(p)
        self.assertEqual(self.starts, [("still", [1], False), ("clip", [1, 2], True)])
        self.assertEqual(self.stale(p), [])

    def test_a_clip_left_of_a_stopped_run_waits_for_the_new_picture(self):
        p = self.op(self.new(shots=2), "set_flow", styleSkipped=True)
        p = self.op(p, "edit_project", defaults={"musicModel": "none"})
        p = self.run_batch(p, Makers(self.src), "still")[1]

        def paused(q, _folder):
            q.batches.append(BatchRecord(id="b_left", what="clip", state="paused", createdAt=time.time(), results=[
                BatchResult(shotId=s.id, kind="clip", state="queued") for s in q.shots]))

        p = self.store.mutate(p.id, None, paused, "test", reversible=False)
        p = self.changed(p, 0, stillPrompt="a lighthouse in the snow")
        gens = Makers(self.src)

        def resume(_request, pid, batch_id, revision):
            batch = Batch(self.store, pid, "clip", gens.make_still, gens.make_clip)
            batch.resume(batch_id, revision)
            batch.run()
            return batch

        with mock.patch("backend_service.routes.storyboard_long.resume_batch", resume):
            p = self.on(p)
        self.assertEqual([(r.state, bool(r.error)) for r in p.batches[1].results], [("skipped", True), ("done", False)])
        self.assertEqual(self.starts, [("still", [1], False), ("clip", [1], True)])
        self.assertEqual(self.stale(p), [])

    def test_the_dialog_hears_which_shots_and_sizes_are_made_again(self):
        def steps(p):
            read = {s["id"]: s for s in rest.plan(p, film_state(p, self.folder(p)))["steps"]}
            return read["pictures"].get("shotIds"), read["clips"].get("draftIds"), read["clips"].get("fullIds")

        p = self.film_of()
        a, b, c = (s.id for s in p.shots)
        self.assertEqual(steps(p), ([], [], []))
        p = self.changed(self.changed(p, stillPrompt="a lighthouse in the snow"), 2, motionPrompt="she turns around")
        self.assertEqual(steps(p), ([b], [], [b, c]))
        p = self.op(p, "lock", shotId=b, locked=True)
        self.assertEqual(steps(p), ([], [], [c]))
        p = self.op(self.op(p, "lock", shotId=b, locked=False), "add_shot", title="New", stillPrompt="a new place")
        self.assertEqual(steps(p), ([b, p.shots[3].id], [p.shots[3].id], [b, c]))

    def test_a_locked_shot_and_a_picture_of_the_persons_own_are_left(self):
        p = self.changed(self.film_of(2), stillPrompt="a lighthouse in the snow")
        locked = self.op(p, "lock", shotId=p.shots[1].id, locked=True)
        self.assertEqual(rest._pictures_left(locked), [])  # noqa: SLF001
        p = self.film_of(2)
        p = self.op(p, "import_take", shotId=p.shots[1].id, still=str(png(self.src / "own.png")))
        p = self.on(p)
        own = p.shots[1].active().hashes["still"]
        p, self.starts = self.changed(p, stillPrompt="a lighthouse in the snow"), []
        p = self.on(p)
        self.assertEqual((self.starts, p.shots[1].active().hashes["still"]), ([("clip", [2], False)], own))

    def test_what_the_run_fills_in_does_not_put_a_picture_behind(self):
        """A character the run gives a picture, then new words for the movement: the clip alone is made again."""
        p = self.film_of(2)
        p = self.op(p, "add_reference", kind="character", name="Mara", description="a keeper", inEveryShot=True)
        p = self.run_batch(p, Makers(self.src), "both", force=True, shot_ids=[s.id for s in p.shots])[1]
        p = self.press_start(self.run_on(p)[0])
        self.assertTrue(p.references.characters[0].has_picture())
        p, self.starts = self.changed(p, motionPrompt="she turns around"), []
        p = self.on(p)
        self.assertEqual(self.starts, [("clip", [2], False)])

    def test_an_older_take_is_noted_before_its_first_change(self):
        """Saved before pictures were noted and fresh: a new movement keeps the picture, new words make another."""
        p = self.older(self.film_of(2))
        self.assertEqual((self.stale(p), self.left(p)), ([], ([], [])))
        still = p.shots[1].active().hashes["still"]
        p = self.on(self.changed(p, motionPrompt="she turns around"))
        self.assertEqual((self.starts, p.shots[1].active().hashes["still"]), ([("clip", [2], False)], still))
        for words, first in (("snow", False), ("rain", True)):  # after the movement, and as the first change
            p, self.starts = self.older(p) if first else p, []
            p = self.on(self.changed(p, stillPrompt=f"a lighthouse in the {words}"))
            self.assertEqual(self.starts, [("still", [2], False), ("clip", [2], False)])

    def test_an_older_take_that_is_stale_already_keeps_its_picture(self):
        """Nobody knows what changed, so the picture the person has is not replaced: only the clip is made."""
        for field in ("motionPrompt", "stillPrompt"):
            p, self.starts = self.older(self.film_of(2), lambda q, f=field: setattr(q.shots[1], f, "something else")), []
            still = p.shots[1].active().hashes["still"]
            self.assertEqual((self.stale(p), self.left(p)), ([2], ([], [2])))
            p = self.on(p)
            self.assertEqual((self.starts, p.shots[1].active().hashes["still"]), ([("clip", [2], False)], still), field)

    def test_a_change_made_now_is_seen_whatever_was_changed_before_the_update(self):
        """QA 2 B: the shot was stale already, so nothing was noted, and the new words were never drawn."""
        for before in ("motionPrompt", "stillPrompt"):
            for change in ({"stillPrompt": "a lighthouse in the snow"}, {"imageModel": "org/another"}):
                p = self.older(self.film_of(2), lambda q, f=before: setattr(q.shots[1], f, "something else"),
                               stillModel="Maker still", clipModel="Maker clip")
                self.starts = []
                p = self.changed(p, **change) if "stillPrompt" in change else self.op(p, "edit_project", defaults=change)
                numbers = [2] if "stillPrompt" in change else [1, 2]
                self.assertEqual(self.left(p)[0], numbers, (before, change))
                p = self.on(p)
                self.assertEqual(self.starts, [("still", numbers, False), ("clip", numbers, False)], (before, change))
                self.assertEqual((self.stale(p), self.unsure(p)), ([], []))

    def test_a_picture_nobody_can_vouch_for_is_said_until_the_person_decides(self):
        """QA 2 C: changed before the update, its picture stays, and the screen says that it may not match."""
        old = self.older(self.film_of(3), lambda q: setattr(q.shots[1], "stillPrompt", "something else"))
        self.assertEqual(self.unsure(old), [2])  # read before anything is saved
        p = self.on(old)
        self.assertEqual((self.starts, self.stale(p), self.unsure(p)), ([("clip", [2], False)], [], [2]))
        kept = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=p.shots[1].activeTake)  # Keep this picture
        self.assertEqual((self.unsure(kept), self.stale(kept), self.left(kept)), ([], [], ([], [])))
        self.assertEqual(self.left(self.changed(kept, stillPrompt="and another"))[0], [2])
        kept = self.store.load(p.id)
        made = self.run_batch(kept, Makers(self.src), "still", shot_ids=[kept.shots[1].id])[1]
        self.assertEqual(self.unsure(made), [])

    def test_a_picture_that_is_known_to_match_is_not_said(self):
        self.assertEqual(self.unsure(self.older(self.film_of(2))), [])
        video = lambda q: setattr(q, "defaults", q.defaults.model_copy(update={"videoModel": "org/another"}))  # noqa: E731
        p = self.older(self.film_of(2), video)
        self.assertEqual((self.stale(p), self.unsure(p)), ([1, 2], []))
        p = self.on(self.changed(p, title="Another name"))
        self.assertEqual(self.unsure(p), [])
        image = lambda q: setattr(q, "defaults", q.defaults.model_copy(update={"imageModel": "org/another"}))  # noqa: E731
        self.assertEqual(self.unsure(self.older(self.film_of(2), image)), [1, 2])

    def test_a_picture_picked_again_after_the_change_is_right(self):
        """QA 2 D: new words, a new picture, then the first one picked again: the run made a third."""
        p = self.film_of(2)
        first = p.shots[1].active()
        p = self.changed(p, stillPrompt="a lighthouse in the snow")
        p = self.run_batch(p, Makers(self.src), "still", shot_ids=[p.shots[1].id])[1]
        self.assertNotEqual(p.shots[1].activeTake, first.id)
        p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=first.id)
        self.assertEqual(self.left(p)[0], [])
        p = self.on(p)
        self.assertNotIn("still", [what for what, _ids, _draft in self.starts])
        self.assertEqual(p.shots[1].active().hashes["still"], first.hashes["still"])
        for change, what in (({"motionPrompt": "she sits down"}, ["clip"]), ({"stillPrompt": "in the rain"}, ["still", "clip"])):
            self.starts = []
            p = self.on(self.changed(p, **change))
            self.assertEqual([w for w, _ids, _draft in self.starts], what)

    def test_a_pick_the_run_makes_says_nothing(self):
        p = self.changed(self.film_of(2), stillPrompt="a lighthouse in the snow")
        with deps.app_fills_in():
            p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=p.shots[1].activeTake)
        self.assertEqual(self.left(p)[0], [2])

    def test_undo_is_a_first_change_too(self):
        p = self.film_of(2)
        p = self.changed(p, stillPrompt="a lighthouse in the snow")
        p = self.older(self.run_batch(p, Makers(self.src), "both", shot_ids=[p.shots[1].id])[1])
        p = self.store.undo(p.id, p.revision)  # the words of before, under the picture of the snow
        self.assertEqual((self.stale(p), self.left(p)[0]), ([2], [2]))

    def test_a_picture_whose_model_nobody_knows_is_made_again_when_the_person_names_one(self):
        """An older take recorded only the model used last, its clip's. The model the run names itself changes nothing."""
        p = self.older(self.film_of(2), stillModel=None, clipModel=None, model="Clips")
        self.assertEqual((self.left(self.press_start(p)), self.unsure(p)), (([], []), []))
        p = self.op(self.store.load(p.id), "edit_project", defaults={"imageModel": "org/another"})
        self.assertEqual(self.stale(p), [1, 2])
        p = self.on(p)
        self.assertEqual(self.starts, [("still", [1, 2], False), ("clip", [1, 2], False)])

    def test_the_note_is_no_change_of_the_persons(self):
        p = self.older(self.film_of(2))
        p = self.changed(p, title="Another name")
        entry = self.store._history_entry(self.folder(p), p.revision)  # noqa: SLF001
        self.assertEqual(list(entry["before"]["shots"]["items"]), [p.shots[1].id])  # not every shot that got its note
        self.assertIn("stillFrom", p.shots[0].active().settings)

    def test_a_picture_that_cannot_be_made_stops_the_run_once(self):
        p = self.changed(self.film_of(2), stillPrompt="a lighthouse in the snow")
        with mock.patch.object(Makers, "make_still", side_effect=RuntimeError("no room")):
            p, view = self.run_on(p)
        self.assertEqual(view.before_nudge, (rest.FAILED, "Some pictures could not be made. Check them on the Pictures step."))
        self.assertEqual([what for what, _ids, _draft in self.starts], ["still"])  # and no clip of the old picture
        self.assertEqual(self.on(p).shots[1].status, "done")

    def test_a_locked_shot_with_no_picture_is_said(self):
        p = self.op(self.film_of(1), "add_shot", title="New", stillPrompt="a new place")
        p = self.op(p, "lock", shotId=p.shots[1].id, locked=True)
        view = self.adapt.read(goal="", project_id=p.id, since=time.time() + 60)
        with self.assertRaisesRegex(ValueError, "locked"):
            view.act(SimpleNamespace())
        self.assertEqual(self.starts, [])


class WriterTests(RunCase):
    """A chat model is asked for only when words have to be written."""

    def writes(self, p, can_write=None):
        return [s["id"] for s in rest.plan(p, film_state(p, self.folder(p)), can_write=can_write)["steps"] if s.get("writes")]

    def test_pictures_from_words_that_are_there_need_no_writer(self):
        p = self.op(self.new(shots=2), "set_flow", styleSkipped=True, castSkipped=True)
        p = self.op(p, "edit_project", defaults={"musicModel": "none"})
        self.assertEqual(self.writes(p), [])
        self.assertTrue(self.adapt.renders_next(p.id))
        p, view = self.run_on(p)
        self.assertEqual((self.starts, view.before_nudge), ([("still", [1, 2], False), ("clip", [1, 2], True)], (rest.COMPLETE, None)))

    def test_words_to_write_need_one(self):
        p = self.new(shots=1)
        self.assertEqual(self.writes(p), ["style"])  # a look nobody described
        p = self.op(p, "add_reference", kind="style", name="Look", description="fog")
        self.assertEqual(self.writes(p), [])
        p = self.op(p, "add_reference", kind="character", name="Mara")
        self.assertEqual(self.writes(p), ["cast"])
        p = self.op(p, "edit_reference", refId=p.references.characters[0].id, description="a keeper")
        self.assertEqual(self.writes(p), [])
        self.assertEqual(self.writes(self.op(p, "add_shot", title="", stillPrompt="")), ["shots"])
        self.assertEqual(self.writes(self.new()), ["style", "shots"])
        self.assertEqual(self.writes(self.new(), lambda: True), ["style", "cast", "shots"])

    def test_a_risky_shot_waits_for_the_writer_that_is_out(self):
        """The shot list checks write such a shot again before its picture: the run does not go on without the writer."""
        p = self.op(self.new(shots=1), "set_flow", styleSkipped=True, castSkipped=True)
        self.assertTrue(self.adapt.renders_next(p.id))
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, stillPrompt="Two men in a fist fight, punching each other")
        self.assertFalse(self.adapt.renders_next(p.id))


if __name__ == "__main__":
    unittest.main()
