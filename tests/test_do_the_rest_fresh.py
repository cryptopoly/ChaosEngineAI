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
from backend_service.keep_going.rest import RestAdapter
from backend_service.lead.guard import LEAD_PROJECT, LeadGuard
from backend_service.storyboard.quality import half_size
from tests.storyboard_fixtures import png
from tests.test_lead_start_fresh import DRAFT, FreshCase
from tests.test_storyboard_variations import Makers

SMALL = {"width": 1280, "height": 720}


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
        self.addCleanup(rest._CLIPS_STARTED.clear)  # noqa: SLF001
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
        return [half_size(p, s.active(), "clip") for s in p.shots]

    def assert_untouched(self, p, before):
        self.assertEqual((self.starts, self.takes(p), self.stale(p), {s.status for s in p.shots}),
                         ([], before, [], {"done"}))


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


if __name__ == "__main__":
    unittest.main()
