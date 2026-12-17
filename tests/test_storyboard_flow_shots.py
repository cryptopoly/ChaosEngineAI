"""The Shots step (WP4): the planner names the cast instead of describing it, sets each shot's cast from the names it
uses, fits a proposal to the asked length within the shot cap, leaves out shots written as the title or end card the
brief asks for, and Rewrite asks for the same moment written again; the plan status gives the shot cap; and the step's
edits (Suggest shots, Extend, who is in a shot, Spread over the shots) are each one Undo."""

import json
from unittest import mock

from backend_service.storyboard import planner
from tests.storyboard_fixtures import StoreCase
from tests.test_storyboard_plan import FakeRuntime, fake_state
from tests.test_storyboard_routes import StoryboardRouteCase


def _shots(n, seconds, **extra):
    return [{"title": f"Shot {i}", "stillPrompt": f"picture {i}", "motionPrompt": "slow push in", "seconds": seconds, **extra}
            for i in range(n)]


class CastNamesTests(StoreCase):
    def cast(self):
        p = self.new()
        p = self.op(p, "add_reference", kind="character", name="Elara", description="a silver-haired elf puppet")
        p = self.op(p, "add_reference", kind="character", name="The Shadow Beasts")
        return p

    def test_the_model_is_told_to_name_the_cast_and_not_describe_it(self):
        self.assertIn("call them by their name", planner.SYSTEM)
        self.assertIn("do not describe their face, hair, body or clothes", planner.SYSTEM)
        self.assertNotIn("Describe each character in the same words", planner.SYSTEM)
        lines = planner.context(self.cast())
        self.assertIn("Character: Elara: a silver-haired elf puppet", lines)
        # A cast member with no words and no picture is the one the model describes.
        self.assertIn("Character: The Shadow Beasts (no look yet)", lines)

    def test_a_shot_that_names_a_character_has_them_in_it(self):
        p = self.cast()
        elara, beasts = (r.id for r in p.references.characters)
        named, unknown = planner.cast_fields(p, {"stillPrompt": "Elara runs; the shadow beasts close in.", "characters": []})
        self.assertEqual((named["referenceImages"], unknown), ([elara, beasts], []))
        listed, unknown = planner.cast_fields(p, {"stillPrompt": "A gate opens.", "characters": ["Elara", "Bob"]})
        self.assertEqual((listed["referenceImages"], unknown), ([elara], ["Bob"]))
        # No list and no name in the words: the shot's cast is not touched.
        self.assertEqual(planner.cast_fields(p, {"stillPrompt": "An empty hall."}), ({}, []))
        # A name inside another word is not a mention.
        self.assertEqual(planner.mentioned(p, {"stillPrompt": "Elaraine waves."}), [])

    def test_propose_sets_each_shots_cast_from_the_names(self):
        p = self.op(self.cast(), "set_plan", brief="A fantasy trailer", filmSeconds=20)
        elara = p.references.characters[0].id
        reply = {"shots": [
            {"title": "Forest", "stillPrompt": "Elara among carved trees", "motionPrompt": "push in", "seconds": 5},
            {"title": "Crystal", "stillPrompt": "A glowing crystal in a hand", "motionPrompt": "glow", "seconds": 5,
             "characters": ["Elara"]},
            {"title": "Hall", "stillPrompt": "An empty throne hall", "motionPrompt": "crane up", "seconds": 5},
            {"title": "Gate", "stillPrompt": "A stone gate", "motionPrompt": "opens", "seconds": 5, "characters": []},
        ]}
        out = planner.propose(fake_state(FakeRuntime([reply])), p, self.folder(p), p.plan.brief, 20, None, None)
        self.assertEqual([s.get("referenceImages") for s in out["shots"]], [[elara], [elara], None, []])
        applied = self.op(p, "apply_plan", mode="replace", shots=out["shots"])
        self.assertEqual([s.referenceImages for s in applied.shots], [[elara], [elara], [], []])


class LengthFitTests(StoreCase):
    def test_fit_lengthens_within_the_cap_and_shortens_to_two_seconds(self):
        short = _shots(4, 4.0)
        self.assertEqual(planner.fit(short, 30, 8.0), 4)
        self.assertEqual(sum(s["seconds"] for s in short), 30.0)
        self.assertLessEqual(max(s["seconds"] for s in short), 8.0)
        long = _shots(12, 7.0)
        planner.fit(long, 60, 10.0)
        self.assertEqual(sum(s["seconds"] for s in long), 60.0)
        tiny = _shots(4, 3.0)
        planner.fit(tiny, 5, 10.0)  # cannot go under 2 s a shot: 8 s is as short as it gets
        self.assertEqual([s["seconds"] for s in tiny], [2.0, 2.0, 2.0, 2.0])
        capped = _shots(2, 6.0)
        planner.fit(capped, 60, 10.0)  # 20 s at most: the rest needs more shots
        self.assertEqual(sum(s["seconds"] for s in capped), 20.0)

    def test_a_long_reply_comes_back_at_the_asked_length(self):
        """2026-12-15 brief of 1 minute: the shots must add up to 60 s, not 46 s or 84 s."""
        p = self.op(self.new(), "set_plan", brief="A one-minute trailer", filmSeconds=60)
        runtime = FakeRuntime([{"shots": _shots(13, 7)}])  # cut to 5 s a shot (D0247): 65 s, fitted down to 60
        out = planner.propose(fake_state(runtime), p, self.folder(p), p.plan.brief, 60, None, None)
        self.assertEqual((out["total"], len(out["shots"])), (60.0, 13))
        self.assertGreater(out["fitted"], 0)
        just = FakeRuntime([{"shots": _shots(12, 4)}])  # 48 s: short, lengthened within 5 s a shot, no fill call
        out = planner.propose(fake_state(just), p, self.folder(p), p.plan.brief, 60, None, None)
        self.assertEqual((len(just.calls), out["total"]), (1, 60.0))
        capped = planner.propose(fake_state(FakeRuntime([{"shots": _shots(15, 4)}])), p, self.folder(p), p.plan.brief, 60,
                                 None, 4.0)
        self.assertEqual(capped["total"], 60.0)
        self.assertLessEqual(max(s["seconds"] for s in capped["shots"]), 4.0)

    def test_the_shot_cap_of_the_plan_status(self):
        self.assertEqual(planner.shot_cap(None), {"seconds": 10.0, "reason": "model"})
        self.assertEqual(planner.shot_cap(4.0), {"seconds": 4.0, "reason": "memory"})
        self.assertEqual(planner.shot_cap(12.0), {"seconds": 10.0, "reason": "memory"})


class TitleCardTests(StoreCase):
    def test_a_shot_written_as_the_end_card_is_left_out_and_the_card_is_kept(self):
        brief = 'A 30 s trailer that ends on the title "The Last Light" on an end card.'
        p = self.op(self.new(), "set_plan", brief=brief, filmSeconds=30)
        reply = {"shots": _shots(6, 5) + [{"title": "End card", "stillPrompt": "Black, the title in gold letters",
                                           "motionPrompt": "", "seconds": 4}]}
        runtime = FakeRuntime([reply])
        out = planner.propose(fake_state(runtime), p, self.folder(p), brief, 30, None, None)
        self.assertNotIn("End card", [s["title"] for s in out["shots"]])
        self.assertEqual(out["total"], 30.0)
        self.assertIn("title on its own card", runtime.calls[0]["prompt"])
        applied = self.op(p, "apply_plan", mode="replace", shots=out["shots"])
        self.assertTrue(applied.export.endCard)
        self.assertEqual(applied.export.endText, "The Last Light")

    def test_without_a_card_in_the_brief_nothing_is_left_out(self):
        shots = _shots(2, 5) + [{"title": "Opening title", "stillPrompt": "a title over the sea", "seconds": 5}]
        self.assertEqual(planner.drop_card_shots(list(shots)), 1)  # the helper itself
        p = self.op(self.new(), "set_plan", brief="A sea advert", filmSeconds=15)
        out = planner.propose(fake_state(FakeRuntime([{"shots": shots}])), p, self.folder(p), p.plan.brief, 15, None, None)
        self.assertEqual(len(out["shots"]), 3)


class RewriteTests(StoreCase):
    def test_an_empty_ask_is_a_rewrite_of_the_same_moment(self):
        p = self.new(shots=2)
        runtime = FakeRuntime([{"stillPrompt": "Low and wide: the lighthouse", "why": "A new angle."}])
        out = planner.rework(fake_state(runtime), p, self.folder(p), p.shots[1], "", [])
        self.assertIn(planner.REWRITE_ASK, runtime.calls[0]["prompt"])
        self.assertIn("Rework shot 2 only", runtime.calls[0]["prompt"])
        self.assertEqual((out["shot"]["stillPrompt"], out["shot"]["seconds"]), ("Low and wide: the lighthouse", p.shots[1].seconds))


class ShotsStepOpsTests(StoreCase):
    def test_suggest_extend_cast_and_spread_are_each_one_undo(self):
        p = self.op(self.new(shots=1), "set_plan", brief="A lighthouse film", filmSeconds=30)
        p = self.op(p, "add_reference", kind="character", name="Mia", description="a keeper in a yellow coat")
        mia = p.references.characters[0].id
        # Suggest shots: the proposal lands as the shots, replacing the one there; one Undo brings it back.
        p = self.op(p, "apply_plan", mode="replace", shots=_shots(3, 5, referenceImages=[mia]))
        self.assertEqual(len(p.shots), 3)
        back = self.store.undo(p.id, p.revision)
        self.assertEqual([s.title for s in back.shots], ["shot 0"])
        p = self.store.redo(back.id, back.revision)
        first, second = p.shots[0].id, p.shots[1].id
        p = self.op(p, "extend_shot", shotId=first)
        self.assertEqual((p.shots[1].startFrom, p.shots[1].title, p.shots[1].referenceImages), ("previous-shot", "Shot 0 (more)", [mia]))
        p = self.op(p, "set_shot_cast", shotId=second, characters=[])
        self.assertEqual(p.shot(second).referenceImages, [])
        total = sum(s.seconds for s in p.shots)
        self.assertEqual(total, 20.0)
        spread = {s.id: s.seconds + 2.5 for s in p.shots}
        p = self.op(p, "set_lengths", seconds=spread)
        self.assertEqual(sum(s.seconds for s in p.shots), 30.0)
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(sum(s.seconds for s in p.shots), 20.0)


class PlanStatusRouteTests(StoryboardRouteCase):
    def test_status_carries_the_shot_cap(self):
        pid, _ = self.create(shots=0)
        with mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            self.assertEqual(self.get(f"/projects/{pid}/plan/status")["shotCap"], {"seconds": 10.0, "reason": "model"})
        with mock.patch("backend_service.lead.ready.longest_clip", return_value=4.0):
            self.assertEqual(self.get(f"/projects/{pid}/plan/status")["shotCap"], {"seconds": 4.0, "reason": "memory"})

    def test_suggest_then_apply_with_a_rewrite(self):
        pid, data = self.create(shots=0)
        runtime = FakeRuntime([{"shots": _shots(6, 5)}, {"stillPrompt": "A new picture", "why": "Fresh."}])
        state = self.client.app.state.chaosengine
        with mock.patch.object(state, "runtime", runtime), \
                mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            out = self.post(f"/projects/{pid}/plan/propose", {"brief": "a sea film", "filmSeconds": 30})
            self.assertEqual(out["total"], 30.0)
            data = self.op(pid, data["project"]["revision"], "apply_plan", {"mode": "replace", "shots": out["shots"]})
            shot = data["project"]["shots"][0]["id"]
            again = self.post(f"/projects/{pid}/plan/rework", {"shotId": shot, "message": ""})
            self.assertEqual(again["shot"]["stillPrompt"], "A new picture")
            self.assertIn(planner.REWRITE_ASK, json.dumps(runtime.calls[1]["prompt"]))
