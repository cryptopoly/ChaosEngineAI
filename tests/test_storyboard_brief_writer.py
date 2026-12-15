"""The writer on Overview (studio flow, WP1): "Tidy it up for me" against a fake chat model, and its route."""

import unittest
from unittest import mock

from backend_service.storyboard import brief_writer, planner
from backend_service.storyboard.models import Project
from tests.test_storyboard_plan import FakeRuntime, fake_state
from tests.test_storyboard_routes import StoryboardRouteCase


def project(brief: str = "", seconds: float | None = 30) -> Project:
    p = Project(id="0123456789abcdef", name="Fox film")
    p.plan.brief = brief
    p.plan.filmSeconds = seconds
    return p


class TidyTests(unittest.TestCase):
    def test_tidies_the_given_brief_with_the_name_and_length(self):
        runtime = FakeRuntime([{"brief": "  A fox crosses a frozen lake at dawn, alone.  "}])
        out = brief_writer.tidy(fake_state(runtime), project("old words"), "fox lake dawn, alone")
        self.assertEqual(out["brief"], "A fox crosses a frozen lake at dawn, alone.")
        self.assertEqual(out["model"], "Tiny Chat 1B")
        call = runtime.calls[0]
        self.assertIn("fox lake dawn, alone", call["prompt"])
        self.assertNotIn("old words", call["prompt"])
        self.assertIn("Fox film", call["prompt"])
        self.assertIn("about 30 seconds", call["prompt"])
        self.assertEqual(call["json_schema"], brief_writer.SCHEMA)
        self.assertIsNone(call["images"])

    def test_falls_back_to_the_projects_own_brief_and_caps_the_length(self):
        runtime = FakeRuntime(["```json\n{\"brief\": \"" + "x" * 5000 + "\"}\n```"])
        out = brief_writer.tidy(fake_state(runtime), project("the saved brief"))
        self.assertIn("the saved brief", runtime.calls[0]["prompt"])
        self.assertEqual(len(out["brief"]), brief_writer.BRIEF_MAX)

    def test_refusals(self):
        with self.assertRaises(planner.PlanError) as no_brief:
            brief_writer.tidy(fake_state(FakeRuntime([])), project("   "))
        self.assertEqual(no_brief.exception.code, "no-brief")
        runtime = FakeRuntime([])
        runtime.loaded_model = None
        with self.assertRaises(planner.PlanError) as no_model:
            brief_writer.tidy(fake_state(runtime), project("tea"))
        self.assertEqual(no_model.exception.code, "no-model")
        with self.assertRaises(planner.PlanError) as down:
            brief_writer.tidy(fake_state(FakeRuntime([RuntimeError("down")])), project("tea"))
        self.assertEqual(down.exception.code, "model-error")
        with self.assertRaises(planner.PlanError) as bad:
            brief_writer.tidy(fake_state(FakeRuntime(["I cannot."])), project("tea"))
        self.assertIn(bad.exception.code, ("bad-reply",))
        self.assertTrue(planner._BUSY.acquire(blocking=False))  # every path let the lock go
        try:
            with self.assertRaises(planner.PlanError) as busy:
                brief_writer.tidy(fake_state(FakeRuntime([{"brief": "x"}])), project("tea"))
            self.assertEqual(busy.exception.code, "busy")
        finally:
            planner._BUSY.release()


class TidyRouteTests(StoryboardRouteCase):
    def state(self):
        return self.client.app.state.chaosengine

    def test_tidy_route_offers_a_brief_and_changes_nothing(self):
        pid, data = self.create(shots=0)
        runtime = FakeRuntime([{"brief": "A lighthouse keeper's last night."}])
        with mock.patch.object(self.state(), "runtime", runtime):
            out = self.post(f"/projects/{pid}/brief/tidy", {"brief": "lighthouse keeper last night"})
        self.assertEqual(out["brief"], "A lighthouse keeper's last night.")
        self.assertEqual(out["model"], "Tiny Chat 1B")
        after = self.get(f"/projects/{pid}")
        self.assertEqual(after["project"]["revision"], data["project"]["revision"])
        self.assertEqual(after["project"]["plan"]["brief"], "")

    def test_tidy_route_errors(self):
        pid, _ = self.create(shots=0)
        out = self.post(f"/projects/{pid}/brief/tidy", {"brief": "  "}, code=400)
        self.assertEqual(out["detail"]["code"], "no-brief")
        with mock.patch.object(self.state().runtime, "loaded_model", None):
            out = self.post(f"/projects/{pid}/brief/tidy", {"brief": "tea"}, code=409)
        self.assertEqual(out["detail"]["code"], "no-model")
        self.post(f"/projects/{pid}/brief/tidy", {"brief": "tea", "extra": 1}, code=422)
        self.post(f"/projects/{pid}/brief/tidy", {"brief": "x" * 4001}, code=422)
        self.post("/projects/nope/brief/tidy", {"brief": "tea"}, code=404)


if __name__ == "__main__":
    unittest.main()
