"""The E2E model advice check (phase 0) passes on consistent catalogues and names what is wrong otherwise."""

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from e2e_phases.model_advice import advice_and_picture_inputs  # noqa: E402

LOOK = {"use": "look", "count": 4, "endFrame": False, "soundGuide": False}
NONE = {"use": "none", "count": 0, "endFrame": False, "soundGuide": False}
STEPS = {"defaultSteps": 50, "cfgOverride": 3.5, "stepPresets": {"fast": 25, "balanced": 50, "quality": 75}}
START = {"use": "start", "count": 2, "endFrame": True, "soundGuide": False}


def pick(job, which="best", licence=None):
    return {"job": job, "pick": which, "reason": "A reason.", "licence": licence}


def catalogues():
    limited = {"name": "Community", "commercial": "limited"}
    return {
        "/api/images/catalog": {"families": [{"variants": [
            {"id": "klein", "pictureInput": LOOK, "engineMissing": None, **STEPS, "maxReferenceImages": 4, "fit": {"status": "fits"}, "licence": limited,
             "advice": [pick("pictures-look", licence=limited), pick("pictures", "faster", licence=limited)]},
            {"id": "qwen", "pictureInput": NONE, "engineMissing": None, **STEPS, "maxReferenceImages": 0, "fit": {"status": "tight"},
             "advice": [pick("pictures")]},
            {"id": "iris", "pictureInput": NONE, "engineMissing": None, **STEPS, "maxReferenceImages": 0, "fit": {"status": "fits"}},
        ]}]},
        "/api/video/catalog": {"families": [{"variants": [
            {"id": "ltx", "pictureInput": START, "engineMissing": None, **STEPS, "acceptsImageInput": True, "fit": {"status": "fits"},
             "advice": [pick("clip-from-picture"), pick("clip-from-words")]},
            {"id": "wan", "pictureInput": NONE, "engineMissing": None, **STEPS, "acceptsImageInput": False, "fit": {"status": "fits"}},
        ]}]},
        "/api/music/catalog": {"families": [{"variants": [{"id": "ace", "fit": {"status": "fits"}, "advice": [pick("song")]}]}]},
        "/api/voice/models": {"models": [
            {"key": "custom", "fit": {"status": "fits"}, "advice": [{**pick("speech"), "thin": True}]},
            {"key": "turbo", "fit": {"status": "fits"}},
        ]},
        "/api/models/search?q=": {"results": [{"variants": [
            {"id": "q4", "capabilities": ["tool-use"], "fit": {"status": "fits"}, "advice": [pick("film-lead")]},
            {"id": "small", "capabilities": [], "fit": {"status": "fits"}},
        ]}]},
        "/api/storyboard/still-models?cast=true": {"fast": "klein", "quality": "klein", "models": [
            {"id": "iris", "pictureInput": NONE}, {"id": "klein", "pictureInput": LOOK}]},
    }


class Suite:
    def __init__(self, payloads):
        self.payloads = payloads

    def _voice_http(self, method, path, body=None, content_type=None, timeout=60.0):
        if path not in self.payloads:
            return 404, b"{}"
        if path == "/api/images/generate":
            code, detail = self.payloads[path]
            return code, json.dumps({"detail": detail}).encode("utf-8")
        return 200, json.dumps(self.payloads[path]).encode("utf-8")


class ModelAdviceCheckTests(unittest.TestCase):
    def run_check(self, change=None):
        payloads = copy.deepcopy(catalogues())
        if change:
            change(payloads)
        return advice_and_picture_inputs(Suite(payloads))

    def images(self, payloads):
        return payloads["/api/images/catalog"]["families"][0]["variants"]

    def test_consistent_catalogues_pass(self):
        status, reason, detail = self.run_check()
        self.assertEqual((status, reason), ("pass", ""))
        self.assertEqual(detail["picks"]["pictures-look/best"], "klein")
        self.assertEqual(detail["stillModelsThatKeepALook"], 1)

    def test_a_row_that_does_not_say_what_pictures_it_takes(self):
        status, reason, _ = self.run_check(lambda p: self.images(p)[2].pop("pictureInput"))
        self.assertEqual(status, "fail")
        self.assertIn("iris does not say what pictures it takes", reason)

    def test_quality_presets_must_follow_the_models_own_steps(self):
        for change in ({"stepPresets": {"fast": 12, "balanced": 24, "quality": 36}}, {"stepPresets": None}, {"cfgOverride": None}):
            status, reason, _ = self.run_check(lambda p, change=change: self.images(p)[2].update(change))
            self.assertEqual((status, reason), ("fail", "iris: the quality presets do not follow the model's own steps and guidance"))

    def test_two_best_picks_for_one_job(self):
        status, reason, _ = self.run_check(lambda p: self.images(p)[2].update(advice=[pick("pictures")]))
        self.assertEqual((status, reason), ("fail", "two best picks for pictures"))

    def test_a_pick_whose_engine_cannot_be_installed(self):
        gap = {"engine": "sdcpp", "name": "stable-diffusion.cpp", "installable": False, "message": "It needs it."}
        status, reason, _ = self.run_check(lambda p: self.images(p)[1].update(engineMissing=gap))
        self.assertEqual(status, "fail")
        self.assertIn("qwen is recommended, but its engine (stable-diffusion.cpp) cannot be installed here", reason)

    def test_a_pick_that_hides_its_missing_engine(self):
        gap = {"engine": "mflux", "name": "mflux", "installable": True, "message": "It needs it."}
        status, reason, _ = self.run_check(lambda p: self.images(p)[1].update(engineMissing=gap))
        self.assertEqual((status, reason), ("fail", "qwen: the pick does not say its engine is missing"))

    def test_a_run_without_its_engine_is_refused_with_the_reason(self):
        gap = {"engine": "sdcpp", "name": "stable-diffusion.cpp", "installable": False, "message": "It needs it."}

        def answer(code, detail):
            def change(payloads):
                self.images(payloads)[2].update(engineMissing=gap)
                payloads["/api/images/generate"] = (code, detail)
            return self.run_check(change)

        status, _, detail = answer(409, "Iris cannot run yet. It runs on stable-diffusion.cpp.")
        self.assertEqual((status, detail["enginesMissing"]), ("pass", ["stable-diffusion.cpp"]))
        self.assertEqual(answer(503, "Not enough memory free.")[0], "pass")
        self.assertIn("Generate answered HTTP 200", answer(200, "")[1])
        self.assertIn("Generate answered HTTP 409", answer(409, "Not ready.")[1])

    def test_a_pick_that_does_not_run_here(self):
        status, reason, _ = self.run_check(lambda p: self.images(p)[1].update(fit={"status": "wont-fit"}))
        self.assertEqual(status, "fail")
        self.assertIn("does not run here", reason)

    def test_a_limited_licence_must_be_named(self):
        def change(payloads):
            self.images(payloads)[0]["advice"][0]["licence"] = None

        status, reason, _ = self.run_check(change)
        self.assertEqual((status, reason), ("fail", "klein: the pick does not name its licence"))

    def test_a_look_pick_must_take_look_pictures(self):
        status, reason, _ = self.run_check(
            lambda p: self.images(p)[0].update(pictureInput=dict(NONE), maxReferenceImages=0))
        self.assertEqual(status, "fail")
        self.assertIn("takes no such pictures", reason)

    def test_automatic_for_a_cast_must_keep_the_look_when_it_can(self):
        status, reason, _ = self.run_check(lambda p: p["/api/storyboard/still-models?cast=true"].update(fast="iris"))
        self.assertEqual(status, "fail")
        self.assertIn("Automatic for a film with a cast picks another", reason)

    def test_a_gated_pick_is_judged_as_the_machine_would_run_it(self):
        def change(payloads):
            payloads["/api/video/catalog"]["families"][0]["variants"][0]["fit"] = {"status": "unknown", "machineStatus": "fits"}

        self.assertEqual(self.run_check(change)[0], "pass")

    def test_a_voice_mark_must_say_its_evidence_is_thin(self):
        def change(payloads):
            payloads["/api/voice/models"]["models"][0]["advice"][0]["thin"] = False

        status, reason, _ = self.run_check(change)
        self.assertEqual(status, "fail")
        self.assertIn("as if a ranking covered it", reason)

    def test_the_film_lead_pick_must_use_tools_and_fit(self):
        def no_tools(payloads):
            payloads["/api/models/search?q="]["results"][0]["variants"][0]["capabilities"] = []

        def too_big(payloads):
            payloads["/api/models/search?q="]["results"][0]["variants"][0]["fit"] = {"status": "wont-fit"}

        self.assertIn("not marked as using tools", self.run_check(no_tools)[1])
        self.assertIn("does not fit this computer", self.run_check(too_big)[1])
        self.assertEqual(self.run_check()[2]["picks"]["film-lead/best"], "q4")

    def test_a_catalogue_that_does_not_answer(self):
        status, reason, _ = self.run_check(lambda p: p.pop("/api/video/catalog"))
        self.assertEqual((status, reason), ("fail", "/api/video/catalog: HTTP 404"))


if __name__ == "__main__":
    unittest.main()
