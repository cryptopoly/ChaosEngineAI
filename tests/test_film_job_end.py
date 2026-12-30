"""AA-09: a film job whose shots all failed ended as "done" for an agent, and a run without a model started at all."""

import unittest
from unittest import mock

from tests import test_storyboard_tools as tool_tests
from tests.storyboard_fixtures import FakeGenerators, png
from tests.test_storyboard_routes import fake_wiring

storyboard_tools = tool_tests.storyboard_tools
REAL_CHECK = storyboard_tools._refuse_missing_models
IMAGE = {"id": "black-forest-labs/FLUX.1-schnell", "name": "FLUX.1 schnell", "fit": "fits"}
VIDEO = {"id": "Lightricks/LTX-Video", "name": "LTX-Video", "fit": "fits"}


class Failing(FakeGenerators):
    def __init__(self, src, stills=(), clips=()):
        super().__init__(src)
        self.stills, self.clips = set(stills), set(clips)  # the titles whose step fails

    def make_still(self, shot, project):
        if shot.title in self.stills:
            raise RuntimeError("the picture model fell over")
        return super().make_still(shot, project)

    def make_clip(self, shot, project, image):
        if shot.title in self.clips:
            raise RuntimeError("the clip model fell over")
        return super().make_clip(shot, project, image)


class _Case(unittest.TestCase):
    setUp, _inbox = tool_tests.StoryboardToolTests.setUp, tool_tests.StoryboardToolTests._inbox
    call, project = tool_tests.StoryboardToolTests.call, tool_tests.StoryboardToolTests.project


class TheJobsStateTests(_Case):
    def end(self, generators, what="both", info=None, **args) -> dict:
        info = info or self.project(shots=2)
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(generators)):
            job = self.call("storyboard_generate", {"project_id": info["projectId"], "revision": info["revision"], "what": what, **args})
            return self.call("wait_for_job", {"job_id": job["jobId"], "timeout_seconds": 60})

    def test_every_shot_failed_is_a_failed_job_that_keeps_its_reasons(self):
        ended = self.end(Failing(self.src, stills=("s0", "s1")))
        self.assertEqual(ended["state"], "failed", ended)
        self.assertIn("Every shot failed.", ended["error"])
        self.assertIn("the picture model fell over", ended["error"])
        self.assertEqual(ended["output"]["state"], "failed")
        self.assertIn("batchId", ended["output"])
        self.assertTrue(any("the picture model fell over" in note for note in ended["notes"]), ended["notes"])

    def test_pictures_made_and_every_clip_failed_is_a_failed_job(self):
        self.assertEqual(self.end(Failing(self.src, clips=("s0", "s1")))["state"], "failed")

    def test_one_shot_made_is_a_job_that_is_done_with_the_failure_in_its_output(self):
        ended = self.end(Failing(self.src, stills=("s0",)))
        self.assertEqual((ended["state"], ended["output"]["state"]), ("done", "failed"), ended)
        self.assertNotIn("error", ended)

    def test_a_shot_with_one_variation_made_did_not_fail(self):
        info = self.project(shots=1)
        self.assertEqual(self.end(FakeGenerators(self.src), "still", info)["state"], "done")
        project = self.call("storyboard_project", {"action": "get", "project_id": info["projectId"]})["project"]
        tries = iter((True, False))

        class Half(FakeGenerators):
            def make_still(inner, shot, project):  # noqa: N805
                if next(tries):
                    raise RuntimeError("the picture model fell over")
                return super().make_still(shot, project)

        ended = self.end(Half(self.src), "more-stills", {"projectId": info["projectId"], "revision": project["revision"]}, count=2)
        self.assertEqual((ended["state"], ended["output"]["state"]), ("done", "failed"), ended)


class TheModelsTests(_Case):
    """The real check, with the lists of installed models as stand-ins."""

    def setUp(self):
        super().setUp()
        nothing = mock.patch("backend_service.mcp_bridge.models._families", return_value=[])
        nothing.start()  # a model on the disk of the computer the tests run on is named instead
        self.addCleanup(nothing.stop)

    def ask(self, what: str, installed: dict, info=None, error=True, **args):
        info = info or self.project(shots=2)
        with mock.patch.object(storyboard_tools, "_refuse_missing_models", REAL_CHECK), \
                mock.patch("backend_service.mcp_bridge.models.installed_models", lambda state, kind: installed.get(kind, [])), \
                mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(FakeGenerators(self.src))):
            answer = self.call("storyboard_generate", {"project_id": info["projectId"], "revision": info["revision"],
                                                       "what": what, **args}, error=error)
            if not error:
                self.call("wait_for_job", {"job_id": answer["jobId"], "timeout_seconds": 60})
        batches = self.call("storyboard_project", {"action": "get", "project_id": info["projectId"]})["project"]["batches"]
        self.assertEqual(bool(batches), not error)
        return answer

    def test_a_run_without_its_model_is_refused_in_the_words_of_generate_image(self):
        with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[]):
            words = self.call("generate_image", {"prompt": "sea"}, error=True)
        self.assertIn("No image model is installed. Call recommend_models", words)
        self.assertEqual(self.ask("still", {}), words)
        self.assertEqual(self.ask("still", {}, draft=True), words)
        self.assertEqual(self.ask("both", {"video": [VIDEO]}), words)
        self.assertIn("No video model is installed.", self.ask("both", {"image": [IMAGE]}))
        self.assertIn("No video model is installed.", self.ask("clip", {"image": [IMAGE]}))

    def test_a_model_the_run_does_not_need_is_not_asked_for(self):
        self.ask("still", {"image": [IMAGE]}, error=False)
        self.ask("both", {"image": [IMAGE], "video": [VIDEO]}, error=False)
        info = self.project(shots=1)
        info = self.call("storyboard_shot", {"action": "import", "project_id": info["projectId"], "revision": info["revision"],
                                             "shot_id": info["shots"][0]["id"], "path": str(png(self.src / "own.png"))})
        self.ask("both", {"video": [VIDEO]}, info, error=False)  # its picture is there: only the clip is made

    def test_the_films_own_model_that_is_gone_is_named(self):
        info = self.project(shots=1)
        info = self.call("storyboard_project", {"action": "edit", "project_id": info["projectId"], "revision": info["revision"],
                                                "fields": {"defaults": {"imageModel": "black-forest-labs/FLUX.1-dev"}}})
        self.assertIn("'black-forest-labs/FLUX.1-dev' is not an installed image model.", self.ask("still", {"image": [IMAGE]}, info))


if __name__ == "__main__":
    unittest.main()
