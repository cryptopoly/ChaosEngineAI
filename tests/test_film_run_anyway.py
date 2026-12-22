"""A film run started with the person's "Run anyway" (review 2026-12-22): the yes goes with every picture or clip of that
run, survives a pause, and reaches the memory check; an agent has no such field."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

from backend_service.storyboard import batch as batch_module
from backend_service.storyboard import generators
from backend_service.storyboard.models import Project, Shot
from tests.test_storyboard_queue import QueueCase
from tests.storyboard_fixtures import FakeGenerators
from tests.test_storyboard_routes import StoryboardRouteCase, fake_wiring


class YesReachesTheCheckTests(StoryboardRouteCase):
    def kept(self, body):
        """The ``runAnyway`` of the record a start with ``body`` leaves."""
        pid, data = self.create()
        with mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(FakeGenerators(self.src))), \
                mock.patch.object(batch_module.Batch, "start_thread"):
            self.post(f"/projects/{pid}/batches", {"revision": data["project"]["revision"], "what": "still", **body})
        return self.get(f"/projects/{pid}")["project"]["batches"][-1]["runAnyway"]

    def test_a_run_keeps_the_yes_it_was_started_with(self):
        self.assertEqual(self.kept({"runAnyway": ["image"]}), ["image"])

    def test_a_run_started_without_it_has_none(self):
        self.assertEqual(self.kept({}), [])

    def test_a_resumed_run_keeps_it(self):
        from backend_service.routes import storyboard, storyboard_long

        record = SimpleNamespace(id="b1", what="still", force=False, draft=False, runAnyway=["image"])
        store = SimpleNamespace(load=lambda _pid: SimpleNamespace(batches=[record]))
        with mock.patch.object(storyboard, "get_store", return_value=store), \
                mock.patch.object(storyboard, "build_batch") as build:
            storyboard_long.resume_batch(SimpleNamespace(), "p1", "b1", 3)
        self.assertEqual(tuple(build.call_args.kwargs["run_anyway"]), ("image",))


class YesGoesWithEveryRequestTests(QueueCase):
    def asked(self, accepted):
        """The ``runAnyway`` of the picture and of the clip a run with ``accepted`` asks for."""
        shot = Shot(id="s1", seconds=3, stillPrompt="a harbour", motionPrompt="waves", startFrom="text")
        project = Project(id="0123456789abcdef", name="Film", shots=[shot])
        seen = []

        def ran(_request, body):
            seen.append(body.runAnyway)
            art = {"imagePath": "a.png", "videoPath": "a.mp4", "numFrames": 73, "fps": 24}
            return {"artifacts": [art], "artifact": art}

        running = SimpleNamespace(_pass=lambda _shot: "final", run_anyway=accepted)
        variant = {"id": "m", "repo": "m", "name": "M", "taskSupport": ["txt2video"]}
        with mock.patch.dict(batch_module.BATCHES, {"b1": running}), \
                mock.patch.object(generators, "_variant", return_value=variant), \
                mock.patch("backend_service.routes.images._generate_image_locked", side_effect=ran), \
                mock.patch("backend_service.routes.video._generate_video_locked", side_effect=ran):
            wiring = generators.studio_generators(SimpleNamespace(), "b1", self.src)
            wiring["make_still"](shot, project)
            wiring["make_clip"](shot, project, None)
        return seen

    def test_only_the_half_the_person_said_yes_to(self):
        self.assertEqual(self.asked(()), [False, False])
        self.assertEqual(self.asked(("image",)), [True, False])
        self.assertEqual(self.asked(("video",)), [False, True])


class NoAgentToolHasTheFieldTests(StoryboardRouteCase):
    def test_no_tool_takes_it(self):
        from backend_service.mcp_bridge.tools import TOOLS

        self.assertNotIn("runanyway", json.dumps(TOOLS).lower().replace("_", ""))
