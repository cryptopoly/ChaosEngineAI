"""A film run started with the person's "Run anyway" (review 2026-12-22): the yes goes with every picture or clip of that
run, survives a pause, and reaches the memory check; an agent has no such field."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

from backend_service.storyboard import batch as batch_module
from backend_service.storyboard import generators
from backend_service.storyboard.models import Project, RunAnyway, Shot
from tests.test_storyboard_queue import QueueCase
from tests.storyboard_fixtures import FakeGenerators
from tests.test_storyboard_routes import StoryboardRouteCase, fake_wiring


PICTURES = {"kind": "image", "model": "big", "width": 1280, "height": 720, "seconds": 0.0}
CLIPS = {"kind": "video", "model": "long", "width": 1280, "height": 720, "seconds": 3.0}


class YesReachesTheCheckTests(StoryboardRouteCase):
    def setUp(self):
        super().setUp()
        for patch in (mock.patch("backend_service.storyboard.generators.studio_generators", fake_wiring(FakeGenerators(self.src))),
                      mock.patch.object(batch_module.Batch, "start_thread"),
                      mock.patch.dict(batch_module.BATCHES)):  # a run that never starts is running work for every later test
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(batch_module.LIVE_BATCHES.intersection_update, set(batch_module.LIVE_BATCHES))

    def started(self, **body):
        """The film's id and its record after a start with ``body``."""
        pid, data = self.create()
        self.post(f"/projects/{pid}/batches", {"revision": data["project"]["revision"], "what": "both", **body})
        return pid, self.get(f"/projects/{pid}")["project"]["batches"][-1]

    def test_a_run_keeps_the_yes_it_was_started_with(self):
        self.assertEqual(self.started(runAnyway=[PICTURES])[1]["runAnyway"], [PICTURES])

    def test_a_run_started_without_it_has_none(self):
        self.assertEqual(self.started()[1]["runAnyway"], [])

    def resumed(self, body):
        """The yes of a run that was started with ``PICTURES`` and ``CLIPS``, paused and resumed with ``body``: what its next
        steps read, and what its record says."""
        pid, record = self.started(runAnyway=[PICTURES, CLIPS])
        live = batch_module.BATCHES.pop(record["id"])
        batch_module.LIVE_BATCHES.discard(record["id"])
        live.done.set()
        store = live.store

        def pause(project, _folder):
            project.batches[-1].state = "paused"

        revision = store.mutate(pid, None, pause, "batch", reversible=False).revision
        self.post(f"/projects/{pid}/batches/{record['id']}/resume", {"revision": revision, **body})
        kept = self.get(f"/projects/{pid}")["project"]["batches"][-1]["runAnyway"]
        self.assertEqual([yes.model_dump() for yes in batch_module.BATCHES[record["id"]].run_anyway], kept)
        return kept

    def test_a_resumed_run_keeps_it_and_takes_a_new_one_of_the_same_kind(self):
        self.assertEqual(self.resumed({}), [PICTURES, CLIPS])
        other = {**PICTURES, "model": "other"}
        self.assertEqual(self.resumed({"runAnyway": [other]}), [other, CLIPS])


class YesGoesWithEveryRequestTests(QueueCase):
    """The yes goes with every picture and clip it names, and with nothing the film has changed to since."""

    def asked(self, *accepted, models=("big", "long"), size=(1280, 720), seconds=3.0):
        """The ``runAnyway`` of the picture and of the clip a film as it is now asks for."""
        shot = Shot(id="s1", seconds=seconds, stillPrompt="a harbour", motionPrompt="waves", startFrom="text")
        project = Project(id="0123456789abcdef", name="Film", shots=[shot],
                          defaults={"width": size[0], "height": size[1], "imageModel": models[0], "videoModel": models[1]})
        seen = []

        def ran(_request, body):
            seen.append(body.runAnyway)
            art = {"imagePath": "a.png", "videoPath": "a.mp4", "numFrames": 73, "fps": 24}
            return {"artifacts": [art], "artifact": art}

        running = SimpleNamespace(_pass=lambda _shot: "final", run_anyway=tuple(RunAnyway(**yes) for yes in accepted))
        with mock.patch.dict(batch_module.BATCHES, {"b1": running}), \
                mock.patch.object(generators, "_variant", side_effect=lambda _request, _kind, model: {
                    "id": model, "repo": model, "name": "M", "taskSupport": ["txt2video"]}), \
                mock.patch("backend_service.routes.images._generate_image_locked", side_effect=ran), \
                mock.patch("backend_service.routes.video._generate_video_locked", side_effect=ran):
            wiring = generators.studio_generators(SimpleNamespace(), "b1", self.src)
            wiring["make_still"](shot, project)
            wiring["make_clip"](shot, project, None)
        return seen

    def test_only_the_half_the_person_said_yes_to(self):
        self.assertEqual(self.asked(), [False, False])
        self.assertEqual(self.asked(PICTURES), [True, False])
        self.assertEqual(self.asked(CLIPS), [False, True])

    def test_another_model_a_larger_size_or_a_longer_shot_ends_it(self):
        both = (PICTURES, CLIPS)
        self.assertEqual(self.asked(*both), [True, True])
        self.assertEqual(self.asked(*both, models=("other", "long")), [False, True])
        self.assertEqual(self.asked(*both, models=("big", "other")), [True, False])
        self.assertEqual(self.asked(*both, size=(1920, 1080)), [False, False])
        self.assertEqual(self.asked(*both, seconds=6.0), [True, False])
        self.assertEqual(self.asked(*both, size=(640, 360), seconds=2.0), [True, True])  # a draft, a shorter shot: less of the same


class NoAgentToolHasTheFieldTests(StoryboardRouteCase):
    def test_no_tool_takes_it(self):
        from backend_service.mcp_bridge.tools import TOOLS

        self.assertNotIn("runanyway", json.dumps(TOOLS).lower().replace("_", ""))
