"""Do the rest on a computer with a graphics card of its own: each step the app renders itself says what it renders, so
the writer leaves the card for it when both do not fit, and a real film goes from pictures to clips to its end on one
unload. Fake makers; the swap and the rule on a render's price are in ``test_keep_going_swap.py``.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.keep_going import rest
from backend_service.keep_going.controller import KeepGoing
from backend_service.keep_going.gpu_swap import AppSwap
from backend_service.keep_going.rest import RestAdapter
from tests.test_do_the_rest_fresh import RunCase
from tests.test_keep_going_controller import FakeHooks
from tests.test_keep_going_swap import RELOAD, FakeSwap

SID = "lead-p1"


class RenderedStepsTests(RunCase):
    def render(self, p):
        return self.adapt.read(goal="", project_id=p.id).extra.get("render")

    def written(self, shots=2, **defaults):
        p = self.op(self.new(shots=shots), "set_flow", styleSkipped=True)
        return self.op(p, "edit_project", defaults={"musicModel": "none", **defaults})

    def test_the_pictures_then_the_clips_with_their_shots_and_size(self):
        p = self.written()
        ids = [s.id for s in p.shots]
        self.assertEqual(self.render(p), ("storyboard_generate", {"project_id": p.id, "what": "still", "shot_ids": ids}))
        for _ in ("they are made", "and marked as the run's"):
            self.adapt.read(goal="", project_id=p.id).act(SimpleNamespace())
        p = self.op(self.store.load(p.id), "set_clip_size", shotIds=ids[1:], size="full")
        self.assertEqual(self.render(p), ("storyboard_generate", {"project_id": p.id, "what": "clip", "shot_ids": ids[1:],
                                                                  "draft": False}))  # the larger ones decide
        p = self.op(p, "set_clip_size", shotIds=ids[1:], size="draft")
        self.assertEqual(self.render(p)[1]["shot_ids"], ids)
        self.assertTrue(self.render(p)[1]["draft"])

    def test_a_character_and_the_sound_step(self):
        p = self.op(self.written(imageModel="org/stills"), "add_reference", kind="character", name="Mara",
                    description="a keeper")
        self.assertEqual(self.render(p), ("generate_image", {"model": "org/stills"}))
        self.make_candidate(None, p, p.references.characters[0].id)
        self.assertIsNone(self.render(p))  # it is picked, nothing is rendered
        steps = lambda **step: {"steps": [step]}  # noqa: E731
        self.assertEqual(self.adapt._lines_step(p, steps(lines=1))["render"], ("speak", {}))
        self.assertEqual(self.adapt._ambience_step(p, steps(ambience=1, ambienceFrom="model"))["render"], ("make_sound", {}))
        self.assertIsNone(self.adapt._ambience_step(p, steps(ambience=1, ambienceFrom="clips"))["render"])
        with mock.patch.object(rest, "music_wanted", return_value=True):
            self.assertEqual(self.adapt._music_step(p, None)["render"], ("make_music", {"model": "none", "instrumental": True}))

    def test_a_paused_batch(self):
        p = self.written()
        with mock.patch.object(rest, "film_state", lambda *a, _real=rest.film_state: self.paused(_real(*a))):
            self.assertEqual(self.render(p), ("storyboard_batch", {"action": "resume", "project_id": p.id, "batch_id": "b1"}))

    @staticmethod
    def paused(film):
        film.batch_paused = "b1"
        return film

    def test_the_price_is_the_batchs_own(self):
        """An unknown figure would be 24 GB: more than a 16 GB card has, so the writer would never leave it."""
        p = self.written()
        with mock.patch("backend_service.routes.storyboard._project_variant",
                        return_value=({"id": "org/stills", "name": "Stills"}, None)), \
                mock.patch("backend_service.routes.storyboard.get_store", return_value=self.store), \
                mock.patch("backend_service.helpers.fit.variant_fit", return_value={"needGb": 9.0}):
            self.assertEqual(AppSwap(None).job_gb(*self.render(p)), 9.0)


class FilmOnOneUnloadTests(RunCase):
    def test_a_film_from_its_words_to_its_end(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = self.op(self.new(shots=2), "set_flow", styleSkipped=True)
        p = self.op(p, "edit_project", defaults={"musicModel": "none"})
        p = self.op(p, "add_reference", kind="character", name="Mara", description="a keeper", inEveryShot=True)
        hooks = FakeHooks()
        swap = FakeSwap(hooks)
        adapt = RestAdapter(jobs=lambda pid: [], starter=self.make_candidate, can_make=lambda: "none here", store=self.store)
        ctrl = KeepGoing(Path(tmp.name) / "runs.json", hooks, threaded=False, adapters=lambda name: adapt, swap=swap)
        ctrl.start(SID, app_request=SimpleNamespace(), project_id=p.id, goal="The film.", adapter="rest")
        for _ in range(5):
            ctrl.poll_waiting()
        self.assertEqual((ctrl.get(SID).stop_code, [s[0] for s in self.starts]), (rest.COMPLETE, ["still", "clip"]))
        self.assertEqual((swap.calls, hooks.turns), (["unload", RELOAD], []))


if __name__ == "__main__":
    unittest.main()
