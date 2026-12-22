"""D0306: Do the rest never puts a smaller clip in the place of the one in the film, and a picture the person picked is
kept until they change something again. What the run fills in itself is no such change (D0303).

Real batches make the takes (fake makers, no model runs); the run is driven move by move as its controller does.
"""

from __future__ import annotations

import json
import unittest
from unittest import mock

from backend_service.keep_going import rest
from backend_service.keep_going.project_state import film_state
from backend_service.storyboard import deps, quality, variations
from backend_service.storyboard.store import PROJECT_FILE
from tests.test_do_the_rest_fresh import LARGE, SMALL, RunCase
from tests.test_lead_start_fresh import DRAFT, MODELS
from tests.test_storyboard_variations import Makers

SNOW = {"stillPrompt": "a lighthouse in the snow"}
TALL = {"exportPreset": "9:16"}


class StyledMakers(Makers):
    """The style's words went into every picture, so another style is a change of it."""

    def _info(self, kind, shot, project):
        return {**super()._info(kind, shot, project), "style": "words"}


class ClipInTheFilmTests(RunCase):
    """QA 3, 1: a full-size clip in the film, and a draft the person only tried beside it."""

    def dialog(self, p):
        """(drafts, full-size clips) the dialog says the run makes, as shot numbers."""
        clips = {s["id"]: s for s in rest.plan(p, film_state(p, self.folder(p)))["steps"]}["clips"]
        numbers = {s.id: n for n, s in enumerate(p.shots, start=1)}
        return tuple([numbers[i] for i in clips[key]] for key in ("draftIds", "fullIds"))

    def tried(self, p, draft, pick=False):
        """One more clip of the first shot at that size, picked or left beside the one in the film."""
        shot = p.shots[0]
        batch, p = self.run_batch(p, Makers(self.src), "more-clips", shot_ids=[shot.id], count=1, draft=draft, draft_sizes=DRAFT)
        made = batch.record().results[0].takeId
        return self.pick(p, made) if pick else p

    def pick(self, p, take_id):
        return self.op(p, "pick_take", shotId=p.shots[0].id, takeId=take_id)

    def runs(self, p, draft):
        """The dialog and the run agree on the size of the first shot's clip."""
        p = self.changed(p, 0, **SNOW)
        said = ([1], []) if draft else ([], [1])
        self.assertEqual(self.dialog(p), said)
        self.starts = []
        p = self.on(p)
        self.assertEqual(self.starts, [("still", [1], False), ("clip", [1], draft)])
        self.assertEqual(self.sizes(p), ["draft" if draft else "full"])

    def test_a_draft_beside_the_full_size_clip_never_takes_its_place(self):
        for name in ("never picked", "picked and put back", "made before it"):
            with self.subTest(name):
                p = self.film_of(1, **({"draft": True, "draft_sizes": DRAFT} if name == "made before it" else {}))
                if name == "made before it":
                    p = self.tried(p, draft=False, pick=True)
                else:
                    full = p.shots[0].activeTake
                    p = self.tried(p, draft=True, pick=name == "picked and put back")
                    p = self.pick(p, full) if p.shots[0].activeTake != full else p
                self.assertEqual((self.sizes(p), len(p.shots[0].takes)), (["full"], 2))
                self.runs(p, draft=False)

    def test_a_draft_picked_for_the_film_is_made_again_as_a_draft(self):
        self.runs(self.tried(self.film_of(1), draft=True, pick=True), draft=True)

    def test_a_full_size_clip_never_in_the_film_says_nothing(self):
        p = self.op(self.op(self.new(shots=1), "set_flow", styleSkipped=True), "edit_project", defaults={"musicModel": "none"})
        p = self.tried(self.run_batch(p, Makers(self.src), "still")[1], draft=False)
        self.assertEqual(self.dialog(p), ([1], []))

    def test_two_new_pictures_do_not_forget_the_clip_that_was_in_the_film(self):
        p = self.changed(self.tried(self.film_of(1), draft=True), 0, **SNOW)
        for _ in range(2):
            p = self.run_batch(p, Makers(self.src), "still", shot_ids=[p.shots[0].id])[1]
            self.assertEqual(self.dialog(p), ([], [1]))
        first = next(t for t in p.shots[0].takes if not t.clip)
        p = self.pick(p, first.id)  # and another of the two is picked
        self.assertEqual(self.dialog(p), ([], [1]))

    def test_a_film_left_between_its_new_picture_and_its_clip_before_this_was_noted(self):
        """Nobody knows which clip was in the film: the largest of them is not lost."""
        p = self.changed(self.tried(self.film_of(1), draft=True), 0, **SNOW)
        p = self.run_batch(p, Makers(self.src), "still", shot_ids=[p.shots[0].id])[1]
        path = self.folder(p) / PROJECT_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        for take in data["shots"][0]["takes"]:
            take["settings"].pop("filmClip", None)
        path.write_text(json.dumps(data), encoding="utf-8")
        p = self.changed(self.store.load(p.id), 0, title="Another name")
        self.assertNotIn("filmClip", p.shots[0].active().settings)
        self.assertEqual(self.dialog(p), ([], [1]))

    def test_a_clip_larger_than_a_draft_would_be_is_not_made_again_as_one(self):
        """1280 x 720 in a 1080p film is nearer a draft than the film's size, but a draft here is smaller."""
        p = self.op(self.op(self.new(shots=1, **LARGE), "set_flow", styleSkipped=True), "edit_project", defaults={"musicModel": "none"})
        p = self.run_batch(p, Makers(self.src), "both", draft=True, draft_sizes={"still": (1280, 720), "clip": (1280, 720)})[1]
        self.assertEqual(self.sizes(p), ["draft"])
        p = self.changed(p, 0, motionPrompt="she turns around")
        self.assertEqual(self.dialog(p), ([], [1]))

    def test_the_dialog_counts_with_the_model_start_names(self):
        """MiniMax-H3 makes its drafts at 480 lines, larger than half of 720p: on Automatic the dialog called such a
        draft a full-size clip, and the run then made a draft."""
        from backend_service.catalog.video_minimax_h3 import MINIMAX_H3_FAMILY

        model = MINIMAX_H3_FAMILY["variants"][0]
        rest._CLIP_MODEL[:] = [0.0, None]  # noqa: SLF001
        self.addCleanup(rest._CLIP_MODEL.__setitem__, slice(None), [0.0, None])  # noqa: SLF001
        with mock.patch.dict(MODELS, {"video": {"id": model["id"], "name": model["name"]}}), \
                mock.patch("backend_service.mcp_bridge.models.film_model", lambda state, kind: MODELS[kind]):
            p = self.film_of(1, draft=True, draft_sizes={"still": (640, 384), "clip": (864, 480)})
            p = self.changed(p, 0, motionPrompt="she turns around")
            clips = {s["id"]: s for s in rest.plan_for(p, self.folder(p), object())["steps"]}["clips"]
            self.assertEqual((len(clips["draftIds"]), len(clips["fullIds"])), (1, 0))
            self.on(self.press_start(p))
        self.assertEqual(self.starts, [("clip", [1], True)])

    def test_a_clip_is_smaller_only_when_the_film_was(self):
        """A model that makes less than the film's size makes the same again: Export offers nothing larger."""
        class Small(Makers):
            def _info(self, kind, shot, project):
                return {**super()._info(kind, shot, project), "width": 1024, "height": 576}

        p = self.run_batch(self.new(shots=1), Small(self.src), "both")[1]
        self.assertEqual(quality.quality(p)["smallerClips"], [])

    def test_a_variation_of_a_smaller_films_clip_is_no_draft(self):
        """The full size of the 720p film is nearer the draft size of the 1080p one."""
        p = self.op(self.film_of(1), "edit_project", defaults=LARGE)
        shot = p.shots[0]
        self.assertFalse(variations.rule_draft(p, shot, "more-clips", shot.active(), {"still": (960, 544), "clip": (960, 544)}))
        batch, p = self.run_batch(p, Makers(self.src), "more-clips", shot_ids=[shot.id], count=1, draft=False,
                                  draft_sizes={"still": (960, 544), "clip": (960, 544)})
        self.assertEqual(p.shots[0].take(batch.record().results[0].takeId).renderPass, "final")


if __name__ == "__main__":
    unittest.main()
