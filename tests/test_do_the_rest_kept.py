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
from backend_service.storyboard import deps, quality, store, variations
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

    def test_a_full_size_clip_of_a_smaller_film_is_not_made_again_as_a_draft(self):
        """In a 4K film a draft is larger than it, but it was the full size of its own film."""
        p = self.op(self.film_of(1), "edit_project", defaults={"width": 3840, "height": 2160, "resolution": "2160p"})
        take = p.shots[0].active()
        width, height = quality.draft_sizes(p)["clip"]
        self.assertGreater(width * height, take.settings["clipWidth"] * take.settings["clipHeight"])
        self.assertTrue(quality.outdoes_draft(p, p.shots[0], take))
        self.assertEqual(self.dialog(self.changed(p, 0, **SNOW)), ([], [1]))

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


class PickedPictureTests(RunCase):
    """QA 3, 2: the person picks a picture for things as they are, and the run then fills something in."""

    def picked(self, clip=True):
        """A film on Automatic turned from 16:9 to 9:16, a new picture made, and the first one picked again."""
        p = self.op(self.new(shots=2), "set_flow", styleSkipped=True)
        p = self.op(p, "edit_project", defaults={"musicModel": "none"})
        p = self.op(p, "add_reference", kind="style", name="Look", description="fog")
        p = self.op(p, "add_reference", kind="character", name="Mara", description="a keeper")
        p = self.changed(p, referenceImages=[p.references.characters[0].id])
        p = self.run_batch(p, StyledMakers(self.src), "both" if clip else "still")[1]
        first = p.shots[1].activeTake
        p = self.op(p, "edit_project", defaults=TALL)
        self.assertEqual(rest._pictures_left(p), [1, 2])  # noqa: SLF001
        p = self.run_batch(p, StyledMakers(self.src), "still", force=True)[1]
        p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=first)
        self.assertEqual(rest._pictures_left(p), [])  # noqa: SLF001
        return p

    def fills(self, p):
        """Everything the run writes into a project that a picture could be made from: its name, and the write."""
        ref, style = p.references.characters[0], p.references.styles[0]

        def app(op, **args):
            def write(q):
                with deps.app_fills_in():
                    self.op(q, op, **args)
            return write

        def candidate(ref_id):
            def write(q):
                self.make_candidate(None, q, ref_id)
                rest.pick_first(self.store, q.id, ref_id)
            return write

        return {
            "the models": self.press_start,
            "a size": app("edit_project", defaults={"width": 1080, "height": 1920}),
            "another shape": app("edit_project", defaults={"exportPreset": "1:1"}),
            "a frame rate": app("edit_project", defaults={"fps": 30}),
            "a lead character": lambda q: rest.add_cast(self.store, q.id, [{"name": "Tom", "description": "a sailor", "inEveryShot": True}]),
            "the character's picture": candidate(ref.id),
            "the character's words": app("edit_reference", refId=ref.id, description="an old keeper"),
            "the look's picture": candidate(style.id),
            "the look's words": app("edit_reference", refId=style.id, description="thick fog"),
            "the cast of the shots": lambda q: rest.tie_cast(self.store, q.id),
            "a longer shot": app("set_lengths", seconds={p.shots[1].id: 7.0}),
        }

    def test_what_the_run_fills_in_keeps_the_pick(self):
        for name in self.fills(self.picked()):
            for clip in (True, False):
                with self.subTest(name, clip=clip):
                    p = self.picked(clip)
                    still = p.shots[1].active().hashes["still"]
                    self.fills(p)[name](p)
                    self.assertEqual(rest._pictures_left(self.store.load(p.id)), [])  # noqa: SLF001
                    p = self.press_start(self.store.load(p.id))  # and the models after it, as every run does
                    self.assertEqual(rest._pictures_left(p), [])  # noqa: SLF001
                    self.assertEqual(p.shots[1].active().hashes["still"], still)
                    self.assertEqual(rest._pictures_left(self.changed(p, **SNOW)), [2])  # noqa: SLF001

    def test_new_words_of_the_runs_own_end_the_pick(self):
        p = self.picked()
        with deps.app_fills_in():
            p = self.changed(p, **SNOW)
        self.assertEqual(rest._pictures_left(p), [2])  # noqa: SLF001

    def test_the_run_goes_on_from_the_picked_picture(self):
        p = self.film_of(2)
        first = p.shots[1].active()
        p = self.op(p, "edit_project", defaults=TALL)
        p = self.run_batch(p, Makers(self.src), "still", force=True)[1]
        p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=first.id)
        p = self.on(self.press_start(p))
        self.assertEqual({what for what, _ids, _draft in self.starts}, {"clip"})
        self.assertEqual(p.shots[1].active().hashes["still"], first.hashes["still"])
        self.starts = []
        p = self.on(self.press_start(p))  # a second run too
        self.assertEqual(self.starts, [])

    def test_a_pick_ends_with_another_picture_model(self):
        p = self.changed(self.film_of(2), **SNOW)
        p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=p.shots[1].activeTake)
        self.assertEqual(rest._pictures_left(p), [])  # noqa: SLF001
        p = self.op(self.press_start(p), "edit_project", defaults={"imageModel": "org/another"})
        self.assertEqual(rest._pictures_left(p), [1, 2])  # noqa: SLF001

    def test_another_shape_is_a_new_picture(self):
        p = self.on(self.op(self.film_of(2), "edit_project", defaults=TALL))
        self.assertEqual(self.starts, [("still", [1, 2], False), ("clip", [1, 2], False)])
        self.assertEqual(self.stale(p), [])

    def test_the_size_a_picture_was_made_for_stays_noted(self):
        """In a film raised to 1080p: by the run's own writes, and at the first save of an older film."""
        def raise_(q):
            q.defaults = q.defaults.model_copy(update={**LARGE, "resolution": "1080p"})

        small = (SMALL["width"], SMALL["height"])
        p = self.op(self.film_of(1), "edit_project", defaults=LARGE)
        rest.add_cast(self.store, p.id, [{"name": "Mara", "description": "a keeper", "inEveryShot": True}])
        p = self.store.load(p.id)
        self.assertEqual((deps.film_size(p.shots[0].active(), "still"), rest._pictures_left(p)), (small, []))  # noqa: SLF001
        p = self.changed(self.older(self.film_of(1), raise_), 0, title="Another name")
        self.assertEqual((deps.film_size(p.shots[0].active(), "still"), rest._pictures_left(p)), (small, []))  # noqa: SLF001


class UnsurePictureTests(RunCase):
    """The notice that a picture from before the update may not match its shot, and Keep this picture."""

    def doubtful(self):
        p = self.older(self.film_of(2), lambda q: setattr(q.shots[1], "stillPrompt", "something else"))
        self.assertEqual(self.unsure(p), [2])
        return p

    def keep(self, p):
        return self.op(p, "pick_take", shotId=p.shots[1].id, takeId=p.shots[1].activeTake)

    def test_keep_is_not_forgotten_after_the_next_run(self):
        p = self.keep(self.doubtful())
        for _ in range(2):
            p = self.on(self.press_start(p))
            self.assertEqual((self.unsure(p), self.stale(p)), ([], []))
        self.assertEqual(self.starts, [("clip", [2], False)])

    def test_what_the_run_fills_in_does_not_take_the_notice_away(self):
        p = self.press_start(self.doubtful())
        rest.add_cast(self.store, p.id, [{"name": "Mara", "description": "a keeper", "inEveryShot": True}])
        p = self.store.load(p.id)
        self.assertEqual((self.unsure(p), rest._pictures_left(p)), ([2], []))  # noqa: SLF001

    def test_undo_of_keep_brings_the_notice_back(self):
        p = self.keep(self.doubtful())
        self.assertEqual(self.unsure(p), [])
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(self.unsure(p), [2])
        p = self.store.redo(p.id, p.revision)
        self.assertEqual(self.unsure(p), [])
        p = self.press_start(p)  # the run writes the keep again, for the models it names
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(self.unsure(p), [2])

    def test_the_notice_goes_when_the_words_are_put_back(self):
        p = self.changed(self.doubtful(), stillPrompt="still 1")
        self.assertEqual((self.unsure(p), self.stale(p)), ([], []))
        p = self.changed(p, motionPrompt="she turns around")  # and the picture is known from then on
        self.assertEqual((self.unsure(p), rest._pictures_left(p)), ([], []))  # noqa: SLF001
        p = self.on(p)
        self.assertEqual(self.starts, [("clip", [2], False)])
        self.assertEqual(rest._pictures_left(self.changed(p, **SNOW)), [2])  # noqa: SLF001

    def test_the_words_are_put_back_after_the_run_made_a_clip_of_the_picture(self):
        """The clip's fingerprint says nothing of its picture: the notice stays with it, and the picture is known still."""
        p = self.on(self.press_start(self.doubtful()))
        self.assertEqual((self.unsure(p), self.stale(p)), ([2], []))
        p, self.starts = self.changed(p, stillPrompt="still 1"), []
        self.assertEqual((self.unsure(p), self.stale(p), rest._pictures_left(p)), ([], [2], []))  # noqa: SLF001
        p = self.on(self.changed(p, motionPrompt="she turns around"))
        self.assertEqual((self.starts, self.unsure(p)), ([("clip", [2], False)], []))

    def test_a_mark_that_holds_no_fingerprint_keeps_the_notice(self):
        """As an earlier build of this branch wrote it."""
        p = self.store.mutate(self.doubtful().id, None, lambda q, _f: q.shots[1].active().settings.update(stillUnsure=True), "test")
        self.assertEqual(self.unsure(self.changed(p, 0, title="Another name")), [2])

    def test_a_lost_picture_is_lost_not_doubtful(self):
        p = self.doubtful()
        (self.folder(p) / p.shots[1].active().still).unlink()
        self.assertEqual(self.unsure(self.store.load(p.id)), [])


class UndoOfTheRunTests(RunCase):
    def test_undo_of_a_character_the_run_added_keeps_the_pictures(self):
        """QA 3, 4: the picture's own note went back too, so a new movement makes the clip alone."""
        p = self.film_of(2)
        rest.add_cast(self.store, p.id, [{"name": "Mara", "description": "a keeper", "inEveryShot": True}])
        p = self.store.load(p.id)
        for step in ("undo", "redo", "undo"):
            p = getattr(self.store, step)(p.id, p.revision)
            self.assertEqual((self.stale(p), rest._pictures_left(p)), ([], []), step)  # noqa: SLF001
        self.assertEqual(p.references.characters, [])
        p = self.changed(p, motionPrompt="she turns around")
        self.assertEqual(rest._pictures_left(p), [])  # noqa: SLF001
        self.on(p)
        self.assertEqual(self.starts, [("clip", [2], False)])

    def test_undo_puts_back_a_note_only_where_nothing_was_noted_since_but_always_a_pick(self):
        def shot(**settings):
            return {"takes": [{"id": "t1", "settings": settings}]}

        now = shot(stillFrom="since", film="after", stillPicked="since")
        store._replay_notes(now, shot(stillFrom="before", film="before", stillPicked="before"),  # noqa: SLF001
                            shot(stillFrom="after", film="after", stillPicked="after"))
        self.assertEqual(now, shot(stillFrom="since", film="before", stillPicked="before"))

    def test_undo_of_the_persons_pick_of_a_picture_ends_it(self):
        p = self.changed(self.film_of(2), **SNOW)
        first = p.shots[1].activeTake
        p = self.run_batch(p, Makers(self.src), "still", shot_ids=[p.shots[1].id])[1]
        p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=first)
        p = self.store.undo(p.id, p.revision)
        self.assertNotIn("stillPicked", p.shots[1].take(first).settings)

    def test_redo_of_the_persons_pick_keeps_the_picture_after_a_start_named_the_models(self):
        """The pick was made on Automatic, and Redo put it back as one for no model: the picture was made again."""
        p = self.changed(self.film_of(2), **SNOW)
        p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=p.shots[1].activeTake)
        p = self.press_start(p)
        self.assertIsNotNone(p.defaults.imageModel)
        for step, left in (("undo", [2]), ("redo", []), ("undo", [2]), ("redo", [])):
            p = getattr(self.store, step)(p.id, p.revision)
            self.assertEqual(rest._pictures_left(p), left, step)  # noqa: SLF001
        p = self.op(p, "edit_project", defaults={"imageModel": "org/another"})
        self.assertEqual(rest._pictures_left(p), [1, 2])  # noqa: SLF001 - and ends as a pick does

    def test_undo_of_new_words_brings_the_pick_back_after_a_start_named_the_models(self):
        """The start passed the pick by, since the words were others at that moment."""
        p = self.changed(self.film_of(2), **SNOW)
        p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=p.shots[1].activeTake)
        p = self.press_start(self.changed(p, stillPrompt="a lighthouse at night"))
        for step, left in (("undo", []), ("redo", [2]), ("undo", [])):
            p = getattr(self.store, step)(p.id, p.revision)
            self.assertEqual(rest._pictures_left(p), left, step)  # noqa: SLF001
        p = self.op(p, "edit_project", defaults={"imageModel": "org/another"})
        self.assertEqual(rest._pictures_left(p), [1, 2])  # noqa: SLF001

    def test_undo_of_a_second_pick_does_not_renew_the_first(self):
        """Picked, other words, picked again: without the second pick the picture is behind its words."""
        p = self.film_of(2)
        for words in (SNOW, {"stillPrompt": "a lighthouse at night"}):
            p = self.changed(p, **words)
            p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=p.shots[1].activeTake)
        self.assertEqual(rest._pictures_left(p), [])  # noqa: SLF001
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(rest._pictures_left(p), [2])  # noqa: SLF001

    def test_redo_of_a_change_does_not_pick_a_picture_that_is_behind(self):
        p = self.changed(self.film_of(2), **SNOW)
        p = self.op(p, "pick_take", shotId=p.shots[1].id, takeId=p.shots[1].activeTake)
        p = self.changed(p, stillPrompt="a lighthouse at night")
        p = self.press_start(p)
        for step in ("undo", "redo"):
            p = getattr(self.store, step)(p.id, p.revision)
        self.assertEqual(rest._pictures_left(p), [2])  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
