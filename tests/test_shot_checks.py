"""Shot list checks (B1488): the six checks, their fixes, "Keep as is", the route and "Do the rest for me".

No model runs: the writer's rework is stood in.
"""

from __future__ import annotations

import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend_service.keep_going import rest
from backend_service.keep_going.rest import RestAdapter, checks_to_fix, fix_checks
from backend_service.storyboard import shot_checks as sc
from backend_service.storyboard.models import Take, new_id
from backend_service.storyboard.shot_checks import ShotFacts, check, resized, shot_size, varied
from tests.storyboard_fixtures import StoreCase, png


def shot(i, seconds=3.0, still="", motion="", cast=(), **kw):
    return ShotFacts(id=i, seconds=seconds, still=still, motion=motion, cast=frozenset(cast), **kw)


def codes(notes):
    return [(n["code"], n["at"]) for n in notes]


class CheckTests(unittest.TestCase):
    def test_three_equal_lengths_in_a_row_are_flagged_and_varied_keeping_the_total(self):
        shots = [shot("a", 4), shot("b", 4.1), shot("c", 4), shot("d", 3)]
        notes = check(shots)
        self.assertEqual(codes(notes), [("equal-run", "a")])
        note = notes[0]
        self.assertEqual((note["shotIds"], note["count"], note["seconds"]), (["a", "b", "c"], 3, 4))
        lengths = note["fix"]["seconds"]
        self.assertEqual(lengths, {"a": 3.1, "b": 5.0})  # b goes up to the 5 s limit only
        new = [lengths.get(s.id, s.seconds) for s in shots[:3]]
        self.assertAlmostEqual(sum(new), 12.1)
        self.assertEqual(check([shot(s.id, lengths.get(s.id, s.seconds)) for s in shots]), [])

    def test_shots_cut_to_a_song_are_never_flagged_for_equal_lengths(self):
        """B1573: varying a beat cut broke it and left the film 7 s short of the song."""
        self.assertEqual(check([shot(i, 3.6, song_cut=True) for i in "abcd"]), [])
        self.assertEqual(codes(check([shot("a", 3.6), shot("b", 3.6, song_cut=True), shot("c", 3.6)])), [])

    def test_two_equal_lengths_are_fine(self):
        self.assertEqual(check([shot("a", 4), shot("b", 4), shot("c", 2.5), shot("d", 4)]), [])

    def test_a_run_at_the_length_limit_gets_half_a_step_shorter_not_longer(self):
        lengths = varied([shot("a", 5), shot("b", 5), shot("c", 5), shot("d", 5)])
        self.assertEqual(lengths, {"b": 4.5})
        self.assertTrue(all(v <= sc.MAX_SHOT_SECONDS for v in lengths.values()))

    def test_long_shots_and_the_longer_limit_with_speech(self):
        notes = check([shot("a", 7, "A wide shot of the sea"), shot("b", 7, "Mia at the door", 'She says "come in"'),
                       shot("c", 9, "Mia at the door", "She says hello")])
        self.assertEqual(codes(notes), [("long", "a"), ("long", "c")])
        self.assertEqual(notes[0]["fix"], {"kind": "lengths", "seconds": {"a": sc.MAX_SHOT_SECONDS}})
        self.assertEqual((notes[1]["limit"], notes[1]["speech"]), (sc.MAX_SPEECH_SHOT_SECONDS, True))

    def test_same_person_same_size_twice_in_a_row_and_the_size_swap(self):
        notes = check([shot("a", 3, "Close-up of Mia at the window", cast=["mia"]),
                       shot("b", 4, "A close-up of Mia, eyes wet", cast=["mia", "tom"])])
        self.assertEqual(codes(notes), [("same-size", "b")])
        self.assertEqual((notes[0]["size"], notes[0]["newSize"], notes[0]["cast"]), ("close", "medium", ["mia"]))
        self.assertEqual(notes[0]["fix"], {"kind": "edit", "shotId": "b", "stillPrompt": "A medium shot of Mia, eyes wet"})

    def test_same_size_needs_the_same_person_and_a_named_size(self):
        self.assertEqual(check([shot("a", 3, "Close-up of Mia", cast=["mia"]), shot("b", 4, "Close-up of Tom", cast=["tom"])]), [])
        self.assertEqual(check([shot("a", 3, "Mia at the window", cast=["mia"]), shot("b", 4, "Mia again", cast=["mia"])]), [])
        self.assertEqual(check([shot("a", 3, "Insert shot of a key", cast=["mia"]), shot("b", 4, "Insert shot of a lock", cast=["mia"])]), [])

    def test_sizes_read_from_the_words(self):
        self.assertEqual(shot_size("Extreme close-up of an eye")[0], "extreme-close")
        self.assertEqual(shot_size("medium close-up, Mia smiles")[0], "medium-close")
        self.assertEqual(shot_size("Wide shot: the harbour, then a close-up later")[0], "wide")
        self.assertEqual(shot_size("Mia, waist-up, by the fire")[0], "medium")
        self.assertIsNone(shot_size("Mia's wide eyes"))
        self.assertIsNone(shot_size("a cute cub"))  # abbreviations count only in capitals
        self.assertEqual(shot_size("CU of the lock")[0], "close")

    def test_size_swap_keeps_a_capital_and_fixes_a_or_an(self):
        text = "An extreme close-up of an eye"
        found = shot_size(text)
        self.assertEqual(resized(text, found[1:], "medium"), "A medium shot of an eye")
        self.assertEqual(resized("a close-up of Mia", (2, 10), "wide"), "a wide shot of Mia")

    def test_readable_text_fights_and_hand_overs(self):
        notes = check([
            shot("a", 3, "Mia reads a handwritten letter by the window"),
            shot("b", 4, "Two knights fight on the bridge", "Swords clash"),
            shot("c", 2.5, "Tom hands the brass key to Mia"),
            shot("d", 3.5, "Tom carries her through the smoke"),
        ])
        self.assertEqual(codes(notes), [("text", "a"), ("fight", "b"), ("hand-over", "c"), ("fight", "d")])
        self.assertEqual(notes[0]["words"], ["handwritten", "letter"])
        self.assertEqual(notes[1]["fix"]["kind"], "rewrite")
        self.assertIn("No fight", notes[1]["fix"]["ask"])
        self.assertIn("the same length", notes[1]["fix"]["ask"])

    def test_negated_words_and_ordinary_words_are_not_flagged(self):
        self.assertEqual(check([
            shot("a", 3, "A quiet harbour at dawn, no text, no logos, no signs"),
            shot("b", 4, "Mia rests her hands on the table, without any writing"),
            shot("c", 2.5, "Mia holds the key in both hands and smiles"),
            shot("d", 3.5, "Tom designs a boat; a signal fire burns"),
        ]), [])

    def test_a_title_is_not_seen_so_it_is_not_checked(self):
        self.assertEqual(check([shot("a", 3, "Iris pours the tea at the kitchen table", title="After the Words"),
                                shot("b", 4, "A close-up of Jonah", title="The Fight Sign")]), [])

    def test_only_open_shots_are_flagged(self):
        notes = check([shot("a", 9, "Two men fight", open=False), shot("b", 3, "Two men fight")])
        self.assertEqual(codes(notes), [("fight", "b")])
        # A run of equal lengths with no open shot left is not flagged.
        self.assertEqual(check([shot(i, 4, open=False) for i in "abc"]), [])

    def test_rewrite_ask_joins_the_asks(self):
        ask = sc.rewrite_ask(["text", "fight", "text"])
        self.assertEqual(ask.count("No words"), 1)
        self.assertTrue(ask.startswith("Write this shot again.") and ask.endswith("the same length."))


class ProjectTests(StoreCase):
    def shots(self, project, rows):
        for title, still, seconds in rows:
            project = self.op(project, "add_shot", title=title, stillPrompt=still, motionPrompt="", seconds=seconds)
        return project

    def test_project_notes_skip_shots_with_a_picture_and_kept_notes(self):
        project = self.shots(self.new(), [("A", "Two men fight", 3), ("B", "A sign over the door", 4)])
        self.assertEqual([n["code"] for n in sc.check_project(project)], ["fight", "text"])
        # Keep as is: stored in flow.checksKept, not part of Undo; the note is left out (or marked with kept).
        key = sc.check_project(project)[0]["key"]
        project = self.op(project, "set_flow", checksKept=[key])
        self.assertEqual([n["code"] for n in sc.check_project(project)], ["text"])
        self.assertEqual([n["kept"] for n in sc.check_project(project, include_kept=True)], [True, False])
        # A shot with a picture is made already: not flagged.
        shot_b = project.shots[1]
        tid = new_id("t")
        rel = f"media/{shot_b.id}/{tid}/still.png"
        png(self.folder(project) / rel)

        def change(p, folder):
            s = p.shot(shot_b.id)
            s.takes.append(Take(id=tid, still=rel, origin="batch"))
            s.activeTake = tid

        project = self.store.mutate(project.id, None, change, "test_take", reversible=False)
        self.assertEqual(sc.check_project(project), [])

    def test_same_size_reads_the_cast_of_each_shot(self):
        project = self.op(self.new(), "add_reference", kind="character", name="Mia", description="a keeper")
        mia = project.references.characters[0].id
        project = self.shots(project, [("A", "Close-up of Mia", 3), ("B", "Close-up of Mia again", 4)])
        self.assertEqual(sc.check_project(project), [])  # not ticked in either shot
        for s in project.shots:
            project = self.op(project, "set_shot_cast", shotId=s.id, characters=[mia])
        self.assertEqual([n["code"] for n in sc.check_project(project)], ["same-size"])

    def test_a_bad_kept_key_is_refused(self):
        from backend_service.storyboard.ops import OpError

        project = self.new()
        with self.assertRaises((OpError, ValueError)):
            self.op(project, "set_flow", checksKept=["Bad Key"])

    def test_route(self):
        from unittest import mock

        from backend_service.routes import storyboard, storyboard_flow

        project = self.shots(self.new(), [("A", "Two men fight", 3)])
        app = FastAPI()
        app.include_router(storyboard_flow.router)
        patch = mock.patch.object(storyboard, "get_store", return_value=self.store)
        patch.start()
        self.addCleanup(patch.stop)
        body = TestClient(app).get(f"/api/storyboard/projects/{project.id}/shot-checks").json()
        self.assertEqual(body["revision"], project.revision)
        self.assertEqual([n["code"] for n in body["notes"]], ["fight"])
        self.assertEqual(body["limits"], {"seconds": 5.0, "speechSeconds": 8.0})


class RestTests(StoreCase):
    """"Do the rest for me" fixes the checks once, before any shot picture, in one op."""

    def setUp(self):
        super().setUp()
        rest._CHECKS_FIXED.clear()  # noqa: SLF001
        self.addCleanup(rest._CHECKS_FIXED.clear)  # noqa: SLF001
        self.asks: list[tuple[str, str]] = []
        self.pictures: list[str] = []

    def rewrite(self, shot, ask):
        self.asks.append((shot.id, ask))
        return {"shot": {"title": shot.title, "stillPrompt": "Mia waits by the bridge, the knights gone",
                         "motionPrompt": "Mist moves", "seconds": 99}}

    def film(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True, castSkipped=True)
        for still in ("Wide shot of a bridge", "Two knights fight on the bridge", "Wide shot of the river"):
            project = self.op(project, "add_shot", title="t", stillPrompt=still, motionPrompt="", seconds=4)
        return project

    def adapter(self, loaded=True):
        return RestAdapter(jobs=lambda pid: [], starter=lambda *a: None, can_make=lambda: None, store=self.store,
                           can_write=lambda: loaded, rewrite=self.rewrite,
                           picture_starter=lambda req, store, pid: self.pictures.append(pid))

    def test_the_run_varies_lengths_and_asks_the_writer_once_in_one_op(self):
        project = self.film()
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertIsNotNone(view.act)
        undo_before = len(project.undoStack)
        view.act(None)
        project = self.store.load(project.id)
        self.assertEqual(len(project.undoStack), undo_before + 1)  # one Undo
        self.assertEqual([s.seconds for s in project.shots], [3.0, 5.0, 4.0])
        self.assertEqual(project.shots[1].stillPrompt, "Mia waits by the bridge, the knights gone")
        self.assertEqual(len(self.asks), 1)
        self.assertIn("No fight", self.asks[0][1])
        # Once: the next read goes on to the pictures.
        self.assertEqual(self.pictures, [])
        self.adapter().read(goal="", project_id=project.id).act(None)
        self.assertEqual((self.pictures, len(self.asks)), ([project.id], 1))

    def test_a_beat_cut_keeps_its_lengths_and_a_new_length_moves_its_out_point(self):
        """B1573: the check fixes changed 17 beat-cut shots to 2.5 s and left their out points at 3.6 s."""
        from backend_service.storyboard.models import Song

        project = self.op(self.new(), "set_flow", styleSkipped=True, castSkipped=True)
        project = self.op(project, "apply_plan", mode="replace", shots=[
            {"title": "verse", "stillPrompt": f"Wide shot of the city {i}", "seconds": 3.6, "trimOut": 3.6}
            for i in range(4)])
        self.assertEqual([n["code"] for n in checks_to_fix(project, lambda: False)], ["equal-run"])  # no song yet

        def change(p, folder):
            p.song = Song(path="media/song/a.wav", seconds=14.4)

        project = self.store.mutate(project.id, None, change, "test_song")
        self.assertEqual(checks_to_fix(project, lambda: False), [])
        # A length set by hand keeps the clip cut at it: the out point follows when it was the old length.
        first = project.shots[0].id
        project = self.op(project, "set_lengths", seconds={first: 2.4})
        self.assertEqual((project.shots[0].seconds, project.shots[0].trimOut), (2.4, 2.4))
        project = self.op(project, "plan_changes", edits=[{"shotId": first, "seconds": 3.0}])
        self.assertEqual((project.shots[0].seconds, project.shots[0].trimOut), (3.0, 3.0))

    def test_without_a_writer_only_the_app_fixes_are_made(self):
        project = self.film()
        self.assertEqual([n["code"] for n in checks_to_fix(project, lambda: False)], ["equal-run"])
        fix_checks(None, self.store, project.id, lambda: False, self.rewrite)
        project = self.store.load(project.id)
        self.assertEqual(self.asks, [])
        self.assertEqual(project.shots[1].stillPrompt, "Two knights fight on the bridge")
        self.assertEqual([s.seconds for s in project.shots], [3.0, 5.0, 4.0])

    def test_a_rewrite_that_returns_the_same_words_makes_no_op(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True, castSkipped=True)
        project = self.op(project, "add_shot", title="t", stillPrompt="Two knights fight on the bridge", seconds=4)
        undo_before = len(project.undoStack)
        fix_checks(None, self.store, project.id, lambda: True,
                   lambda shot, ask: {"shot": {"title": shot.title, "stillPrompt": shot.stillPrompt,
                                               "motionPrompt": shot.motionPrompt}})
        self.assertEqual(len(self.store.load(project.id).undoStack), undo_before)

    def test_long_shots_are_left_to_the_owner(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True, castSkipped=True)
        project = self.op(project, "add_shot", title="t", stillPrompt="A wide shot of the sea", seconds=9)
        self.assertEqual(checks_to_fix(project, lambda: True), [])
        self.adapter().read(goal="", project_id=project.id).act(None)
        self.assertEqual((self.pictures, self.store.load(project.id).shots[0].seconds), ([project.id], 9))

    def test_a_writer_that_cannot_answer_leaves_the_shot_and_the_run_goes_on(self):
        from backend_service.storyboard.planner import PlanError

        def busy(shot, ask):
            raise PlanError("busy", "busy")

        project = self.film()
        fix_checks(None, self.store, project.id, lambda: True, busy)
        project = self.store.load(project.id)
        self.assertEqual(project.shots[1].stillPrompt, "Two knights fight on the bridge")
        self.assertEqual([s.seconds for s in project.shots], [3.0, 5.0, 4.0])
        self.assertEqual(checks_to_fix(project, lambda: True), [])


if __name__ == "__main__":
    unittest.main()
