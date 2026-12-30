"""Do the rest for me (WP9): the lead's Keep going run with the rest's job (``keep_going/rest.py``).

The steps not done, in order, the first candidate picked and marked "Writer's pick", the takes and music the run made
marked too, the owner's skips kept, a stop before Export, and the same controller (Stop, Carry on, the nudge cap).
No model runs: the controller gets fake hooks and the candidate maker is stood in.
"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.keep_going.controller import KeepGoing
from backend_service.keep_going.nudge import TurnOutcome
from backend_service.keep_going import rest
from backend_service.keep_going.rest import RestAdapter, order_refusal, plan
from backend_service.keep_going.project_state import film_state
from backend_service.lead.guard import LeadGuard
from backend_service.storyboard.models import BatchRecord, Take, new_id
from backend_service.storyboard.store import to_format_3
from backend_service.storyboard.models import dump
from tests.storyboard_fixtures import StoreCase, png
from tests.test_keep_going_controller import FakeHooks


def can_make():
    return None  # a music model can run here


def no_music():
    return "no music model is installed"


class RestCase(StoreCase):
    def setUp(self):
        super().setUp()
        self.jobs: list = []
        self.started: list[str] = []
        # B1556: the sound and speech checks read the models and voices installed on this computer; a run here
        # finds none, whatever the machine has.
        for name, value in (("_cached_sound_model", lambda project: (None, "No sound model is installed.")),
                            ("_cached_no_speech", lambda: "No voice is ready.")):
            patcher = mock.patch.object(rest, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def adapter(self, music=can_make):
        return RestAdapter(jobs=lambda pid: [j for j in self.jobs if j.projectId == pid],
                           starter=lambda req, project, ref_id: self.started.append(ref_id), can_make=music,
                           store=self.store)

    def film(self, project):
        return film_state(project, self.folder(project))

    def plan(self, project, music=can_make):
        return plan(project, self.film(project), music)

    def candidate(self, project, ref_id, n=2):
        for i in range(n):
            path = png(self.src / f"c-{ref_id}-{i}-{time.time_ns()}.png", (20 * i, 40, 60))
            project = self.op(project, "add_own_candidate", refId=ref_id, source=str(path))
        return project

    def ref(self, project, kind, name="", description=""):
        project = self.op(project, "add_reference", kind=kind, name=name, description=description)
        group = {"style": "styles", "character": "characters", "place": "places"}[kind]
        return project, getattr(project.references, group)[-1].id

    def take(self, project, shot_index=0, clip=False, created=None):
        """A take made by a batch: a still (and a clip), active."""
        shot = project.shots[shot_index]
        tid = new_id("t")
        rel_still = f"media/{shot.id}/{tid}/still.png"
        png(self.folder(project) / rel_still, (5, 5, 5))

        def change(p, folder):
            s = p.shot(shot.id) if hasattr(p, "shot") else next(x for x in p.shots if x.id == shot.id)
            s.takes.append(Take(id=tid, still=rel_still, createdAt=created or time.time(), origin="batch"))
            s.activeTake = tid
            s.status = "done"

        return self.store.mutate(project.id, None, change, "test_take", reversible=False), tid


class PlanTests(RestCase):
    def test_order_and_skips(self):
        project = self.new()
        steps = self.plan(project)
        self.assertEqual([s["id"] for s in steps["steps"]], ["style", "cast", "shots", "pictures", "clips", "timeline"])
        states = {s["id"]: s["state"] for s in steps["steps"]}
        # No style picked: to do; no characters: the run invents no cast.
        self.assertEqual((states["style"], states["cast"], steps["current"]), ("todo", "skipped", "style"))
        project = self.op(project, "set_flow", styleSkipped=True)
        self.assertEqual(self.plan(project)["current"], "shots")

    def test_cast_skipped_by_the_owner_stays_skipped_and_an_empty_card_is_not_cast(self):
        project = self.op(self.new(), "set_flow", castSkipped=True, styleSkipped=True)
        project, _empty = self.ref(project, "character")
        self.assertEqual({s["id"]: s["state"] for s in self.plan(project)["steps"]}["cast"], "skipped")

    def test_a_character_without_a_picture_is_to_do_and_done_once_picked(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        project, cid = self.ref(project, "character", "Elara", "a lighthouse keeper")
        self.assertEqual(self.plan(project)["current"], "cast")
        project = self.candidate(project, cid, 1)
        project = self.op(project, "pick_candidate", refId=cid, candidateId=project.reference(cid).candidates[0].id)
        self.assertEqual({s["id"]: s["state"] for s in self.plan(project)["steps"]}["cast"], "done")

    def test_music_skipped_when_the_film_has_none_or_none_can_be_made(self):
        project = self.new(shots=1)
        timeline = lambda p, m=can_make: {s["id"]: s["state"] for s in self.plan(p, m)["steps"]}["timeline"]  # noqa: E731
        self.assertEqual(timeline(project), "todo")
        self.assertEqual(timeline(project, no_music), "skipped")
        project = self.op(project, "edit_project", defaults={"musicModel": "none"})
        self.assertEqual(timeline(project), "skipped")

    def test_clips_are_not_done_while_no_shot_has_its_picture(self):
        """Run 2 bug 6: the steps read Clips "done" while no shot had a picture yet."""
        project = self.op(self.new(shots=2), "set_flow", styleSkipped=True)
        states = {s["id"]: s["state"] for s in self.plan(project)["steps"]}
        self.assertEqual((states["pictures"], states["clips"]), ("todo", "todo"))
        project, _tid = self.take(project, 0)
        project, _tid = self.take(project, 1)
        states = {s["id"]: s["state"] for s in self.plan(project)["steps"]}
        self.assertEqual((states["pictures"], states["clips"]), ("done", "todo"))

    def test_shots_must_match_the_film_length(self):
        project = self.op(self.new(shots=2), "set_flow", styleSkipped=True)
        project = self.op(project, "set_plan", filmSeconds=30)
        self.assertEqual(self.plan(project)["current"], "shots")
        ids = [s.id for s in project.shots]
        project = self.op(project, "set_lengths", seconds={ids[0]: 15, ids[1]: 15})
        self.assertEqual(self.plan(project)["current"], "pictures")


class OrderTests(RestCase):
    """Run 2, film B: the lead wrote the shots and queued their pictures before any style or cast picture existed, so
    no shot used the cast. The run now keeps the flow's order: style picked, cast made and picked, shots with their
    cast, then the shot pictures with those pictures."""

    def guard(self, project_id):
        def step():
            project = self.store.load(project_id)
            return self.plan(project)["current"]
        return LeadGuard(project_id, lambda kind: ["m"], rest_step=step)

    def pick(self, project, ref_id):
        project = self.candidate(project, ref_id, 1)
        return self.op(project, "pick_candidate", refId=ref_id, candidateId=project.reference(ref_id).candidates[0].id)

    def test_no_shot_and_no_shot_picture_before_the_style_and_cast_pictures(self):
        project = self.new()
        project, style = self.ref(project, "style", "Look", "warm orchard light")
        project, ada = self.ref(project, "character", "Ada", "a young beekeeper")
        guard = self.guard(project.id)
        add = {"action": "add", "project_id": project.id, "revision": project.revision}
        make = {"project_id": project.id, "revision": project.revision, "what": "still"}
        for call, args in (("storyboard_shot", add), ("storyboard_generate", make)):
            refusal = guard.check(call, args)
            self.assertIsNotNone(refusal, call)
            self.assertIn("style step", refusal.text)
        project = self.pick(project, style)
        self.assertIn("cast step", guard.check("storyboard_generate", make).text)
        self.assertIsNotNone(guard.check("storyboard_shot", add))
        self.assertIsNone(guard.check("storyboard_shot", {**add, "action": "edit"}))  # an owner's shot may be edited
        project = self.pick(project, ada)
        self.assertIsNone(guard.check("storyboard_shot", add))  # the shots now
        self.assertIn("shots step", guard.check("storyboard_generate", make).text)
        project = self.op(project, "add_shot", title="The swarm", stillPrompt="Ada lifts the swarm from the branch",
                          motionPrompt="bees drift", referenceImages=[ada])
        self.assertIsNone(guard.check("storyboard_generate", make))

    def test_no_run_holds_nothing_back(self):
        guard = LeadGuard("p1", lambda kind: ["m"])
        self.assertIsNone(guard.check("storyboard_generate", {"project_id": "p1", "what": "still"}))

    def test_a_shot_that_names_a_cast_member_gets_their_picture_before_its_own(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        project, ada = self.ref(project, "character", "Ada", "a young beekeeper")
        project, felix = self.ref(project, "character", "Felix", "her old neighbour")
        project = self.pick(self.pick(project, ada), felix)
        project = self.op(project, "add_shot", title="The swarm", stillPrompt="Ada holds the box while felix watches",
                          motionPrompt="bees drift")
        project = self.op(project, "add_shot", title="The tree", stillPrompt="An apple tree at dusk", motionPrompt="")
        steps = self.plan(project)
        self.assertEqual(steps["current"], "shots")
        view = self.adapter().read(goal="x", project_id=project.id)
        self.assertIsNotNone(view.act)
        self.assertFalse(view.next_step)  # the app ties the cast itself; no turn for the writer
        view.act(None)
        project = self.store.load(project.id)
        self.assertEqual([s.referenceImages for s in project.shots], [[ada, felix], []])
        self.assertEqual(self.plan(project)["current"], "pictures")


class ShotCountTests(RestCase):
    def test_the_shots_nudge_gives_the_count_the_brief_asks_for(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        project = self.op(project, "set_plan", brief="Ada takes a swarm, in two shots.", filmSeconds=10)
        nudge = self.adapter().read(goal="x", project_id=project.id).next_step
        self.assertIn("The brief asks for 2 shots: write exactly 2.", nudge)


class RendersNextTests(RestCase):
    """B1525 run fix 11: the run tells the chat room when its next move is a render of the app's own."""

    def test_the_next_characters_pictures_are_a_render_and_writing_is_not(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        adapter = self.adapter()
        self.assertFalse(adapter.renders_next(project.id))  # no cast yet: the writer suggests one first
        project, first = self.ref(project, "character", "Iris", "a retired keeper")
        project, second = self.ref(project, "character", "Jonah", "her son")
        self.assertTrue(adapter.renders_next(project.id))
        project = self.candidate(project, first, 1)
        project = self.op(project, "pick_candidate", refId=first, candidateId=project.reference(first).candidates[0].id)
        self.assertTrue(adapter.renders_next(project.id))  # Jonah's picture next
        project = self.candidate(project, second, 1)
        project = self.op(project, "pick_candidate", refId=second, candidateId=project.reference(second).candidates[0].id)
        self.assertFalse(adapter.renders_next(project.id))  # the shots next: the writer's turn


class WriterCastTests(RestCase):
    """D0244: a film with no cast and a chat model loaded gets the writer's cast; one picture each, the first picked."""

    def setUp(self):
        super().setUp()
        rest._CAST_ASKED.clear()  # noqa: SLF001
        self.addCleanup(rest._CAST_ASKED.clear)  # noqa: SLF001
        self.asked: list[str] = []

    def writer(self, characters):
        def write(req, project, folder):
            self.asked.append(project.id)
            return characters
        return write

    def cast_adapter(self, characters, loaded=True):
        return RestAdapter(jobs=lambda pid: [j for j in self.jobs if j.projectId == pid],
                           starter=lambda req, project, ref_id: self.started.append(ref_id), can_make=can_make,
                           store=self.store, can_write=lambda: loaded, writer=self.writer(characters))

    def cast_state(self, project, loaded=True):
        return {s["id"]: s["state"] for s in plan(project, self.film(project), can_make, lambda: loaded)["steps"]}["cast"]

    def test_no_chat_model_or_a_cast_the_owner_skipped_stays_skipped(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        self.assertEqual(self.cast_state(project, loaded=False), "skipped")
        self.assertEqual(self.cast_state(project), "todo")
        project = self.op(project, "set_flow", castSkipped=True)
        self.assertEqual(self.cast_state(project), "skipped")
        view = self.cast_adapter([{"name": "Elara", "description": "a keeper"}]).read(goal="", project_id=project.id)
        self.assertIsNone(view.act)
        self.assertEqual(self.asked, [])

    def test_the_writer_cast_is_added_then_each_gets_one_picture_and_the_first_is_picked(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        adapter = self.cast_adapter([{"name": "Elara", "description": "a keeper in a yellow coat", "inEveryShot": True},
                                     {"name": "Tomas", "description": "a fisherman"}])
        adapter.read(goal="", project_id=project.id).act(None)
        project = self.store.load(project.id)
        names = [r.name for r in project.references.characters]
        self.assertEqual(names, ["Elara", "Tomas"])
        self.assertEqual(self.asked, [project.id])
        self.assertTrue(project.undoStack)  # one Undo, as the Cast step's suggestion
        # Next: one picture of the first character, made by the app.
        adapter.read(goal="", project_id=project.id).act(None)
        self.assertEqual(self.started, [project.references.characters[0].id])
        cid = project.references.characters[0].id
        project = self.candidate(project, cid, 1)
        adapter.read(goal="", project_id=project.id).act(None)
        project = self.store.load(project.id)
        picked = project.reference(cid).picked
        self.assertIn(picked, project.flow.writerPicks)
        # The writer is asked once only.
        self.assertEqual(self.asked, [project.id])

    def test_a_writer_that_finds_no_one_leaves_the_cast_skipped(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        adapter = self.cast_adapter([])
        adapter.read(goal="", project_id=project.id).act(None)
        project = self.store.load(project.id)
        self.assertEqual(project.references.characters, [])
        self.assertEqual(self.cast_state(project), "skipped")
        self.assertEqual(plan(project, self.film(project), can_make, lambda: True)["current"], "shots")

    def test_the_app_adapter_reads_the_loaded_chat_model(self):
        from backend_service.keep_going.adapters import adapter_for

        state = SimpleNamespace(runtime=SimpleNamespace(loaded_model=None))
        adapter = adapter_for("rest", state)
        self.assertFalse(adapter._can_write())  # noqa: SLF001
        state.runtime.loaded_model = SimpleNamespace(name="chat")
        self.assertTrue(adapter._can_write())  # noqa: SLF001
        self.assertIsNone(adapter_for("rest")._can_write)  # noqa: SLF001 - no app state: no writer

    def test_the_real_writer_route_is_the_cast_steps_suggestion(self):
        from unittest import mock

        project = self.op(self.new(), "set_flow", styleSkipped=True)
        reply = {"characters": [{"name": "Elara", "description": "a keeper", "inEveryShot": True}], "model": "m", "seconds": 1}
        req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        with mock.patch("backend_service.storyboard.planner_cast.suggest_cast", return_value=reply) as suggest:
            self.assertEqual(rest.suggest_cast(req, project, self.folder(project)), reply["characters"])
        suggest.assert_called_once()
        from backend_service.storyboard.planner import PlanError

        with mock.patch("backend_service.storyboard.planner_cast.suggest_cast", side_effect=PlanError("none", "bad-reply")):
            self.assertEqual(rest.suggest_cast(req, project, self.folder(project)), [])
        with mock.patch("backend_service.storyboard.planner_cast.suggest_cast", side_effect=PlanError("busy", "busy")):
            with self.assertRaises(PlanError):
                rest.suggest_cast(req, project, self.folder(project))


class AdapterTests(RestCase):
    def test_first_candidate_is_picked_and_marked_then_the_owner_pick_clears_the_mark(self):
        project, sid = self.ref(self.new(), "style", "Look", "foggy blue dawn")
        project = self.candidate(project, sid, 3)
        first, second = [c.id for c in project.reference(sid).candidates[:2]]
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertIsNotNone(view.act)
        view.act(None)
        project = self.store.load(project.id)
        ref = project.reference(sid)
        self.assertEqual((ref.picked, ref.images[0].path), (first, ref.candidates[0].path))
        self.assertIn(first, project.flow.writerPicks)
        self.assertEqual(self.plan(project)["current"], "shots")
        # The owner picks another: the writer's mark goes.
        project = self.op(project, "pick_candidate", refId=sid, candidateId=second)
        self.assertNotIn(first, project.flow.writerPicks)
        # Undo of the writer's pick is the owner's: it is one undo entry like their own.
        self.assertTrue(project.undoStack)

    def test_words_and_no_candidates_start_pictures_and_wait_while_they_are_made(self):
        project, sid = self.ref(self.new(), "style", "Look", "foggy blue dawn")
        adapter = self.adapter()
        view = adapter.read(goal="", project_id=project.id)
        view.act(None)
        self.assertEqual(self.started, [sid])
        self.jobs.append(SimpleNamespace(id="cj_1", projectId=project.id, refId=sid, state="running", error=None))
        self.assertTrue(adapter.busy(project.id))
        view = adapter.read(goal="", project_id=project.id)
        self.assertTrue(view.wait)
        self.assertIsNone(view.act)

    def test_a_failed_job_of_this_run_stops_once_and_carry_on_tries_again(self):
        project, sid = self.ref(self.new(), "style", "Look", "foggy blue dawn")
        rest._STARTED[(project.id, sid)] = "cj_9"  # noqa: SLF001 - as start_candidates records it
        self.jobs.append(SimpleNamespace(id="cj_9", projectId=project.id, refId=sid, state="failed",
                                         error="No picture model is installed."))
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertEqual(view.before_nudge, ("step_failed", "No picture model is installed."))
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertIsNotNone(view.act)  # Carry on: a new try

    def test_a_style_with_no_words_is_the_writers_and_a_named_only_character_too(self):
        project = self.new()
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertIsNone(view.act)
        self.assertIn('add_ref', view.next_step)
        self.assertIn('"style"', view.next_step)
        self.assertIn("Never render or export", view.summary)
        project = self.op(project, "set_flow", styleSkipped=True)
        project, cid = self.ref(project, "character", "Elara")
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertIn(f"ref_id {cid}", view.next_step)

    def test_shots_step_names_the_length_and_the_cast(self):
        project = self.op(self.new(), "set_plan", brief="A keeper and her light.", filmSeconds=60)
        project, cid = self.ref(project, "character", "Elara", "a keeper")
        project = self.candidate(project, cid, 1)
        project = self.op(project, "pick_candidate", refId=cid, candidateId=project.reference(cid).candidates[0].id)
        project = self.op(project, "set_flow", styleSkipped=True)
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertIn("storyboard_shot add", view.next_step)
        self.assertIn("60 s", view.next_step)
        self.assertIn(f"Elara = {cid}", view.next_step)

    def test_shots_cut_to_a_song_are_asked_for_ten_at_a_time_with_their_song_time_and_lyric(self):
        """B1568: the cut plan's 63 blank shots were asked for at once with no song time or lyric."""
        from backend_service.storyboard.models import Song, SongSection

        project = self.op(self.new(), "set_plan", brief="A music video about a raptor.")
        project = self.op(project, "set_flow", styleSkipped=True, castSkipped=True)
        project = self.op(project, "apply_plan", mode="replace", shots=[
            {"title": f"verse {i}", "stillPrompt": "", "seconds": 3.0, "trimOut": 3.0} for i in range(12)])

        def change(p, folder):
            p.song = Song(path="media/song/a.wav", seconds=36.0, lyrics=["Coins in the rain", "Rocket to the moon"],
                          sections=[SongSection(start=0, end=6, label="intro"), SongSection(start=6, end=36, label="verse")])

        self.store.mutate(project.id, None, change, "test_song")
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertIn("these 10 shots", view.next_step)
        self.assertIn("shot 1 (shot_id", view.next_step)
        self.assertIn("0:00 to 0:03 in the song, intro, no words sung", view.next_step)
        self.assertIn('sung: "Coins in the rain"', view.next_step)
        self.assertIn("The other 2 come next.", view.next_step)
        self.assertNotIn("shot 11 (", view.next_step)

    def test_a_lone_lead_is_left_out_of_written_shots_whose_words_do_not_show_him(self):
        """B1570: the lone CryptoRaptor (in every shot) was pasted onto the newspaper close-up and into the screens."""
        project = self.op(self.new(), "set_plan", brief="A music video about a raptor.")
        project, cid = self.ref(project, "character", "CryptoRaptor", "a green velociraptor rapper in a black cap")
        project = self.op(project, "edit_reference", refId=cid, inEveryShot=True)
        project = self.op(project, "set_flow", styleSkipped=True)
        words = ["Close-up of a newspaper headline about coins", "The raptor raps on a rooftop at night",
                 "Wide shot of a wall of trading screens", "CryptoRaptor walks through the rain", ""]
        project = self.op(project, "apply_plan", mode="replace", shots=[
            {"title": "Part", "stillPrompt": w, "seconds": 3.0} for w in words])
        shots = sorted(project.shots, key=lambda s: s.order)
        self.assertEqual(rest._unseen(project), {shots[0].id: [cid], shots[2].id: [cid]})
        rest.tie_cast(self.store, project.id)
        project = self.store.load(project.id)
        out = {s.id: s.castOut for s in project.shots}
        self.assertEqual([out[s.id] for s in shots], [[cid], [], [cid], [], []])
        self.assertEqual(rest._unseen(project), {})

        # He or she counts for the only character; a shot with a picture is never changed.
        from backend_service.storyboard import cast

        self.assertTrue(cast.implied(project, project.reference(cid), "He turns to the camera"))
        self.assertFalse(cast.implied(project, project.reference(cid), "A bull and a bear fight"))

    def test_a_tick_the_writer_gives_a_shot_without_people_is_dropped_an_owners_tick_stays(self):
        """B1699: the writer ticked the lead for a wide view of a lighthouse in a storm, and she stood in the picture."""
        from backend_service.lead.guard import LEAD_PROJECT, LeadGuard
        from backend_service.mcp_bridge import tools  # noqa: F401 - first: the two modules import each other
        from backend_service.mcp_bridge import storyboard_tools

        project = self.op(self.new(), "set_plan", brief="A lighthouse keeper guides a boat home.")
        project, maren = self.ref(project, "character", "Maren", "a lighthouse keeper with short silver hair")
        project, erik = self.ref(project, "character", "Erik", "a young man in an oilskin jacket")
        project = self.op(project, "edit_reference", refId=maren, inEveryShot=True)
        project = self.op(project, "set_flow", styleSkipped=True)
        storm = "Exterior wide shot of the lighthouse on a rocky headland. Huge waves crash against the rocks in the rain."

        def lead(step, **args):
            with mock.patch.object(storyboard_tools, "_store", lambda: self.store):
                self.assertIsNone(LeadGuard(project.id, rest_step=lambda: step).check("storyboard_shot", args))
                token = LEAD_PROJECT.set(project.id)
                try:
                    storyboard_tools.storyboard_shot(None, {"project_id": project.id, "revision": self.store.load(project.id).revision, **args})
                finally:
                    LEAD_PROJECT.reset(token)
            return sorted(self.store.load(project.id).shots, key=lambda s: s.order)

        def add(step, words, ticks):
            return lead(step, action="add", fields={"title": "Part", "stillPrompt": words, "referenceImages": ticks})[-1]

        self.assertEqual(add("shots", storm, [maren]).referenceImages, [])
        for words in ("Maren lights the lamp in the tower.", "The keeper on the stairs of the tower, lantern raised.",
                      "Close-up of two hands on the wheel of the lamp.", "Der Leuchtturm im Sturm, hohe Wellen."):
            self.assertEqual(add("shots", words, [maren]).referenceImages, [maren], words)
        self.assertEqual(add("shots", storm, [maren, erik]).referenceImages, [erik])  # only one for every shot
        asked = add(None, storm, [maren])  # outside a run, the owner asked for it in the chat
        self.assertEqual(asked.referenceImages, [maren])
        kept = lead("shots", action="edit", shot_id=asked.id, fields={"referenceImages": [maren, erik]})[-1]
        self.assertEqual(kept.referenceImages, [maren, erik])  # a tick it had stays

        rest.tie_cast(self.store, project.id)
        first = sorted(self.store.load(project.id).shots, key=lambda s: s.order)[0]
        self.assertEqual((first.referenceImages, first.castOut), ([], [maren]))

    def test_shots_length_step_names_the_floor_of_shots_with_lines(self):
        # Check 17 Dec (bug O): the lead cut a speaking shot to 4 s, the app lengthened it back to 5 s for its line,
        # and the same "the shots run 21 s" ask came back twice.
        project = self.op(self.new(shots=2), "set_plan", brief="A keeper and her son.", filmSeconds=20)
        project = self.op(project, "set_flow", styleSkipped=True, castSkipped=True)
        project = self.op(project, "set_lines", shotId=project.shots[1].id,
                          lines=[{"speaker": "", "text": "I won't ask again. But the door is open."}])
        view = self.adapter().read(goal="", project_id=project.id)
        self.assertIn("The shots run", view.next_step)
        self.assertIn("shot 2 at least 5 s", view.next_step)
        self.assertNotIn("shot 1 at least", view.next_step)
        self.assertIn("Change the other shots.", view.next_step)

    def test_the_pictures_and_the_clips_are_the_apps(self):
        # B1525 fix C: once the shots are written, their pictures and clips need no writing: the app starts them itself.
        project = self.op(self.new(shots=2), "set_flow", styleSkipped=True, castSkipped=True)
        started: list[str] = []
        adapter = RestAdapter(jobs=lambda pid: [], starter=lambda *a: None, can_make=can_make, store=self.store,
                              picture_starter=lambda req, store, pid: started.append(f"pictures of {pid}"),
                              clip_starter=lambda req, store, pid: started.append(pid))
        self.assertTrue(adapter.renders_next(project.id))
        adapter.read(goal="", project_id=project.id).act(None)
        self.assertEqual([started.pop()], [f"pictures of {project.id}"])
        project, _ = self.take(project, 0)
        project, _ = self.take(project, 1)
        self.assertTrue(adapter.renders_next(project.id))  # the writer stays out between pictures and clips
        view = adapter.read(goal="", project_id=project.id, since=time.time() + 60)
        self.assertIsNotNone(view.act)
        view.act(None)
        self.assertEqual(started, [project.id])

    def test_the_apps_clip_batches_failing_stop_the_run_once(self):
        project = self.op(self.new(shots=1), "set_flow", styleSkipped=True, castSkipped=True)
        project, _ = self.take(project, 0)

        def change(p, _f):
            p.batches.append(BatchRecord(id="b1", what="clip", state="failed", createdAt=time.time()))

        project = self.store.mutate(project.id, None, change, "test", reversible=False)
        with rest._LOCK:  # noqa: SLF001
            rest._BATCHES_STARTED[project.id] = ["b1"]  # noqa: SLF001
        adapter = RestAdapter(jobs=lambda pid: [], starter=lambda *a: None, can_make=can_make, store=self.store,
                              clip_starter=lambda *a: None)
        view = adapter.read(goal="", project_id=project.id, since=time.time() + 60)
        self.assertEqual(view.before_nudge, (rest.FAILED, "Some clips could not be made. Check them on the Clips step."))
        self.assertIsNotNone(adapter.read(goal="", project_id=project.id, since=time.time() + 60).act)  # once

    def test_start_clips_starts_the_clips_left_at_their_clip_size(self):
        project = self.op(self.new(shots=2), "set_flow", styleSkipped=True, castSkipped=True)
        project, _ = self.take(project, 0)
        project, _ = self.take(project, 1)
        project = self.op(project, "set_clip_size", size="draft", shotIds=[project.shots[0].id])
        project = self.op(project, "set_clip_size", size="full", shotIds=[project.shots[1].id])
        calls = []

        class FakeBatch:
            def __init__(self, n):
                self.id = f"b{n}"

        def fake_start(request, pid, revision, what, shot_ids, force, draft):
            calls.append((what, shot_ids, draft))
            return FakeBatch(len(calls))

        import backend_service.mcp_bridge.tools  # noqa: F401 - loads storyboard_tools, patched below
        import backend_service.routes.storyboard  # noqa: F401

        with mock.patch("backend_service.routes.storyboard.start_batch", fake_start), \
                mock.patch("backend_service.mcp_bridge.storyboard_tools._store", return_value=self.store):
            rest.start_clips(None, self.store, project.id)
        self.assertEqual(calls, [("clip", [project.shots[0].id], True), ("clip", [project.shots[1].id], False)])
        self.assertEqual(rest._BATCHES_STARTED[project.id], ["b1", "b2"])  # noqa: SLF001

    def test_the_app_makes_the_music_after_the_lines_and_the_ambience(self):
        # B1525 fix C: the music needs no writing (the brief's words, as Make music on the Timeline), so the writer
        # that stepped aside for the lines and the ambience stays out.
        project = self.op(self.new(shots=1), "set_flow", styleSkipped=True, castSkipped=True)
        project, _ = self.take(project, 0)
        made: list[str] = []
        adapter = RestAdapter(jobs=lambda pid: [], starter=lambda *a: None, can_make=can_make, store=self.store,
                              music_starter=lambda req, store, pid: made.append(pid))
        with mock.patch.object(rest, "_clips_left", return_value=[]):
            self.assertEqual(plan(project, self.film(project), can_make)["current"], "timeline")
            self.assertTrue(adapter.renders_next(project.id))
            view = adapter.read(goal="", project_id=project.id, since=time.time() + 60)
            view.act(None)
            self.assertEqual(made, [project.id])
            with rest._LOCK:  # noqa: SLF001
                rest._MUSIC[project.id] = {"state": "running", "error": None}  # noqa: SLF001
            self.assertTrue(adapter.busy(project.id))
            with rest._LOCK:  # noqa: SLF001
                rest._MUSIC[project.id] = {"state": "failed", "error": "No music model can run here."}  # noqa: SLF001
            self.assertEqual(adapter.read(goal="", project_id=project.id, since=time.time() + 60).before_nudge,
                             (rest.FAILED, "No music model can run here."))
            self.assertFalse(adapter.busy(project.id))

    def test_takes_made_by_the_run_are_marked_and_the_owner_pick_clears_them(self):
        project = self.op(self.new(shots=1), "set_flow", styleSkipped=True)
        since = time.time() - 1
        project, old = self.take(project, 0, created=since - 100)  # made before the run: never marked
        project, tid = self.take(project, 0)
        view = self.adapter().read(goal="", project_id=project.id, since=since)
        view.act(None)
        project = self.store.load(project.id)
        self.assertEqual(project.flow.writerPicks, [tid])
        project = self.op(project, "pick_take", shotId=project.shots[0].id, takeId=old)
        self.assertEqual(project.flow.writerPicks, [])

    def test_everything_before_export_done_stops_the_run(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        project = self.op(project, "edit_project", defaults={"musicModel": "none"})
        with mock.patch.object(rest, "_clips_left", return_value=[]), \
                mock.patch.object(rest, "_pictures_left", return_value=[]), \
                mock.patch("backend_service.storyboard.stages._shots", return_value={"status": "done"}):
            project = self.op(project, "add_shot", title="one", stillPrompt="sea")
            view = self.adapter().read(goal="", project_id=project.id)
        self.assertEqual((view.complete, view.before_nudge), ("complete_rest", ("complete_rest", None)))


class ControllerTests(RestCase):
    def setUp(self):
        super().setUp()
        self.tmp2 = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp2.cleanup)
        self.hooks = FakeHooks()
        self.adapt = self.adapter()
        self.ctrl = KeepGoing(Path(self.tmp2.name) / "runs.json", self.hooks, threaded=False,
                              adapters=lambda name: self.adapt if name == "rest" else None)

    def test_picks_need_no_turn_then_the_writer_is_nudged_and_stop_ends_it(self):
        project, sid = self.ref(self.new(), "style", "Look", "foggy")
        project = self.candidate(project, sid, 2)
        project, cid = self.ref(project, "character", "Elara", "a keeper")
        project = self.candidate(project, cid, 2)
        sess = f"lead-{project.id}"
        self.ctrl.start(sess, grant_mode="auto", hours=2, app_request=object(), project_id=project.id,
                        goal="A keeper.", template={}, adapter="rest")
        project = self.store.load(project.id)
        self.assertTrue(project.reference(sid).picked and project.reference(cid).picked)
        self.assertEqual(len(project.flow.writerPicks), 2)
        # One turn: the shots, written by the lead. Picks were not nudges.
        self.assertEqual(len(self.hooks.turns), 1)
        self.assertIn("storyboard_shot add", self.hooks.turns[0].prompt)
        status = self.ctrl.status(sess)
        self.assertEqual((status["job"], status["nudges"], status["state"]), ("rest", 1, "running"))
        self.ctrl.stop(sess, "user_stopped")
        self.assertEqual(self.ctrl.status(sess)["stopCode"], "user_stopped")
        self.assertTrue(self.ctrl.status(sess)["resumable"])

    def test_threaded_app_steps_in_a_row_keep_the_run_going(self):
        # Two picks in a row from the wait thread: the second leaves the run waiting again, and the same thread must
        # read once more (it used to return there, leaving the run waiting for ever).
        project, sid = self.ref(self.new(), "style", "Look", "foggy")
        project = self.candidate(project, sid, 2)
        project, cid = self.ref(project, "character", "Elara", "a keeper")
        project = self.candidate(project, cid, 2)
        sess = f"lead-{project.id}"
        ctrl = KeepGoing(Path(self.tmp2.name) / "runs-threaded.json", self.hooks, threaded=True, poll_seconds=0.01,
                         adapters=lambda name: self.adapt if name == "rest" else None)
        ctrl.start(sess, grant_mode="auto", hours=2, app_request=object(), project_id=project.id,
                   goal="A keeper.", template={}, adapter="rest")
        deadline = time.time() + 5
        while time.time() < deadline and not self.hooks.turns:
            time.sleep(0.02)
        self.assertEqual(len(self.store.load(project.id).flow.writerPicks), 2)
        self.assertEqual(len(self.hooks.turns), 1)
        ctrl.stop(sess, "user_stopped")

    def test_candidates_in_progress_hold_the_run_without_a_turn(self):
        project, sid = self.ref(self.new(), "style", "Look", "foggy")
        sess = f"lead-{project.id}"

        def starter(req, p, ref_id):
            self.jobs.append(SimpleNamespace(id="cj_1", projectId=p.id, refId=ref_id, state="running", error=None))

        self.adapt._starter = starter  # noqa: SLF001
        self.ctrl.start(sess, grant_mode="auto", hours=2, app_request=object(), project_id=project.id,
                        goal="x", template={}, adapter="rest")
        self.assertEqual((self.ctrl.get(sess).state, len(self.hooks.turns)), ("waiting", 0))

    def test_a_step_that_cannot_start_stops_with_its_reason(self):
        project, sid = self.ref(self.new(), "style", "Look", "foggy")
        sess = f"lead-{project.id}"

        def starter(req, p, ref_id):
            raise ValueError("No picture model is installed.")

        self.adapt._starter = starter  # noqa: SLF001
        self.ctrl.start(sess, grant_mode="auto", hours=2, app_request=object(), project_id=project.id,
                        goal="x", template={}, adapter="rest")
        status = self.ctrl.status(sess)
        self.assertEqual((status["stopCode"], status["stopDetail"]), ("step_failed", "No picture model is installed."))

    def test_finished_after_a_turn_is_complete_rest_and_cannot_be_carried_on(self):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        project = self.op(project, "edit_project", defaults={"musicModel": "none"})
        project = self.op(project, "add_shot", title="", stillPrompt="")
        sess = f"lead-{project.id}"
        self.ctrl.start(sess, grant_mode="auto", hours=2, app_request=object(), project_id=project.id,
                        goal="x", template={}, adapter="rest")
        self.assertEqual(len(self.hooks.turns), 1)  # the shot's words
        with mock.patch.object(rest, "_clips_left", return_value=[]), mock.patch.object(rest, "_shots_due", return_value=False), \
                mock.patch.object(rest, "_pictures_left", return_value=[]):
            self.ctrl.on_turn_finished(TurnOutcome(session_id=sess, assistant={"text": "Done.", "toolCalls": []},
                                                   extra={"runId": self.ctrl.get(sess).id}))
        status = self.ctrl.status(sess)
        self.assertEqual((status["stopCode"], status["resumable"]), ("complete_rest", False))


    def test_a_waiting_run_with_nothing_left_stops_at_once_while_the_writer_is_away(self):
        # Check 17 Dec: after the last step the run waited 2 min for the writer it no longer needed, then stopped.
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        project = self.op(project, "edit_project", defaults={"musicModel": "none"})
        project = self.op(project, "add_shot", title="", stillPrompt="")
        sess = f"lead-{project.id}"
        self.ctrl.start(sess, grant_mode="auto", hours=2, app_request=object(), project_id=project.id,
                        goal="x", template={}, adapter="rest")
        self.hooks.chat_away = lambda: True
        run = self.ctrl.get(sess)
        run.state, run.turn_pending = "waiting", False  # the turn ended and a render sent the writer away
        self.ctrl.poll_waiting()
        self.assertEqual((run.state, len(self.hooks.turns)), ("waiting", 1))  # the shot's words are left: it waits
        with mock.patch.object(rest, "_clips_left", return_value=[]), mock.patch.object(rest, "_shots_due", return_value=False), \
                mock.patch.object(rest, "_pictures_left", return_value=[]):
            self.assertTrue(self.adapt.finished(project.id))
            self.ctrl.poll_waiting()
        status = self.ctrl.status(sess)
        self.assertEqual((status["state"], status["stopCode"]), ("stopped", "complete_rest"))


class OffPlanRenderTests(unittest.TestCase):
    """B1525 fix K: on the style step the lead made two plain portraits the film never used. While Do the rest is on,
    a render outside the project's flow is refused, naming what the step wants."""

    def guard(self, step):
        return LeadGuard("p1", lambda kind: ["m"], rest_step=lambda: step)

    def test_plain_renders_are_refused_with_the_steps_own_tool(self):
        portrait = {"prompt": "Portrait of Iris"}
        text = self.guard("style").check("generate_image", portrait).text
        self.assertIn("style step", text)
        self.assertIn("generate_image", text)
        self.assertIn("add_ref", text)
        self.assertIn("the app makes the shot pictures itself", self.guard("pictures").check("generate_image", portrait).text)
        for step in ("cast", "shots", "clips", "timeline"):
            for name in ("generate_image", "generate_video", "speak", "make_sound"):
                self.assertIsNotNone(self.guard(step).check(name, {"prompt": "x"}), (step, name))

    def test_the_sound_step_may_make_the_music_and_no_run_holds_nothing_back(self):
        self.assertIsNone(self.guard("timeline").check("make_music", {"prompt": "x"}))
        self.assertIsNotNone(self.guard("style").check("make_music", {"prompt": "x"}))
        self.assertIsNone(self.guard(None).check("generate_image", {"prompt": "x"}))
        self.assertIsNone(order_refusal(None, "make_sound", {}))


class GuardAndTextTests(unittest.TestCase):
    def test_render_refused_only_while_the_rest_runs(self):
        on = [True]
        guard = LeadGuard("p1", lambda kind: ["m"], before_export=lambda: on[0])
        self.assertIsNotNone(guard.check("storyboard_render", {"project_id": "p1"}))
        on[0] = False
        self.assertIsNone(guard.check("storyboard_render", {"project_id": "p1"}))

    def test_the_leads_text_says_so(self):
        from backend_service.lead import lead_text

        project = SimpleNamespace(id="p1", defaults=SimpleNamespace(width=1280, height=720, fps=24))
        self.assertNotIn("Do the rest", lead_text(project))
        self.assertIn("never call storyboard_render", lead_text(project, rest=True))


class BundleTests(StoreCase):
    def test_no_writer_picks_keep_a_bundle_in_the_older_format(self):
        project = self.new(shots=1)
        self.assertIsNotNone(to_format_3(dump(project)))


class ServiceTests(RestCase):
    def _request(self, loaded=None):
        state = SimpleNamespace(runtime=SimpleNamespace(loaded_model=loaded))
        return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=state))), state

    def test_nothing_left_and_no_model_for_the_writer_are_refused_before_any_pick_but_picks_alone_need_no_model(self):
        from backend_service.lead import service

        request, state = self._request()
        ctrl = mock.MagicMock()
        ctrl.get.return_value = None
        ctrl.working_lead.return_value = None
        with mock.patch.object(service, "_controller", return_value=ctrl), \
                mock.patch.object(service, "ensure"), \
                mock.patch("backend_service.helpers.chat_room.away", return_value=False), \
                mock.patch("backend_service.tools.studio_gate.running_turns", return_value=[]), \
                mock.patch("backend_service.storyboard.store.default_store", return_value=self.store):
            done = self.op(self.new(), "set_flow", styleSkipped=True)
            with mock.patch.object(service, "_rest_plan", return_value={"current": None, "steps": []}):
                with self.assertRaises(service.LeadError):
                    service._start(request, done, "auto", 2, "rest")  # noqa: SLF001
            with self.assertRaises(service.LeadError) as no_model:
                service._start(request, done, "auto", 2, "rest")  # noqa: SLF001 - shots: the writer's
            self.assertEqual(str(no_model.exception), service.NO_MODEL)
            # A style to pick, then the writer's steps: refused before anything is picked (design review B1).
            project, sid = self.ref(self.new(), "style", "Look", "fog")
            with self.assertRaises(service.LeadError):
                service._start(request, project, "auto", 2, "rest")  # noqa: SLF001
            ctrl.start.assert_not_called()
            # A look with no words yet: the writer's too, though every other step is the app's.
            words = {"current": "style", "steps": [{"id": "style", "state": "todo", "writes": True}, {"id": "clips", "state": "todo"}]}
            with mock.patch.object(service, "_rest_plan", return_value=words), self.assertRaises(service.LeadError):
                service._start(request, project, "auto", 2, "rest")  # noqa: SLF001
            ctrl.start.assert_not_called()
            # Only picks left (the style and the cast): they need no chat model.
            picks_only = {"current": "style", "steps": [{"id": "style", "state": "todo"}, {"id": "cast", "state": "todo"},
                                                        {"id": "shots", "state": "done"}, {"id": "timeline", "state": "skipped"}]}
            with mock.patch.object(service, "_rest_plan", return_value=picks_only):
                service._start(request, project, "auto", 2, "rest")  # noqa: SLF001
            self.assertEqual(ctrl.start.call_args.kwargs["adapter"], "rest")
            # B1572: only the sound step left (lines, ambience, music: all the app's own) needs no chat model either.
            ctrl.start.reset_mock()
            sound_only = {"current": "timeline", "steps": [{"id": "clips", "state": "done"},
                                                           {"id": "timeline", "state": "todo", "ambience": 1}]}
            with mock.patch.object(service, "_rest_plan", return_value=sound_only):
                service._start(request, project, "auto", 2, "rest")  # noqa: SLF001
            ctrl.start.assert_called_once()
            # Nor do pictures of shots that have their words.
            ctrl.start.reset_mock()
            written = self.op(self.new(shots=2), "set_flow", styleSkipped=True)
            service._start(request, written, "auto", 2, "rest")  # noqa: SLF001
            ctrl.start.assert_called_once()
            # A run stopped on a full thread: Carry on starts a fresh thread, then a new run.
            full = SimpleNamespace(state="stopped", stop_code="context_full", adapter="rest")
            ctrl.get.return_value = full
            ctrl.start.reset_mock()
            with mock.patch.object(service, "_rest_plan", return_value=picks_only), \
                    mock.patch.object(service, "fresh") as fresh:
                service._start(request, project, "auto", 2, "rest")  # noqa: SLF001
            fresh.assert_called_once_with(state, project)
            ctrl.resume.assert_not_called()
            ctrl.start.assert_called_once()


if __name__ == "__main__":
    unittest.main()


class ReadyCheckNoHubTests(unittest.TestCase):
    """The lead's ready check reads the installed models through the bridge, which needs no live Hub metadata: on a
    cold start those requests held the first Overview's "Before we start" list for seconds (spec 55's first test)."""

    def test_the_bridge_families_make_no_hub_request(self):
        from unittest import mock

        from backend_service.mcp_bridge import models as bridge_models

        state = SimpleNamespace(_library=lambda: [])
        with mock.patch("backend_service.helpers.images._image_repo_live_metadata") as images_hub, \
                mock.patch("backend_service.helpers.video._image_repo_live_metadata") as video_hub:
            self.assertTrue(bridge_models._families(state, "image"))
            self.assertTrue(bridge_models._families(state, "video"))
        images_hub.assert_not_called()
        video_hub.assert_not_called()


class MakingTests(RestCase):
    """Re-run 17 Dec: the run card said "Making the sound" through a two-minute wait. The plan says whether anything
    is being made, so the card names a step only then."""

    def test_plan_for_says_whether_anything_is_being_made(self):
        project = self.op(self.new(shots=1), "set_flow", styleSkipped=True, castSkipped=True)
        self.assertFalse(rest.plan_for(project, self.folder(project))["making"])
        with rest._LOCK:  # noqa: SLF001
            rest._MUSIC[project.id] = {"state": "running", "error": None}  # noqa: SLF001
        try:
            self.assertTrue(rest.plan_for(project, self.folder(project))["making"])
        finally:
            with rest._LOCK:  # noqa: SLF001
                rest._MUSIC.pop(project.id, None)  # noqa: SLF001


class ClipsNeedPicturesTests(RestCase):
    """B1525 fix D: the lead said the stills were done and asked for clips; seven clips came from words alone and
    ignored the cast, and Pictures read "7 of 7" because a clip counted as a picture."""

    guard, pick = OrderTests.guard, OrderTests.pick

    def cast_film(self, shots=2):
        project = self.op(self.new(), "set_flow", styleSkipped=True)
        for index in range(shots):  # shots that show Iris, so she stays in them (B1570)
            project = self.op(project, "add_shot", title=f"shot {index}", stillPrompt=f"Iris at the window {index}",
                              motionPrompt="waves")
        project, iris = self.ref(project, "character", "Iris", "a woman in her seventies")
        project = self.op(project, "edit_reference", refId=iris, inEveryShot=True)
        return self.pick(project, iris), iris

    def clip_take(self, project, shot_index=0, origin="batch"):
        from tests.storyboard_fixtures import fake_mp4

        shot = project.shots[shot_index]
        tid = new_id("t")
        rel = f"media/{shot.id}/{tid}/clip.mp4"
        fake_mp4(self.folder(project) / rel)

        def change(p, _folder):
            s = p.shot(shot.id)
            s.takes.append(Take(id=tid, clip=rel, createdAt=time.time(), origin=origin))
            s.activeTake, s.status = tid, "done"

        return self.store.mutate(project.id, None, change, "test_take", reversible=False)

    def test_a_clip_made_here_is_not_a_picture(self):
        from backend_service.storyboard.guide import build
        from backend_service.storyboard.stages import has_picture

        project, _ = self.cast_film()
        project, _ = self.take(project, 1)
        project = self.clip_take(project, 0)
        self.assertFalse(has_picture(project.shots[0]))
        self.assertEqual(self.plan(project)["current"], "pictures")
        self.assertEqual(rest._pictures_left(project), [1])  # noqa: SLF001
        self.assertEqual(build(project)["noPicture"], [project.shots[0].id])
        project = self.clip_take(project, 0, origin="upload")  # the owner's own clip is their footage
        self.assertTrue(has_picture(project.shots[0]))
        self.assertEqual(build(project)["noPicture"], [])

    def test_the_run_refuses_clips_on_the_pictures_step(self):
        project, _ = self.cast_film()
        guard = self.guard(project.id)
        self.assertEqual(self.plan(project)["current"], "pictures")
        args = {"project_id": project.id, "revision": project.revision}
        for what in ("clip", "more-clips", "redo-clip"):
            refusal = guard.check("storyboard_generate", {**args, "what": what})
            self.assertIsNotNone(refusal, what)
            self.assertIn("pictures step", refusal.text)
        self.assertIsNone(guard.check("storyboard_generate", {**args, "what": "still"}))
        self.assertIsNone(guard.check("storyboard_generate", {**args, "what": "both"}))

    def test_start_clips_leaves_a_shot_with_no_picture_for_its_picture(self):
        project, _ = self.cast_film()
        project, _ = self.take(project, 0)

        def failed(p, _folder):
            p.shots[1].status = "failed"  # a failed shot with no picture is "redo": its clip would come from words

        project = self.store.mutate(project.id, None, failed, "test", reversible=False)
        calls = []

        def fake_start(request, pid, revision, what, shot_ids, force, draft):
            calls.append((what, shot_ids))
            return SimpleNamespace(id=f"b{len(calls)}")

        import backend_service.mcp_bridge.tools  # noqa: F401 - loads storyboard_tools, patched below
        import backend_service.routes.storyboard  # noqa: F401

        with mock.patch("backend_service.routes.storyboard.start_batch", fake_start), \
                mock.patch("backend_service.mcp_bridge.storyboard_tools._store", return_value=self.store):
            rest.start_clips(None, self.store, project.id)
        self.assertEqual([ids for _what, ids in calls], [[project.shots[0].id]])
