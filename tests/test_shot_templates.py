"""Shot list templates (B1492): every template laid out at every length passes the shot list checks, a music video's
cuts land on its song's sections and beats, the writer (a stub) fills each slot and the app keeps the template's
facts, the picker's route, the ``set_plan`` op and the format 3 export."""

import json
from types import SimpleNamespace as NS
from unittest import mock

from backend_service.storyboard import planner_template, shot_templates
from backend_service.storyboard.models import Song, SongSection
from backend_service.storyboard.shot_checks import ShotFacts, check, shot_size
from backend_service.storyboard.store import to_format_3
from tests.storyboard_fixtures import StoreCase
from tests.test_storyboard_plan import FakeRuntime, fake_state
from tests.test_storyboard_routes import StoryboardRouteCase

LENGTHS = (10, 15, 20, 30, 45, 60, 75, 90, 120)


def song_of(bpm: float, seconds: float = 92.0) -> Song:
    """A song with beats at ``bpm`` and verse / chorus / bridge sections that start on beats, as the analysis gives."""
    beat = 60.0 / bpm
    beats = [round(i * beat, 3) for i in range(1, int(seconds / beat))]
    snap = lambda t: min(beats, key=lambda b: abs(b - t))  # noqa: E731
    parts = [(0, 8, "intro", 0.2), (8, 30, "A", 0.5), (30, 46, "B", 0.9), (46, 66, "A", 0.5), (66, 80, "B", 1.0),
             (80, 86, "C", 0.4), (86, seconds, "outro", 0.1)]
    sections = [SongSection(start=0 if a == 0 else snap(a), end=seconds if b == seconds else snap(b), label=label,
                            energy=energy) for a, b, label, energy in parts]
    return Song(path="media/song/a.wav", seconds=seconds, beats=beats, sections=sections)


def stub_writer(rows_seen: list[int]):
    """A writer that fills whatever slots it is sent, with plain words and the names it is given."""

    def reply(prompt: str) -> dict:
        listed = [line for line in prompt.splitlines() if line[:1].isdigit() and ". " in line]
        rows_seen.append(len(listed))
        return {"shots": [{"title": f"Shot {line.split('.')[0]}", "stillPrompt": "Mia stands by the window at dusk",
                           "motionPrompt": "She turns slowly; rain on the glass.", "characters": ["Mia"],
                           "lines": [{"speaker": "Mia", "text": "We have to go."}]} for line in listed]}

    return reply


class ScriptedRuntime(FakeRuntime):
    """``FakeRuntime`` whose replies are computed from the prompt (one per call)."""

    def __init__(self, writer):
        super().__init__([])
        self.writer = writer

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return NS(text=json.dumps(self.writer(kwargs["prompt"])))


class LayoutTests(StoreCase):
    def test_every_template_passes_the_checks_at_every_length(self):
        for template_id in shot_templates.TEMPLATE_IDS:
            for seconds in (None, *LENGTHS):
                with self.subTest(template=template_id, seconds=seconds):
                    rows = shot_templates.skeleton(template_id, seconds)
                    self.assertEqual(check(shot_templates._facts(rows)), [])
                    self.assertTrue(all(2.0 <= r["seconds"] <= r["limit"] for r in rows))
                    self.assertTrue(all(r["limit"] <= (8.0 if r["speech"] else 5.0) for r in rows))
                    total = sum(r["seconds"] for r in rows)
                    if seconds is None or seconds <= 90:
                        self.assertAlmostEqual(total, seconds or shot_templates.TEMPLATES[template_id].seconds, delta=1.0)

    def test_the_templates_own_shape(self):
        trailer = shot_templates.skeleton("trailer", 30)
        self.assertEqual([r["beat"] for r in trailer][0], "hook")
        self.assertEqual(trailer[-1]["beat"], "sting")
        self.assertTrue(trailer[-1]["peak"])
        dialogue = shot_templates.skeleton("dialogue", 60)
        self.assertEqual((dialogue[0]["size"], dialogue[0]["who"]), ("wide", "AB"))  # the scene opens wide
        self.assertEqual(sum(r["speech"] for r in dialogue), 7)
        self.assertEqual(sum(r["seconds"] for r in dialogue), 60)
        self.assertEqual(len(shot_templates.skeleton("trailer", 60)), 19)  # a longer trailer has more shots
        self.assertLessEqual(max(r["seconds"] for r in shot_templates.skeleton("trailer", 30, cap=4.0)), 4.0)

    def test_music_video_cuts_land_on_the_songs_sections_and_beats(self):
        for bpm in (60, 72, 87, 96, 110, 120, 128, 140, 174):
            with self.subTest(bpm=bpm):
                song = song_of(bpm)
                rows = shot_templates.song_skeleton(song)
                self.assertEqual(check(shot_templates._facts(rows)), [])
                starts = [round(r["start"], 3) for r in rows]
                for section in song.sections:  # every section starts a shot
                    self.assertIn(round(section.start, 3), starts)
                beats = set(round(b, 3) for b in song.beats) | {round(s.start, 3) for s in song.sections}
                for start in starts[1:]:  # every cut is on a beat
                    self.assertLessEqual(min(abs(start - b) for b in beats), 0.01, start)
                self.assertAlmostEqual(rows[-1]["start"] + rows[-1]["seconds"], song.seconds, places=2)
                self.assertTrue(all(2.0 - 1e-6 <= r["seconds"] <= 5.0 + 1e-6 for r in rows))
                self.assertTrue(all(r["trimOut"] == r["seconds"] for r in rows))
                roles = {r["beat"] for r in rows}
                self.assertEqual(roles, {"intro", "verse", "chorus", "bridge", "outro"})
                self.assertTrue(all(r["peak"] for r in rows if r["beat"] == "chorus"))

    def test_a_music_video_keeps_the_asked_length_ended_on_the_song(self):
        beat = 60 / 78.8  # the 17 Dec run's song: 78.8 BPM, two sections, 19.84 s
        song = Song(path="media/song/a.wav", seconds=19.84, beats=[round(i * beat, 3) for i in range(1, 27)],
                    sections=[SongSection(start=0.0, end=12.3, label="A", energy=0.5),
                              SongSection(start=12.3, end=19.84, label="B", energy=0.9)])
        self.assertEqual(shot_templates.song_length(song, None), 19.84)  # automatic: the whole song
        for asked in (8, 13, 15):
            with self.subTest(asked=asked):
                total = shot_templates.song_length(song, asked)
                self.assertLessEqual(total, asked)
                on = [round(b, 3) for b in song.beats] + [0.0, 12.3, 19.84]
                self.assertLessEqual(min(abs(total - b) for b in on), 0.01)  # on a beat or a section's end
                rows = shot_templates.song_skeleton(song, asked)
                self.assertAlmostEqual(rows[-1]["start"] + rows[-1]["seconds"], total, places=2)
        self.assertEqual(shot_templates.song_length(song, 13), 12.3)  # a section's end within reach
        p = self.op(self.new(), "set_plan", brief="A music video", filmSeconds=15).model_copy(update={"song": song})
        rows = shot_templates.layout(p, "music-video", p.plan.filmSeconds)
        self.assertLess(rows[-1]["start"] + rows[-1]["seconds"], 15.01)

    def test_which_template_a_film_gets(self):
        p = self.new()
        self.assertEqual(shot_templates.suggest(p), "none")  # the length alone picks nothing
        for brief, expected in (("A 30 second trailer for a heist film", "trailer"),
                                ("Two old friends have a conversation on a bench", "dialogue"),
                                ("A music video for my song", "music-video"), ("A cat chases a leaf", "none"),
                                # B0153: a brief that says "no dialogue" is not a dialogue scene.
                                ("A red fox crosses a snowy forest. Four shots, no people, no dialogue.", "none"),
                                ("Not a trailer, just a calm walk in the rain", "none")):
            p = self.op(p, "set_plan", brief=brief)
            self.assertEqual((shot_templates.suggest(p), shot_templates.chosen(p)), (expected, expected))
        p = self.op(p, "set_plan", template="trailer")
        self.assertEqual(shot_templates.chosen(p), "trailer")
        p = self.op(p, "set_plan", template="none")
        self.assertEqual(shot_templates.chosen(p), "none")
        self.assertIsNone(to_format_3(p.model_dump()))  # a picked template is not in format 3
        p = self.op(p, "set_plan", template="auto")
        self.assertNotIn("template", to_format_3(p.model_dump())["plan"])
        p = p.model_copy(update={"song": song_of(120)})
        self.assertEqual(shot_templates.suggest(p), "music-video")


class WriterTests(StoreCase):
    def cast(self, p):
        return self.op(p, "add_characters", characters=[{"name": "Mia", "description": "a tall woman"},
                                                       {"name": "Tom", "description": "a short man"}])

    def test_the_writer_fills_a_dialogue_scene_and_the_app_keeps_the_template(self):
        p = self.cast(self.op(self.new(), "set_plan", brief="Mia and Tom argue in a kitchen", filmSeconds=60))
        mia, tom = (r.id for r in p.references.characters)
        seen: list[int] = []
        runtime = ScriptedRuntime(stub_writer(seen))
        out = planner_template.propose(fake_state(runtime), p, self.folder(p), p.plan.brief, 60, "dialogue")
        rows = shot_templates.skeleton("dialogue", 60)
        self.assertEqual(len(out["shots"]), len(rows))
        self.assertEqual(seen, [10, 2])  # at most 10 slots a call
        self.assertEqual([s["seconds"] for s in out["shots"]], [r["seconds"] for r in rows])
        self.assertEqual(out["beats"], [r["beat"] for r in rows])
        for shot, row in zip(out["shots"], rows):
            self.assertEqual(shot_size(shot["stillPrompt"])[0], row["size"])  # the size words lead "What we see"
            who = {"A": [mia], "B": [tom], "AB": [mia, tom]}.get(row["who"])
            if who:
                self.assertEqual(shot["referenceImages"], who)
            if row["speech"]:  # the writer named Mia: her line stays hers, seen or heard off screen
                self.assertEqual([line["speaker"] for line in shot["lines"]], [mia])
            else:
                self.assertNotIn("lines", shot)
        self.assertEqual(out["checks"], 0)
        self.assertEqual(out["total"], 60)
        prompt = runtime.calls[0]["prompt"]
        self.assertIn("A is Mia. B is Tom.", prompt)
        self.assertIn("1. The place: wide shot, 5 s, we see Mia and Tom, no one speaks.", prompt)
        # The written list lands as the film's shots, and the checks find nothing to say.
        p = self.op(p, "apply_plan", mode="replace", shots=out["shots"])
        from backend_service.storyboard.shot_checks import check_project

        self.assertEqual(check_project(p), [])

    def test_the_writers_speaker_stays_and_a_line_without_one_takes_the_slots_person(self):
        p = self.cast(self.op(self.new(), "set_plan", brief="Mia and Tom argue in a kitchen", filmSeconds=20))
        mia, tom = (r.id for r in p.references.characters)

        def writer(prompt):  # Tom says every line it can; the third slot's line has no speaker
            listed = [line for line in prompt.splitlines() if line[:1].isdigit() and ". " in line]
            return {"shots": [{"title": f"Shot {n}", "stillPrompt": "In the kitchen", "motionPrompt": "Still.",
                               "lines": [{"speaker": "" if n == 3 else "tom", "text": "You built a life on that rock."}]}
                              for n in range(1, len(listed) + 1)]}

        out = planner_template.propose(fake_state(ScriptedRuntime(writer)), p, self.folder(p), p.plan.brief, 20,
                                       "dialogue")
        rows = shot_templates.skeleton("dialogue", 20)
        speakers = [(row["who"], [line["speaker"] for line in shot.get("lines", [])])
                    for row, shot in zip(rows, out["shots"]) if row["speech"]]
        self.assertTrue(all(said == [tom] for who, said in speakers if who == "A"))  # kept, though Mia is seen
        third = [line["speaker"] for line in out["shots"][2].get("lines", [])]
        if rows[2]["speech"]:
            self.assertEqual(third, [{"A": mia, "B": tom}[rows[2]["who"]]])

    def test_a_short_dialogue_gives_both_people_lines_in_turn(self):
        for seconds in (5, 10, 15, 20, 30, 45, 60, 90, 120):
            with self.subTest(seconds=seconds):
                rows = shot_templates.skeleton("dialogue", seconds)
                said = [r["who"] for r in rows if r["speech"]]
                self.assertEqual(set(said), {"A", "B"})
                last, listener = "", ""
                for r in (r for r in rows if r["who"] in ("A", "B")):
                    if r["speech"]:  # they take turns; after the listener's face the speaker goes on
                        self.assertEqual(r["who"], last if listener else ("B" if last == "A" else "A"), said)
                        last, listener = r["who"], ""
                    else:  # a silent face is the listener of the line before it
                        self.assertNotEqual(r["who"], last)
                        listener = r["who"]

    def test_a_music_video_is_written_on_the_song_and_skipped_slots_are_asked_again(self):
        p = self.cast(self.op(self.new(), "set_plan", brief="A music video for a rainy song"))
        p = p.model_copy(update={"song": song_of(120)})
        calls: list[int] = []
        writer = stub_writer(calls)

        def lazy(prompt):  # the first answer leaves out its last two slots
            reply = writer(prompt)
            if len(calls) == 1:
                reply["shots"] = reply["shots"][:-2]
            return reply

        runtime = ScriptedRuntime(lazy)
        out = planner_template.propose(fake_state(runtime), p, self.folder(p), p.plan.brief, None, "music-video")
        rows = shot_templates.layout(p, "music-video", None)
        self.assertEqual(calls[:2], [10, 2])  # the two it skipped, asked for again
        self.assertEqual([s["trimOut"] for s in out["shots"]], [round(r["seconds"], 3) for r in rows])
        self.assertAlmostEqual(out["total"], 92.0, places=1)
        self.assertTrue(all("lines" not in s for s in out["shots"]))  # nobody speaks over a song
        self.assertEqual(out["checks"], 0)

    def test_a_music_video_slot_names_its_song_time_and_the_lyric_sung_there(self):
        """B1568: the writer got only the order, so the lyric story ran out by 1:30 and was told again."""
        p = self.cast(self.op(self.new(), "set_plan", brief="A music video for a rainy song"))
        song = song_of(120).model_copy(update={"lyrics": ["Rain on the window", "Lights of the city"]})
        p = p.model_copy(update={"song": song})
        prompts: list[str] = []

        def writer(prompt):
            prompts.append(prompt)
            return stub_writer([])(prompt)

        planner_template.propose(fake_state(ScriptedRuntime(writer)), p, self.folder(p), p.plan.brief, None, "music-video")
        listed = [line for prompt in prompts for line in prompt.splitlines() if line[:1].isdigit() and ". " in line]
        self.assertTrue(listed[0].split(". ", 1)[1].count("in the song"))
        self.assertIn("0:00 to 0:0", listed[0])
        sung = [line for line in listed if 'sung: "Rain on the window"' in line]
        self.assertTrue(sung)  # spread over the sung sections: the first line falls in the first verse
        self.assertNotIn("intro", sung[0].split(". ", 1)[0])
        self.assertTrue(any("no words sung" in line for line in listed))  # the intro has none
        self.assertIn("follow the lyrics in time", prompts[0])

    def test_a_story_slot_that_shows_no_one_leaves_the_lone_lead_out(self):
        """B1570: a slot whose template names no one and whose words do not show the lead has the lead left out."""
        p = self.op(self.new(), "set_plan", brief="A music video for a rainy song")
        p = self.op(p, "add_characters", characters=[{"name": "Rex", "description": "a green velociraptor",
                                                      "inEveryShot": True}])
        rex = p.references.characters[0].id
        p = p.model_copy(update={"song": song_of(120)})

        def writer(prompt):
            listed = [line for line in prompt.splitlines() if line[:1].isdigit() and ". " in line]
            return {"shots": [{"title": "Shot", "stillPrompt": "The raptor dances in the rain" if "we see" in line
                               else "A newspaper on a wet street", "motionPrompt": "Rain falls."} for line in listed]}

        out = planner_template.propose(fake_state(ScriptedRuntime(writer)), p, self.folder(p), p.plan.brief, None,
                                       "music-video")
        rows = shot_templates.layout(p, "music-video", None)
        for row, shot in zip(rows, out["shots"]):
            if row["who"]:
                self.assertNotIn(rex, shot.get("castOut", []))
            else:
                self.assertEqual(shot.get("castOut"), [rex], shot)

    def test_song_words_read_timed_captions_and_the_songs_place_on_the_timeline(self):
        from backend_service.storyboard import song_words
        from backend_service.storyboard.models import Caption

        p = self.op(self.new(), "set_plan", brief="A music video")
        for _ in range(3):
            p = self.op(p, "add_shot", title="Part", seconds=4.0)
        clip = NS(start=2.0, trimIn=0.0)  # the song starts 2 s into the film
        song = Song(path="media/song/a.wav", seconds=20.0, clipId="a1",
                    sections=[SongSection(start=0, end=2, label="intro"), SongSection(start=2, end=20, label="verse")])
        p = p.model_copy(update={"song": song, "captions": [Caption(id="c1", clipId="a1", start=2.5, end=5.0,
                                                                     text="First line")]})
        with mock.patch.object(type(p), "clip", lambda self, cid: clip if cid == "a1" else None):
            places = song_words.for_shots(p)
        ids = [s.id for s in sorted(p.shots, key=lambda s: s.order)]
        self.assertEqual(set(places), set(ids[1:]) | {ids[0]})
        self.assertTrue(places[ids[0]].startswith("0:00 to 0:02 in the song"))
        self.assertIn('sung: "First line"', places[ids[1]])  # 2 to 6 s in the song
        self.assertIn("no words sung", places[ids[2]])
        self.assertEqual(song_words.sung([(0, 3, "x" * 200)], 0, 3)[0][-3:], "...")

    def test_risky_words_from_the_writer_are_left_for_the_checks(self):
        p = self.op(self.new(), "set_plan", brief="A trailer", filmSeconds=30)
        runtime = ScriptedRuntime(lambda prompt: {"shots": [
            {"title": "Sign", "stillPrompt": "A neon sign that says OPEN", "motionPrompt": "flicker"}] * 10})
        out = planner_template.propose(fake_state(runtime), p, self.folder(p), p.plan.brief, 30, "trailer")
        self.assertGreater(out["checks"], 0)
        facts = planner_template.facts(p, out["shots"])
        self.assertEqual({n["code"] for n in check(facts)}, {"text"})  # only the words: lengths and sizes hold


class RouteTests(StoryboardRouteCase):
    def test_the_picker_and_propose_use_the_template(self):
        pid, data = self.create(shots=0)
        data = self.op(pid, data["project"]["revision"], "set_plan", {"brief": "A trailer for a ghost story",
                                                                      "filmSeconds": 30})
        with mock.patch("backend_service.lead.ready.longest_clip", return_value=None):
            out = self.get(f"/projects/{pid}/shot-templates")
            self.assertEqual((out["chosen"], out["suggested"], out["used"]), ("auto", "trailer", "trailer"))
            self.assertEqual([t["id"] for t in out["templates"]], ["trailer", "dialogue", "music-video"])
            self.assertEqual(len(out["slots"]), out["templates"][0]["shots"])
            runtime = ScriptedRuntime(stub_writer([]))
            with mock.patch.object(self.client.app.state.chaosengine, "runtime", runtime):
                proposal = self.post(f"/projects/{pid}/plan/propose", {"brief": "", "filmSeconds": 30})
            self.assertEqual(proposal["template"], "trailer")
            self.assertEqual(len(proposal["shots"]), len(out["slots"]))
            data = self.op(pid, data["project"]["revision"], "set_plan", {"template": "none"})
            out = self.get(f"/projects/{pid}/shot-templates")
            self.assertEqual((out["used"], out["slots"]), ("none", []))
            self.op(pid, data["project"]["revision"], "set_plan", {"template": "advert"}, code=400)

    def test_facts_of_a_plain_list(self):
        self.assertEqual(check([ShotFacts(id="a", seconds=3)]), [])


class RunTests(StoreCase):
    """The runs: "Do the rest for me" and the lead's own Start write the shots from the template, and the lead's run
    fixes the checks once before any picture (D0247), as the rest does."""

    def setUp(self):
        super().setUp()
        from backend_service.keep_going import rest, shot_list

        for kept in (shot_list._TEMPLATE_TRIED, rest._CHECKS_FIXED):  # noqa: SLF001
            kept.clear()
            self.addCleanup(kept.clear)
        patch = mock.patch("backend_service.lead.ready.longest_clip", return_value=None)
        patch.start()
        self.addCleanup(patch.stop)

    def request(self, runtime):
        return NS(app=NS(state=NS(chaosengine=fake_state(runtime))))

    def trailer(self):
        p = self.op(self.new(), "set_flow", styleSkipped=True, castSkipped=True)
        return self.op(p, "set_plan", brief="A trailer for a ghost story", filmSeconds=30)

    def rest(self, writer=None, pictures=None):
        from backend_service.keep_going.rest import RestAdapter

        return RestAdapter(jobs=lambda pid: [], starter=lambda *a: None, can_make=lambda: None, store=self.store,
                           can_write=lambda: True, template_writer=writer, picture_starter=pictures)

    def test_do_the_rest_writes_the_shots_from_the_template(self):
        p = self.trailer()
        undo_before = len(p.undoStack)
        view = self.rest().read(goal="", project_id=p.id)
        self.assertIsNotNone(view.act)
        view.act(self.request(ScriptedRuntime(stub_writer([]))))
        p = self.store.load(p.id)
        rows = shot_templates.skeleton("trailer", 30)
        self.assertEqual([s.seconds for s in p.shots], [r["seconds"] for r in rows])
        self.assertEqual(len(p.undoStack), undo_before + 1)  # one Undo for the whole list
        pictures = []
        self.rest(pictures=lambda req, store, pid: pictures.append(pid)).read(goal="", project_id=p.id).act(None)
        self.assertEqual(pictures, [p.id])  # written once: on to the pictures

    def test_a_writer_that_cannot_answer_leaves_the_shots_to_the_lead(self):
        from backend_service.storyboard.planner import PlanError

        def down(*args):
            raise PlanError("The chat model could not answer.", "model-error")

        p = self.trailer()
        view = self.rest(down).read(goal="", project_id=p.id)
        view.act(self.request(None))
        self.assertEqual(self.store.load(p.id).shots, [])
        view = self.rest(down).read(goal="", project_id=p.id)
        self.assertIsNone(view.act)
        self.assertIn("storyboard_shot add", view.next_step)
        self.assertIn("each 2 to 5 s (up to 8 s when someone speaks)", view.next_step)

    def test_the_leads_own_run_writes_the_template_then_fixes_the_checks_once(self):
        from backend_service.keep_going.adapters import StoryboardAdapter
        from backend_service.keep_going.project_state import film_state

        def lead():
            return StoryboardAdapter(reader=lambda pid: film_state(self.store.load(pid), self.store.folder(pid)),
                                     can_write=lambda: True, store=self.store, shot_list=True)

        p = self.trailer()
        view = lead().read(goal=p.plan.brief, project_id=p.id, outcome=None, last_reply="")
        self.assertIsNotNone(view.act)
        runtime = ScriptedRuntime(stub_writer([]))
        view.act(self.request(runtime))
        p = self.store.load(p.id)
        self.assertEqual(len(p.shots), 10)
        # The owner makes three shots the same length: the checks are fixed once, before any picture.
        p = self.op(p, "set_lengths", seconds={s.id: 3.0 for s in p.shots[:3]})
        view = lead().read(goal=p.plan.brief, project_id=p.id, outcome=None, last_reply="")
        self.assertIsNotNone(view.act)
        view.act(self.request(runtime))
        p = self.store.load(p.id)
        self.assertNotEqual(len({s.seconds for s in p.shots[:3]}), 1)
        view = lead().read(goal=p.plan.brief, project_id=p.id, outcome=None, last_reply="")
        self.assertIsNone(view.act)  # once per project: the lead goes on to the pictures
        self.assertTrue(view.next_step)
        # The adapter the app builds for the lead's run has the step; one without the app state does not.
        from backend_service.keep_going.adapters import adapter_for

        self.assertTrue(adapter_for("storyboard", NS(runtime=NS(loaded_model=None))).shot_list)
        self.assertFalse(adapter_for("storyboard").shot_list)
