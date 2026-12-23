"""One voice per character (B1489): each cast member keeps a voice, a shot's spoken lines name who says them, and the
app speaks every line with its speaker's voice (a line with no speaker: the film's narrator voice).

Covers the voice picks (distinct, matched to the character's words), the ops (lines by name, rewording drops the old
clip, a removed character's lines go to the narrator, a voice only on a character), old projects loading unchanged,
the speech job with a stand-in speaker (clips anchored to their shot, one after another; a new voice is spoken again),
the planner's lines, Do the rest's sound step, and the routes. No model runs.
"""

from __future__ import annotations

import io
import json
import time
import unittest
import wave
from unittest import mock

from backend_service.keep_going import rest
from backend_service.keep_going.project_state import film_state
from backend_service.storyboard import cast_voices, planner, spoken
from backend_service.storyboard.models import Project, Reference
from backend_service.storyboard.ops import OpError
from backend_service.storyboard.store import ProjectStore
from tests.storyboard_fixtures import StoreCase
from tests.test_storyboard_routes import StoryboardRouteCase
from tests import test_storyboard_tools as tool_tests


def voice(vid, gender, kind="builtin", available=True, language="en-US", grade=None, about=""):
    return {"id": vid, "name": vid, "kind": kind, "gender": gender, "language": language, "available": available,
            "grade": grade, "about": about, "capabilities": {"speak": True}}


VOICES = [
    voice("af_heart", "female", grade="A"),
    voice("af_bella", "female", grade="A-"),
    voice("am_michael", "male", grade="C+"),
    voice("am_fenrir", "male", grade="C+"),
    voice("preset:Uncle_Fu", "male", kind="preset", language="zh", about="Seasoned, low and mellow"),
    voice("clone:abc", None, kind="clone"),
    voice("design", None, kind="design"),
    voice("am_onyx", "male", available=False),
]


def wav_bytes(seconds=1.5, rate=8000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x10\x00" * int(seconds * rate))
    return buf.getvalue()


class FakeSpeaker:
    def __init__(self, seconds=1.5):
        self.calls, self.seconds = [], seconds

    def __call__(self, text, voice_id, **kw):
        self.calls.append((text, voice_id))
        self.styles = getattr(self, "styles", [])
        self.styles.append(kw)
        return {"wav": wav_bytes(self.seconds), "durationS": self.seconds, "clonedVoice": False}


class VoiceCase(StoreCase):
    def cast(self, project, *people):
        for name, description in people:
            project = self.op(project, "add_reference", kind="character", name=name, description=description)
        return project

    def chars(self, project):
        return {r.name: r for r in project.references.characters}


class PickTests(VoiceCase):
    def test_guess_reads_gender_and_age(self):
        self.assertEqual(cast_voices.guess(Reference(id="r1", name="Mara", description="A woman in her thirties")),
                         {"gender": "female", "age": None})
        self.assertEqual(cast_voices.guess(Reference(id="r2", name="Tom", description="an old fisherman, he has a beard")),
                         {"gender": "male", "age": "old"})
        self.assertEqual(cast_voices.guess(Reference(id="r3", name="Robot")), {"gender": None, "age": None})

    def test_each_character_gets_a_distinct_matching_voice(self):
        p = self.cast(self.new(), ("Mara", "a young woman"), ("Tom", "a man with a beard"), ("Ada", "a girl"))
        picks = cast_voices.pick(p, VOICES)
        chars = self.chars(p)
        self.assertEqual(len(set(picks.values())), 3)
        self.assertTrue(picks[chars["Mara"].id].startswith("af_"))
        self.assertTrue(picks[chars["Ada"].id].startswith("af_"))
        self.assertTrue(picks[chars["Tom"].id].startswith("am_"))
        # never a cloned, a designed or an unavailable voice
        self.assertFalse({"clone:abc", "design", "am_onyx"} & set(picks.values()))

    def test_narrator_and_taken_voices_are_avoided_until_all_are_used(self):
        p = self.new(voice="af_heart")
        p = self.cast(p, ("Mara", "a woman"))
        self.assertEqual(cast_voices.pick(p, VOICES)[self.chars(p)["Mara"].id], "af_bella")
        p = self.cast(p, ("Ann", "a woman"), ("Bea", "a woman"), ("Cy", "a woman"), ("Di", "a woman"), ("Eve", "a woman"))
        picks = cast_voices.pick(p, VOICES)
        self.assertEqual(len(picks), 6)
        # Bug N: a woman never gets a man's voice to keep voices apart; once the women's voices are in use, each gets
        # one made from her own words ("Describe a voice").
        self.assertEqual(set(picks.values()), {"af_bella", "design"})
        without_design = cast_voices.pick(p, [v for v in VOICES if v["id"] != "design"])
        self.assertEqual(set(without_design.values()), {"af_heart", "af_bella"})  # in use again, never a man's

    def test_set_character_keeps_voice_and_no_voices_gives_nothing(self):
        p = self.cast(self.new(), ("Mara", "a woman"))
        p = self.op(p, "edit_reference", refId=p.references.characters[0].id, voice="am_fenrir")
        self.assertEqual(cast_voices.pick(p, VOICES), {})
        p = self.cast(p, ("Tom", "a man"))
        self.assertEqual(cast_voices.pick(p, [voice("x", "male", available=False)]), {})


class OpTests(VoiceCase):
    def test_lines_take_a_cast_name_or_the_narrator(self):
        p = self.cast(self.new(shots=1), ("Mara", "a woman"))
        mara = p.references.characters[0].id
        p = self.op(p, "edit_shot", shotId=p.shots[0].id,
                    lines=[{"speaker": "mara", "text": "Who is there?"}, {"speaker": "", "text": "Nobody answered."}])
        lines = p.shots[0].lines
        self.assertEqual([(ln.speaker, ln.text) for ln in lines], [(mara, "Who is there?"), (None, "Nobody answered.")])
        with self.assertRaisesRegex(OpError, "not in the cast"):
            self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"speaker": "Zed", "text": "Hi"}])

    def test_add_shot_with_lines_and_too_many_lines(self):
        p = self.new()
        p = self.op(p, "add_shot", title="A", stillPrompt="sea", lines=[{"text": "The sea was calm."}])
        self.assertEqual(p.shots[0].lines[0].speaker, None)
        with self.assertRaises(OpError):
            self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": f"line {i}"} for i in range(7)])

    def test_voice_only_on_a_character(self):
        p = self.new()
        p = self.op(p, "add_reference", kind="place", name="Harbour")
        with self.assertRaisesRegex(OpError, "Only a character"):
            self.op(p, "edit_reference", refId=p.references.places[0].id, voice="af_heart")
        with self.assertRaisesRegex(OpError, "Only a character"):
            self.op(p, "set_voices", voices={p.references.places[0].id: "af_heart"})
        p = self.cast(p, ("Mara", "a woman"))
        p = self.op(p, "set_voices", voices={p.references.characters[0].id: "af_bella"})
        self.assertEqual(p.references.characters[0].voice, "af_bella")
        p = self.op(p, "edit_reference", refId=p.references.characters[0].id, voice="")
        self.assertIsNone(p.references.characters[0].voice)

    def test_removed_character_lines_go_to_the_narrator(self):
        p = self.cast(self.new(shots=1), ("Mara", "a woman"))
        mara = p.references.characters[0].id
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"speaker": mara, "text": "Hello."}])
        p = self.op(p, "remove_reference", refId=mara)
        self.assertIsNone(p.shots[0].lines[0].speaker)

    def test_old_project_loads_without_voices_or_lines(self):
        p = self.cast(self.new(shots=1), ("Mara", "a woman"))
        data = json.loads((self.folder(p) / "project.json").read_text())
        for ref in data["references"]["characters"]:
            ref.pop("voice", None)
        for shot in data["shots"]:
            shot.pop("lines", None)
        loaded = Project.model_validate(data)
        self.assertEqual(loaded.schemaVersion, 4)
        self.assertIsNone(loaded.references.characters[0].voice)
        self.assertEqual(loaded.shots[0].lines, [])

    def test_undo_takes_lines_back(self):
        p = self.new(shots=1)
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": "Once."}])
        p = self.store.undo(p.id, p.revision)
        self.assertEqual(p.shots[0].lines, [])


class SpeakTests(VoiceCase):
    def run_job(self, p, speaker, voices=VOICES, shot_ids=None):
        job = spoken.start(self.store, p.id, shot_ids, speaker=speaker, voices=lambda: voices)
        self.assertTrue(spoken.wait(job.id, 10))
        return spoken.get(job.id), self.store.load(p.id)

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(spoken, "default_voice", return_value="af_heart")
        patch.start()
        self.addCleanup(patch.stop)

    def test_each_line_is_spoken_with_its_speakers_voice(self):
        p = self.cast(self.new(shots=2, voice="am_michael"), ("Mara", "a woman"), ("Tom", "a man"))
        mara, tom = (r.id for r in p.references.characters)
        p = self.op(p, "set_lines", shotId=p.shots[0].id,
                    lines=[{"speaker": mara, "text": "Who is there?"}, {"speaker": tom, "text": "Only me."}])
        p = self.op(p, "set_lines", shotId=p.shots[1].id,
                    lines=[{"speaker": mara, "text": "Come in."}, {"text": "She opened the door."}])
        self.assertEqual(len(spoken.left(p)), 4)
        speaker = FakeSpeaker(1.5)
        job, p = self.run_job(p, speaker)
        self.assertEqual(job.state, "done", job.error)
        self.assertEqual(len(job.spoken), 4)
        chars = self.chars(p)
        self.assertEqual(set(job.picked), {mara, tom})
        self.assertNotEqual(chars["Mara"].voice, chars["Tom"].voice)
        self.assertNotIn("am_michael", {chars["Mara"].voice, chars["Tom"].voice})  # the narrator's own voice
        used = dict(speaker.calls)
        self.assertEqual(used["Who is there?"], chars["Mara"].voice)
        self.assertEqual(used["Come in."], chars["Mara"].voice)  # the same voice for all her lines
        self.assertEqual(used["Only me."], chars["Tom"].voice)
        self.assertEqual(used["She opened the door."], "am_michael")
        first, second = p.shots[0].lines
        a, b = p.clip(first.clipId), p.clip(second.clipId)
        self.assertEqual((a.kind, a.anchor.shotId, a.anchor.offset), ("voice", p.shots[0].id, spoken.LEAD_IN))
        self.assertAlmostEqual(b.anchor.offset, spoken.LEAD_IN + 1.5 + spoken.GAP, places=3)
        self.assertEqual(a.source.label, "Mara")
        self.assertTrue((self.folder(p) / a.source.path).is_file())
        self.assertEqual(spoken.left(p), [])

    def test_every_cast_member_gets_a_distinct_voice_before_the_lines(self):
        p = self.cast(self.new(shots=1), ("Iris", "an old woman"), ("Jonah", "her son, a man"))
        iris, jonah = (r.id for r in p.references.characters)
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"speaker": iris, "text": "I am staying."}])
        job, p = self.run_job(p, FakeSpeaker())
        # Bug N: only a character with a line a voice speaks gets a voice; Jonah has none yet, so he gets one later.
        self.assertEqual(set(job.picked), {iris})
        chars = self.chars(p)
        self.assertIsNone(chars["Jonah"].voice)
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"speaker": iris, "text": "I am staying."},
                                                                  {"speaker": jonah, "text": "Then I stay too."}])
        job, p = self.run_job(p, FakeSpeaker())
        self.assertEqual(set(job.picked), {jonah})
        chars = self.chars(p)
        self.assertNotEqual(chars["Iris"].voice, chars["Jonah"].voice)

    def test_a_new_voice_is_spoken_again_and_replaces_the_clip(self):
        p = self.cast(self.new(shots=1), ("Mara", "a woman"))
        mara = p.references.characters[0].id
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"speaker": mara, "text": "Hello."}])
        _job, p = self.run_job(p, FakeSpeaker())
        old_clip = p.shots[0].lines[0].clipId
        p = self.op(p, "add_caption", clipId=old_clip, start=0.0, end=1.0, text="Hello.")
        p = self.op(p, "edit_reference", refId=mara, voice="af_bella")
        self.assertEqual(len(spoken.left(p)), 1)
        speaker = FakeSpeaker()
        _job, p = self.run_job(p, speaker)
        self.assertEqual(speaker.calls, [("Hello.", "af_bella")])
        self.assertIsNone(p.clip(old_clip))
        self.assertEqual([c for c in p.captions if c.clipId == old_clip], [])
        self.assertEqual(len([a for a in p.audio if a.kind == "voice"]), 1)

    def test_rewording_drops_the_clip_and_keeping_the_words_keeps_it(self):
        p = self.new(shots=1)
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": "One."}, {"text": "Two."}])
        _job, p = self.run_job(p, FakeSpeaker())
        one, two = p.shots[0].lines
        p = self.op(p, "set_lines", shotId=p.shots[0].id,
                    lines=[{"id": one.id, "text": "One."}, {"id": two.id, "text": "Two, again."}])
        self.assertEqual(p.shots[0].lines[0].clipId, one.clipId)
        self.assertIsNone(p.shots[0].lines[1].clipId)
        self.assertIsNone(p.clip(two.clipId))
        self.assertEqual(len(spoken.left(p)), 1)

    def test_nothing_left_is_refused(self):
        p = self.new(shots=1)
        with self.assertRaisesRegex(ValueError, "No shot has a spoken line"):
            spoken.start(self.store, p.id, speaker=FakeSpeaker(), voices=lambda: VOICES)

    def test_a_failing_speaker_fails_the_job(self):
        p = self.new(shots=1)
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": "One."}])

        def broken(text, voice_id):
            raise RuntimeError("The voice model is not downloaded.")

        job, _p = self.run_job(p, broken)
        self.assertEqual(job.state, "failed")
        self.assertIn("not downloaded", job.error)

    def test_long_lines_are_noted(self):
        p = self.new(shots=1)
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": "A very long line."}])
        job, p = self.run_job(p, FakeSpeaker(seconds=6.0))
        self.assertEqual((p.shots[0].seconds, job.notes), (7.0, []))  # its clip is still to make: the shot grows
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": "An even longer line than that."}])
        job, p = self.run_job(p, FakeSpeaker(seconds=9.0))
        self.assertEqual(p.shots[0].seconds, 8.0)  # up to the speech limit, then the note
        self.assertTrue(any("longer than the shot" in n for n in job.notes), job.notes)


class PlannerTests(VoiceCase):
    def test_line_fields_map_names_and_drop_unknown_speakers(self):
        p = self.cast(self.new(), ("Mara", "a woman"))
        mara = p.references.characters[0].id
        got = planner.line_fields(p, {"lines": [{"speaker": "Mara", "text": "Hi."}, {"speaker": "Zed", "text": "Yo."},
                                                {"speaker": "", "text": "  "}, {"text": "third"}]})
        self.assertEqual(got, {"lines": [{"speaker": mara, "text": "Hi."}, {"speaker": None, "text": "Yo."}]})
        self.assertEqual(planner.line_fields(p, {"lines": "nonsense"}), {})

    def test_planned_shot_lines_become_shot_lines(self):
        p = self.cast(self.new(), ("Mara", "a woman"))
        mara = p.references.characters[0].id
        p = self.op(p, "apply_plan", mode="replace",
                    shots=[{"title": "A", "stillPrompt": "sea", "lines": [{"speaker": mara, "text": "Hi."}]}])
        self.assertEqual(p.shots[0].lines[0].speaker, mara)


class RestTests(VoiceCase):
    def plan(self, p, speech=None):
        # No sound model on this test machine, whatever the real home holds: no ambience bed joins the step.
        return rest.plan(p, film_state(p, self.folder(p)), lambda: "no music model", None, lambda: speech,
                         lambda _p: (None, "No sound model is installed."))

    def test_sound_step_speaks_lines_before_music(self):
        p = self.new(shots=1)
        self.assertEqual(self.plan(p)["steps"][-1], {"id": "timeline", "state": "skipped"})
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": "Once."}])
        step = self.plan(p)["steps"][-1]
        self.assertEqual(step, {"id": "timeline", "state": "todo", "lines": 1, "music": False, "speech": None})
        step = self.plan(p, speech="No voice is ready.")["steps"][-1]
        self.assertEqual((step["state"], step["speech"]), ("skipped", "No voice is ready."))

    def test_adapter_starts_the_lines_and_waits(self):
        p = self.new(shots=1)
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": "Once."}])
        started = []
        adapter = rest.RestAdapter(jobs=lambda pid: [], can_make=lambda: "no music model", store=self.store,
                                   can_speak=lambda: None, speaker=lambda _request, store, pid: started.append(pid))
        project, film = self.store.load(p.id), film_state(p, self.folder(p))
        steps = rest.plan(project, film, lambda: "no music model", None, lambda: None)
        own = adapter._lines_step(project, steps)  # noqa: SLF001
        own["act"](None)
        self.assertEqual(started, [p.id])

    def test_shots_step_asks_for_lines_when_the_brief_has_speech(self):
        p = self.new()
        p = self.op(p, "set_plan", brief="Two friends talk on a pier, with dialogue.")
        text = rest.RestAdapter._shots_step(p, film_state(p, self.folder(p)))  # noqa: SLF001
        self.assertIn("lines [{speaker, text}]", text)
        p = self.op(p, "set_plan", brief="Waves at dawn.")
        self.assertNotIn("lines [{speaker", rest.RestAdapter._shots_step(p, film_state(p, self.folder(p))))  # noqa: SLF001


KOKORO_ONLY = [v for v in VOICES if v["kind"] == "builtin"]  # no voice the list calls old, no "Describe a voice"


class FitTests(VoiceCase):
    """Check 17 Dec (bug N): Iris, a woman in her seventies, got Kokoro af_heart although the clips said all her lines.
    Only a character with a line a voice speaks gets a voice, and only one that fits them."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(spoken, "default_voice", return_value="af_heart")
        patch.start()
        self.addCleanup(patch.stop)

    def run_job(self, p, speaker, voices):
        job = spoken.start(self.store, p.id, None, speaker=speaker, voices=lambda: voices)
        self.assertTrue(spoken.wait(job.id, 10))
        return spoken.get(job.id), self.store.load(p.id)

    def kettle(self):
        """Iris and Jonah in shot 1 (their lines are said by the clip), a narrator line in shot 2."""
        p = self.cast(self.new(shots=2), ("Iris", "a retired lighthouse keeper, a woman in her seventies with a grey "
                                                  "braid"), ("Jonah", "her son in his forties with a short beard"))
        iris, jonah = (r.id for r in p.references.characters)
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, referenceImages=[iris, jonah])
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"speaker": iris, "text": "The sea is my home."},
                                                                  {"speaker": jonah, "text": "Please, Mum."}])
        p = self.op(p, "set_lines", shotId=p.shots[1].id, lines=[{"text": "The kettle sang."}])
        return p, iris, jonah

    def test_guess_reads_the_voice_words_first_and_decades(self):
        guess = cast_voices.guess
        self.assertEqual(guess(Reference(id="a", name="Iris", description="a woman in her seventies")),
                         {"gender": "female", "age": "old"})
        self.assertEqual(guess(Reference(id="b", name="Iris", description="a woman with a grey braid")),
                         {"gender": "female", "age": "old"})
        self.assertEqual(guess(Reference(id="c", name="Jonah", description="a man in his 40s")),
                         {"gender": "male", "age": None})
        self.assertEqual(guess(Reference(id="d", name="Ed", description="a man in his 70s")), {"gender": "male", "age": "old"})
        jonah = Reference(id="e", name="Jonah", description="her son, grey-haired",
                          voiceDescription="A middle-aged man's voice, warm and tentative")
        self.assertEqual(guess(jonah), {"gender": "male", "age": None})  # his own words win; "aged" is not "old"
        iris = Reference(id="f", name="Iris", description="a keeper", voiceDescription="An elderly woman's voice, low")
        self.assertEqual(guess(iris), {"gender": "female", "age": "old"})

    def test_an_old_woman_gets_no_young_voice(self):
        p = self.cast(self.new(), ("Iris", "a woman in her seventies"), ("Tom", "a fisherman, he has a beard"))
        iris, tom = (r.id for r in p.references.characters)
        picks = cast_voices.pick(p, KOKORO_ONLY)
        self.assertEqual(list(picks), [tom])
        self.assertTrue(picks[tom].startswith("am_"))
        self.assertEqual(cast_voices.no_fit(p, KOKORO_ONLY), [{"refId": iris, "gender": "female", "age": "old"}])
        # A model that makes a voice from words: she gets one from her own words.
        self.assertEqual(cast_voices.pick(p, VOICES)[iris], "design")
        self.assertEqual(cast_voices.no_fit(p, VOICES), [])
        # A voice the list calls old and a woman's: that one.
        mature = [*KOKORO_ONLY, voice("preset:Grace", "female", kind="preset", about="Mature and calm")]
        self.assertEqual(cast_voices.pick(p, mature)[iris], "preset:Grace")
        # An old man: the old Chinese preset only when nothing in English fits and no voice can be made from words.
        p2 = self.cast(self.new(), ("Ed", "an old man"))
        ed = p2.references.characters[0].id
        self.assertEqual(cast_voices.pick(p2, VOICES)[ed], "design")
        self.assertEqual(cast_voices.pick(p2, [v for v in VOICES if v["id"] != "design"])[ed], "preset:Uncle_Fu")

    def test_speakers_whose_lines_the_clips_say_get_no_voice(self):
        p, iris, jonah = self.kettle()
        self.assertEqual(spoken.voiced_speakers(p), set())
        speaker = FakeSpeaker()
        job, p = self.run_job(p, speaker, VOICES)
        self.assertEqual(job.picked, {})
        self.assertEqual(speaker.calls, [("The kettle sang.", "af_heart")])
        self.assertIsNone(p.reference(iris).voice)
        self.assertIsNone(p.reference(jonah).voice)

    def test_a_line_moved_to_a_voice_gets_a_fitting_voice_or_none(self):
        p, iris, jonah = self.kettle()
        first = p.shots[0].lines[0]
        p = self.op(p, "line_voice", shotId=p.shots[0].id, lineIds=[first.id])  # "Speak it with a voice instead"
        self.assertEqual(spoken.voiced_speakers(p), {iris})
        self.assertEqual(spoken.no_fit(p, KOKORO_ONLY), [{"refId": iris, "gender": "female", "age": "old"}])
        self.assertEqual(spoken.no_fit_lines(p, KOKORO_ONLY), 1)
        # Kokoro only: her line is left unspoken with a note, never read by a young voice; the narrator's is spoken.
        speaker = FakeSpeaker()
        job, p = self.run_job(p, speaker, KOKORO_ONLY)
        self.assertEqual((job.state, job.picked, job.total, len(job.spoken)), ("done", {}, 1, 1))
        self.assertEqual(speaker.calls, [("The kettle sang.", "af_heart")])
        self.assertIn("No voice here sounds like Iris", job.notes[0])
        self.assertIsNone(p.reference(iris).voice)
        self.assertIsNone(rest._lines_failed(p.id))  # noqa: SLF001 - no job of the run's; nothing to stop on
        # Do the rest does not count her line, so it goes on to the music rather than speak it again.
        film = film_state(p, self.folder(p))
        with mock.patch.object(rest, "_SPEECH_CHECK", [time.monotonic(), None, KOKORO_ONLY]):
            steps = rest.plan(p, film, lambda: "no music model", None, None)
        self.assertNotIn("lines", steps["steps"][-1])
        self.assertEqual(rest.lines_wanted(p, lambda: None, lambda: KOKORO_ONLY), (0, None))
        # With "Describe a voice" ready, she is spoken from her own words, the same seed for every line of hers.
        speaker = FakeSpeaker()
        job, p = self.run_job(p, speaker, VOICES)
        self.assertEqual(job.picked, {iris: "design"})
        self.assertEqual(speaker.calls, [("The sea is my home.", "design")])
        style = speaker.styles[0]
        self.assertIn("elderly woman", style["style"])  # her voice words, read from her look
        self.assertEqual(style["seed"], spoken.zlib.crc32(iris.encode()) % 2**31)
        self.assertIsNone(p.reference(jonah).voice)  # his lines are still the clip's


class RouteTests(StoryboardRouteCase):
    def test_lines_state_and_suggest(self):
        pid, data = self.create(shots=1)
        data = self.op(pid, data["project"]["revision"], "add_reference", {"kind": "character", "name": "Mara",
                                                                          "description": "a woman"})
        with mock.patch.object(spoken, "list_voices", return_value=VOICES):
            state = self.get(f"/projects/{pid}/lines")
            self.assertEqual((state["total"], state["left"], state["speech"]), (0, 0, None))
            got = self.post(f"/projects/{pid}/voices/suggest")
            ref = data["project"]["references"]["characters"][0]["id"]
            self.assertEqual(got["voices"][ref], "af_heart")
            self.post(f"/projects/{pid}/lines/speak", {}, code=400)  # nothing to speak yet
            self.assertEqual(state["noFit"], [])
        with mock.patch.object(spoken, "list_voices", return_value=[]):
            self.assertEqual(self.post(f"/projects/{pid}/voices/suggest")["voices"], {})
            self.assertIn("No voice is ready", self.get(f"/projects/{pid}/lines")["speech"])
        self.get(f"/projects/{pid}/lines/sj_missing", code=404)

    def test_lines_state_names_a_speaker_no_voice_fits(self):
        pid, data = self.create(shots=1)
        data = self.op(pid, data["project"]["revision"], "add_reference", {"kind": "character", "name": "Iris",
                                                                          "description": "a woman in her seventies"})
        ref = data["project"]["references"]["characters"][0]["id"]
        shot = data["project"]["shots"][0]["id"]
        self.op(pid, data["project"]["revision"], "set_lines", {"shotId": shot, "lines": [{"speaker": "Iris",
                                                                                           "text": "Off screen."}]})
        with mock.patch.object(spoken, "list_voices", return_value=KOKORO_ONLY):
            state = self.get(f"/projects/{pid}/lines")
        self.assertEqual(state["noFit"], [{"refId": ref, "gender": "female", "age": "old"}])
        with mock.patch.object(spoken, "list_voices", return_value=VOICES):
            self.assertEqual(self.get(f"/projects/{pid}/lines")["noFit"], [])


class AgentToolTests(unittest.TestCase):
    """The lead writes lines by cast name and sets a character's voice through the agent tools (the agent tool tests'
    own set-up, borrowed without their tests)."""

    setUp = tool_tests.StoryboardToolTests.setUp
    _inbox = tool_tests.StoryboardToolTests._inbox
    call = tool_tests.StoryboardToolTests.call
    project = tool_tests.StoryboardToolTests.project

    def test_lines_and_a_character_voice_through_the_tools(self):
        info = self.project(shots=1)
        pid = info["projectId"]
        info = self.call("storyboard_project", {"action": "add_ref", "project_id": pid, "revision": info["revision"],
                                                "kind": "character", "name": "Mara", "description": "a woman"})
        ref = info["refId"]
        info = self.call("storyboard_project", {"action": "edit_ref", "project_id": pid, "revision": info["revision"],
                                                "ref_id": ref, "voice": "af_bella"})
        got = self.call("storyboard_project", {"action": "get", "project_id": pid})
        shot = got["shotIds"][0]
        self.assertEqual(got["project"]["references"]["characters"][0]["voice"], "af_bella")
        self.call("storyboard_shot", {"action": "edit", "project_id": pid, "revision": got["revision"], "shot_id": shot,
                                      "lines": [{"speaker": "Mara", "text": "Hello."}, {"speaker": "", "text": "Rain."}]})
        lines = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]["shots"][0]["lines"]
        self.assertEqual([(ln["speaker"], ln["text"]) for ln in lines], [(ref, "Hello."), (None, "Rain.")])

    def test_a_speaker_not_in_the_cast_goes_to_the_narrator_with_a_note(self):
        # Re-run 17 Dec: the lead is never pushed to add a cast member just to say a line.
        info = self.project(shots=1)
        pid = info["projectId"]
        info = self.call("storyboard_project", {"action": "add_ref", "project_id": pid, "revision": info["revision"],
                                                "kind": "character", "name": "Mae", "description": "a woman"})
        got = self.call("storyboard_project", {"action": "get", "project_id": pid})
        out = self.call("storyboard_shot", {"action": "edit", "project_id": pid, "revision": got["revision"],
                                            "shot_id": got["shotIds"][0],
                                            "lines": [{"speaker": "Passerby", "text": "Nice night."},
                                                      {"speaker": "mae", "text": "It is."}]})
        self.assertIn("Not in the cast: Passerby", out["note"])
        project = self.call("storyboard_project", {"action": "get", "project_id": pid})["project"]
        self.assertEqual([(ln["speaker"], ln["text"]) for ln in project["shots"][0]["lines"]],
                         [(None, "Nice night."), (info["refId"], "It is.")])
        self.assertEqual([r["name"] for r in project["references"]["characters"]], ["Mae"])  # nobody added


if __name__ == "__main__":
    unittest.main()
