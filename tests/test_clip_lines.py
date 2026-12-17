"""Lines said in the clip (D0260): a line whose speaker is in the picture is written into the clip's prompt with the
speaker's voice, heard by speech-to-text once the clip is made, made again once when it was not said, and kept as the
dialogue in the mix; narrator and off-screen lines stay with a voice.

Covers the voice words, which lines go to the clip, the prompt, the word error, the batch's check and one remake (a
stand-in clip maker and ear), the speech job leaving said lines alone, the timeline hiding an older voice clip of a
line the clip now says, the mix routing (no music mute, the dialogue level, the dip under the heard times), the
fingerprint, the ops and the guide. No model runs.
"""

from __future__ import annotations

import unittest

from backend_service.storyboard import clip_lines, clip_sound, deps, spoken
from backend_service.storyboard.assemble import Lane
from backend_service.storyboard.assemble_graphs import build_mix_graph, clip_speech_spans
from backend_service.storyboard.models import ClipLine, ClipSpeech, Reference, TakeSound
from backend_service.storyboard.ops import OpError
from backend_service.storyboard.render_plan import AudioInput, ShotInput
from backend_service.storyboard.timeline import build_render_plan, compute_timeline
from tests.storyboard_fixtures import FakeGenerators, StoreCase, fake_wav


class VoiceWordsTests(unittest.TestCase):
    def test_read_from_the_look(self):
        iris = Reference(id="r1", name="Iris", description="An elderly woman with a grey braid, a Scottish fisherwoman")
        self.assertEqual(clip_lines.default_voice_description(iris),
                         "an elderly woman's voice, soft and slightly hoarse, a Scottish accent, slow and unhurried")
        jonah = Reference(id="r2", name="Jonah", description="A bearded man in a teal henley")
        self.assertEqual(clip_lines.default_voice_description(jonah), "a man's voice, clear and natural, an even pace")
        kid = Reference(id="r3", name="Pip", description="a little girl of eight")
        self.assertTrue(clip_lines.default_voice_description(kid).startswith("a girl's voice"))

    def test_own_words_win(self):
        ref = Reference(id="r1", name="Iris", description="old woman", voiceDescription="  a deep   gravelly voice ")
        self.assertEqual(clip_lines.voice_description(ref), "a deep gravelly voice")


class WordErrorTests(unittest.TestCase):
    def test_words_ignore_case_and_punctuation(self):
        self.assertEqual(clip_lines.word_error("The sea is home.", "the sea, is HOME"), 0.0)
        self.assertEqual(clip_lines.word_error("The sea is home.", "the tea is home"), 0.25)
        self.assertEqual(clip_lines.word_error("The sea is home.", ""), 1.0)
        self.assertGreater(clip_lines.word_error("Stay.", "stay with me tonight please"), 1.0)

    def test_judge(self):
        asked = {"lines": [{"id": "l1", "text": "You came back."}, {"id": "l2", "text": "I always do."}]}
        good = clip_lines.judge(asked, {"text": "You came back. I always do.", "spans": [[0.4, 1.4], [1.9, 2.8]]})
        self.assertTrue(good.ok)
        self.assertEqual(good.spans, [(0.4, 1.4), (1.9, 2.8)])
        bad = clip_lines.judge(asked, {"text": "Thank you.", "spans": []})
        self.assertFalse(bad.ok)
        unchecked = clip_lines.judge(asked, None)
        self.assertIsNone(unchecked.ok)
        self.assertTrue(clip_lines.better(bad, good))
        self.assertFalse(clip_lines.better(good, unchecked))


class LinesCase(StoreCase):
    def film(self):
        """Two shots: Iris and Jonah in shot 1, only Jonah in shot 2."""
        p = self.new(shots=2)
        p = self.op(p, "add_reference", kind="character", name="Iris", description="An elderly woman, Scottish")
        p = self.op(p, "add_reference", kind="character", name="Jonah", description="A bearded man")
        iris, jonah = (r.id for r in p.references.characters)
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, referenceImages=[iris, jonah])
        p = self.op(p, "edit_shot", shotId=p.shots[1].id, referenceImages=[jonah])
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"speaker": "Iris", "text": "You came back."},
                                                                  {"speaker": "Jonah", "text": "I always do."},
                                                                  {"text": "The storm had passed."}])
        p = self.op(p, "set_lines", shotId=p.shots[1].id, lines=[{"speaker": "Iris", "text": "The sea is home."}])
        return p

    def run_batch(self, project, hear, what="both"):
        from backend_service.storyboard.batch import Batch

        gens = FakeGenerators(self.src)
        seeds: list = []

        def make_clip(shot, proj, start):
            seeds.append(shot.seed)
            path, info = gens.make_clip(shot, proj, start)
            _, said = clip_lines.with_lines(proj, shot, "Waves roll.")
            return path, {**info, **({"speech": clip_lines.asked(said)} if said else {})}

        batch = Batch(self.store, project.id, what, gens.make_still, make_clip, gens.unload, gens.last_frame,
                      shot_ids=[s.id for s in project.shots], force=True)
        batch.hear = hear
        batch.start(project.revision)
        batch.run()
        return self.store.load(project.id), seeds


class RoutingTests(LinesCase):
    def test_only_speakers_in_the_picture_go_to_the_clip(self):
        p = self.film()
        one, two = p.shots
        self.assertEqual([ln.text for ln in clip_lines.planned(p, one)], ["You came back.", "I always do."])
        self.assertEqual(clip_lines.planned(p, two), [])  # Iris is off screen in shot 2: a voice speaks it
        self.assertEqual(sorted(ln.text for _, ln in spoken.left(p)), ["The sea is home.", "The storm had passed."])
        self.assertEqual(spoken.in_clip_count(p), 2)

    def test_a_line_moved_to_a_voice_and_an_upload_shot_stay_with_a_voice(self):
        p = self.film()
        first = p.shots[0]
        p = self.op(p, "line_voice", shotId=first.id, lineIds=[first.lines[0].id])
        self.assertEqual([ln.text for ln in clip_lines.planned(p, p.shots[0])], ["I always do."])
        p = self.op(p, "line_voice", shotId=first.id, lineIds=[first.lines[0].id], useVoice=False)
        self.assertEqual(len(clip_lines.planned(p, p.shots[0])), 2)
        with self.assertRaises(OpError):
            self.op(p, "line_voice", shotId=first.id, lineIds=["l-none"])

    def test_the_prompt_names_the_speaker_their_voice_and_the_words(self):
        p = self.film()
        p = self.op(p, "edit_reference", refId=p.references.characters[1].id, voiceDescription="a deep calm voice")
        text, said = clip_lines.with_lines(p, p.shots[0], "Iris turns from the stove")
        self.assertEqual(len(said), 2)
        self.assertTrue(text.startswith("Iris turns from the stove. Iris speaks in an elderly woman's voice"))
        self.assertIn(': "You came back."', text)
        self.assertIn('Jonah speaks in a deep calm voice: "I always do."', text)
        self.assertIn("Audio: Iris's voice and Jonah's voice", text)
        self.assertNotIn("The storm had passed", text)  # the narrator is never in the clip
        same, none = clip_lines.with_lines(p, p.shots[1], "Waves.")
        self.assertEqual((same, none), ("Waves.", []))
        long, _ = clip_lines.with_lines(p, p.shots[0], "x" * 5000)
        self.assertLessEqual(len(long), 4000)
        self.assertIn('"You came back."', long)  # the motion words give way, never the lines


class CheckAndRemakeTests(LinesCase):
    def test_a_clip_that_says_its_lines_is_kept_and_the_voice_left_alone(self):
        p = self.film()
        heard = []

        def hear(path):
            heard.append(path)
            return {"text": "You came back. I always do.", "spans": [[0.5, 2.6]]}

        p, seeds = self.run_batch(p, hear)
        take = p.shots[0].active()
        self.assertTrue(take.speech.ok)
        self.assertEqual(take.speech.tries, 1)
        self.assertEqual([c.text for c in take.speech.lines], ["You came back.", "I always do."])
        self.assertIsNone(p.shots[1].active().speech)  # shot 2's clip says nothing; its line is a voice's
        self.assertEqual(len(heard), 1)
        self.assertEqual(sorted(ln.text for _, ln in spoken.left(p)), ["The sea is home.", "The storm had passed."])
        self.assertEqual(clip_lines.speech_spans(p.shots[0]), [(0.5, 2.6)])
        self.assertEqual(deps.fingerprint(p, p.shots[0]), take.basis)

    def test_a_clip_that_did_not_say_them_is_made_again_once_with_a_new_seed(self):
        p = self.film()
        answers = iter([{"text": "Thank you.", "spans": []}, {"text": "You came back. I always do.", "spans": [[1, 2]]}])
        p, seeds = self.run_batch(p, lambda path: next(answers))
        take = p.shots[0].active()
        self.assertTrue(take.speech.ok)
        self.assertEqual(take.speech.tries, 2)
        self.assertEqual(len(seeds), 3)  # shot 1 twice, shot 2 once
        self.assertIsNotNone(seeds[1])  # the remake asked for its own new seed
        self.assertEqual(p.shots[0].seed, None)  # the shot keeps its own

    def test_still_wrong_after_the_remake_keeps_the_closer_one_with_a_warning(self):
        p = self.film()
        answers = iter([{"text": "You came.", "spans": [[1, 2]]}, {"text": "Nothing like it", "spans": []}])
        p, _ = self.run_batch(p, lambda path: next(answers))
        take = p.shots[0].active()
        self.assertFalse(take.speech.ok)
        self.assertEqual(take.speech.heard, "You came.")  # the closer of the two
        self.assertEqual(take.speech.tries, 2)
        self.assertEqual([ln.text for ln in clip_lines.mismatched(p.shots[0])], ["You came back.", "I always do."])
        from backend_service.storyboard.guide import build

        self.assertEqual(build(p, folder=self.folder(p))["unheard"], [p.shots[0].id])
        # "Speak it with a voice instead": the lines leave the clip, the speech job speaks them, the warning goes
        ids = [ln.id for ln in clip_lines.mismatched(p.shots[0])]
        p = self.op(p, "line_voice", shotId=p.shots[0].id, lineIds=ids)
        self.assertEqual(clip_lines.mismatched(p.shots[0]), [])
        self.assertEqual(len(spoken.left(p)), 4)
        self.assertEqual(deps.fingerprint(p, p.shots[0]), take.basis)  # moving a line to a voice remakes nothing

    def test_no_speech_to_text_here_keeps_the_clip_unchecked(self):
        p, seeds = self.run_batch(self.film(), lambda path: None)
        self.assertIsNone(p.shots[0].active().speech.ok)
        self.assertEqual(len(seeds), 2)
        self.assertEqual(clip_lines.mismatched(p.shots[0]), [])

    def test_a_model_without_sound_leaves_every_line_to_a_voice(self):
        from backend_service.storyboard.batch import Batch

        p = self.film()
        gens = FakeGenerators(self.src)  # its clips say nothing (no ``speech`` in their info)
        batch = Batch(self.store, p.id, "both", gens.make_still, gens.make_clip, gens.unload, gens.last_frame, force=True)
        batch.start(p.revision)
        batch.run()
        p = self.store.load(p.id)
        self.assertEqual(len(spoken.left(p)), 4)
        self.assertEqual(spoken.in_clip_count(p), 0)

    def test_rewording_a_said_line_makes_the_shot_stale(self):
        p, _ = self.run_batch(self.film(), lambda path: {"text": "You came back. I always do.", "spans": []})
        shot = p.shots[0]
        lines = [{"id": ln.id, "speaker": ln.speaker, "text": ln.text} for ln in shot.lines]
        lines[0]["text"] = "You came home."
        p = self.op(p, "set_lines", shotId=shot.id, lines=lines)
        self.assertNotEqual(deps.fingerprint(p, p.shots[0]), p.shots[0].active().basis)
        self.assertFalse(clip_lines.carried(p.shots[0], p.shots[0].lines[0]))  # a voice speaks it until remade


class MixTests(LinesCase):
    def said_film(self):
        p, _ = self.run_batch(self.film(), lambda path: {"text": "You came back. I always do.", "spans": [[0.5, 2.5]]})
        return p

    def test_an_older_voice_clip_of_a_said_line_leaves_the_mix_and_comes_back_with_a_voice(self):
        p = self.film()
        first = p.shots[0].lines[0]
        p = self.op(p, "add_audio", kind="voice", path=str(fake_wav(self.src / "line.wav")),
                    anchor={"shotId": p.shots[0].id, "offset": 0.3})
        clip_id = p.audio[-1].id

        def link(project, folder):
            project.shot(p.shots[0].id).lines[0].clipId = clip_id

        self.store.mutate(p.id, None, link, "test")
        answers = {"text": "You came back. I always do.", "spans": []}
        p, _ = self.run_batch(self.store.load(p.id), lambda path: answers)
        self.assertNotIn(clip_id, [a.id for a in compute_timeline(p).audio])
        self.assertIsNotNone(p.clip(clip_id))  # kept in the project
        p = self.op(p, "line_voice", shotId=p.shots[0].id, lineIds=[first.id])
        self.assertIn(clip_id, [a.id for a in compute_timeline(p).audio])

    def test_a_clip_that_says_lines_is_never_muted_for_music_and_sits_at_the_lines_level(self):
        p = self.said_film()
        shot = p.shots[0]
        take = shot.active()
        take.sound = TakeSound(rmsDb=-30.0, peakDb=-10.0, heldNotes=9, music=True)
        self.assertFalse(clip_sound.music_muted(shot, take))
        self.assertEqual(clip_sound.native_db(p, shot), 9.0)  # -30 to -14 is +16, capped by the -1 dBFS peak ceiling
        other = p.shots[1]
        other.active().sound = TakeSound(rmsDb=-30.0, peakDb=-10.0, heldNotes=9, music=True)
        self.assertTrue(clip_sound.music_muted(other))

    def test_the_render_plan_carries_the_heard_times(self):
        p = self.said_film()
        plan = build_render_plan(p, preview=True, folder=self.folder(p))
        self.assertEqual(plan["shots"][0]["speech"], [[0.5, 2.5]])
        self.assertNotIn("speech", plan["shots"][1])

    def test_music_dips_under_the_clips_speech_and_the_clips_sound_does_not(self):
        shots = [ShotInput(id="a", video="/x/a.mp4", hash="a", trim_in=1.0, trim_out=5.0, speech=[(0.5, 2.0), (3.0, 4.0)]),
                 ShotInput(id="b", video="/x/b.mp4", hash="b", speed=2.0, speech=[(1.0, 3.0)])]
        spans = clip_speech_spans(shots, [0.0, 4.0])
        self.assertEqual(spans, [(0.0, 1.0), (2.0, 3.0), (4.5, 5.5)])
        lanes = [Lane(AudioInput(id="m", kind="music", path="/x/m.wav", duck=True), 1, 10.0)]
        graph, _ = build_mix_graph(lanes, 48000 * 8, None, duck_db=10.0, speech_spans=[(2.0, 3.0)])
        self.assertIn("clip((t-1.75)/0.25,0,1)*clip((3.5-t)/0.5,0,1)", graph)
        self.assertNotIn("[natd]", graph)  # the clip's own speech is the dialogue: never dipped
        self.assertNotIn("sidechaincompress", graph)
        plain, _ = build_mix_graph(lanes, 48000 * 8, None, duck_db=10.0)
        self.assertNotIn("volume='", plain)


class OpsTests(LinesCase):
    def test_voice_words_on_a_character_only(self):
        p = self.film()
        iris = p.references.characters[0].id
        p = self.op(p, "edit_reference", refId=iris, voiceDescription="  a low,  warm voice ")
        self.assertEqual(p.reference(iris).voiceDescription, "a low, warm voice")
        p = self.op(p, "edit_reference", refId=iris, voiceDescription="")
        self.assertIsNone(p.reference(iris).voiceDescription)
        p = self.op(p, "add_reference", kind="place", name="Kitchen")
        with self.assertRaises(OpError):
            self.op(p, "edit_reference", refId=p.references.places[0].id, voiceDescription="x")

    def test_the_writers_voice_words_come_with_a_new_character(self):
        p = self.new()
        p = self.op(p, "add_characters", characters=[{"name": "Iris", "description": "old", "voiceDescription": "a soft voice"}])
        self.assertEqual(p.references.characters[0].voiceDescription, "a soft voice")

    def test_set_lines_keeps_a_lines_own_choice(self):
        p = self.film()
        shot = p.shots[0]
        p = self.op(p, "line_voice", shotId=shot.id, lineIds=[shot.lines[0].id])
        lines = [{"id": ln.id, "speaker": ln.speaker, "text": ln.text} for ln in p.shots[0].lines]
        p = self.op(p, "set_lines", shotId=shot.id, lines=lines)
        self.assertTrue(p.shots[0].lines[0].useVoice)

    def test_old_projects_load_and_keep_their_voice_lines(self):
        take = ClipSpeech(lines=[ClipLine(id="l1", text="Hi.")])
        self.assertEqual(ClipSpeech.model_validate(take.model_dump(mode="json")), take)
        p = self.film()
        self.assertTrue(all(not ln.useVoice for s in p.shots for ln in s.lines))


if __name__ == "__main__":
    unittest.main()
