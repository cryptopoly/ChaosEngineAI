"""Film sound layers (B1491): each clip's own sound levelled before the join, music found in a clip muted, the music
and ambience dipped under the spoken lines from their known times, and one ambience bed per scene under every cut.

Synthetic sound only (numpy and the bundled ffmpeg): a held chord, noise, a gliding voice-like tone, quiet and loud
clips. No model runs: the sound model is a stand-in that writes a file.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
import unittest
import wave
from pathlib import Path

import numpy as np

from backend_service.keep_going import rest
from backend_service.keep_going.project_state import film_state
from backend_service.storyboard import ambience, clip_sound, ffmpeg_bin
from backend_service.storyboard.assemble import render
from backend_service.storyboard.assemble_graphs import build_mix_graph, duck_spans, duck_volume
from backend_service.storyboard.models import (ExportSettings, Project, Shot, SoundSettings, Take, TakeSound)
from backend_service.storyboard.render_plan import RenderPlan
from backend_service.storyboard.timeline import build_render_plan, compute_timeline
from tests.storyboard_fixtures import StoreCase
from tests.test_storyboard_routes import StoryboardRouteCase

RATE = 16000


def _ffmpeg() -> str | None:
    try:
        return ffmpeg_bin.ffmpeg_exe()
    except RuntimeError:
        return None


def write_wav(path: Path, samples: np.ndarray, rate: int = RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def times(seconds: float, rate: int = RATE) -> np.ndarray:
    return np.arange(0, seconds, 1 / rate)


def pad(seconds=5.0, rate=RATE, level=0.1):
    """A held chord (A minor, four harmonics each): the kind of music a clip model adds."""
    t = times(seconds, rate)
    out = sum(level / h * np.sin(2 * np.pi * f * h * t) for f in (220.0, 261.6, 329.6) for h in (1, 2, 3, 4))
    return out + 0.003 * np.random.default_rng(3).standard_normal(t.size)


def noise(seconds=5.0, rate=RATE, level=0.1, seed=1):
    return level * np.random.default_rng(seed).standard_normal(int(seconds * rate))


def voice_like(seconds=5.0, rate=RATE):
    """Speech-like: harmonics on a pitch that glides, in syllables."""
    t = times(seconds, rate)
    f0 = 140 + 60 * np.sin(2 * np.pi * 0.7 * t) + 20 * np.sin(2 * np.pi * 3.1 * t)
    phase = 2 * np.pi * np.cumsum(f0) / rate
    syllables = np.clip(np.sin(2 * np.pi * 2.5 * t), 0, 1)
    return syllables * sum(0.1 / h * np.sin(h * phase) for h in range(1, 12)) + 0.003 * noise(seconds, rate, 1.0, 5)


def pop_song(seconds=5.0, rate=RATE):
    """A song the held-note check alone misses: a chord a second, a sung melody on eighth notes, a kick on the beat."""
    t = times(seconds, rate)
    chords = ((220.0, 277.2, 329.6), (196.0, 246.9, 293.7), (174.6, 220.0, 261.6), (246.9, 311.1, 370.0))
    out = np.zeros(t.size)
    for n in range(int(np.ceil(seconds))):
        part = (t >= n) & (t < n + 1)
        out[part] += sum(0.05 / h * np.sin(2 * np.pi * f * h * t[part]) for f in chords[n % 4] for h in (1, 2))
    melody = (440.0, 493.9, 523.3, 587.3, 659.3, 587.3, 523.3, 392.0)
    for n in range(int(seconds * 4)):
        part = (t >= n * 0.25) & (t < (n + 1) * 0.25)
        f0 = melody[n % len(melody)] * (1 + 0.004 * np.sin(2 * np.pi * 5 * t[part]))
        out[part] += sum(0.06 / h * np.sin(2 * np.pi * f0 * h * t[part]) for h in (1, 2, 3))
    for beat in np.arange(0, seconds, 0.5):  # 120 BPM
        part = (t >= beat) & (t < beat + 0.12)
        out[part] += 0.4 * np.exp(-(t[part] - beat) * 30) * np.sin(2 * np.pi * 60 * (t[part] - beat))
    return out + 0.003 * np.random.default_rng(4).standard_normal(t.size)


def buzz(seconds=5.0, rate=RATE):
    """A bee swarm or an engine: a steady buzz rich in harmonics, its pitch wavering a little."""
    t = times(seconds, rate)
    f0 = 210 * (1 + 0.01 * np.sin(2 * np.pi * 0.8 * t))
    phase = 2 * np.pi * np.cumsum(f0) / rate
    return sum(0.08 / h * np.sin(h * phase) for h in range(1, 9)) + 0.01 * noise(seconds, rate, 1.0, 6)


def rms_db(samples: np.ndarray) -> float:
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(samples)))) + 1e-12)


def decode(exe: str, path: Path, rate: int = 48000) -> np.ndarray:
    raw = subprocess.run([exe, "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


class HeldNotesTests(unittest.TestCase):
    def test_a_held_chord_is_music_and_noise_or_speech_is_not(self):
        self.assertGreaterEqual(clip_sound.held_notes(pad().astype(np.float32)), clip_sound.MUSIC_MIN_NOTES)
        self.assertGreaterEqual(clip_sound.held_notes((pad() + noise(level=0.05)).astype(np.float32)),
                                clip_sound.MUSIC_MIN_NOTES)
        self.assertLessEqual(clip_sound.held_notes(noise().astype(np.float32)), 2)
        self.assertLessEqual(clip_sound.held_notes(voice_like().astype(np.float32)), 2)

    def test_one_steady_hum_is_one_note_not_music(self):
        hum = 0.1 * np.sin(2 * np.pi * 120 * times(5.0)) + noise(level=0.01)
        self.assertLessEqual(clip_sound.held_notes(hum.astype(np.float32)), 1)

    def test_moving_tones_over_a_beat_are_music_and_buzz_speech_or_noise_are_not(self):
        f32 = lambda x: x.astype(np.float32)  # noqa: E731
        self.assertTrue(clip_sound.is_music(f32(pop_song())))
        for name, x in (("buzz", buzz()), ("speech", voice_like()), ("noise", noise())):
            with self.subTest(name):
                self.assertFalse(clip_sound.is_music(f32(x)), clip_sound.moving_tones(f32(x)))

    def test_a_short_or_brief_note_is_not_held(self):
        self.assertEqual(clip_sound.held_notes(pad(seconds=0.3).astype(np.float32)), 0)
        blip = np.concatenate([pad(seconds=0.6), noise(seconds=4.4, level=0.05)])  # 0.6 s of chord, then noise
        self.assertLess(clip_sound.held_notes(blip.astype(np.float32)), clip_sound.MUSIC_MIN_NOTES)


class LevelGainTests(unittest.TestCase):
    def test_gain_brings_rms_to_the_target_within_limits(self):
        self.assertEqual(clip_sound.level_gain(TakeSound(rmsDb=-30.0, peakDb=-20.0)), 6.0)
        self.assertEqual(clip_sound.level_gain(TakeSound(rmsDb=-16.0, peakDb=-4.0)), -8.0)
        self.assertEqual(clip_sound.level_gain(TakeSound(rmsDb=-47.0, peakDb=-30.0)), clip_sound.MAX_BOOST_DB)
        self.assertEqual(clip_sound.level_gain(TakeSound(rmsDb=-30.0, peakDb=-3.0)), 2.0)  # the peak holds it back
        self.assertEqual(clip_sound.level_gain(None), 0.0)
        self.assertEqual(clip_sound.level_gain(TakeSound()), 0.0)

    def test_native_db_mutes_music_keeps_song_mutes_and_levels_the_rest(self):
        take = Take(id="t1", clip="media/s1/t1/clip.mp4", origin="generate",
                    sound=TakeSound(rmsDb=-34.0, peakDb=-20.0, heldNotes=12, music=True))
        shot = Shot(id="s1", takes=[take], activeTake="t1")
        project = Project(id="0123456789abcdef", name="F", shots=[shot])
        self.assertEqual(clip_sound.native_db(project, shot), -math.inf)
        shot.keepClipMusic = True
        self.assertEqual(clip_sound.native_db(project, shot), 10.0)
        shot.nativeSoundDb = -3.0
        self.assertEqual(clip_sound.native_db(project, shot), 7.0)
        project.export = ExportSettings(sound=SoundSettings(levelClips=False))
        self.assertEqual(clip_sound.native_db(project, shot), -3.0)
        shot.nativeSoundDb = -60.0
        project.export = ExportSettings()
        self.assertEqual(clip_sound.native_db(project, shot), -60.0)
        take.origin = "upload"  # the owner's own footage is never muted for music
        shot.keepClipMusic, shot.nativeSoundDb = False, 0.0
        self.assertEqual(clip_sound.native_db(project, shot), 10.0)


class DuckTests(unittest.TestCase):
    def test_spans_join_when_their_ramps_meet(self):
        self.assertEqual(duck_spans([(5.0, 6.0), (1.0, 2.0), (2.5, 3.0)], 10.0), [(1.0, 3.0), (5.0, 6.0)])
        self.assertEqual(duck_spans([(9.0, 12.0), (-1.0, 0.5)], 10.0), [(0.0, 0.5), (9.0, 10.0)])

    def test_no_dip_without_depth_or_lines(self):
        self.assertIsNone(duck_volume([(1.0, 2.0)], 0))
        self.assertIsNone(duck_volume([], 8))
        text = duck_volume([(1.0, 2.0)], 8)
        self.assertIn("eval=frame", text)
        self.assertIn("0.601893", text)  # 8 dB down: 1 - 10^(-8/20)

    def test_the_graph_uses_the_envelope_not_the_compressor(self):
        from backend_service.storyboard.assemble import Lane
        from backend_service.storyboard.render_plan import AudioInput

        lanes = [Lane(AudioInput(id="m", kind="music", path="/x/m.wav", duck=True), 1, 10.0),
                 Lane(AudioInput(id="v", kind="voice", path="/x/v.wav", start=2.0), 2, 1.5)]
        graph, _ = build_mix_graph(lanes, 48000 * 8, None, duck_db=8.0, native_gain_db=-3.0)
        self.assertNotIn("sidechaincompress", graph)
        self.assertIn("clip((t-1.75)/0.25,0,1)*clip((4-t)/0.5,0,1)", graph)
        self.assertIn("volume=-3dB[nat]", graph)
        older, _ = build_mix_graph(lanes, 48000 * 8, None)
        self.assertIn("sidechaincompress", older)


@unittest.skipIf(_ffmpeg() is None, "ffmpeg is not available")
class RenderedSoundTests(unittest.TestCase):
    """Real ffmpeg on synthetic sound: levelled clips, the dip under a line."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.exe = _ffmpeg()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def clip(self, name: str, sound: np.ndarray, seconds: float) -> Path:
        wav = write_wav(self.root / f"{name}.wav", sound, 48000)
        out = self.root / f"{name}.mp4"
        subprocess.run([self.exe, "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i",
                        f"color=c=gray:s=64x36:r=24:d={seconds}", "-i", str(wav), "-shortest",
                        "-c:v", "libx264" if "libx264" in ffmpeg_bin.ffmpeg_encoders() else "mpeg4",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(out)], check=True)
        return out

    def plan(self, name: str, shots: list[dict], audio: list[dict] | None = None, duck_db: float | None = None):
        return RenderPlan.from_dict({"width": 64, "height": 36, "fps": 24, "preview": True, "loudness_lufs": None,
                                     "out_path": str(self.root / f"{name}.mp4"), "work_dir": str(self.root / f"w-{name}"),
                                     "shots": shots, "audio": audio or [], "duck_db": duck_db})

    def test_levelling_brings_two_clips_within_2_db(self):
        loud = self.clip("loud", noise(2.0, 48000, 0.2, 7), 2.0)   # about -14 dB RMS
        quiet = self.clip("quiet", noise(2.0, 48000, 0.006, 8), 2.0)  # about -44 dB RMS
        gains = []
        for path in (loud, quiet):
            sound = clip_sound.measure(path)
            self.assertFalse(sound.music)
            gains.append(clip_sound.level_gain(sound))
        before = [rms_db(decode(self.exe, p)[4800:-4800]) for p in (loud, quiet)]
        self.assertGreater(before[0] - before[1], 25)
        plan = self.plan("levelled", [
            {"id": "a", "video": str(loud), "hash": "loud1", "trim_in": 0, "trim_out": 2, "native_sound_db": gains[0]},
            {"id": "b", "video": str(quiet), "hash": "quiet1", "trim_in": 0, "trim_out": 2, "native_sound_db": gains[1]},
        ])
        render(plan)
        film = decode(self.exe, Path(plan.out_path))
        after = [rms_db(film[int(a * 48000):int(b * 48000)]) for a, b in ((0.2, 1.8), (2.2, 3.8))]
        # The quiet clip is boosted the most it may be (12 dB), so they meet within the limit's reach; two clips in
        # the common range (-16 to -36 dB) meet within 2 dB.
        self.assertLess(abs(after[0] - after[1]), 30 - clip_sound.MAX_BOOST_DB + 2)
        mid = self.clip("mid", noise(2.0, 48000, 0.02, 9), 2.0)  # about -34 dB RMS
        plan = self.plan("levelled2", [
            {"id": "a", "video": str(loud), "hash": "loud1", "trim_in": 0, "trim_out": 2, "native_sound_db": gains[0]},
            {"id": "c", "video": str(mid), "hash": "mid1", "trim_in": 0, "trim_out": 2,
             "native_sound_db": clip_sound.level_gain(clip_sound.measure(mid))},
        ])
        render(plan)
        film = decode(self.exe, Path(plan.out_path))
        after = [rms_db(film[int(a * 48000):int(b * 48000)]) for a, b in ((0.2, 1.8), (2.2, 3.8))]
        self.assertLess(abs(after[0] - after[1]), 2.0)
        self.assertLess(abs(after[0] - clip_sound.TARGET_RMS_DB), 2.5)

    def test_music_in_a_clip_is_measured_as_music(self):
        sound = clip_sound.measure(self.clip("padded", pad(4.0, 48000), 4.0))
        self.assertTrue(sound.music)
        self.assertFalse(clip_sound.measure(self.clip("talk", voice_like(4.0, 48000), 4.0)).music)
        song = clip_sound.measure(self.clip("song", pop_song(4.0, 48000), 4.0))
        self.assertLess(song.heldNotes, clip_sound.MUSIC_MIN_NOTES)  # no held notes: the second signal finds it
        self.assertTrue(song.music)
        self.assertFalse(clip_sound.measure(self.clip("bees", buzz(4.0, 48000), 4.0)).music)

    def test_a_clips_own_sound_dips_under_a_spoken_line(self):
        picture = self.clip("babble", voice_like(6.0, 48000), 6.0)  # a clip model's own speech-like sound
        line = write_wav(self.root / "line.wav", np.zeros(int(1.5 * 48000)), 48000)  # its times are what count
        plan = self.plan("natduck", [{"id": "a", "video": str(picture), "hash": "bab1", "trim_in": 0, "trim_out": 6,
                                      "native_sound_db": 0}],
                         [{"id": "v", "kind": "voice", "path": str(line), "start": 2.5}], duck_db=0.0)
        render(plan)
        film = decode(self.exe, Path(plan.out_path))
        before = rms_db(film[int(0.4 * 48000):int(1.6 * 48000)])
        under = rms_db(film[int(2.8 * 48000):int(3.8 * 48000)])
        self.assertGreater(before - under, 15.0)  # even with the music's dip set to none

    def test_music_dips_under_a_line_by_the_duck_depth(self):
        picture = self.clip("silent", np.zeros(6 * 48000), 6.0)
        music = write_wav(self.root / "music.wav", 0.1 * np.sin(2 * np.pi * 440 * times(6.0, 48000)), 48000)
        line = write_wav(self.root / "line.wav", np.zeros(int(1.5 * 48000)), 48000)  # its times are what count
        plan = self.plan("ducked", [{"id": "a", "video": str(picture), "hash": "sil1", "trim_in": 0, "trim_out": 6,
                                     "native_sound_db": "-inf"}],
                         [{"id": "m", "kind": "music", "path": str(music), "start": 0, "duck": True},
                          {"id": "v", "kind": "voice", "path": str(line), "start": 2.5}], duck_db=8.0)
        render(plan)
        film = decode(self.exe, Path(plan.out_path))
        before = rms_db(film[int(0.5 * 48000):int(1.5 * 48000)])
        under = rms_db(film[int(2.7 * 48000):int(3.8 * 48000)])
        after = rms_db(film[int(5.0 * 48000):int(5.8 * 48000)])
        self.assertAlmostEqual(before - under, 8.0, delta=1.0)
        self.assertAlmostEqual(before, after, delta=0.5)

    def test_a_line_said_in_the_clip_dips_the_music_and_keeps_the_clips_own_sound(self):
        """D0260: the clip's own speech is the dialogue: never dipped; the music dips under its heard times."""
        speech = np.zeros(6 * 48000)
        speech[int(2.5 * 48000):int(4.0 * 48000)] = voice_like(1.5, 48000)
        picture = self.clip("saysit", speech, 6.0)
        music = write_wav(self.root / "music2.wav", 0.1 * np.sin(2 * np.pi * 440 * times(6.0, 48000)), 48000)
        plan = self.plan("inclip", [{"id": "a", "video": str(picture), "hash": "say1", "trim_in": 0, "trim_out": 6,
                                     "native_sound_db": 0, "speech": [[2.5, 4.0]]}],
                         [{"id": "m", "kind": "music", "path": str(music), "start": 0, "duck": True}], duck_db=10.0)
        render(plan)
        film = decode(self.exe, Path(plan.out_path))
        alone = decode(self.exe, picture)
        said = rms_db(alone[int(2.7 * 48000):int(3.8 * 48000)])
        music_before = rms_db(film[int(0.5 * 48000):int(1.5 * 48000)])
        mixed = rms_db(film[int(2.7 * 48000):int(3.8 * 48000)])
        self.assertGreater(mixed, said - 1.0)  # the speech keeps its level: not dipped like a voice clip would
        self.assertLess(rms_db(film[int(4.6 * 48000):int(5.0 * 48000)]), music_before + 0.5)
        self.assertIn("speech", plan.shots[0].to_dict())


class AmbienceCase(StoreCase):
    def film(self):
        """Four shots in two places: shots 1-2 on the pier, 3-4 in the cabin."""
        project = self.new(shots=4)
        project = self.op(project, "add_reference", kind="place", name="Pier", description="A wooden pier at night. Waves.")
        project = self.op(project, "add_reference", kind="place", name="Cabin", description="A small cabin by a wood stove.")
        pier, cabin = (r.id for r in project.references.places)
        for shot, place in zip(project.shots, (pier, None, cabin, None)):
            if place:
                project = self.op(project, "edit_shot", shotId=shot.id, referenceImages=[place])
        return project

    def maker(self):
        calls = []

        def make(caption, seconds):
            calls.append((caption, seconds))
            return write_wav(self.src / f"bed-{len(calls)}.wav", noise(seconds, RATE, 0.05, len(calls)))

        make.model_max = 120
        return make, calls

    def run_job(self, project, **kw):
        job = ambience.start(self.store, project.id, **kw)
        self.assertTrue(ambience.wait(job.id, 20))
        return ambience.get(job.id), self.store.load(project.id)


class AmbienceTests(AmbienceCase):
    def test_scenes_and_descriptions(self):
        project = self.film()
        scenes = ambience.scenes(project)
        self.assertEqual([len(s.shot_ids) for s in scenes], [2, 2])
        self.assertEqual([s.place.name for s in scenes], ["Pier", "Cabin"])
        text = ambience.describe(project, scenes[0])
        self.assertIn("Pier: A wooden pier at night", text)
        self.assertIn("Sounds: waves, water lapping", text)  # sound words, read from the place's words
        self.assertIn("no music", text)
        self.assertNotIn("Waves.", text)  # the place's first sentence only
        self.assertIn("Sounds: room tone,", ambience.describe(project, scenes[1]))  # a cabin is inside
        self.assertIn("a crackling fire", ambience.describe(project, scenes[1]))
        self.assertEqual(ambience.ask_seconds(scenes[0], 11), 9.0)
        self.assertEqual(ambience.ask_seconds(scenes[0], 5), 5.0)

    def test_a_scene_with_no_place_is_described_by_its_sounds_not_its_picture_prompt(self):
        project = self.op(self.new(), "set_plan", brief="Iris and her son Jonah at her kitchen table on a windy, rainy "
                                                        "evening; the kettle boils.")
        project = self.op(project, "add_shot", title="t", seconds=4, motionPrompt="She pours",
                          stillPrompt="Wide shot of a small kitchen at dusk, Iris at the table under the lamp, its "
                                      "warm glow pooling over the worn oilcloth and the chipped blue teapot beside her")
        text = ambience.describe(project, ambience.scenes(project)[0])
        self.assertTrue(text.startswith("Background ambience of a kitchen. Sounds: room tone, rain, wind, a kettle."),
                        text)
        self.assertNotIn("Wide shot", text)
        self.assertLessEqual(len(text), 300)
        self.assertEqual(ambience._cut_words("a warm glow pooling over", 14), "a warm glow")  # noqa: SLF001

    def test_an_indoor_scene_hears_only_its_own_sounds(self):
        # Re-run 17 Dec: "rain, wind, waves, a crackling fire" for a kitchen whose brief said "the sea is her home" and
        # whose shot had "a small black stove"; the kettle was cut off.
        project = self.op(self.new(), "set_plan", brief="Iris sits at a kitchen table in her cottage on a windy evening. "
                                                        "She says the sea is her home. Rain against the window, a kettle.")
        project = self.op(project, "add_shot", title="t", seconds=4,
                          stillPrompt="Insert shot of a battered kettle on a small black stove, steam rising")
        text = ambience.describe(project, ambience.scenes(project)[0])
        self.assertIn("Sounds: room tone, rain, wind, a kettle.", text)
        self.assertNotIn("waves", text)
        self.assertNotIn("fire", text)
        pier = self.op(self.new(), "add_reference", kind="place", name="Pier", description="A wooden pier, waves below.")
        pier = self.op(pier, "add_shot", title="p", seconds=4, referenceImages=[pier.references.places[0].id])
        self.assertIn("waves", ambience.describe(pier, ambience.scenes(pier)[0]))  # outdoors: kept

    def test_a_place_only_mentioned_in_the_brief_adds_no_sound(self):
        # Check 17 Dec: "move to the city" in the brief gave a cottage kitchen "distant traffic".
        brief = ("A 20 second dialogue scene. Iris and Jonah sit at a kitchen table in her cottage on a windy evening. "
                 "Jonah asks her to move to the city with him; Iris refuses, says the sea is her home, then pours him "
                 "tea. Rain against the window, a kettle, warm lamp light.")
        project = self.op(self.new(), "set_plan", brief=brief)
        project = self.op(project, "add_shot", title="t", seconds=4,
                          stillPrompt="Wide shot of a small coastal cottage kitchen at dusk, a wooden table under a lamp")
        text = ambience.describe(project, ambience.scenes(project)[0])
        self.assertIn("Sounds: room tone, rain, wind, a kettle.", text)
        self.assertNotIn("traffic", text)
        self.assertNotIn("waves", text)
        # The rule itself: a sentence about another place is left out; a place someone goes to or thinks of is cut.
        self.assertEqual(ambience.brief_here("They walk the city streets. Rain in the kitchen.", {"kitchen"}).strip(),
                         "Rain in the kitchen.")
        self.assertNotIn("city", ambience.brief_here("In the kitchen he asks her to move to the big city.", {"kitchen"}))
        self.assertNotIn("sea", ambience.brief_here("He dreams of the sea.", set()))
        # The city scene itself keeps its traffic, also when someone moves to it.
        city = self.op(self.new(), "set_plan", brief="Ada moves to the city. The city streets are loud.")
        city = self.op(city, "add_shot", title="c", seconds=4, stillPrompt="Ada on a busy city street at night")
        self.assertIn("distant traffic", ambience.describe(city, ambience.scenes(city)[0]))

    def test_one_bed_per_scene_covers_every_cut(self):
        project = self.film()
        make, calls = self.maker()
        job, project = self.run_job(project, maker=make)
        self.assertEqual(job.state, "done", job.error)
        self.assertEqual(len(calls), 2)
        beds = ambience.beds(project)
        self.assertEqual(len(beds), 2)
        self.assertTrue(all(b.loop and b.duck and b.kind == "sfx" for b in beds))
        timeline = compute_timeline(project)
        spans = {a.id: a for a in timeline.audio}
        for scene in ambience.scenes(project):
            bed = spans[ambience.bed_for(project, scene).id]
            for shot_id in scene.shot_ids:
                shot = timeline.shot(shot_id)
                self.assertLessEqual(bed.start, shot.start + 1e-6)
                self.assertGreaterEqual(bed.end, shot.end - 1e-6)
        first, second = (spans[ambience.bed_for(project, s).id] for s in ambience.scenes(project))
        self.assertAlmostEqual(first.start, 0.0)
        self.assertAlmostEqual(first.end - second.start, ambience.FADE, places=3)  # they crossfade on the cut
        self.assertAlmostEqual(second.end, timeline.total)
        self.assertEqual(ambience.left(project), [])
        with self.assertRaises(ValueError):
            ambience.start(self.store, project.id, maker=make)

    def test_a_bed_follows_its_scene_and_is_replaced_when_the_scene_changes(self):
        project = self.film()
        make, calls = self.maker()
        _job, project = self.run_job(project, maker=make)
        last = project.shots[-1]
        project = self.op(project, "edit_shot", shotId=last.id, seconds=8.0)
        timeline = compute_timeline(project)
        bed = next(a for a in timeline.audio if a.id == ambience.bed_for(project, ambience.scenes(project)[1]).id)
        self.assertAlmostEqual(bed.end, timeline.total)
        project = self.op(project, "remove_shot", shotId=last.id)  # the bed now ends with the shot before
        scene = ambience.scenes(project)[1]
        self.assertIsNotNone(ambience.bed_for(project, scene))
        cabin = project.references.places[1].id
        project = self.op(project, "edit_shot", shotId=project.shots[1].id, referenceImages=[cabin])  # scenes move
        self.assertEqual(len(ambience.left(project)), 2)
        _job, project = self.run_job(project, maker=make)
        self.assertEqual(len(ambience.beds(project)), 2)  # the two stale beds are gone
        self.assertEqual(ambience.left(project), [])

    def test_beds_off(self):
        project = self.film()
        project = self.op(project, "edit_project", export={"sound": {"ambience": False}})
        self.assertEqual(ambience.left(project), [])
        self.assertTrue(project.export.sound.levelClips)  # the rest of the sound settings stay

    def test_beds_off_takes_a_made_bed_out_of_the_mix_and_on_brings_it_back(self):
        from backend_service.storyboard.timeline import compute_timeline

        project = self.film()
        make, _calls = self.maker()
        _job, project = self.run_job(project, maker=make)
        bed_ids = {b.id for b in ambience.beds(project)}
        self.assertEqual(len(bed_ids), 2)
        self.assertTrue(bed_ids <= {a.id for a in compute_timeline(project).audio})
        project = self.op(project, "edit_project", export={"sound": {"ambience": False}})
        self.assertFalse(bed_ids & {a.id for a in compute_timeline(project).audio})  # out of the mix and the export
        self.assertEqual({b.id for b in ambience.beds(project)}, bed_ids)  # kept in the project
        project = self.op(project, "edit_project", export={"sound": {"ambience": True}})
        self.assertTrue(bed_ids <= {a.id for a in compute_timeline(project).audio})

    @unittest.skipIf(_ffmpeg() is None, "ffmpeg is not available")
    def test_without_a_model_the_bed_is_cut_from_the_scenes_own_sound(self):
        project = self.new(shots=2)
        exe = _ffmpeg()
        folder = self.folder(project)
        for n, shot in enumerate(project.shots):
            wav = write_wav(self.src / f"c{n}.wav", (pad(4.0) if n == 0 else noise(4.0, RATE, 0.05, n)))
            mp4 = self.src / f"c{n}.mp4"
            subprocess.run([exe, "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x36:r=24:d=4",
                            "-i", str(wav), "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(mp4)], check=True)
            project = self.op(project, "import_take", shotId=shot.id, clip=str(mp4))
        self.assertEqual(len(clip_sound.unmeasured(project)), 2)
        self.assertEqual(ambience.wanted(project, lambda _p: (None, "none")), (0, None))  # nothing measured yet
        job, project = self.run_job(project, use_model=False)
        self.assertEqual(job.state, "done", job.error)
        self.assertEqual(job.measured, 2)
        self.assertTrue(project.shots[0].active().sound.music)
        self.assertFalse(project.shots[1].active().sound.music)
        self.assertEqual(ambience.source_shot(project, ambience.scenes(project)[0]), project.shots[1].id)
        bed = ambience.beds(project)[0]
        self.assertEqual(bed.source.label, "Ambience")
        samples = decode(exe, folder / bed.source.path, 48000)
        self.assertAlmostEqual(len(samples) / 48000, 4.0 - ambience.SEAM, delta=0.15)

    def test_a_near_silent_bed_is_made_again_then_left_out_never_boosted(self):
        project = self.film()
        calls = []

        def silent(caption, seconds):  # -70 dB with a click, as a real model once made
            calls.append(caption)
            x = noise(seconds, RATE, 10 ** (-70 / 20), len(calls))
            x[int(2 * RATE)] = 0.9
            return write_wav(self.src / f"quiet-{len(calls)}.wav", x)

        silent.model_max = 120
        job, project = self.run_job(project, maker=silent)
        self.assertEqual(job.state, "done", job.error)
        self.assertEqual(len(calls), 4)  # each scene asked twice
        self.assertEqual(ambience.beds(project), [])
        self.assertEqual(len(job.notes), 2)
        self.assertIn("near-silence", job.notes[0])

    @unittest.skipIf(_ffmpeg() is None, "ffmpeg is not available")
    def test_a_model_bed_loops_without_a_click_and_is_levelled_from_its_steady_level(self):
        project = self.film()
        make, _calls = self.maker()  # noise at -26 dB
        _job, project = self.run_job(project, maker=make)
        bed = ambience.beds(project)[0]
        self.assertAlmostEqual(bed.gainDb, ambience.TARGET_RMS_DB + 26.0, delta=1.0)
        samples = decode(_ffmpeg(), self.folder(project) / bed.source.path, 48000)
        loop = np.concatenate([samples, samples])
        seam = samples.size
        jump = abs(float(loop[seam]) - float(loop[seam - 1]))
        self.assertLess(jump, 6 * float(np.median(np.abs(np.diff(samples)))) + 0.02)

    def test_steady_level_ignores_a_click(self):
        x = noise(10.0, 48000, 10 ** (-70 / 20)).astype(np.float32)
        x[48000 * 4:48000 * 4 + 2400] = 0.5  # a 50 ms click
        self.assertLess(ambience.steady_db(x), -65)
        self.assertGreater(rms_db(x), -50)  # the file-wide level a click lifts

    def test_a_bed_with_silent_ends_loops_without_a_dropout(self):
        # The sound model's file: a fade up from silence, 9.5 s of steady sound, then 0.35 s of near-silence.
        rate = 48000
        body = noise(9.5, rate, 0.08, 3).astype(np.float32)
        body[:int(0.45 * rate)] *= np.linspace(0.004, 1.0, int(0.45 * rate), dtype=np.float32)
        x = np.concatenate([np.zeros(int(0.2 * rate), np.float32), body, np.full(int(0.35 * rate), 1e-5, np.float32)])
        out = self.base / "bed.wav"
        level = ambience.bed_from(x, out)
        self.assertAlmostEqual(level, rms_db(body[rate:]), delta=1.0)
        with wave.open(str(out)) as f:
            loop = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32767
        self.assertLess(loop.size, x.size - int(0.5 * rate))  # the silent head and tail are gone
        twice = np.concatenate([loop, loop])
        size = rate // 20
        windows = [rms_db(twice[i:i + size]) for i in range(0, twice.size - size, size)]
        self.assertGreater(min(windows), level - 12)  # no 50 ms window drops out, the seam included

    def test_a_loud_crack_is_turned_down_and_the_rest_left_alone(self):
        rate = 48000
        x = noise(6.0, rate, 0.05, 4).astype(np.float32)
        x[2 * rate:2 * rate + 480] = 0.99  # a 10 ms crack at 0 dBFS
        limited = ambience.limit_peaks(x, rate)
        steady = 10 ** (ambience.steady_db(x, rate) / 20)
        self.assertLess(float(np.max(np.abs(limited[2 * rate - 2400:2 * rate + 2400]))),
                        steady * 10 ** ((ambience.CREST_DB + 1) / 20))
        self.assertTrue(np.allclose(limited[4 * rate:], x[4 * rate:]))  # away from the crack: untouched

    def test_trim_keeps_a_steady_bed_whole(self):
        x = noise(3.0, 48000, 0.05, 5).astype(np.float32)
        self.assertEqual(ambience.trim_quiet(x).size, x.size)

    def test_loop_seam_is_continuous(self):
        x = np.sin(2 * np.pi * 3 * np.arange(48000) / 48000).astype(np.float32)
        loop = ambience.loop_from(x, 48000, 0.25)
        self.assertEqual(loop.size, 48000 - 12000)
        self.assertLess(abs(float(loop[-1]) - float(loop[0])), 0.01)


class PlanTests(AmbienceCase):
    def test_render_plan_carries_levelled_sound_layers_and_the_duck(self):
        project = self.new(shots=2)
        folder = self.folder(project)
        clip = folder / "media" / "c.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        clip.write_bytes(b"\x00" * 64)
        rel = "media/c.mp4"

        def change(p, _f):
            for n, shot in enumerate(p.shots):
                take = Take(id=f"t{n}", clip=rel, measuredSeconds=4.0, origin="generate", hashes={"clip": "a" * 64},
                            sound=TakeSound(rmsDb=-30.0, peakDb=-20.0, heldNotes=20 if n else 0, music=bool(n)))
                shot.takes, shot.activeTake, shot.status = [take], take.id, "done"

        project = self.store.mutate(project.id, None, change, "test", reversible=False)
        wav = write_wav(self.src / "m.wav", noise(2.0))
        project = self.op(project, "add_audio", kind="music", path=str(wav), start=0)
        project = self.op(project, "edit_project", export={"sound": {"musicDb": -4, "clipDb": -2, "duckDb": 10}})
        plan = build_render_plan(project, preview=True, folder=folder)
        self.assertEqual(plan["shots"][0]["native_sound_db"], 6.0)
        self.assertEqual(plan["shots"][1]["native_sound_db"], "-inf")
        self.assertEqual(plan["audio"][0]["gain_db"], project.audio[0].gainDb - 4.0)  # its own gain, then the layer's
        self.assertEqual((plan["native_gain_db"], plan["duck_db"]), (-2.0, 10.0))
        RenderPlan.from_dict(plan)  # the plan is valid
        project = self.op(project, "edit_shot", shotId=project.shots[1].id, keepClipMusic=True)
        self.assertEqual(build_render_plan(project, preview=True, folder=folder)["shots"][1]["native_sound_db"], 6.0)

    def test_do_the_rest_makes_the_beds_after_the_lines(self):
        project = self.film()
        film = film_state(project, self.folder(project))
        model = ({"id": "sa3", "name": "Sound", "maxSeconds": 120}, None)
        steps = rest.plan(project, film, lambda: "no music model", None, lambda: None, lambda _p: model)
        self.assertEqual(steps["steps"][-1]["ambience"], 2)
        self.assertEqual(steps["steps"][-1]["ambienceFrom"], "model")
        none = rest.plan(project, film, lambda: "no music model", None, lambda: None, lambda _p: (None, "no"))
        self.assertNotIn("ambience", none["steps"][-1])
        started = []
        adapter = rest.RestAdapter(store=self.store, sound_check=lambda _p: model, can_make=lambda: "no music model",
                                   can_speak=lambda: None, jobs=lambda _pid: [],
                                   ambience_starter=lambda req, store, pid: started.append(pid))
        adapter._ambience_step(project, steps)["act"](None)  # the sound step, once the clips are done
        self.assertEqual(started, [project.id])

    def test_no_ambience_is_planned_under_a_song_with_no_spoken_lines(self):
        """B1575: rain and traffic were planned under a mastered rap song with no lines."""
        from backend_service.storyboard.models import Song

        project = self.film()
        model = ({"id": "sa3", "name": "Sound", "maxSeconds": 120}, None)

        def add_song(p, _f):
            p.song = Song(path="media/song/a.wav", seconds=8.0)

        project = self.store.mutate(project.id, None, add_song, "test_song", reversible=False)
        film = film_state(project, self.folder(project))
        steps = rest.plan(project, film, lambda: "no music model", None, lambda: None, lambda _p: model)
        self.assertNotIn("ambience", steps["steps"][-1])
        project = self.op(project, "set_lines", shotId=project.shots[0].id, lines=[{"speaker": "", "text": "Hello."}])
        # B1582: lines (a stale lyric copy or a typed one) no longer bring the beds back under the song
        self.assertEqual(rest.ambience_wanted(project, lambda _p: model), (0, None))
        project.song = None
        self.assertEqual(rest.ambience_wanted(project, lambda _p: model)[0], 2)  # no song: beds as before

    def test_a_failed_job_stops_the_run_once(self):
        project = self.film()
        rest._AMBIENCE_STARTED[project.id] = "nope"
        self.assertIsNone(rest._ambience_failed(project.id))  # an unknown job is not a failure

        def broken(caption, seconds):
            raise RuntimeError("the sound model fell over")

        job = ambience.start(self.store, project.id, maker=broken)
        self.assertTrue(ambience.wait(job.id, 20))
        rest._AMBIENCE_STARTED[project.id] = job.id
        self.assertIn("fell over", rest._ambience_failed(project.id))
        self.assertIsNone(rest._ambience_failed(project.id))


class MeasureOnMakeTests(StoreCase):
    @unittest.skipIf(_ffmpeg() is None, "ffmpeg is not available")
    def test_a_made_clip_is_measured_when_it_is_put_in_the_take(self):
        from backend_service.storyboard.batch import put_media

        exe = _ffmpeg()
        project = self.new(shots=1)
        wav = write_wav(self.src / "p.wav", pad(3.0))
        mp4 = self.src / "p.mp4"
        subprocess.run([exe, "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", "color=c=gray:s=64x36:r=24:d=3",
                        "-i", str(wav), "-shortest", "-c:v", "mpeg4", "-c:a", "aac", str(mp4)], check=True)
        shot = project.shots[0]
        take = Take(id="t1", origin="generate")
        put_media(self.folder(project), shot, take, "clip", mp4, {"measuredSeconds": 3.0})
        self.assertIsNotNone(take.sound)
        self.assertTrue(take.sound.music)
        self.assertIsNotNone(take.sound.rmsDb)


class RouteTests(StoryboardRouteCase):
    def test_status_and_make(self):
        pid, data = self.create(shots=2)
        state = self.get(f"/projects/{pid}/ambience")
        self.assertEqual(len(state["scenes"]), 1)
        self.assertEqual(state["left"], 1)
        self.assertEqual(state["music"], [])
        data = self.op(pid, data["project"]["revision"], "edit_project", {"export": {"sound": {"ambience": False}}})
        self.assertEqual(self.get(f"/projects/{pid}/ambience")["left"], 0)
        response = self.client.post(f"/api/storyboard/projects/{pid}/ambience/make", json={},
                                    headers={"Authorization": "Bearer app-token"})
        self.assertEqual(response.status_code, 400, response.text)
        self.get(f"/projects/{pid}/ambience/aj-none", code=404)

    def test_sound_settings_are_checked(self):
        pid, data = self.create(shots=1)
        self.op(pid, data["project"]["revision"], "edit_project", {"export": {"sound": {"duckDb": 99}}}, code=400)


if __name__ == "__main__":
    unittest.main()
