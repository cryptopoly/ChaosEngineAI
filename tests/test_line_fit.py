"""Spoken lines that fit their shots (B1525 run fix 5): a shot whose clip is still to be made grows to fit its lines
(up to 8 s), a made clip is never stretched, and the speech job keeps two lines from being spoken at once. No model
runs: a stand-in speaker gives the line lengths."""

from __future__ import annotations

from unittest import mock

from backend_service.keep_going import rest
from backend_service.storyboard import line_fit, spoken
from backend_service.storyboard.models import Take
from backend_service.storyboard.timeline import compute_timeline
from tests.test_storyboard_voices import FakeSpeaker, VOICES, VoiceCase

LONG = "You built a whole life on that rock, Mum, and you never once asked me what I wanted from it."


class LineFitTests(VoiceCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(spoken, "default_voice", return_value="af_heart")
        patch.start()
        self.addCleanup(patch.stop)

    def made(self, project, *indexes, seconds=4.0):
        """Give the shots at ``indexes`` a made clip of ``seconds``."""
        def change(p, _f):
            for n in indexes:
                shot = p.shots[n]
                take = Take(id=f"t{n}", clip="media/c.mp4", measuredSeconds=seconds, origin="generate",
                            hashes={"clip": "a" * 64})
                shot.takes, shot.activeTake, shot.status = [take], take.id, "done"

        return self.store.mutate(project.id, None, change, "test", reversible=False)

    def test_the_estimate_reads_the_words(self):
        self.assertLess(line_fit.estimate_seconds("Hi."), 1.0)
        self.assertGreater(line_fit.estimate_seconds(LONG), 7.0)

    def test_an_open_shot_grows_up_to_eight_seconds_and_a_made_clip_does_not(self):
        p = self.new(shots=3)
        for shot, text in zip(p.shots, ("Stay.", LONG, LONG + " " + LONG)):
            p = self.op(p, "edit_shot", shotId=shot.id, seconds=3)
            p = self.op(p, "set_lines", shotId=shot.id, lines=[{"text": text}])
        grow = line_fit.lengths(p)
        self.assertNotIn(p.shots[0].id, grow)  # short line: fits
        self.assertGreater(grow[p.shots[1].id], 7.0)
        self.assertEqual(grow[p.shots[2].id], 8.0)  # the speech limit
        p = self.made(p, 1)
        self.assertNotIn(p.shots[1].id, line_fit.lengths(p))  # its clip is made: never stretched

    def test_do_the_rest_lengthens_before_the_clips(self):
        p = self.op(self.new(shots=1), "set_flow", styleSkipped=True, castSkipped=True)
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, seconds=3)
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": LONG}])
        adapter = rest.RestAdapter(jobs=lambda pid: [], starter=lambda *a: None, can_make=lambda: None,
                                   store=self.store, can_write=lambda: False)
        view = adapter.read(goal="", project_id=p.id)
        self.assertEqual(view.extra["rest"]["current"], "pictures")
        self.assertIsNotNone(view.act)
        view.act(None)
        self.assertGreater(self.store.load(p.id).shots[0].seconds, 7.0)
        self.assertIsNone(adapter.read(goal="", project_id=p.id).act)  # once: it fits now

    def test_the_speech_job_keeps_lines_apart(self):
        p = self.new(shots=2)
        p = self.made(p, 0, 1)  # both clips made at 4 s: no shot can grow
        before = [s.seconds for s in p.shots]
        p = self.op(p, "set_lines", shotId=p.shots[0].id, lines=[{"text": LONG}])
        p = self.op(p, "set_lines", shotId=p.shots[1].id, lines=[{"text": "No."}])
        job = spoken.start(self.store, p.id, None, speaker=FakeSpeaker(5.0), voices=lambda: VOICES)
        self.assertTrue(spoken.wait(job.id, 10))
        job, p = spoken.get(job.id), self.store.load(p.id)
        self.assertEqual(job.state, "done", job.error)
        timeline = compute_timeline(p)
        spans = sorted((s.start, s.start + s.duration) for s in timeline.audio)
        self.assertEqual(len(spans), 2)
        self.assertGreaterEqual(spans[1][0], spans[0][1] + line_fit.GAP - 1e-3)  # the second waits for the first
        self.assertTrue(any("longer than the shot" in n for n in job.notes))  # the note stays
        self.assertEqual([s.seconds for s in p.shots], before)
