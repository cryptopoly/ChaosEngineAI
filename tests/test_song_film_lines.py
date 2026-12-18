"""A film cut to its song (B1581 to B1584): no spoken lines from the writer, no line fit stretch, no voice or ambience
from Do the rest, the way back for a project already in that state, and a music video's cast kept to the brief."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.keep_going import rest
from backend_service.mcp_bridge import access
from backend_service.storyboard import deps, line_fit, ops, planner, planner_cast, readiness, song_lines  # noqa: F401
from backend_service.storyboard.models import (Anchor, AudioClip, AudioSource, Caption, Project, Shot, Song,
                                               SpokenLine, Take)
from backend_service.storyboard.timeline import compute_timeline

LYRICS = ["Introducing the CryptoRaptor", "Getting you ready for the crypto rapture",
          "Gonna free you from your banking captor", "Listen as I rap about a monetary fracture"]


def song_project(lines=True) -> Project:
    p = Project(id="00000000000000ab", name="mv",
                song=Song(path="media/song/s.wav", seconds=8.0, lyrics=list(LYRICS)))
    for n in range(4):
        p.shots.append(Shot(id=f"s{n}", order=n, title=f"B {n}", stillPrompt="a raptor raps", seconds=2.0, trimOut=2.0))
    if lines:
        p.shots[1].lines = [SpokenLine(id="l1", text="Gonna free you from your banking captor, listen as I rap about "
                                                      "a monetary fracture", clipId="a1")]
        p.shots[2].lines = [SpokenLine(id="l2", text="Welcome to my show, friends")]
    return p


class NoStretchNoVoiceTests(unittest.TestCase):
    def test_line_fit_never_lengthens_a_song_film(self):
        p = song_project()
        self.assertEqual(line_fit.lengths(p), {})
        p.song = None
        self.assertTrue(line_fit.lengths(p))  # without the song the long line still lengthens its shot

    def test_do_the_rest_speaks_nothing_and_adds_no_ambience_even_with_stale_lines(self):
        p = song_project()
        self.assertEqual(rest.lines_wanted(p, can_speak=lambda: None), (0, None))
        self.assertEqual(rest.ambience_wanted(p, model_check=lambda _p: ("model", None)), (0, None))
        self.assertEqual(rest._line_floors(p), "")  # noqa: SLF001
        self.assertEqual(rest._lines_hint(p), "")  # noqa: SLF001

    def test_the_writer_gives_no_lines_in_a_song_film(self):
        p = song_project(lines=False)
        raw = {"lines": [{"speaker": "", "text": "Introducing the CryptoRaptor"}]}
        self.assertEqual(planner.line_fields(p, raw), {})
        p.song = None
        self.assertEqual(planner.line_fields(p, raw)["lines"][0]["text"], "Introducing the CryptoRaptor")


class AgentToolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for patcher in (mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.base / "sb")}),
                        mock.patch.object(access, "_path", lambda: self.base / "agent_access.json")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(api_token="t"))
        access.set_enabled(True)
        self.headers = {"Authorization": f"Bearer {access.get_token()}"}

    def call(self, name, arguments):
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        result = self.client.post("/mcp", json=body, headers=self.headers).json()["result"]
        self.assertFalse(result["isError"], result["content"][0]["text"])
        return json.loads(result["content"][0]["text"])

    def test_lines_from_an_agent_are_dropped_in_a_song_film_but_typed_ones_stay(self):
        from backend_service.routes.storyboard import get_store

        info = self.call("storyboard_project", {"action": "create", "name": "MV"})
        pid = info["projectId"]
        info = self.call("storyboard_shot", {"action": "add", "project_id": pid, "revision": info["revision"],
                                             "fields": {"title": "a", "stillPrompt": "raptor", "seconds": 2}})
        store = get_store()
        folder = store.folder(pid)
        (folder / "media" / "song").mkdir(parents=True, exist_ok=True)
        (folder / "media" / "song" / "s.wav").write_bytes(b"RIFF")

        def add_song(p, _folder):
            p.song = Song(path="media/song/s.wav", seconds=8.0, lyrics=list(LYRICS))

        project = store.mutate(pid, None, add_song, "set_song")
        shot_id = project.shots[0].id
        reply = self.call("storyboard_shot", {"action": "edit", "project_id": pid, "revision": project.revision,
                                              "shot_id": shot_id, "fields": {"stillPrompt": "raptor on stage"},
                                              "lines": [{"speaker": "", "text": "Introducing the CryptoRaptor"}]})
        self.assertIn("cut to its song", reply["note"])
        project = store.load(pid)
        self.assertEqual(project.shots[0].lines, [])
        self.assertEqual(project.shots[0].stillPrompt, "raptor on stage")
        # The owner's own line, typed on the Shots step (an op), is kept and does not lengthen the shot.
        project = ops.run_op(store, pid, project.revision, "edit_shot",
                             {"shotId": shot_id, "lines": [{"speaker": "", "text": "A long spoken welcome to the "
                                                            "show from me, before the song starts to play"}]})
        self.assertEqual(len(project.shots[0].lines), 1)
        self.assertEqual(line_fit.lengths(project), {})


class WayBackTests(unittest.TestCase):
    def stretched(self) -> Project:
        p = song_project()
        p.shots[1].seconds = p.shots[1].trimOut = 6.5  # line fit's stretch, before the fix
        p.audio = [AudioClip(id="a1", kind="voice", source=AudioSource(path="media/audio/a1.wav", measuredSeconds=4.0),
                             anchor=Anchor(shotId="s1")),
                   AudioClip(id="a2", kind="sfx", role="ambience", source=AudioSource(path="media/audio/a2.wav"),
                             anchor=Anchor(shotId="s0"))]
        p.captions = [Caption(id="c1", clipId="a1", start=2.0, end=6.0, text="Gonna free you")]
        return p

    def test_sung_tells_a_lyric_copy_from_other_words(self):
        self.assertTrue(song_lines.sung(LYRICS, "gonna free you from your banking captor, listen as I rap"))
        self.assertFalse(song_lines.sung(LYRICS, "Welcome to my show, friends"))
        self.assertFalse(song_lines.sung(LYRICS, ""))

    def test_without_lyrics_every_narrator_line_counts(self):
        p = song_project()
        p.song.lyrics = []
        self.assertEqual(song_lines.lyric_lines(p), {"s1": ["l1"], "s2": ["l2"]})

    def test_cut_lengths_need_the_plan_to_match_the_unstretched_shots(self):
        p = self.stretched()
        lyric = song_lines.lyric_lines(p)
        planned = [{"seconds": 2.0}] * 4
        self.assertEqual(song_lines.cut_lengths(p, planned, lyric), {"s1": 2.0})
        self.assertEqual(song_lines.cut_lengths(p, [{"seconds": 2.0}] * 3, lyric), {})  # another shot count
        self.assertEqual(song_lines.cut_lengths(p, [{"seconds": 1.5}] * 4, lyric), {})  # cut another way

    def test_the_op_takes_out_lyric_lines_voices_captions_and_beds_and_puts_the_cut_back(self):
        p = self.stretched()
        self.assertEqual(song_lines.summary(p), {"lines": 1, "voices": 1, "beds": 1})
        song_lines.song_lines_out(p, Path("."), song_lines.SongLinesOut(seconds={"s1": 2.0}))
        self.assertEqual(p.shots[1].lines, [])
        self.assertEqual([line.id for line in p.shots[2].lines], ["l2"])  # typed by hand: kept
        self.assertEqual(p.audio, [])
        self.assertEqual(p.captions, [])
        self.assertEqual((p.shots[1].seconds, p.shots[1].trimOut), (2.0, 2.0))
        self.assertAlmostEqual(compute_timeline(p).total, p.song.seconds)

    def test_a_clip_made_longer_is_cut_back_not_made_again(self):
        p = self.stretched()
        shot = p.shots[1]
        shot.takes = [Take(id="t1", still="media/s1/t1/still.png", clip="media/s1/t1/clip.mp4", measuredSeconds=6.5)]
        shot.activeTake = "t1"
        shot.takes[0].basis = deps.fingerprint(p, shot)
        song_lines.song_lines_out(p, Path("."), song_lines.SongLinesOut(seconds={"s1": 2.0}))
        self.assertEqual(shot.takes[0].basis, deps.fingerprint(p, shot))

    def test_export_check_offers_the_way_back(self):
        p = self.stretched()
        timeline = compute_timeline(p)
        qual = {"draftShots": [], "staleShots": [], "target": {"width": 1280, "height": 720, "fps": 24}}
        worth = readiness.readiness(p, timeline, None, qual)["worthFixing"]
        item = next(w for w in worth if w["code"] == "song-lines")
        self.assertEqual(item["action"], "song-lines-out")
        self.assertIn("ambience bed", item["message"])
        self.assertTrue(any(w["code"] == "song-length" for w in worth))  # the film runs past the song
        song_lines.song_lines_out(p, Path("."), song_lines.SongLinesOut(seconds={"s1": 2.0}))
        worth = readiness.readiness(p, compute_timeline(p), None, qual)["worthFixing"]
        self.assertFalse([w for w in worth if w["code"] in ("song-lines", "song-length")])

    def test_the_op_refuses_a_project_with_no_song(self):
        p = song_project()
        p.song = None
        with self.assertRaises(ops.OpError):
            song_lines.song_lines_out(p, Path("."), song_lines.SongLinesOut())


class SongCastTests(unittest.TestCase):
    BRIEF = ("The star is the CryptoRaptor, rapping on a neon stage. Story shots: a bull and a bear facing off, a "
             "whale swimming through a city of coins, a bank vault crumbling.")

    def test_only_the_lead_and_the_brief_names_stay(self):
        cast = [{"name": "CryptoRaptor", "inEveryShot": True}, {"name": "Bull Trader", "inEveryShot": False},
                {"name": "Bear Trader", "inEveryShot": False}, {"name": "Whale Diver", "inEveryShot": False},
                {"name": "Vault Guard", "inEveryShot": False}]
        self.assertEqual([c["name"] for c in planner_cast.song_cast(cast, self.BRIEF)], ["CryptoRaptor"])

    def test_a_named_second_performer_stays_and_no_lead_keeps_the_first(self):
        brief = "A duet: Crypto Raptor and Luna Moth sing on the moon."
        cast = [{"name": "CryptoRaptor", "inEveryShot": False}, {"name": "Luna Moth", "inEveryShot": False},
                {"name": "Al", "inEveryShot": False}]
        self.assertEqual([c["name"] for c in planner_cast.song_cast(cast, brief)], ["CryptoRaptor", "Luna Moth"])
        self.assertEqual(planner_cast.song_cast([{"name": "Zed", "inEveryShot": False}], brief)[0]["name"], "Zed")

    def test_the_writer_is_told_in_a_song_film(self):
        p = song_project(lines=False)
        p.plan.brief = self.BRIEF
        asked = {}

        def fake_ask(_state, prompt, _schema, max_tokens=3000):
            asked["prompt"] = prompt
            return {"characters": [{"name": "CryptoRaptor", "who": "a raptor", "look": "green", "lead": True},
                                   {"name": "Bull Trader", "who": "a man", "look": "suit", "lead": False}]}, {}

        with mock.patch.object(planner_cast, "ask", fake_ask):
            out = planner_cast.suggest_cast(None, p, Path("."))
        self.assertIn("music video", asked["prompt"])
        self.assertEqual([c["name"] for c in out["characters"]], ["CryptoRaptor"])


if __name__ == "__main__":
    unittest.main()
