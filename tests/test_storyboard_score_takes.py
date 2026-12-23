"""The Timeline step's music and effects (WP6): takes of the film's music made in the project, one picked onto the
music lane at 0 as the film's length plus 10 s with the music fade, the pick replacing the take there before (one
Undo step), the project's music and effects models, honest times (measured from this computer's runs, else
estimated), the writer's music words, and a described effect put on the effects lane at the playhead."""

from types import SimpleNamespace
from unittest import mock

from backend_service import music_library
from tests.storyboard_fixtures import fake_wav
from tests.test_storyboard_plan import FakeRuntime
from tests.test_storyboard_routes import StoryboardRouteCase

MUSIC_ROWS = [
    {"id": "m-ready", "name": "Score Maker", "ready": True, "reason": None, "minSeconds": 10, "maxSeconds": 600},
    {"id": "m-missing", "name": "Big Score", "ready": False, "reason": "Big Score is not downloaded yet.", "minSeconds": 10, "maxSeconds": 600},
]
SOUND_ROWS = [
    {"id": "stabilityai/stable-audio-open-small", "name": "Open Small", "ready": True, "reason": None, "minSeconds": 1, "maxSeconds": 11},
    {"id": "stabilityai/stable-audio-3-small-sfx", "name": "Stable Audio 3 Small SFX", "ready": True, "reason": None, "minSeconds": 1, "maxSeconds": 120},
]


class _MusicCase(StoryboardRouteCase):
    def setUp(self):
        super().setUp()
        lib = self.base / "music-library"
        lib.mkdir()
        for target in ("backend_service.music_library.library_dir",):
            patcher = mock.patch(target, lambda: lib)
            patcher.start()
            self.addCleanup(patcher.stop)
        rows = mock.patch("backend_service.storyboard.score.model_rows", lambda sound: list(SOUND_ROWS if sound else MUSIC_ROWS))
        rows.start()
        self.addCleanup(rows.stop)
        auto = mock.patch("backend_service.mcp_bridge.models.music_model",
                          lambda state, instrumental=False: {"id": "m-ready", "name": "Score Maker"})
        auto.start()
        self.addCleanup(auto.stop)
        est = mock.patch("backend_service.music_runtime.estimate_run",
                         lambda model, seconds, variations=1, warm=True, steps=None: {"seconds": 33.0 * variations, "coldStartSeconds": 0.0})
        est.start()
        self.addCleanup(est.stop)
        self.asked = []

    def fake_music(self, request, body, source="ui"):
        self.asked.append({**body.model_dump(), "source": source})
        items = [music_library.create({"caption": body.caption, "model": body.modelId, "durationS": body.seconds,
                                       "jobSeconds": 12.0 * body.variations, "variation": i + 1, "title": body.title},
                                      fake_wav(self.base / f"take-{len(self.asked)}-{i}.wav"), ".wav")
                 for i in range(body.variations)]
        return {"items": items, "seconds": 12.0 * body.variations}

    def film(self):
        pid, data = self.create(shots=2)  # two shots of 4 s
        data = self.op(pid, data["project"]["revision"], "set_plan", {"brief": "A trailer with a big orchestral score.", "filmSeconds": 8})
        return pid, data

    def make(self, pid, body, code=200):
        with mock.patch("backend_service.routes.music.generate_music_locked", self.fake_music):
            return self.post(f"/projects/{pid}/score", body, code=code)

    def music(self, payload):
        return [a for a in payload["project"]["audio"] if a["kind"] == "music"]


class ScoreTakeTests(_MusicCase):
    def test_takes_are_listed_and_none_is_in_the_film_until_picked(self):
        pid, _ = self.film()
        out = self.make(pid, {"count": 2, "caption": "Low strings, a music box, drums from 0:04.", "place": False})
        self.assertEqual(len(out["made"]), 2)
        self.assertEqual(self.music(out), [])
        asked = self.asked[0]
        self.assertEqual((asked["variations"], asked["seconds"], asked["instrumental"], asked["modelId"], asked["source"]),
                         (2, 18, True, "m-ready", "storyboard"))
        self.assertEqual(asked["caption"], "Low strings, a music box, drums from 0:04.")
        info = self.get(f"/projects/{pid}/score")
        self.assertEqual([t["id"] for t in info["takes"]], out["made"])
        self.assertEqual([t["onLane"] for t in info["takes"]], [False, False])
        self.assertEqual((info["seconds"], info["filmSeconds"], info["spareSeconds"]), (18, 8.0, 10))
        self.assertTrue(all(music_library.get(i)["projectId"] == pid for i in out["made"]))
        stage = next(s for s in out["guide"]["stages"]["stages"] if s["id"] == "timeline")
        self.assertNotEqual(stage["status"], "done")

    def test_a_pick_lands_at_0_faded_and_replaces_the_take_before_in_one_undo(self):
        pid, _ = self.film()
        first, second = self.make(pid, {"count": 2, "place": False})["made"]
        out = self.post(f"/projects/{pid}/score/pick", {"itemId": second})
        [clip] = self.music(out)
        self.assertEqual((clip["start"], clip["fadeOut"], clip["duck"], clip["gainDb"]), (0.0, 2.0, True, -6.0))
        stage = next(s for s in out["guide"]["stages"]["stages"] if s["id"] == "timeline")
        self.assertEqual(stage["status"], "done")
        info = self.get(f"/projects/{pid}/score")
        self.assertEqual([t["onLane"] for t in info["takes"]], [False, True])

        out = self.post(f"/projects/{pid}/score/pick", {"itemId": first, "revision": out["project"]["revision"]})
        self.assertEqual(len(self.music(out)), 1)
        self.assertEqual([t["onLane"] for t in self.get(f"/projects/{pid}/score")["takes"]], [True, False])

        undone = self.post(f"/projects/{pid}/undo", {"revision": out["project"]["revision"]})
        self.assertEqual(len(self.music(undone)), 1)
        self.assertEqual([t["onLane"] for t in self.get(f"/projects/{pid}/score")["takes"]], [False, True])

        cleared = self.post(f"/projects/{pid}/score/pick", {"itemId": None})
        self.assertEqual(self.music(cleared), [])

    def test_a_pick_keeps_music_that_is_not_a_take(self):
        pid, data = self.film()
        own = fake_wav(self.src / "own.wav")
        data = self.op(pid, data["project"]["revision"], "add_audio", {"kind": "music", "path": str(own), "start": 2})
        [take] = self.make(pid, {"count": 1, "place": False})["made"]
        out = self.post(f"/projects/{pid}/score/pick", {"itemId": take})
        self.assertEqual(len(self.music(out)), 2)

    def test_a_take_of_another_project_or_a_stale_revision_is_refused(self):
        pid, _ = self.film()
        other, _ = self.create(shots=1)
        [take] = self.make(other, {"count": 1, "place": False})["made"]
        self.post(f"/projects/{pid}/score/pick", {"itemId": take}, code=400)
        [mine] = self.make(pid, {"count": 1, "place": False})["made"]
        self.post(f"/projects/{pid}/score/pick", {"itemId": mine, "revision": 1}, code=409)
        self.post(f"/projects/{pid}/score/pick", {"itemId": "not-an-id"}, code=422)
        self.make(pid, {"count": 3}, code=422)

    def test_the_stage_rail_button_still_makes_one_and_puts_it_in(self):
        pid, _ = self.film()
        out = self.make(pid, {})
        self.assertEqual((len(out["made"]), len(self.music(out))), (1, 1))
        self.assertEqual(self.asked[0]["caption"], "A trailer with a big orchestral score")

    def test_the_projects_music_model_and_no_music(self):
        pid, data = self.film()
        data = self.op(pid, data["project"]["revision"], "edit_project", {"defaults": {"musicModel": "m-missing"}})
        info = self.get(f"/projects/{pid}/score")
        self.assertIsNone(info["model"])
        self.assertEqual((info["needed"]["name"], info["reason"], info["choice"]), ("Big Score", "Big Score is not downloaded yet.", "m-missing"))
        self.assertEqual(self.make(pid, {"count": 1}, code=409)["detail"]["code"], "no-music-model")
        out = self.make(pid, {"count": 1, "modelId": "m-ready", "place": False})  # the picker's model wins
        self.assertEqual((len(out["made"]), self.asked[-1]["modelId"]), (1, "m-ready"))
        self.op(pid, out["project"]["revision"], "edit_project", {"defaults": {"musicModel": "none"}})
        info = self.get(f"/projects/{pid}/score")
        self.assertEqual((info["model"], info["needed"], info["choice"]), (None, None, "none"))
        self.assertEqual(self.make(pid, {"count": 1}, code=409)["detail"]["code"], "no-music")

    def test_times_are_measured_from_runs_here_else_estimated(self):
        pid, _ = self.film()
        info = self.get(f"/projects/{pid}/score")
        self.assertLessEqual({"seconds": 33.0, "coldSeconds": 0.0, "basis": "estimated", "runs": 0}.items(), info["estimate"].items())
        self.assertIn("lane", info["estimate"])
        self.make(pid, {"count": 2, "place": False})  # 24 s for 2 takes of 18 s: 0.667 s a second of music
        info = self.get(f"/projects/{pid}/score")
        self.assertEqual((info["estimate"]["basis"], info["estimate"]["runs"]), ("measured", 1))
        self.assertAlmostEqual(info["estimate"]["seconds"], 12.0, places=1)

    def test_the_writer_writes_the_music_words(self):
        pid, _ = self.film()
        runtime = FakeRuntime([{"words": "Soft harp, then drums from 0:04, a held chord at the end."}])
        self.client.app.state.chaosengine.runtime = runtime
        out = self.post(f"/projects/{pid}/score/write")
        self.assertEqual(out["words"], "Soft harp, then drums from 0:04, a held chord at the end.")
        self.assertEqual(out["model"], "Tiny Chat 1B")
        self.assertIn("18 s", runtime.calls[0]["prompt"])
        self.assertIn("Instrumental only", runtime.calls[0]["system_prompt"])
        self.client.app.state.chaosengine.runtime = SimpleNamespace(loaded_model=None)
        self.assertEqual(self.post(f"/projects/{pid}/score/write", code=409)["detail"]["code"], "no-model")


class EffectTests(_MusicCase):
    def fake_sound(self, request, body, source="ui"):
        self.asked.append({**body.model_dump(), "source": source})
        item = music_library.create({"caption": body.caption, "model": body.modelId, "durationS": body.seconds,
                                     "jobSeconds": 6.0, "kind": "sound"}, fake_wav(self.base / f"fx-{len(self.asked)}.wav"), ".wav")
        return {"items": [item], "seconds": 6.0}

    def test_an_effect_lands_on_the_effects_lane_at_the_playhead(self):
        pid, _ = self.film()
        info = self.get(f"/projects/{pid}/effects")
        self.assertEqual(info["model"]["id"], "stabilityai/stable-audio-3-small-sfx")  # Stable Audio 3 first
        self.assertEqual(info["estimate"]["basis"], "estimated")
        with mock.patch("backend_service.routes.music.generate_sound_locked", self.fake_sound):
            out = self.post(f"/projects/{pid}/effects", {"caption": "Stone grinding as the gate opens", "seconds": 3, "at": 4.5})
        [fx] = [a for a in out["project"]["audio"] if a["kind"] == "sfx"]
        self.assertEqual((fx["start"], fx["source"]["label"]), (4.5, "Stone grinding as the gate opens"))
        self.assertEqual((self.asked[0]["seconds"], self.asked[0]["modelId"]), (3, "stabilityai/stable-audio-3-small-sfx"))
        info = self.get(f"/projects/{pid}/effects")
        self.assertEqual((info["estimate"]["basis"], info["estimate"]["seconds"]), ("measured", 6.0))

    def test_no_effects_model(self):
        pid, data = self.film()
        self.op(pid, data["project"]["revision"], "edit_project", {"defaults": {"soundModel": "none"}})
        info = self.get(f"/projects/{pid}/effects")
        self.assertEqual((info["model"], info["needed"]), (None, None))
        out = self.post(f"/projects/{pid}/effects", {"caption": "Wind"}, code=409)
        self.assertEqual(out["detail"]["code"], "no-sound-model")


class PickScoreOpTests(StoryboardRouteCase):
    def test_it_refuses_to_replace_a_clip_that_is_not_music(self):
        pid, data = self.create(shots=1)
        fx = fake_wav(self.src / "fx.wav")
        data = self.op(pid, data["project"]["revision"], "add_audio", {"kind": "sfx", "path": str(fx)})
        clip = data["project"]["audio"][0]["id"]
        self.op(pid, data["project"]["revision"], "pick_score", {"path": None, "replace": [clip]}, code=400)
