"""SF-01: a film with a vocal to lip-sync uses a clips model that can follow one, or is told before anything is made.

The catalogue's own rows, told what is on the disk; no model runs."""

from __future__ import annotations

import copy
import unittest
from unittest import mock

from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.helpers import engine_presence, hardware_class
from backend_service.helpers.fit import annotate_fit
from backend_service.mcp_bridge import models as bridge_models
from backend_service.storyboard import automatic
from backend_service.storyboard.estimate import estimate
from tests.storyboard_fixtures import StoreCase, fake_mp4, fake_wav, on_computer
from tests.test_storyboard_routes import StoryboardRouteCase

MAC_LTX_25, MAC_LTX_23 = "dgrauet/ltx-2.5-mlx-q4", "dgrauet/ltx-2.3-mlx-q4"
CARD_LTX_25, CARD_LTX_23 = "Lightricks/LTX-2.5-Diffusers~nf4", "OzzyGT/LTX-2.3-Distilled-bnb-nf4"
CARD = {"platform": "win32", "arch": "amd64", "totalMemoryGb": 64}


def row(model_id):
    return next(v for f in VIDEO_MODEL_FAMILIES for v in f["variants"] if v["id"] == model_id)


class SungFilmCase(StoryboardRouteCase):
    def setUp(self):
        super().setUp()
        self.installed: set[str] = {MAC_LTX_25}
        self.missing: set[str] = set()
        self.can_install = True
        real = bridge_models._families

        def families(state, kind):
            if kind != "video":
                return real(state, kind)
            out = copy.deepcopy(VIDEO_MODEL_FAMILIES)
            for variant in (v for f in out for v in f["variants"]):
                variant["availableLocally"] = variant["id"] in self.installed
                variant["engineMissing"] = {"engine": "ltx2-mlx", "name": "LTX", "installable": self.can_install,
                                            "message": "The LTX engine is not installed."} if variant["id"] in self.missing else None
            return annotate_fit(out, "video", hardware_class.host_hardware_class())

        for target, name, value in (
            (bridge_models, "_families", families),
            (engine_presence, "missing_engine", lambda variant, *a, **k: variant.get("engineMissing")),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def film(self, shots=2, sung=1, **defaults):
        pid, data = self.create(shots=shots)
        self.ids = [s["id"] for s in data["project"]["shots"]]
        revision = data["project"]["revision"]
        for shot_id in self.ids[:sung]:
            data = self.op(pid, revision, "set_vocal_clip", {"shotId": shot_id, "audio": str(fake_wav(self.src / "v.wav"))})
            revision = data["project"]["revision"]
        if defaults:
            self.op(pid, revision, "edit_project", {"defaults": defaults})
        return pid

    def clips_line(self, pid):
        ready = self.get(f"/projects/{pid}/lead/ready")
        return next(line for line in ready["lines"] if line["id"] == "clips"), ready["canStart"]

    def gap(self, pid):
        return self.post(f"/projects/{pid}/estimate", {"what": "clip"})["lipSync"]

    def start(self, pid, code=200):
        with mock.patch("backend_service.lead.service.start") as began, \
                mock.patch("backend_service.lead.service.snapshot", return_value={}):
            answer = self.post(f"/projects/{pid}/lead/start", {"grant": "auto", "job": "rest"}, code)
        self.assertEqual(began.called, code == 200)
        return answer


class AutomaticTests(SungFilmCase):
    def test_a_film_with_a_vocal_takes_the_installed_model_that_can_lip_sync(self):
        self.installed = {MAC_LTX_25, MAC_LTX_23}
        pid = self.film()
        line, can = self.clips_line(pid)
        self.assertEqual((line["modelId"], line.get("lipSync")), (MAC_LTX_23, None))
        self.assertIsNone(self.gap(pid))
        self.start(pid)
        self.assertEqual(self.get(f"/projects/{pid}")["project"]["defaults"]["videoModel"], MAC_LTX_23)

    def test_every_other_film_keeps_the_usual_pick(self):
        self.installed = {MAC_LTX_25, MAC_LTX_23}
        pid = self.film(sung=0)
        self.assertEqual(self.clips_line(pid)[0]["modelId"], MAC_LTX_25)
        own = self.film()  # a shot of one's own footage has no clip made for it
        self.op(own, self.get(f"/projects/{own}")["project"]["revision"], "edit_shot", {"shotId": self.ids[0], "startFrom": "upload"})
        self.assertEqual(self.clips_line(own)[0]["modelId"], MAC_LTX_25)

    def test_with_none_on_the_disk_it_is_said_before_the_pictures_with_the_model_to_get(self):
        pid = self.film()
        line, can = self.clips_line(pid)
        gap = line["lipSync"]
        self.assertEqual((line["level"], can), ("stop", False))
        self.assertEqual((gap["shotIds"], gap["chosen"], gap["model"]), (self.ids[:1], False, row(MAC_LTX_25)["name"]))
        self.assertEqual((gap["pick"]["id"], gap["pick"]["installed"], gap["pick"]["sizeGb"]), (MAC_LTX_23, False, row(MAC_LTX_23)["sizeGb"]))
        self.assertEqual(line["recommended"]["id"], MAC_LTX_23)
        self.assertEqual(self.gap(pid), gap)
        said = str(self.start(pid, 400)["detail"])
        self.assertIn(row(MAC_LTX_23)["name"], said)
        self.assertIsNone(self.get(f"/projects/{pid}")["project"]["defaults"]["videoModel"])  # nothing was named for it

    def test_a_model_the_person_named_is_told_at_the_same_moment(self):
        self.installed = {MAC_LTX_25, MAC_LTX_23}
        gap = self.clips_line(self.film(videoModel=MAC_LTX_25))[0]["lipSync"]
        self.assertEqual((gap["chosen"], gap["pick"]["id"], gap["pick"]["installed"]), (True, MAC_LTX_23, True))

    def test_no_clips_model_at_all_names_the_one_to_get(self):
        self.installed = set()
        line, _ = self.clips_line(self.film())
        self.assertEqual((line["model"], line["lipSync"]["model"], line["lipSync"]["pick"]["id"]), (None, None, MAC_LTX_23))

    def test_a_model_whose_engine_the_app_cannot_install_is_not_offered(self):
        self.installed, self.missing = {MAC_LTX_25, MAC_LTX_23}, {MAC_LTX_23}
        pid = self.film()
        gap = self.gap(pid)
        self.assertEqual((gap["pick"]["id"], gap["pick"]["engineMissing"]["engine"]), (MAC_LTX_23, "ltx2-mlx"))
        self.can_install = False
        self.assertIsNone(self.gap(pid)["pick"])

    def test_memory_counts(self):
        on_computer(self, platform="darwin", arch="arm64", totalMemoryGb=8)
        self.assertIsNone(self.gap(self.film())["pick"])  # none fits: the way out is a film without lip sync

    def test_a_card_must_have_the_memory_lip_sync_asks_for(self):
        self.installed = {CARD_LTX_25, CARD_LTX_23}
        for card, memory, model in ((24, 64, CARD_LTX_23), (16, 64, None), (24, 32, None)):
            with self.subTest(card=card, memory=memory), \
                    mock.patch("backend_service.helpers.memory_gate.total_memory_gb", return_value=memory):
                on_computer(self, **{**CARD, "gpuVramTotalGb": card})
                pick = automatic.lip_sync_model(object())
                self.assertEqual(pick and pick["id"], model)

    def test_a_shot_already_in_sync_or_locked_asks_for_nothing(self):
        pid = self.film()
        project = self.get(f"/projects/{pid}")["project"]
        self.op(pid, project["revision"], "lock", {"shotId": self.ids[0], "locked": True})
        self.assertIsNone(self.gap(pid))

    def test_without_lip_sync_the_film_goes_on_and_undo_brings_the_vocals_back(self):
        pid = self.film(shots=3, sung=2)
        revision = self.get(f"/projects/{pid}")["project"]["revision"]
        data = self.op(pid, revision, "clear_vocals", {"shotIds": self.ids[:2]})
        self.assertEqual([s["vocalClip"] for s in data["project"]["shots"]], [None] * 3)
        self.assertIsNone(self.gap(pid))
        self.start(pid)
        # The start named the models, which is no Undo step of its own.
        data = self.post(f"/projects/{pid}/undo", {"revision": self.get(f"/projects/{pid}")["project"]["revision"]})
        self.assertEqual([bool(s["vocalClip"]) for s in data["project"]["shots"]], [True, True, False])

    def test_the_sentences(self):
        pick = {"id": "m", "name": "Model B", "sizeGb": 20.5, "installed": False, "engineMissing": None}
        gap = {"shotIds": ["s"], "model": "Model A", "chosen": False, "pick": pick}
        say = automatic.lip_sync_sentence
        self.assertEqual(say(gap), "Model A cannot lip-sync here. Model B can (20.5 GB): get it under Video > Models, then choose it for the film.")
        self.assertIn("choose it as the film's clips model", say({**gap, "pick": {**pick, "installed": True}}))
        self.assertIn("remove the vocal", say({**gap, "pick": None}))
        from backend_service.storyboard.failure import classify

        self.assertEqual(classify(say(gap)), "lipsync-model")


class TakesInTheTimeTests(StoreCase):
    """SF-11: a sung shot makes three takes, and the time counts them all, also for a row with no lip-sync figures."""

    VIDEO = {"id": "vid", "name": "Vid One", "estimatedGenerationSeconds": 40.0, "defaultDurationSeconds": 4.0,
             "runtimeFootprintMpsGb": 20.0, "runtimeFootprintGb": 20.0, "sizeGb": 15.0}

    def seconds(self, project, *shots, video=None):
        return estimate(project, self.folder(project), what="clip", shot_ids=[project.shots[n].id for n in shots],
                        image_variant=None, video_variant=video or self.VIDEO, missing=[], hardware=hardware_class.host_hardware_class())["seconds"]

    def test_from_the_catalogue(self):
        p = self.new(shots=2)
        ordinary = self.seconds(p, 0)
        p = self.op(p, "set_vocal_clip", shotId=p.shots[0].id, audio=str(fake_wav(self.src / "v.wav")))
        self.assertEqual(self.seconds(p, 0), ordinary)  # speech: one take
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, vocalSinging=True)
        self.assertEqual(self.seconds(p, 0), 3 * ordinary)
        p = self.op(p, "edit_shot", shotId=p.shots[0].id, vocalTakes=4)
        self.assertEqual(self.seconds(p, 0, 1), 5 * ordinary)
        mac = row(MAC_LTX_23)
        self.assertAlmostEqual(self.seconds(p, 0, video=mac) / self.seconds(p, 1, video=mac), 4, places=2)

    def test_from_the_takes_of_this_film(self):
        """An ordinary clip's own time prices a sung one three times over, and the other way round."""
        for made, took in ((1, 20.0), (0, 60.0)):
            with self.subTest(made=made):
                p = self.new(shots=2)
                p = self.op(p, "set_vocal_clip", shotId=p.shots[0].id, audio=str(fake_wav(self.src / "v.wav")))
                p = self.op(p, "edit_shot", shotId=p.shots[0].id, vocalSinging=True)
                p = self.op(p, "import_take", shotId=p.shots[made].id, clip=str(fake_mp4(self.src / "c.mp4")))
                take = p.shots[made].active()
                take.settings, take.measuredSeconds = {"clipSeconds": took, "clipModel": "Vid One"}, 4.0
                self.assertEqual((self.seconds(p, 1), self.seconds(p, 0)), (20.0, 60.0))


if __name__ == "__main__":
    unittest.main()
