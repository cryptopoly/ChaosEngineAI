"""Model advice: the quality ranks in the catalogue (``catalog.advice``), the pick for one computer
(``helpers.model_advice``) and what a film set to Automatic uses (``bridge_models.film_model``)."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.catalog.advice import ADVICE_JOBS, UNRANKED, UNRANKED_ABLE, UNRANKED_NEWEST, ranked_ids
from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
from backend_service.catalog.image_upscale_models import UPSCALE_MODEL_ID
from backend_service.catalog.music_models import MUSIC_MODEL_FAMILIES
from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.catalog.video_upscale_models import VIDEO_UPSCALE_MODELS, VIDEO_UPSCALE_QUALITY_MODELS
from backend_service.helpers import model_advice
from backend_service.helpers.hardware_class import hardware_class
from backend_service.helpers.media_input import picture_input
from backend_service.catalog.text_models import MODEL_FAMILIES
from backend_service.catalog.voice_models import VOICE_MODELS
from backend_service.mcp_bridge import models as bridge_models
from backend_service.voice_runtime import _STT_MODELS

MAC_64 = hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": 64})
MAC_16 = hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": 16})
NVIDIA_24 = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64, "gpuVramTotalGb": 24})

QWEN = "Qwen/Qwen-Image-2.1-mflux-q8"
QWEN_GGUF = "leejet/Qwen-Image-2.1-GGUF-q4k"
KLEIN = "black-forest-labs/flux-3-image-klein-mflux"
KLEIN_GGUF = "leejet/flux-3-image-klein-GGUF-q8"
KLEIN_Q4 = "leejet/flux-3-image-klein-GGUF-q4k"
IDEOGRAM = "leejet/Ideogram-4.6-dev-GGUF-q4km"
IRIS = "speridlabs/iris-3b-mflux"


def _ids(families):
    return {variant["id"]: variant for family in families for variant in family["variants"]}


CATALOGUE = {
    "image": _ids(IMAGE_MODEL_FAMILIES),
    "video": _ids(VIDEO_MODEL_FAMILIES),
    "music": _ids(MUSIC_MODEL_FAMILIES),
    "image-upscale": {UPSCALE_MODEL_ID: {}},
    "video-upscale": {row["id"]: row for row in VIDEO_UPSCALE_MODELS + VIDEO_UPSCALE_QUALITY_MODELS},
    "text": {v["id"]: {**v, "capabilities": v.get("capabilities") or f.get("capabilities") or []}
             for f in MODEL_FAMILIES for v in f["variants"]},
    "voice": {row["key"]: row for row in VOICE_MODELS},
    "stt": {row["key"]: row for row in _STT_MODELS},
}


def row(model_id, status="fits", seconds=None, installed=False, commercial="yes", **extra):
    return {"id": model_id, "name": model_id, "fit": {"status": status}, "availableLocally": installed,
            "estimatedGenerationSeconds": seconds, "sizeGb": 5.0,
            "licence": {"name": "Some Licence", "commercial": commercial}, **extra}


class RankDataTests(unittest.TestCase):
    def test_every_ranked_model_is_a_catalogue_row_of_the_jobs_kind(self):
        for job, spec in ADVICE_JOBS.items():
            ids = ranked_ids(job)
            self.assertEqual(len(ids), len(set(ids)), job)
            for model in ids:
                self.assertIn(model, CATALOGUE[spec["kind"]], f"{job}: {model}")

    def test_every_rank_has_a_short_reason_a_source_and_a_date(self):
        for job, spec in ADVICE_JOBS.items():
            for rank in spec["ranks"]:
                self.assertTrue(rank["models"], job)
                self.assertLessEqual(len(rank["reason"]), 130, rank["reason"])
                self.assertNotIn("—", rank["reason"])
                # Where a model runs is the fit's to say, per computer: ACE-Step 1.5 does not fit a 32 GB Mac.
                self.assertNotIn("most computers", rank["reason"])
                self.assertTrue(rank["source"] and rank["checked"], job)

    def test_the_only_territory_limited_rank_is_minimax_h3_for_clips(self):
        # D0287: H3 leads the open-weights video boards; it is picked only once its licence statement is confirmed.
        for job, spec in ADVICE_JOBS.items():
            for model in ranked_ids(job):
                if CATALOGUE[spec["kind"]][model].get("territoryGate"):
                    self.assertIn(job, ("clip-from-picture", "clip-from-words"), model)
                    self.assertTrue(model.startswith("leejet/MiniMax-H3-GGUF"), model)
        self.assertTrue(ranked_ids("clip-from-picture")[0].startswith("leejet/MiniMax-H3-GGUF"))

    def test_the_jobs_about_pictures_rank_only_models_that_take_them(self):
        for model in ranked_ids("pictures-look"):
            self.assertEqual(picture_input(CATALOGUE["image"][model], "image")["use"], "look", model)
        for model in ranked_ids("clip-from-picture"):
            self.assertEqual(picture_input(CATALOGUE["video"][model], "video")["use"], "start", model)

    def test_speech_and_speech_to_text_orders_are_all_marked_thin_and_say_so(self):
        # No fair comparison covers these models: the order is the app's own default, and every line says so.
        for job in ("speech", "voice-clone", "speech-to-text"):
            self.assertTrue(ADVICE_JOBS[job]["ranks"], job)
            self.assertIs(ADVICE_JOBS[job].get("standIn"), False, job)
            for rank in ADVICE_JOBS[job]["ranks"]:
                self.assertTrue(rank.get("thin"), rank["models"])
                if job != "voice-clone":  # B0154: cloning is ordered on automatic scores, still no listening ranking
                    self.assertRegex(rank["reason"], r"No (independent )?ranking", rank["models"])
        from backend_service.catalog.voice_models import DEFAULT_CLONE_MODEL

        self.assertEqual(ADVICE_JOBS["voice-clone"]["ranks"][0]["models"][0], DEFAULT_CLONE_MODEL)


class RecommendTests(unittest.TestCase):
    def pick(self, rows, **kwargs):
        return model_advice.recommend("pictures", rows, hardware_kind="apple", **kwargs)

    def test_the_best_rank_that_fits_comfortably(self):
        picks = self.pick([row(KLEIN), row(QWEN)])
        self.assertEqual(picks["best"]["id"], QWEN)
        self.assertEqual(picks["best"]["reason"], ADVICE_JOBS["pictures"]["ranks"][0]["reason"])
        self.assertEqual(picks["best"]["say"], {"key": "qwenImage21"})  # the page words the reason by it
        self.assertFalse(picks["best"]["tight"])

    def test_a_tight_fit_gives_way_to_a_lower_rank_that_fits(self):
        self.assertEqual(self.pick([row(QWEN, "tight"), row(KLEIN)])["best"]["id"], KLEIN)

    def test_a_tight_fit_is_picked_and_marked_when_nothing_fits_comfortably(self):
        best = self.pick([row(QWEN, "wont-fit"), row(KLEIN, "tight")])["best"]
        self.assertEqual((best["id"], best["tight"]), (KLEIN, True))

    def test_nothing_that_runs_here_gives_no_pick(self):
        self.assertEqual(self.pick([row(QWEN, "wont-fit"), row(KLEIN, "unknown"), row(IRIS, "wont-fit")]),
                         {"best": None, "faster": None})

    def test_with_no_ranked_model_that_runs_one_that_can_do_the_job_stands_in(self):
        rows = [row(QWEN, "wont-fit"), row(IRIS, "tight"), row("org/other"), row("org/installed", installed=True),
                row("org/limited", installed=True, territoryGate={"key": "x"})]
        best = self.pick(rows)["best"]
        self.assertEqual((best["id"], best["thin"], best["reason"]), ("org/installed", True, UNRANKED_ABLE))
        self.assertIsNone(self.pick(rows)["faster"])
        self.assertEqual(self.pick([row(IRIS, "tight"), row("org/other")])["best"]["id"], "org/other")  # comfortable first
        # A ranked model that runs always comes before a stand-in.
        self.assertEqual(self.pick([*rows, row(KLEIN, "tight")])["best"]["id"], KLEIN)
        # Only a model that can do the job: nothing here keeps a look, or starts a clip from a picture.
        takes_none = {"pictureInput": {"use": "none", "count": 0}}
        self.assertIsNone(model_advice.recommend("pictures-look", [row(IRIS, **takes_none)])["best"])
        self.assertIsNone(model_advice.recommend("clip-from-picture", [row("org/words", **takes_none)])["best"])
        look = model_advice.recommend("pictures-look", [row(IRIS, **takes_none), row("org/look", pictureInput={"use": "look", "count": 4})])
        self.assertEqual(look["best"]["id"], "org/look")

    def test_the_stand_in_is_the_newest_model_that_runs_and_the_line_says_what_is_true(self):
        def made(model_id, status, released, **extra):
            return row(model_id, status, releaseDate=released, **extra)

        old, new = made("org/old", "fits", "2024-11"), made("org/new", "tight", "2025-07")
        for rows in ([old, new], [new, old]):  # never the order of the catalogue
            best = self.pick(rows)["best"]
            self.assertEqual((best["id"], best["tight"], best["reason"]), ("org/new", True, UNRANKED_NEWEST))
        # "The one that can do this" only where it is the only one: not beside a row that is left out for another reason.
        self.assertEqual(self.pick([old, made("org/new", "wont-fit", "2025-07")])["best"]["reason"], UNRANKED)
        for mine, others in ((made("org/old", "fits", "2024-11", installed=True), [new]),
                             (made("org/new", "tight", "2025-07", installed=True), [old])):
            expected = UNRANKED_ABLE if mine["id"] == "org/old" else UNRANKED_NEWEST
            for only in (False, True):  # a film's Automatic looks at what is on disk, and says no more than is true
                best = self.pick([mine, *others], installed_only=only)["best"]
                self.assertEqual((best["id"], best["reason"]), (mine["id"], expected))

    def test_a_later_build_does_not_make_a_stand_in_newer(self):
        def build(model_id, status, released, size, repo="org/model"):
            return row(model_id, status, releaseDate=released, repo=repo, sizeGb=size)

        first, four, eight = (build("org/model", "tight", "2024-11", 9.0), build("org/model-q4", "tight", "2025-03", 2.0),
                              build("org/model-q8", "tight", "2025-03", 4.0))
        other = build("org/other", "tight", "2025-01", 1.0, repo="org/other")
        self.assertEqual(self.pick([first, four, eight, other])["best"]["id"], "org/other")
        # Of one model's builds: a comfortable one, then the one its makers released, then the larger file.
        self.assertEqual(self.pick([eight, four, first])["best"]["id"], "org/model")
        best = self.pick([four, eight])["best"]
        self.assertEqual((best["id"], best["reason"]), ("org/model-q8", UNRANKED))  # two builds, one model
        self.assertEqual(self.pick([first, {**four, "fit": {"status": "fits"}}, eight])["best"]["id"], "org/model-q4")

    def test_a_rank_without_votes_never_replaces_a_better_ranked_model_that_just_fits(self):
        self.assertTrue(next(rank for rank in ADVICE_JOBS["pictures"]["ranks"] if IDEOGRAM in rank["models"])["thin"])
        for only in (False, True):
            picks = self.pick([row(KLEIN_GGUF, "tight", installed=True), row(IDEOGRAM, installed=True)], installed_only=only)
            self.assertEqual((picks["best"]["id"], picks["best"]["tight"]), (KLEIN_GGUF, True))
            self.assertNotIn("better", picks["best"])
        # The best of those that just fit, and nothing changes where votes say how large the step is or it does not run.
        self.assertEqual(self.pick([row(QWEN, "tight"), row(KLEIN, "tight"), row(IDEOGRAM)])["best"]["id"], QWEN)
        self.assertEqual(self.pick([row(QWEN, "tight"), row(KLEIN), row(IDEOGRAM)])["best"]["id"], KLEIN)
        self.assertEqual(self.pick([row(KLEIN_GGUF, "wont-fit"), row(IDEOGRAM)])["best"]["id"], IDEOGRAM)
        # Songs and music without vocals from a song model are the same choice.
        ace, step, both = "ACE-Music/ACE-Music-V1-Flash", "ACE-Step/Ace-Step1.5", ["songs", "instrumental"]
        rows = [row(step, makes=both), row(ace, "tight", makes=both)]
        self.assertEqual([model_advice.recommend(job, rows)["best"]["id"] for job in ("song", "instrumental")], [ace, ace])

    def test_music_without_vocals_falls_back_to_a_song_model_that_makes_it(self):
        ace, step = "ACE-Music/ACE-Music-V1-Flash", "ACE-Step/Ace-Step1.5"
        both = ["songs", "instrumental"]
        rows = [row("stabilityai/stable-audio-3-medium", "unknown", makes=["sfx", "instrumental"]),
                row(step, makes=both), row(ace, makes=both), row("org/sfx", makes=["sfx"])]
        best = model_advice.recommend("instrumental", rows)["best"]
        self.assertEqual((best["id"], best["thin"]), (ace, True))  # the song ranks order the stand-ins
        self.assertEqual(best["reason"], ADVICE_JOBS["instrumental"]["fallback"]["reason"])
        self.assertIn("No ranking", best["reason"])
        self.assertIsNone(model_advice.recommend("instrumental", [row("org/sfx", makes=["sfx"])])["best"])
        self.assertEqual(model_advice.recommend("sound", [row("org/sfx", makes=["sfx"]), row(ace, makes=both)])["best"]["id"], "org/sfx")

    def test_the_installed_pack_of_a_rank_is_preferred(self):
        rows = [row(KLEIN), row(KLEIN_GGUF, installed=True)]
        self.assertEqual(self.pick(rows)["best"]["id"], KLEIN_GGUF)

    def test_a_tight_build_that_is_quicker_stays_the_pick_of_its_model(self):
        def build(model_id, status, seconds, installed=False):
            return row(model_id, status, seconds=seconds, installed=installed, engine="mflux")

        for eight_bit, four_bit, expected in (
            (340, 520, QWEN), (520, 340, QWEN_GGUF), (340, 340, QWEN_GGUF),
            (None, 520, QWEN_GGUF), (340, None, QWEN_GGUF), (None, None, QWEN_GGUF),  # a time nobody knows changes nothing
        ):
            with self.subTest(eight_bit=eight_bit, four_bit=four_bit):
                best = self.pick([build(QWEN, "tight", eight_bit), build(QWEN_GGUF, "fits", four_bit)])["best"]
                self.assertEqual((best["id"], best["tight"]), (expected, expected == QWEN))
        # Only a build of the same model, only one listed before the one that fits, and never one that does not run here.
        self.assertEqual(self.pick([build(QWEN, "tight", 5), build(KLEIN, "fits", 500)])["best"]["id"], KLEIN)
        self.assertEqual(self.pick([build(QWEN, "fits", 500), build(QWEN_GGUF, "tight", 5)])["best"]["id"], QWEN)
        self.assertEqual(self.pick([build(QWEN, "wont-fit", 5), build(QWEN_GGUF, "fits", 500)])["best"]["id"], QWEN_GGUF)
        # A better-ranked model that is tight is still named beside it.
        best = self.pick([build(QWEN, "tight", 900), build(KLEIN, "tight", 30), build(KLEIN_GGUF, "fits", 90)])["best"]
        self.assertEqual((best["id"], best["tight"], best["better"]["id"]), (KLEIN, True, QWEN))

    def test_an_installed_build_gives_way_only_to_an_installed_one(self):
        def picked(eight_bit, four_bit, **kwargs):
            rows = [row(QWEN, "tight", seconds=340, installed=eight_bit, engine="mflux"),
                    row(QWEN_GGUF, "fits", seconds=520, installed=four_bit, engine="mflux")]
            return (self.pick(rows, **kwargs)["best"] or {}).get("id")

        self.assertEqual(picked(False, True), QWEN_GGUF)
        self.assertEqual((picked(True, True), picked(True, False)), (QWEN, QWEN))
        # A film's Automatic takes what is on disk and nothing else.
        self.assertEqual([picked(*here, installed_only=True) for here in ((False, True), (True, True), (True, False), (False, False))],
                         [QWEN_GGUF, QWEN, QWEN, None])

    def test_a_faster_pick_needs_a_third_of_the_time_or_less(self):
        def timed(model_id, status="fits", seconds=None):
            return row(model_id, status, seconds=seconds, engine="mflux")

        self.assertEqual(self.pick([timed(QWEN, seconds=300), timed(KLEIN, seconds=100)])["faster"]["id"], KLEIN)
        self.assertIsNone(self.pick([timed(QWEN, seconds=300), timed(KLEIN, seconds=101)])["faster"])
        self.assertIsNone(self.pick([timed(QWEN, seconds=300), timed(KLEIN)])["faster"])  # no time known
        self.assertIsNone(self.pick([timed(QWEN, seconds=300), timed(KLEIN, "tight", seconds=5)])["faster"])

    def test_a_time_from_another_kind_of_machine_is_not_compared(self):
        rows = [row(QWEN, seconds=300, engine="mflux"),
                row(KLEIN_GGUF, seconds=5, engine="sdcpp", footprintMeasuredOn="cuda")]
        self.assertIsNone(model_advice.recommend("pictures", rows, hardware_kind="apple")["faster"])
        # Nor the other way round: the mflux time is a Mac one, so a card has no time for the pick (B1486).
        self.assertIsNone(model_advice.recommend("pictures", rows, hardware_kind="cuda")["faster"])

    def test_a_torch_pipelines_time_is_an_nvidia_time_and_does_not_count_on_a_mac(self):
        # A FLUX.1 Dev row (a torch pipeline, 8 s on a card) was the "faster" pick on a 32 GB Mac on that figure.
        flux1 = "black-forest-labs/FLUX.1-dev"
        rows = [row("leejet/Qwen-Image-2.1-GGUF-q4k", seconds=520, engine="sdcpp", estimatedGenerationSecondsCuda=21.0,
                    footprintMeasuredOn="cuda"),  # where its memory was measured says nothing about its two times
                row(KLEIN_GGUF, seconds=5.5, engine="sdcpp", footprintMeasuredOn="cuda"),
                row(flux1, seconds=8.4, runtime="Stub diffusion pipeline")]
        self.assertIsNone(model_advice.recommend("pictures", rows, hardware_kind="apple")["faster"])
        self.assertEqual(model_advice.recommend("pictures", rows, hardware_kind="cuda")["faster"]["id"], KLEIN_GGUF)
        # With 32 and 36 GB that is the FLUX.1 Schnell build timed on a Mac (114 s against 520 s). The torch build ranked
        # before it hid it while its figure left out the T5 text encoder and so read as a fit.
        for gb in (32, 36):
            picks = model_advice.picks_for_hardware(hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": gb}))["pictures"]
            self.assertEqual((picks["best"]["id"], picks["faster"]["id"]), ("leejet/Qwen-Image-2.1-GGUF-q4k", "leejet/FLUX.1-schnell-gguf-q4k"))
            self.assertEqual((picks["best"]["seconds"], picks["faster"]["seconds"], picks["faster"]["tight"]), (520.0, 114.0, False))

    def test_a_mac_time_does_not_count_on_an_nvidia_card(self):
        # B1486: on a card the faster pick compared a Mac figure (520 s) with a card figure (5.5 s).
        qwen = "leejet/Qwen-Image-2.1-GGUF-q4k"
        rows = [row(qwen, seconds=520, engine="sdcpp"),
                row(KLEIN_GGUF, seconds=5.5, engine="sdcpp", footprintMeasuredOn="cuda")]
        picks = model_advice.recommend("pictures", rows, hardware_kind="cuda")
        self.assertIsNone(picks["best"]["seconds"])
        self.assertIsNone(picks["faster"])
        mac_only = [row(QWEN, seconds=300, engine="mflux"), row(KLEIN, seconds=30, engine="mflux")]
        self.assertIsNone(model_advice.recommend("pictures", mac_only, hardware_kind="cuda")["faster"])
        rows[0]["estimatedGenerationSecondsCuda"] = 21.0  # a card figure of its own counts
        picks = model_advice.recommend("pictures", rows, hardware_kind="cuda")
        self.assertEqual(picks["best"]["seconds"], 21.0)
        self.assertEqual(picks["faster"]["id"], KLEIN_GGUF)

    def test_a_better_ranked_model_that_is_only_tight_is_named_beside_the_pick(self):
        best = self.pick([row(QWEN, "tight"), row(KLEIN)])["best"]
        self.assertEqual((best["id"], best["better"]), (KLEIN, {"id": QWEN, "name": QWEN}))
        self.assertIsNone(self.pick([row(QWEN), row(KLEIN, "tight")])["best"]["better"])
        self.assertNotIn("better", self.pick([row(QWEN, "tight")])["best"])  # the pick itself is the tight one

    def test_the_pick_does_not_move_with_a_gate_that_only_a_token_or_live_hub_data_lifts(self):
        # LTX-2.5 is gated: with live Hub data and no token its fit read "unknown" and the pick fell to LTX-2.3,
        # and came back when the Hub did not answer in time.
        from unittest import mock

        from backend_service.helpers import video

        def picks(gated):
            with mock.patch.object(video, "_image_repo_live_metadata", lambda repo: {"gated": gated}), \
                    mock.patch("backend_service.helpers.huggingface._hf_token_value", lambda: ""), \
                    mock.patch.object(video, "_video_variant_validation_error", lambda variant: "not downloaded"), \
                    mock.patch.object(video, "is_apple_silicon", lambda: True):  # the MLX row is listed on a Mac only
                families = video._video_model_payloads([], MAC_64)
            rows = _ids(families)
            self.assertEqual(rows["dgrauet/ltx-2.5-mlx-q4"]["fit"]["status"], "unknown" if gated else "fits")
            return {v["id"]: sorted((a["job"], a["pick"]) for a in v["advice"]) for v in rows.values() if v.get("advice")}

        self.assertEqual(picks(True), picks(False))
        self.assertIn("dgrauet/ltx-2.5-mlx-q4", picks(True))

    def test_a_limiting_licence_is_named(self):
        self.assertEqual(self.pick([row(QWEN, commercial="no")])["best"]["licence"],
                         {"name": "Some Licence", "commercial": "no"})
        self.assertEqual(self.pick([row(QWEN, commercial="limited")])["best"]["licence"]["commercial"], "limited")
        self.assertIsNone(self.pick([row(QWEN)])["best"]["licence"])

    def test_a_territory_limited_row_is_picked_only_once_confirmed(self):
        rows = [row(QWEN, territoryGate="x"), row(KLEIN)]
        with mock.patch("backend_service.licence_gate.is_confirmed", return_value=False):
            self.assertEqual(self.pick(rows)["best"]["id"], KLEIN)
        with mock.patch("backend_service.licence_gate.is_confirmed", return_value=True):
            self.assertEqual(self.pick(rows)["best"]["id"], QWEN)

    def test_installed_only(self):
        rows = [row(QWEN), row(KLEIN, installed=True)]
        self.assertEqual(self.pick(rows, installed_only=True)["best"]["id"], KLEIN)
        self.assertIsNone(self.pick([row(QWEN)], installed_only=True)["best"])

    def test_annotate_marks_the_picked_rows(self):
        families = [{"variants": [row(QWEN, seconds=300, engine="mflux"), row(KLEIN, seconds=30, engine="mflux"),
                                  row(IRIS, seconds=5, engine="mflux")]}]
        model_advice.annotate_advice(families, "image", "apple")
        qwen, klein, iris = families[0]["variants"]
        self.assertEqual([(a["job"], a["pick"]) for a in qwen["advice"]], [("pictures", "best")])
        self.assertEqual([(a["job"], a["pick"]) for a in klein["advice"]],
                         [("pictures", "faster"), ("pictures-look", "best")])
        self.assertNotIn("advice", iris)


class VoiceAdviceTests(unittest.TestCase):
    def voice(self, key, status="fits", installed=False, **extra):
        return {"key": key, "name": key, "fit": {"status": status}, "installed": installed, "sizeGb": 2.0,
                "licence": {"name": "Apache 2.0", "commercial": "yes"}, "estimates": {"secondsPer10sAudio": 3.0}, **extra}

    def marks(self, rows):
        return {row["key"]: [(a["job"], a["pick"], a["thin"]) for a in row.get("advice", [])] for row in rows}

    def test_the_default_natural_and_cloning_models_are_marked_thin(self):
        rows = [self.voice("qwen3-tts-0.6b"), self.voice("qwen3-tts-1.7b"), self.voice("qwen3-tts-custom-0.6b"),
                self.voice("qwen3-tts-custom-1.7b"), self.voice("chatterbox-turbo")]
        marks = self.marks(model_advice.annotate_keyed(rows, "voice"))
        self.assertEqual(marks["qwen3-tts-custom-1.7b"], [("speech", "best", True)])
        self.assertEqual(marks["qwen3-tts-1.7b"], [("voice-clone", "best", True)])
        self.assertEqual([marks[k] for k in ("qwen3-tts-0.6b", "qwen3-tts-custom-0.6b", "chatterbox-turbo")], [[], [], []])

    def test_a_voice_that_fits_with_room_goes_before_a_better_one_that_just_fits(self):
        rows = [self.voice("qwen3-tts-custom-1.7b", "tight"), self.voice("qwen3-tts-custom-0.6b"),
                self.voice("voxcpm2", "tight"), self.voice("qwen3-tts-1.7b")]
        marks = self.marks(model_advice.annotate_keyed(rows, "voice"))
        self.assertEqual((marks["qwen3-tts-custom-0.6b"], marks["qwen3-tts-1.7b"]),
                         ([("speech", "best", True)], [("voice-clone", "best", True)]))

    def test_a_model_that_does_not_run_here_gives_way_and_no_unranked_model_stands_in(self):
        rows = [self.voice("qwen3-tts-custom-1.7b", "unknown"), self.voice("qwen3-tts-custom-0.6b"), self.voice("orpheus-3b")]
        self.assertEqual(self.marks(model_advice.annotate_keyed(rows, "voice"))["qwen3-tts-custom-0.6b"],
                         [("speech", "best", True)])
        only = [self.voice("orpheus-3b"), self.voice("chatterbox-turbo")]
        self.assertEqual(self.marks(model_advice.annotate_keyed(only, "voice")), {"orpheus-3b": [], "chatterbox-turbo": []})

    def test_speech_to_text_follows_the_apps_defaults(self):
        def stt(key, **extra):
            return {"id": f"repo/{key}", "key": key, "name": key, "sizeGb": 1.0, "installed": False, "licence": "MIT", **extra}

        mac = [stt("parakeet-tdt-v3"), stt("whisper-large-v3-turbo"), stt("whisper-base")]
        self.assertEqual(self.marks(model_advice.annotate_keyed(mac, "stt"))["parakeet-tdt-v3"],
                         [("speech-to-text", "best", True)])
        card = [stt("qwen3-asr-1.7b", gpuFacts=["This GPU has 4 GB"]), stt("whisper-large-v3-turbo")]
        marks = self.marks(model_advice.annotate_keyed(card, "stt"))
        self.assertEqual((marks["qwen3-asr-1.7b"], marks["whisper-large-v3-turbo"]), ([], [("speech-to-text", "best", True)]))


class FilmLeadTests(unittest.TestCase):
    """The chat model recommended to lead a film: one that uses tools, judged on its own memory."""

    def picks(self, system):
        from backend_service.helpers.model_family_payload import _model_family_payloads

        return [(v, a) for f in _model_family_payloads(system, []) for v in f["variants"] for a in v.get("advice", [])
                if a["job"] == "film-lead"]

    def test_only_rows_the_catalogue_marks_as_using_tools_are_ranked_and_all_but_the_first_are_thin(self):
        ranks = ADVICE_JOBS["film-lead"]["ranks"]
        for index, rank in enumerate(ranks):
            for model in rank["models"]:
                self.assertIn("tool-use", CATALOGUE["text"][model]["capabilities"], model)
            self.assertEqual(bool(rank.get("thin")), index > 0, rank["models"])
        self.assertIn("led a whole test film by itself here", ranks[0]["reason"])
        self.assertIs(ADVICE_JOBS["film-lead"]["standIn"], False)

    def test_a_64_gb_mac_and_a_24_gb_card_get_the_model_that_led_a_film(self):
        for system in ({"platform": "Darwin", "arch": "arm64", "totalMemoryGb": 64},
                       {"platform": "Linux", "arch": "x86_64", "totalMemoryGb": 64, "gpuVramTotalGb": 24}):
            (variant, pick), = self.picks(system)
            # The build that led the film, though it is only a tight fit: nothing renders beside the lead.
            self.assertEqual(variant["id"], "ggml-org/Qwen4-35B-A3B-GGUF")
            self.assertEqual((pick["pick"], pick["thin"], variant["fit"]["status"]), ("best", False, "tight"))
            self.assertGreater(pick["sizeGb"], 0)

    def test_a_48_gb_mac_gets_a_smaller_build_of_it_marked_thin(self):
        (variant, pick), = self.picks({"platform": "Darwin", "arch": "arm64", "totalMemoryGb": 48})
        self.assertIn("Qwen4-35B-A3B-MTPLX", variant["id"])
        self.assertTrue(pick["thin"])
        self.assertIn("not the one tried", pick["reason"])

    def test_a_small_computer_gets_a_smaller_model_marked_thin(self):
        (variant, pick), = self.picks({"platform": "Darwin", "arch": "arm64", "totalMemoryGb": 16})
        self.assertIn(variant["id"], ADVICE_JOBS["film-lead"]["ranks"][-1]["models"])
        self.assertTrue(pick["thin"])

    def test_the_ready_check_names_it(self):
        from unittest import mock

        from backend_service.lead import ready

        families = [{"variants": [{"id": "a"}, {"id": "b", "advice": [{"job": "film-lead", "pick": "best", "id": "b"}]}]}]
        state = mock.Mock()
        with mock.patch("backend_service.helpers.discovery._model_family_payloads", return_value=families):
            self.assertEqual(ready.lead_recommended(state)["id"], "b")
        # It reads what the app holds about the engines: a check of them can run for a minute, and Start waited for it.
        state._system_snapshot.assert_called_once_with()
        state._system_snapshot_provider.assert_not_called()
        with mock.patch("backend_service.helpers.discovery._model_family_payloads", side_effect=RuntimeError):
            self.assertIsNone(ready.lead_recommended(state))


class ReferenceMachineTests(unittest.TestCase):
    """What a new install is told, from the catalogue as it is. A change here means the advice changed."""

    def ids(self, hardware):
        return {job: tuple((picks[key] or {}).get("id") for key in ("best", "faster"))
                for job, picks in model_advice.picks_for_hardware(hardware).items()}

    def test_a_64_gb_mac(self):
        picks = self.ids(MAC_64)
        # The 8-bit build needs 43 GB of the 48 (its text encoder stays in half precision), a tight fit. It is still the
        # pick: the 4-bit build fits with ease and is slower here (520 s against 340).
        self.assertEqual(picks["pictures"], (QWEN, KLEIN))
        best = model_advice.picks_for_hardware(MAC_64)["pictures"]["best"]
        self.assertEqual((best["tight"], best["seconds"], best["engineMissing"]), (True, 340.0, None))
        mac_96 = hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": 96})
        self.assertEqual(self.ids(mac_96)["pictures"], (QWEN, KLEIN))
        self.assertEqual(picks["pictures-look"], (KLEIN, None))
        self.assertEqual(picks["clip-from-picture"], ("dgrauet/ltx-2.5-mlx-q4", None))
        self.assertEqual(picks["clip-from-words"], ("dgrauet/ltx-2.5-mlx-q4", None))
        self.assertEqual(picks["song"], ("ACE-Music/ACE-Music-V1-Flash", None))
        # The ranked models need an NVIDIA card: the best song model that makes instrumentals stands in.
        self.assertEqual(picks["instrumental"], ("ACE-Music/ACE-Music-V1-Flash", None))
        self.assertTrue(model_advice.picks_for_hardware(MAC_64)["instrumental"]["best"]["thin"])
        self.assertEqual(picks["sound"], ("stabilityai/stable-audio-open-small", None))

    def test_a_16_gb_mac(self):
        """Such a Mac gives 10.7 GB. The 8-bit FLUX 3 Klein takes 11.5 with its text encoder; its 4-bit build was measured
        at 7.1, so it is the picture model of a small Mac (D0310)."""
        for gb in (16, 18):
            full = model_advice.picks_for_hardware(hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": gb}))
            for job in ("pictures", "pictures-look"):
                best = full[job]["best"]
                self.assertEqual((best["id"], best["tight"], best["seconds"], full[job]["faster"]), (KLEIN_Q4, False, 63.0, None), (gb, job))
        full = model_advice.picks_for_hardware(MAC_16)
        for job in ("clip-from-picture", "clip-from-words", "song", "instrumental"):
            self.assertIsNone(full[job]["best"], job)
        self.assertEqual(full["sound"]["best"]["id"], "stabilityai/stable-audio-open-small")

    def test_a_24_gb_nvidia_card(self):
        full = model_advice.picks_for_hardware(NVIDIA_24)
        picks = {job: tuple((p[key] or {}).get("id") for key in ("best", "faster")) for job, p in full.items()}
        self.assertEqual(picks["pictures"], ("leejet/Qwen-Image-2.1-GGUF-q4k", KLEIN_GGUF))
        self.assertEqual(full["pictures"]["best"]["licence"]["commercial"], "no")  # named with the pick
        self.assertEqual(picks["pictures-look"], (KLEIN_GGUF, None))
        self.assertEqual(picks["clip-from-picture"], ("Lightricks/LTX-2.5-Diffusers~nf4", None))
        self.assertTrue(full["clip-from-picture"]["best"]["tight"])
        # The card's own times, whatever computer asks: a minute of song takes 1.6 s there against 20.
        self.assertEqual(picks["song"], ("ACE-Music/ACE-Music-V1-Flash", "ACE-Step/acestep-v15-xl-turbo"))
        self.assertEqual(picks["instrumental"],
                         ("stabilityai/stable-audio-3-medium", "stabilityai/stable-audio-3-small-music"))
        self.assertEqual(picks["sound"], ("stabilityai/stable-audio-3-small-sfx", None))


def _installed(kind, *ids, status="fits"):
    out = []
    for model_id in ids:
        variant = copy.deepcopy(CATALOGUE[kind][model_id])
        variant.update(availableLocally=True, fit={"status": status})
        out.append(({"name": "Family"}, variant))
    return out


class FilmAutomaticTests(unittest.TestCase):
    def film(self, kind, installed, cast=False, default="fastest"):
        with mock.patch.object(bridge_models, "_installed_variants", return_value=installed), \
                mock.patch.object(bridge_models, "default_model", return_value={"id": default}):
            return bridge_models.film_model(object(), kind, cast=cast)["id"]

    def test_a_film_with_a_cast_gets_the_model_that_keeps_a_look_not_the_fastest(self):
        installed = _installed("image", IRIS, IDEOGRAM, KLEIN)
        self.assertEqual(self.film("image", installed, cast=True), KLEIN)  # the best ranked, not the first or fastest

    def test_a_film_with_no_cast_yet_gets_the_look_model_only_when_it_is_ranked_for_pictures_too(self):
        self.assertEqual(self.film("image", _installed("image", IRIS, KLEIN)), KLEIN)
        base = "black-forest-labs/flux-3-image-klein-base-mflux"  # keeps a look, but nothing ranks its pictures
        self.assertEqual(self.film("image", _installed("image", IRIS, base)), "fastest")
        self.assertEqual(self.film("image", _installed("image", IRIS, base), cast=True), base)
        self.assertEqual(self.film("image", _installed("image", IRIS)), "fastest")

    def test_a_cast_with_no_look_model_installed_falls_back(self):
        installed = _installed("image", IRIS, "Qwen/Qwen-Image-2.1-mflux")  # words only, and a redraw of one picture
        self.assertEqual(self.film("image", installed, cast=True), "fastest")

    def test_clips_go_to_a_model_that_starts_from_a_picture(self):
        installed = _installed("video", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "dgrauet/ltx-2.3-mlx-q4", "dgrauet/ltx-2.5-mlx-q4")
        self.assertEqual(self.film("video", installed), "dgrauet/ltx-2.5-mlx-q4")
        unranked = _installed("video", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
        self.assertEqual(self.film("video", unranked), "Wan-AI/Wan2.2-TI2V-5B-Diffusers")  # no rank, but it can
        self.assertEqual(self.film("video", _installed("video", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")), "fastest")

    def test_the_films_own_choice_wins_and_a_failed_lookup_keeps_the_default(self):
        from backend_service.storyboard.automatic import film_model_id

        from backend_service.storyboard.models import Reference

        def project(image=None, cast=()):
            return SimpleNamespace(defaults=SimpleNamespace(imageModel=image, videoModel=None),
                                   references=SimpleNamespace(characters=[Reference(id=f"r_{i}", name=name)
                                                                          for i, name in enumerate(cast)]))

        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        self.assertEqual(film_model_id(request, project(image="own"), "image"), "own")
        with mock.patch.object(bridge_models, "film_model", return_value={"id": KLEIN}) as film:
            self.assertEqual(film_model_id(request, project(), "image"), KLEIN)  # no cast yet: the same rule
            film.assert_called_once_with(request.app.state.chaosengine, "image", cast=False)
        with mock.patch.object(bridge_models, "film_model", return_value={"id": KLEIN}) as film:
            self.assertEqual(film_model_id(request, project(cast=["Mia"]), "image"), KLEIN)
            film.assert_called_once_with(request.app.state.chaosengine, "image", cast=True)
        with mock.patch.object(bridge_models, "film_model", return_value={"id": KLEIN}) as film:
            film_model_id(request, project(cast=[""]), "image")  # an empty card is not a cast
            film.assert_called_once_with(request.app.state.chaosengine, "image", cast=False)
        with mock.patch.object(bridge_models, "film_model", side_effect=RuntimeError("no catalogue")):
            self.assertIsNone(film_model_id(request, project(cast=["Mia"]), "image"))


class ReadyCheckAdviceTests(unittest.TestCase):
    def test_the_recommended_model_of_a_line(self):
        from backend_service.lead import ready

        families = [{"variants": [row(QWEN, seconds=300), row(KLEIN, seconds=30, installed=True, commercial="limited")]}]
        model_advice.annotate_advice(families, "image", "apple")
        with mock.patch.object(bridge_models, "_families", return_value=families):
            look = ready.recommended(object(), "image", "pictures-look")
            best = ready.recommended(object(), "image", "pictures")
        self.assertEqual((look["id"], look["installed"], look["sizeGb"]), (KLEIN, True, 5.0))
        self.assertEqual(look["licence"]["commercial"], "limited")
        self.assertTrue(look["reason"])
        self.assertEqual((best["id"], best["installed"]), (QWEN, False))
        with mock.patch.object(bridge_models, "_families", side_effect=RuntimeError("x")):
            self.assertIsNone(ready.recommended(object(), "image", "pictures"))


if __name__ == "__main__":
    unittest.main()
