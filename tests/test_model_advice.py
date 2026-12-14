"""Model advice: the quality ranks in the catalogue (``catalog.advice``), the pick for one computer
(``helpers.model_advice``) and what a film set to Automatic uses (``bridge_models.film_model``)."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.catalog.advice import ADVICE_JOBS, ranked_ids
from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
from backend_service.catalog.image_upscale_models import UPSCALE_MODEL_ID
from backend_service.catalog.music_models import MUSIC_MODEL_FAMILIES
from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.catalog.video_upscale_models import VIDEO_UPSCALE_MODELS, VIDEO_UPSCALE_QUALITY_MODELS
from backend_service.helpers import model_advice
from backend_service.helpers.hardware_class import hardware_class
from backend_service.helpers.media_input import picture_input
from backend_service.mcp_bridge import models as bridge_models

MAC_64 = hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": 64})
MAC_16 = hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": 16})
NVIDIA_24 = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64, "gpuVramTotalGb": 24})

QWEN = "Qwen/Qwen-Image-2.1-mflux-q8"
KLEIN = "black-forest-labs/flux-3-image-klein-mflux"
KLEIN_GGUF = "leejet/flux-3-image-klein-GGUF-q8"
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
    "voice": {},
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

    def test_a_model_limited_to_some_territories_is_never_ranked(self):
        for job, spec in ADVICE_JOBS.items():
            for model in ranked_ids(job):
                self.assertFalse(CATALOGUE[spec["kind"]][model].get("territoryGate"), model)

    def test_the_jobs_about_pictures_rank_only_models_that_take_them(self):
        for model in ranked_ids("pictures-look"):
            self.assertEqual(picture_input(CATALOGUE["image"][model], "image")["use"], "look", model)
        for model in ranked_ids("clip-from-picture"):
            self.assertEqual(picture_input(CATALOGUE["video"][model], "video")["use"], "start", model)

    def test_speech_has_no_rank_until_there_is_evidence(self):
        self.assertEqual(ADVICE_JOBS["speech"]["ranks"], [])
        self.assertEqual(ADVICE_JOBS["voice-clone"]["ranks"], [])


class RecommendTests(unittest.TestCase):
    def pick(self, rows, **kwargs):
        return model_advice.recommend("pictures", rows, hardware_kind="apple", **kwargs)

    def test_the_best_rank_that_fits_comfortably(self):
        picks = self.pick([row(KLEIN), row(QWEN)])
        self.assertEqual(picks["best"]["id"], QWEN)
        self.assertEqual(picks["best"]["reason"], ADVICE_JOBS["pictures"]["ranks"][0]["reason"])
        self.assertFalse(picks["best"]["tight"])

    def test_a_tight_fit_gives_way_to_a_lower_rank_that_fits(self):
        self.assertEqual(self.pick([row(QWEN, "tight"), row(KLEIN)])["best"]["id"], KLEIN)

    def test_a_tight_fit_is_picked_and_marked_when_nothing_fits_comfortably(self):
        best = self.pick([row(QWEN, "wont-fit"), row(KLEIN, "tight")])["best"]
        self.assertEqual((best["id"], best["tight"]), (KLEIN, True))

    def test_nothing_that_runs_here_gives_no_pick(self):
        self.assertEqual(self.pick([row(QWEN, "wont-fit"), row(KLEIN, "unknown"), row(IRIS)]),
                         {"best": None, "faster": None})  # a model with no rank is never recommended

    def test_the_installed_pack_of_a_rank_is_preferred(self):
        rows = [row(KLEIN), row(KLEIN_GGUF, installed=True)]
        self.assertEqual(self.pick(rows)["best"]["id"], KLEIN_GGUF)

    def test_a_faster_pick_needs_a_third_of_the_time_or_less(self):
        self.assertEqual(self.pick([row(QWEN, seconds=300), row(KLEIN, seconds=100)])["faster"]["id"], KLEIN)
        self.assertIsNone(self.pick([row(QWEN, seconds=300), row(KLEIN, seconds=101)])["faster"])
        self.assertIsNone(self.pick([row(QWEN, seconds=300), row(KLEIN)])["faster"])  # no time known
        self.assertIsNone(self.pick([row(QWEN, seconds=300), row(KLEIN, "tight", seconds=5)])["faster"])

    def test_a_time_from_another_kind_of_machine_is_not_compared(self):
        rows = [row(QWEN, seconds=300), row(KLEIN_GGUF, seconds=5, footprintMeasuredOn="cuda")]
        self.assertIsNone(self.pick(rows)["faster"])
        self.assertEqual(model_advice.recommend("pictures", rows, hardware_kind="cuda")["faster"]["id"], KLEIN_GGUF)

    def test_a_limiting_licence_is_named(self):
        self.assertEqual(self.pick([row(QWEN, commercial="no")])["best"]["licence"],
                         {"name": "Some Licence", "commercial": "no"})
        self.assertEqual(self.pick([row(QWEN, commercial="limited")])["best"]["licence"]["commercial"], "limited")
        self.assertIsNone(self.pick([row(QWEN)])["best"]["licence"])

    def test_a_territory_limited_row_is_never_picked(self):
        self.assertEqual(self.pick([row(QWEN, territoryGate={"id": "x"}), row(KLEIN)])["best"]["id"], KLEIN)

    def test_installed_only(self):
        rows = [row(QWEN), row(KLEIN, installed=True)]
        self.assertEqual(self.pick(rows, installed_only=True)["best"]["id"], KLEIN)
        self.assertIsNone(self.pick([row(QWEN)], installed_only=True)["best"])

    def test_annotate_marks_the_picked_rows(self):
        families = [{"variants": [row(QWEN, seconds=300), row(KLEIN, seconds=30), row(IRIS, seconds=5)]}]
        model_advice.annotate_advice(families, "image", "apple")
        qwen, klein, iris = families[0]["variants"]
        self.assertEqual([(a["job"], a["pick"]) for a in qwen["advice"]], [("pictures", "best")])
        self.assertEqual([(a["job"], a["pick"]) for a in klein["advice"]],
                         [("pictures", "faster"), ("pictures-look", "best")])
        self.assertNotIn("advice", iris)


class ReferenceMachineTests(unittest.TestCase):
    """What a new install is told, from the catalogue as it is. A change here means the advice changed."""

    def ids(self, hardware):
        return {job: tuple((picks[key] or {}).get("id") for key in ("best", "faster"))
                for job, picks in model_advice.picks_for_hardware(hardware).items()}

    def test_a_64_gb_mac(self):
        picks = self.ids(MAC_64)
        self.assertEqual(picks["pictures"], (QWEN, KLEIN))
        self.assertEqual(picks["pictures-look"], (KLEIN, None))
        self.assertEqual(picks["clip-from-picture"], ("dgrauet/ltx-2.5-mlx-q4", None))
        self.assertEqual(picks["clip-from-words"], ("dgrauet/ltx-2.5-mlx-q4", None))
        self.assertEqual(picks["song"], ("ACE-Music/ACE-Music-V1-Flash", None))
        self.assertEqual(picks["instrumental"], (None, None))  # the ranked models need an NVIDIA card
        self.assertEqual(picks["sound"], ("stabilityai/stable-audio-open-small", None))

    def test_a_16_gb_mac(self):
        full = model_advice.picks_for_hardware(MAC_16)
        self.assertEqual((full["pictures"]["best"]["id"], full["pictures"]["best"]["tight"]), (KLEIN_GGUF, True))
        self.assertEqual(full["pictures-look"]["best"]["id"], KLEIN_GGUF)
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
        self.assertEqual(picks["song"], ("ACE-Music/ACE-Music-V1-Flash", None))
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

    def test_without_a_cast_the_quick_default_stays(self):
        self.assertEqual(self.film("image", _installed("image", IRIS, KLEIN)), "fastest")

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

        def project(image=None, cast=()):
            return SimpleNamespace(defaults=SimpleNamespace(imageModel=image, videoModel=None),
                                   references=SimpleNamespace(characters=list(cast)))

        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        self.assertEqual(film_model_id(request, project(image="own"), "image"), "own")
        self.assertIsNone(film_model_id(request, project(), "image"))  # no cast: the caller's quick default
        with mock.patch.object(bridge_models, "film_model", return_value={"id": KLEIN}) as film:
            self.assertEqual(film_model_id(request, project(cast=["Mia"]), "image"), KLEIN)
            film.assert_called_once_with(request.app.state.chaosengine, "image", cast=True)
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
