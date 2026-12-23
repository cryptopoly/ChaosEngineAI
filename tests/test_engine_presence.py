"""M1, M11: an engine that is not installed is known in one place (``helpers.engine_presence``) and used everywhere a
model is offered, recommended or picked. Nothing here loads a model or asks a network."""

from __future__ import annotations

import copy
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.helpers import engine_presence, model_advice
from backend_service.helpers.hardware_class import hardware_class
from backend_service.mcp_bridge import models as bridge_models
from backend_service.mcp_bridge import tools as bridge_tools

MACS = (16, 18, 24, 32, 36, 48, 64, 96, 128, 192)
CARDS = (8, 10, 12, 16, 20, 24, 32, 48)
MACHINES = {
    **{f"Mac {gb} GB": hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": gb}) for gb in MACS},
    **{f"NVIDIA {gb} GB": hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64, "gpuVramTotalGb": gb})
       for gb in CARDS},
}
ROWS = {v["id"]: v for families in (IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES) for f in families for v in f["variants"]}
FIXED = {name for name, engine in engine_presence.ENGINES.items() if not engine.installable}
INSTALLABLE = set(engine_presence.ENGINES) - FIXED


def picks_on(machine, **kwargs):
    """The picks of that machine, with the warm mflux worker as it would have it (small Macs run it one-off)."""
    from backend_service.image_runtime import mflux_engine

    warm = machine.kind == "apple" and machine.total_gb >= mflux_engine.WARM_MIN_MEMORY_GB
    with mock.patch.object(mflux_engine, "warm_worker_wanted", return_value=warm):
        return model_advice.picks_for_hardware(machine, **kwargs)


def picked(picks):
    return {(job, which): pick for job, both in picks.items() for which, pick in both.items() if pick}


def absent(*names):
    """Those engines are not installed, every other one is."""
    return mock.patch.object(engine_presence, "installed", side_effect=lambda name: name not in names)


def cannot_install(engine):
    """This computer has no build of that engine, whatever the app can install elsewhere."""
    gap = engine_presence._gap
    return mock.patch.object(engine_presence, "_gap", side_effect=lambda name: gap(name) | ({"installable": False} if name == engine else {}))


class EngineOfARowTests(unittest.TestCase):
    def test_every_row_of_another_program_names_it(self):
        self.assertEqual(engine_presence.engine_of(ROWS["leejet/Qwen-Image-2.1-GGUF-q4k"]), "sdcpp")
        self.assertEqual(engine_presence.engine_of(ROWS["Qwen/Qwen-Image-2.1-mflux-q8"]), "mflux")
        self.assertEqual(engine_presence.engine_of(ROWS["dgrauet/ltx-2.5-mlx-q4"]), "ltx2-mlx")
        self.assertEqual(engine_presence.engine_of(ROWS["prince-canuma/LTX-2.3-dev"]), "mlx-video")
        self.assertEqual(engine_presence.engine_of(ROWS["black-forest-labs/FLUX.1-dev-nunchaku-int4"]), "nunchaku")
        self.assertIsNone(engine_presence.engine_of(ROWS["Wan-AI/Wan2.1-T2V-1.3B-Diffusers"]))
        h3 = [v for v in ROWS.values() if "MiniMax-H3" in v["id"]]
        self.assertTrue(h3)
        self.assertEqual({engine_presence.engine_of(v) for v in h3}, {"sdcpp"})

    def test_what_is_missing_says_whether_the_app_can_install_it(self):
        with absent("sdcpp", "mflux"):
            sd = engine_presence.missing_engine(ROWS["leejet/Qwen-Image-2.1-GGUF-q4k"])
            mflux = engine_presence.missing_engine(ROWS["Qwen/Qwen-Image-2.1-mflux-q8"])
            self.assertIsNone(engine_presence.missing_engine(ROWS["dgrauet/ltx-2.5-mlx-q4"]))
        self.assertEqual((sd["engine"], sd["name"], sd["installable"]), ("sdcpp", "stable-diffusion.cpp", False))
        self.assertEqual((mflux["engine"], mflux["installable"], mflux["downloadGb"]), ("mflux", True, 1.3))
        for gap in (sd, mflux):
            self.assertNotIn("einstall", gap["message"])  # reinstalling the app does not add an engine


    def test_an_engine_with_an_installer_still_depends_on_the_computer(self):
        """stable-diffusion.cpp's builds need macOS 26 on Apple Silicon, or Windows or Linux on x86_64 (D0297)."""
        computers = (
            ("Darwin", "arm64", "25.0.0", True), ("Darwin", "arm64", "27.4.0", True), ("Darwin", "arm64", "24.6.0", False),
            ("Darwin", "x86_64", "25.0.0", False), ("Windows", "AMD64", "11", True), ("Windows", "ARM64", "11", False),
            ("Linux", "x86_64", "6.8.0-generic", True), ("Linux", "aarch64", "6.8.0", False),
        )
        with_installer = replace(engine_presence.ENGINES["sdcpp"], installable=True, action="Install it here.")
        for system, machine, release, fits in computers:
            here = mock.patch.multiple(engine_presence.platform, system=lambda s=system: s, machine=lambda m=machine: m,
                                       release=lambda r=release: r)
            with self.subTest(system=system, machine=machine, release=release), here, absent("sdcpp"):
                self.assertFalse(engine_presence.can_install("sdcpp")[0])  # no installer yet
                with mock.patch.dict(engine_presence.ENGINES, sdcpp=with_installer):
                    ok, reason = engine_presence.can_install("sdcpp")
                    gap = engine_presence.missing_engine(ROWS["leejet/Qwen-Image-2.1-GGUF-q4k"])
                self.assertEqual((ok, gap["installable"], gap["noBuild"]), (fits, fits, not fits))
                self.assertEqual("macOS 26" in reason, not fits)
                self.assertIn(reason, gap["message"])


class AdviceTests(unittest.TestCase):
    """The app's own pick function, over many machine sizes."""

    def test_with_every_engine_no_pick_lacks_one(self):
        for name, machine in MACHINES.items():
            with self.subTest(machine=name):
                for pick in picked(picks_on(machine)).values():
                    self.assertIsNone(pick["engineMissing"])

    def test_a_model_whose_engine_the_app_cannot_install_is_never_recommended(self):
        changed = 0
        for name, machine in MACHINES.items():
            before = picked(picks_on(machine))
            after = picked(picks_on(machine, missing=FIXED))
            for key, pick in after.items():
                with self.subTest(machine=name, job=key):
                    self.assertNotIn(engine_presence.engine_of(ROWS.get(pick["id"]) or {}), FIXED)
                    better = (pick.get("better") or {}).get("id")
                    self.assertNotIn(engine_presence.engine_of(ROWS.get(better) or {}), FIXED)
            for key, pick in before.items():
                on_fixed = engine_presence.engine_of(ROWS.get(pick["id"]) or {}) in FIXED
                changed += on_fixed
                if key[1] == "best" and not on_fixed:  # a pick on another engine stays the pick
                    self.assertEqual(after[key]["id"], pick["id"], (name, key))
        self.assertGreater(changed, 20)

    def test_what_is_recommended_without_stable_diffusion_cpp(self):
        """Every one of these runs by the memory figure the Studio shows, so nobody swaps one dead end for another."""
        expected = {
            "Mac 16 GB": None, "Mac 24 GB": "speridlabs/iris-3b-mflux",
            "Mac 36 GB": "black-forest-labs/flux-3-image-klein-mflux", "Mac 64 GB": "black-forest-labs/flux-3-image-klein-mflux",
            "Mac 96 GB": "Qwen/Qwen-Image-2.1-mflux-q8",
            "NVIDIA 8 GB": None, "NVIDIA 10 GB": "stabilityai/stable-diffusion-xl-base-1.0",
            "NVIDIA 12 GB": "black-forest-labs/FLUX.2-klein-4B", "NVIDIA 16 GB": "black-forest-labs/FLUX.2-klein-4B",
            "NVIDIA 24 GB": "black-forest-labs/FLUX.2-klein-4B", "NVIDIA 32 GB": "black-forest-labs/FLUX.2-klein-4B",
            "NVIDIA 48 GB": "black-forest-labs/flux-3-image-klein",
        }
        for name, model in expected.items():
            best = picks_on(MACHINES[name], missing=FIXED)["pictures"]["best"]
            self.assertEqual(best and best["id"], model, name)

    def test_small_cards_and_pcs_without_a_card_get_what_runs_there(self):
        """Nunchaku by hand, no stable-diffusion.cpp: FLUX.1 Dev's 4-bit row takes 16.5 GB on the card, so it is no pick
        below 20 GB. Without a card FLUX.1's text encoder alone is 19 GB, so a 32 GB PC gets a model that holds. With
        nothing comfortable there, the best tight one is the pick and says that it is slow (D0305)."""
        for gb, model in ((6, None), (8, None), (10, "stabilityai/stable-diffusion-xl-base-1.0"),
                          (12, "black-forest-labs/FLUX.2-klein-4B")):
            card = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64, "gpuVramTotalGb": gb})
            with cannot_install("sdcpp"):
                best = picks_on(card, missing={"sdcpp"})["pictures"]["best"]
            self.assertEqual(best and best["id"], model, f"NVIDIA {gb} GB")
        sdxl, klein, ltx, wan = ("stabilityai/stable-diffusion-xl-base-1.0", "black-forest-labs/flux-3-image-klein",
                                 "Lightricks/LTX-Video", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
        for gb, picture, clip, from_picture in (
            (16, None, None, None), (24, None, None, None), (32, (sdxl, "slow"), None, None),
            (48, (klein, "slow"), (ltx, "slow"), None), (64, (klein, ""), (ltx, "slow"), None),
            (96, (klein, ""), (ltx, ""), (wan, "slow")), (128, (klein, ""), (ltx, ""), (wan, "")),
        ):
            pc = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": gb})
            with cannot_install("sdcpp"):
                picks = picks_on(pc, missing=FIXED)
            for job, expected in (("pictures", picture), ("clip-from-words", clip), ("clip-from-picture", from_picture)):
                best = picks[job]["best"]
                self.assertEqual(best and (best["id"], "slow" if best["slow"] else ""), expected, f"PC {gb} GB, {job}")
                self.assertEqual(bool(best and best["slow"]), bool(best and best["tight"]))

    def test_a_model_whose_engine_the_app_installs_stays_the_pick_and_says_so(self):
        for name, machine in MACHINES.items():
            before = picked(picks_on(machine))
            after = picked(picks_on(machine, missing=INSTALLABLE))
            self.assertEqual({k: p["id"] for k, p in before.items()}, {k: p["id"] for k, p in after.items()}, name)
            for key, pick in after.items():
                engine = engine_presence.engine_of(ROWS.get(pick["id"]) or {})
                self.assertEqual((pick["engineMissing"] or {}).get("engine"), engine if engine in INSTALLABLE else None, (name, key))

    def test_the_family_best_fit_skips_it_too(self):
        from backend_service.helpers.fit import annotate_fit

        families = [copy.deepcopy(f) for f in IMAGE_MODEL_FAMILIES]
        with absent(*FIXED):
            engine_presence.mark_missing_engines(families)
        annotate_fit(families, "image", MACHINES["NVIDIA 24 GB"])
        best = {f["bestFitVariantId"] for f in families} - {None}
        self.assertTrue(best)
        self.assertEqual([b for b in best if engine_presence.engine_of(ROWS[b]) in FIXED], [])


class PayloadTests(unittest.TestCase):
    def rows(self, *missing):
        from backend_service.helpers.images import _image_model_payloads
        from backend_service.helpers.video import _video_model_payloads

        mac = MACHINES["Mac 96 GB"]
        with absent(*missing), mock.patch("backend_service.helpers.images.is_apple_silicon", return_value=True), \
                mock.patch("backend_service.helpers.video.is_apple_silicon", return_value=True):
            families = _image_model_payloads([], mac, live=False) + _video_model_payloads([], mac, live=False)
        return {v["id"]: v for f in families for v in f["variants"]}

    def test_each_row_says_what_it_lacks(self):
        rows = self.rows("sdcpp", "mflux", "ltx2-mlx")
        self.assertEqual(rows["leejet/flux-3-image-klein-GGUF-q8"]["engineMissing"]["engine"], "sdcpp")
        self.assertEqual(rows["leejet/flux-3-image-klein-GGUF-q8"].get("advice"), None)
        qwen = rows["Qwen/Qwen-Image-2.1-mflux-q8"]
        self.assertEqual(qwen["engineMissing"]["engine"], "mflux")
        self.assertEqual(qwen["advice"][0]["engineMissing"], qwen["engineMissing"])
        self.assertEqual(rows["dgrauet/ltx-2.5-mlx-q4"]["engineMissing"]["engine"], "ltx2-mlx")
        self.assertIsNone(rows["Wan-AI/Wan2.1-T2V-1.3B-Diffusers"]["engineMissing"])
        self.assertTrue(all(row["engineMissing"] is None for row in self.rows().values()))


class PicksForTheUserTests(unittest.TestCase):
    """What picks a model without asking: only an engine that is here, and a reason when there is none."""

    def setUp(self):
        base = {"availableLocally": True, "fit": {"status": "fits"}}
        self.image = [{**base, "id": "Qwen/Qwen-Image-2.1-mflux-q8", "name": "Qwen-Image-2.1", "engine": "mflux",
                       "repo": "Qwen/Qwen-Image-2.1", "taskSupport": ["txt2img"]}]
        self.video = [{**base, "id": "dgrauet/ltx-2.5-mlx-q4", "name": "LTX-2.5", "repo": "dgrauet/ltx-2.5-mlx-q4",
                       "runtime": "ltx-2-mlx (MLX native)", "taskSupport": ["txt2video"]}]
        self.plain = {**base, "id": "b/diffusers-row", "repo": "b/diffusers-row", "name": "Df", "taskSupport": ["txt2img"]}
        self.ctx = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))

    def families(self, image=None):
        rows = {"image": image or self.image, "video": self.video}
        return mock.patch.object(bridge_models, "_families", side_effect=lambda _s, kind: [{"name": "F", "variants": rows[kind]}])

    def test_automatic_and_the_agent_skip_a_downloaded_model_without_its_engine(self):
        with self.families([*self.image, self.plain]), absent("mflux", "ltx2-mlx"):
            self.assertEqual([r["id"] for r in bridge_models.installed_models(object(), "image")], ["b/diffusers-row"])
            self.assertEqual(bridge_models.film_model(object(), "image", cast=True)["id"], "b/diffusers-row")
            self.assertIsNone(bridge_models.film_model(object(), "video"))
        with self.families(), absent():
            self.assertEqual(bridge_models.film_model(object(), "video")["id"], "dgrauet/ltx-2.5-mlx-q4")

    def test_with_nothing_else_it_says_what_to_install(self):
        with self.families(), absent("mflux", "ltx2-mlx"):
            for kind, model, engine in (("image", "Qwen-Image-2.1", "mflux"), ("video", "LTX-2.5", "LTX-2.3 MLX")):
                with self.assertRaises(bridge_tools.ToolError) as refused:
                    bridge_tools._pick_variant(self.ctx, kind, None)
                for word in (model, engine, "Install"):
                    self.assertIn(word, str(refused.exception))
                hint = bridge_tools.list_models(self.ctx, {"kind": kind})["hint"]
                self.assertIn(engine, hint)

    def test_a_look_at_the_models_checks_each_fit_once(self):
        """The catalogue carries the fit already. A second pass read the memory in use again for every warm row, in
        each of the several looks a ready check or a time estimate takes."""
        from collections import Counter

        from backend_service.helpers import fit

        checks: Counter[str] = Counter()

        def counted(variant, kind, *args, **kwargs):
            checks[variant["id"]] += 1
            return fit_of(variant, kind, *args, **kwargs)

        fit_of = fit.variant_fit
        state = SimpleNamespace(_library=lambda: [])
        for kind in ("image", "video"):
            checks.clear()
            with mock.patch.object(fit, "variant_fit", side_effect=counted):
                rows = [v for f in bridge_models._families(state, kind) for v in f["variants"]]
            self.assertTrue(rows and all(v["fit"]["status"] for v in rows))
            self.assertEqual({v["id"]: checks[v["id"]] for v in rows if checks[v["id"]] != 1}, {})

    def test_the_agents_recommendations_follow_the_same_gate(self):
        rows = [{**row, "availableLocally": False, "releaseDate": "2026-10"} for row in
                (self.image[0], {**self.plain, "id": "a/gguf", "engine": "sdcpp"})]
        with absent("mflux", "sdcpp"):
            families = engine_presence.mark_missing_engines([{"name": r["id"], "variants": [r]} for r in rows])
            with mock.patch.object(bridge_models, "_families", return_value=families):
                told = bridge_models.recommend(object(), "image")
        self.assertEqual([r["id"] for r in told["models"]], ["Qwen/Qwen-Image-2.1-mflux-q8"])
        self.assertIn("mflux", told["models"][0]["needsEngine"])

    def test_the_agent_hears_of_the_tight_pick_when_nothing_fits_comfortably(self):
        """The Studios recommend it (D0305); the agent said there was nothing to download."""
        from backend_service.helpers.fit import annotate_fit

        pc = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 48})
        with absent("sdcpp"):
            families = engine_presence.mark_missing_engines([copy.deepcopy(f) for f in IMAGE_MODEL_FAMILIES])
        # Everything that fits comfortably is on the disk already.
        annotate_fit(families, "image", pc)
        for family in families:
            family["variants"] = [v for v in family["variants"] if v["fit"]["status"] != "fits"]
        with mock.patch.object(bridge_models, "_families", return_value=families), \
                mock.patch("backend_service.helpers.hardware_class.host_hardware_class", return_value=pc):
            told = bridge_models.recommend(object(), "image")
        self.assertEqual([r["id"] for r in told["models"]], ["black-forest-labs/flux-3-image-klein"])
        self.assertEqual(told["models"][0]["fit"], "tight")
        self.assertIn("without a graphics card, but slowly", told["models"][0]["fitReason"])

    def test_the_agent_recommends_what_the_studios_recommend(self):
        """It listed the best fit of each family, newest first: at 48 GB without a card the agent said SDXL and the
        Studio FLUX 3 Klein."""
        from backend_service.catalog import VIDEO_MODEL_FAMILIES
        from backend_service.helpers.fit import annotate_fit
        from backend_service.helpers.model_advice import advice_for, jobs_for

        pcs = [({"platform": "win32", "arch": "amd64", "totalMemoryGb": gb}, ("sdcpp",)) for gb in (32, 48, 64, 128)]
        macs = [({"platform": "darwin", "arch": "arm64", "totalMemoryGb": gb}, ()) for gb in (16, 36, 64, 128)]
        for facts, missing in pcs + macs:
            here = hardware_class(facts)
            for kind, catalogue in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES)):
                with absent(*missing):
                    families = engine_presence.mark_missing_engines([copy.deepcopy(f) for f in catalogue])
                annotate_fit(families, kind, here)
                with self.subTest(facts, kind=kind), mock.patch.object(bridge_models, "_families", return_value=families), \
                        mock.patch("backend_service.helpers.hardware_class.host_hardware_class", return_value=here):
                    told = bridge_models.recommend(object(), kind, limit=10)
                    picks = advice_for(kind, families)
                    best = [picks[job]["best"]["id"] for job in jobs_for(kind) if picks[job]["best"]]
                    faster = [picks[job]["faster"]["id"] for job in jobs_for(kind) if picks[job]["faster"]]
                    self.assertEqual([r["id"] for r in told["models"]], list(dict.fromkeys([*best, *faster])))
                    # The best one is on the disk already: it is named, not left out without a word.
                    for family in families:
                        for variant in family["variants"]:
                            variant["availableLocally"] = bool(best) and variant["id"] == best[0]
                    again = bridge_models.recommend(object(), kind, limit=10)
                    self.assertNotIn(best[0] if best else None, [r["id"] for r in again["models"]])
                    self.assertEqual("installed already" in again.get("note", ""), bool(best))

    def test_with_nothing_to_recommend_the_agent_hears_of_the_smallest_model_as_the_studios_name_it(self):
        """It was told to call recommend_models, which gave nothing on a card of 6 or 8 GB."""
        from backend_service.catalog import VIDEO_MODEL_FAMILIES
        from backend_service.helpers.fit import annotate_fit

        for card, kind, catalogue, name in ((6, "image", IMAGE_MODEL_FAMILIES, "Stable Diffusion XL Base 1.0"), (8, "image", IMAGE_MODEL_FAMILIES, "Stable Diffusion XL Base 1.0"),
                                            (8, "video", VIDEO_MODEL_FAMILIES, "LTX-Video")):
            here = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 32, "gpuVramTotalGb": card})
            with absent():
                families = engine_presence.mark_missing_engines([copy.deepcopy(f) for f in catalogue])
            annotate_fit(families, kind, here)
            with self.subTest(card=card, kind=kind), mock.patch.object(bridge_models, "_families", return_value=families), \
                    mock.patch("backend_service.helpers.hardware_class.host_hardware_class", return_value=here):
                told = bridge_models.recommend(object(), kind)
                self.assertEqual(told["models"], [])
                self.assertIn(name, told["smallest"]["name"])
                self.assertIn(f"{told['smallest']['name']} asks for the least memory", told["note"])
                self.assertIn(f"a model can use about {card} GB here", told["note"])
                self.assertIn(f"{kind.capitalize()} Studio, after ticking Run anyway", told["note"])
                # One that more than all the memory holds is never named: its run would always be refused.
                for family in families:
                    for variant in family["variants"]:
                        variant["fit"]["overTotal"] = True
                nothing = bridge_models.recommend(object(), kind)
                self.assertNotIn("smallest", nothing)
                self.assertIn("can run on this computer: each needs more memory than it has", nothing["note"])

    def test_a_song_model_above_all_the_memory_is_never_said_to_be_yours_to_choose(self):
        from backend_service.helpers.music_fit import music_fit

        song = {"id": "ace-xl", "name": "ACE-Step XL", "availableLocally": True, "platforms": ["apple-silicon"],
                "estimates": {"peakGb": 29.0, "basis": "measured"}}
        for ram, words, never in ((24, "more than all the memory of this computer", "choose it yourself"),
                                  (36, "you can choose it yourself anyway", "more than all")):
            song["fit"] = music_fit(song, hardware_class({"platform": "darwin", "arch": "arm64", "totalMemoryGb": ram}))
            with self.subTest(ram=ram), mock.patch.object(bridge_models, "_families", return_value=[{"name": "ACE", "variants": [song]}]):
                said = bridge_models.nothing_automatic(object(), "music")
                self.assertIn(words, said)
                self.assertNotIn(never, said)

    def test_the_ready_check_names_the_engine(self):
        from backend_service.routes import storyboard

        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        with self.families(), absent("mflux", "ltx2-mlx"):
            for named in (None, "dgrauet/ltx-2.5-mlx-q4"):
                variant, why = storyboard._project_variant(request, "video", named)
                self.assertIsNone(variant)
                self.assertIn("LTX-2.3 MLX", why)


class ProbeTests(unittest.TestCase):
    def test_the_real_probes(self):
        with mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=None):
            self.assertFalse(engine_presence.installed("sdcpp"))
        with mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=Path("sd")):
            self.assertTrue(engine_presence.installed("sdcpp"))
        for name, target in (("mflux", "backend_service.image_runtime.mflux_engine.is_installed"),
                             ("ltx2-mlx", "backend_service.ltx2_mlx_runtime.is_installed"),
                             ("mlx-video", "backend_service.mlx_video_wan_convert.is_mlx_video_available"),
                             ("nunchaku", "backend_service.inference.accelerators.nunchaku_available")):
            for answer in (True, False):
                with mock.patch(target, return_value=answer):
                    self.assertIs(engine_presence.installed(name), answer, name)

    def test_a_probe_that_fails_does_not_hide_a_model(self):
        with mock.patch("backend_service.image_runtime.mflux_engine.is_installed", side_effect=OSError):
            self.assertTrue(engine_presence.installed("mflux"))


if __name__ == "__main__":
    unittest.main()


class DownloadsTests(unittest.TestCase):
    """The download routes refuse what the screens' Download button refuses, with the same reason."""

    IMAGE = "/api/images/download"
    VIDEO = "/api/video/download"

    def setUp(self):
        from tests.test_video_routes import make_client, restore_env

        self.client, folder, before = make_client()
        self.addCleanup(folder.cleanup)
        self.addCleanup(restore_env, before)
        self.started: list[str] = []
        patcher = mock.patch.object(
            self.client.app.state.chaosengine, "start_download",
            side_effect=lambda repo, *args, **kwargs: self.started.append(repo) or {"repo": repo})
        patcher.start()
        self.addCleanup(patcher.stop)

    def ask(self, path, **body):
        return self.client.post(path, json=body)

    def test_a_model_whose_engine_the_app_cannot_install_is_not_downloaded(self):
        reason = engine_presence._gap("sdcpp")["message"]
        clip = next(v for f in VIDEO_MODEL_FAMILIES for v in f["variants"]
                    if engine_presence.engine_of(v) == "sdcpp")
        with absent("sdcpp"), cannot_install("sdcpp"), mock.patch("backend_service.licence_gate.require_variant"):
            for path, body in (
                (self.IMAGE, {"repo": "leejet/Qwen-Image-2.1-GGUF"}),
                (self.VIDEO, {"repo": clip["repo"], "modelId": clip["id"]}),
            ):
                refused = self.ask(path, **body)
                self.assertEqual(refused.status_code, 409, refused.text)
                self.assertIn(reason, refused.text)
        self.assertEqual(self.started, [])

    def test_a_repo_another_model_runs_from_and_an_engine_the_app_installs_still_download(self):
        with absent("mflux", "nunchaku"):
            # The same weights serve the diffusers row.
            self.assertEqual(self.ask(self.IMAGE, repo="black-forest-labs/FLUX.1-schnell").status_code, 200)
            # One click brings mflux.
            self.assertEqual(self.ask(self.IMAGE, repo="speridlabs/iris-3b").status_code, 200)
            self.assertEqual(self.ask(self.IMAGE, repo="mit-han-lab/svdq-int4-flux.1-dev").status_code, 409)
        self.assertEqual(self.started, ["black-forest-labs/FLUX.1-schnell", "speridlabs/iris-3b"])


class RunsWithoutTheEngineTests(unittest.TestCase):
    def test_a_picture_and_a_clip_are_refused_with_the_reason_before_anything_loads(self):
        from backend_service import app
        from backend_service.image_runtime import ImageRuntimeUnavailableError
        from backend_service.models import ImageGenerationRequest, VideoGenerationRequest

        manager = mock.Mock()
        with absent("sdcpp", "ltx2-mlx"):
            # The class the image route answers with a plain 409.
            with self.assertRaises(ImageRuntimeUnavailableError) as picture:
                app._generate_image_artifacts(
                    ImageGenerationRequest(modelId="x", prompt="x"), ROWS["leejet/Qwen-Image-2.1-GGUF-q4k"], manager)
            with self.assertRaises(RuntimeError) as clip:
                app._generate_video_artifact(
                    VideoGenerationRequest(modelId="x", prompt="x"), ROWS["dgrauet/ltx-2.5-mlx-q4"], manager)
        self.assertIn("stable-diffusion.cpp", str(picture.exception))
        self.assertIn("LTX-2.3 MLX", str(clip.exception))
        manager.generate.assert_not_called()
