"""M1, M11: an engine that is not installed is known in one place (``helpers.engine_presence``) and used everywhere a
model is offered, recommended or picked. Nothing here loads a model or asks a network."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import sdcpp_release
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
INSTALLABLE = {name for name, engine in engine_presence.ENGINES.items() if engine.installable}
FIXED = {"sdcpp", "nunchaku"}  # what the app cannot install on a computer that stable-diffusion.cpp has no build for
MAC = sdcpp_release.Host("darwin", "arm64", macos=(26, 0))
WINDOWS = sdcpp_release.Host("win32", "amd64", vulkan=True, nvidia=((8, 9), (610, 12)))
OTHER_CARD = sdcpp_release.Host("win32", "amd64", vulkan=True)
OLD_MAC = sdcpp_release.Host("darwin", "arm64", macos=(15, 7))


def on(host):
    """This computer, as ``sdcpp_release.choose`` is asked about it."""
    return mock.patch.object(sdcpp_release, "read_host", return_value=host)


HERE = on(MAC)  # never the computer the tests run on


def setUpModule():
    HERE.start()


def tearDownModule():
    HERE.stop()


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
        with absent("sdcpp", "mflux", "nunchaku"):
            sd = engine_presence.missing_engine(ROWS["leejet/Qwen-Image-2.1-GGUF-q4k"])
            mflux = engine_presence.missing_engine(ROWS["Qwen/Qwen-Image-2.1-mflux-q8"])
            nunchaku = engine_presence.missing_engine(ROWS["black-forest-labs/FLUX.1-dev-nunchaku-int4"])
            self.assertIsNone(engine_presence.missing_engine(ROWS["dgrauet/ltx-2.5-mlx-q4"]))
        self.assertEqual((sd["engine"], sd["name"], sd["installable"]), ("sdcpp", "stable-diffusion.cpp", True))
        self.assertEqual((mflux["engine"], mflux["installable"], mflux["downloadGb"]), ("mflux", True, 1.3))
        self.assertEqual((nunchaku["installable"], nunchaku["reasonCode"]), (False, None))
        for gap in (sd, mflux):
            self.assertIn("Install", gap["message"])
            self.assertNotIn("einstall", gap["message"])  # reinstalling the app does not add an engine

    def test_the_release_module_alone_says_whether_stable_diffusion_cpp_can_be_installed(self):
        """D0297: the gate has no rule of its own about systems, processors or drivers."""
        for host in (MAC, OLD_MAC, WINDOWS, OTHER_CARD, sdcpp_release.Host("win32", "amd64"), sdcpp_release.Host("win32", "arm64"),
                     sdcpp_release.Host("linux", "x86_64", glibc=(2, 39), vulkan=True), sdcpp_release.Host("linux", "x86_64", glibc=(2, 35)),
                     sdcpp_release.Host("linux", "aarch64"), sdcpp_release.Host("darwin", "x86_64"), sdcpp_release.Host("freebsd", "amd64")):
            build, code = sdcpp_release.choose(host)
            with self.subTest(host=host), on(host), absent("sdcpp"):
                self.assertEqual(engine_presence.can_install("sdcpp")[0], build is not None)
                gap = engine_presence.missing_engine(ROWS["leejet/Qwen-Image-2.1-GGUF-q4k"])
                self.assertEqual((gap["installable"], gap["reasonCode"]), (build is not None, code))
                if build:
                    self.assertEqual((gap["downloadGb"], gap["diskGb"]), (build.download_bytes / 1e9, build.disk_bytes / 1e9))
                else:
                    self.assertEqual((gap["downloadGb"], gap["diskGb"]), (None, None))
                    self.assertIn(sdcpp_release.REASONS[code], gap["message"])
        with mock.patch.object(sdcpp_release, "choose", return_value=(sdcpp_release.MAC, None)), on(OLD_MAC):
            self.assertTrue(engine_presence.can_install("sdcpp")[0])

    def test_a_catalogue_asks_about_the_computer_once(self):
        """On Windows the question starts nvidia-smi."""
        families = [copy.deepcopy(f) for f in IMAGE_MODEL_FAMILIES]
        with absent("sdcpp"), on(WINDOWS) as asked:
            engine_presence.mark_missing_engines(families)
        self.assertEqual(asked.call_count, 1)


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
            with on(OLD_MAC):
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
            "Mac 16 GB": "speridlabs/iris-3b-mflux", "Mac 24 GB": "speridlabs/iris-3b-mflux",
            "Mac 36 GB": "black-forest-labs/FLUX.2-klein-4B-mflux", "Mac 64 GB": "Qwen/Qwen-Image-2.1-mflux-q8",
            "NVIDIA 8 GB": None, "NVIDIA 10 GB": "stabilityai/stable-diffusion-xl-base-1.0",
            "NVIDIA 12 GB": "black-forest-labs/FLUX.1-dev-gguf-q4ks", "NVIDIA 16 GB": "black-forest-labs/FLUX.1-dev-gguf-q4ks",
            "NVIDIA 24 GB": "black-forest-labs/FLUX.2-klein-4B", "NVIDIA 32 GB": "black-forest-labs/flux-3-image-klein",
        }
        for name, model in expected.items():
            with on(OLD_MAC):
                best = picks_on(MACHINES[name], missing=FIXED)["pictures"]["best"]
            self.assertEqual(best and best["id"], model, name)

    def test_a_model_whose_engine_the_app_installs_stays_the_pick_and_says_so(self):
        """The 18 computers get the picks they would get with every engine there, stable-diffusion.cpp's included."""
        self.assertIn("sdcpp", INSTALLABLE)
        self.assertEqual(len(MACHINES), 18)
        for name, machine in MACHINES.items():
            before = picked(picks_on(machine))
            with on(MAC if machine.kind == "apple" else WINDOWS):
                after = picked(picks_on(machine, missing=INSTALLABLE))
            self.assertEqual({k: p["id"] for k, p in before.items()}, {k: p["id"] for k, p in after.items()}, name)
            for key, pick in after.items():
                engine = engine_presence.engine_of(ROWS.get(pick["id"]) or {})
                self.assertEqual((pick["engineMissing"] or {}).get("engine"), engine if engine in INSTALLABLE else None, (name, key))

    def test_the_family_best_fit_skips_it_too(self):
        from backend_service.helpers.fit import annotate_fit

        families = [copy.deepcopy(f) for f in IMAGE_MODEL_FAMILIES]
        with absent(*FIXED), on(OLD_MAC):
            engine_presence.mark_missing_engines(families)
        annotate_fit(families, "image", MACHINES["NVIDIA 24 GB"])
        best = {f["bestFitVariantId"] for f in families} - {None}
        self.assertTrue(best)
        self.assertEqual([b for b in best if engine_presence.engine_of(ROWS[b]) in FIXED], [])


class PayloadTests(unittest.TestCase):
    def rows(self, *missing):
        from backend_service.helpers.images import _image_model_payloads
        from backend_service.helpers.video import _video_model_payloads

        mac = MACHINES["Mac 64 GB"]
        with absent(*missing), mock.patch("backend_service.helpers.images.is_apple_silicon", return_value=True), \
                mock.patch("backend_service.helpers.video.is_apple_silicon", return_value=True):
            families = _image_model_payloads([], mac, live=False) + _video_model_payloads([], mac, live=False)
        return {v["id"]: v for f in families for v in f["variants"]}

    def test_each_row_says_what_it_lacks(self):
        rows = self.rows("sdcpp", "mflux", "ltx2-mlx")
        self.assertEqual(rows["leejet/flux-3-image-klein-GGUF-q8"]["engineMissing"]["engine"], "sdcpp")
        self.assertTrue(rows["leejet/flux-3-image-klein-GGUF-q8"]["engineMissing"]["installable"])
        with on(OLD_MAC):
            self.assertIsNone(self.rows("sdcpp")["leejet/flux-3-image-klein-GGUF-q8"].get("advice"))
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
        with absent("mflux", "sdcpp"), on(OLD_MAC):
            families = engine_presence.mark_missing_engines([{"name": r["id"], "variants": [r]} for r in rows])
            with mock.patch.object(bridge_models, "_families", return_value=families):
                told = bridge_models.recommend(object(), "image")
        self.assertEqual([r["id"] for r in told["models"]], ["Qwen/Qwen-Image-2.1-mflux-q8"])
        self.assertIn("mflux", told["models"][0]["needsEngine"])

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
