"""M1, M11: an engine that is not installed is known in one place (``helpers.engine_presence``) and used everywhere a
model is offered, recommended or picked. Nothing here loads a model or asks a network."""

from __future__ import annotations

import copy
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import sdcpp_release
from backend_service.catalog.advice import ADVICE_JOBS
from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
from backend_service.helpers import engine_presence, model_advice
from backend_service.helpers.hardware_class import hardware_class
from backend_service.mcp_bridge import models as bridge_models
from backend_service.mcp_bridge import tools as bridge_tools
from tests.storyboard_fixtures import StoreCase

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

    def test_a_program_too_old_for_a_model_is_missing_for_that_model_only(self):
        from backend_service import sdcpp_image_runtime

        ideogram, qwen = ROWS["leejet/Ideogram-4.6-dev-GGUF-q4km"], ROWS["leejet/Qwen-Image-2.1-GGUF-q4k"]
        for source, host, build, installable in (("own", MAC, 1213, True), ("own", OLD_MAC, 1213, False), ("bundled", MAC, 1213, False),
                                                 ("own", MAC, 1218, None), ("own", MAC, None, None)):
            with self.subTest(source=source, build=build), on(host), absent(), \
                 mock.patch.object(sdcpp_release, "resolve", return_value=(source, Path("sd"))), \
                 mock.patch.object(sdcpp_image_runtime, "sd_build_number", return_value=build):
                families = engine_presence.mark_missing_engines([{"variants": [dict(ideogram), dict(qwen)]}])
                gap, other = (row["engineMissing"] for row in families[0]["variants"])
                self.assertIsNone(other)
                self.assertEqual(gap, engine_presence.missing_engine(ideogram))
                if installable is None:
                    self.assertIsNone(gap)
                    continue
                self.assertEqual((gap["installable"], gap["build"], gap["minBuild"]), (installable, 1213, 1218))
                self.assertIn("build 1218 or newer, and this one is build 1213", gap["message"])
                self.assertEqual(gap["diskGb"] is not None, installable)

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
                    left = after[key]
                    # A tight build is the pick only beside a build of its model that fits: without that one a model that
                    # fits with ease comes first, and the tight one is named beside it.
                    named = (left["better"] or {}).get("id") if pick["tight"] and not left["tight"] else None
                    self.assertIn(pick["id"], (left["id"], named), (name, key))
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
            with on(OLD_MAC):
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
        sdxl, klein = "stabilityai/stable-diffusion-xl-base-1.0", "black-forest-labs/flux-3-image-klein"
        wan_q8, wan, kandinsky = ("samuelchristlie/Wan2.1-T2V-1.3B-GGUF-q8", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                                  "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers")
        for gb, picture, clip, from_picture in (
            (16, None, None, None), (24, None, None, None), (32, (sdxl, "slow"), None, None),
            (48, (klein, "slow"), (wan_q8, "slow"), None), (64, (klein, ""), (wan, "slow"), None),
            (96, (klein, ""), (kandinsky, "slow"), (kandinsky, "slow")), (128, (klein, ""), (kandinsky, "slow"), (kandinsky, "slow")),
        ):
            pc = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": gb})
            with cannot_install("sdcpp"):
                picks = picks_on(pc, missing=FIXED)
            for job, expected in (("pictures", picture), ("clip-from-words", clip), ("clip-from-picture", from_picture)):
                best = picks[job]["best"]
                self.assertEqual(best and (best["id"], "slow" if best["slow"] else ""), expected, f"PC {gb} GB, {job}")
                self.assertEqual(bool(best and best["slow"]), bool(best and best["tight"]))

    def test_more_memory_never_gives_a_worse_pick(self):
        """Every kind of computer in the sizes that are sold, with and without stable-diffusion.cpp: a computer with at least
        as much of everything gets a model ranked at least as high, or as new where nothing ranked runs. Where nothing ranked
        makes clips, words and a picture go to one model (the box beside them says "to use your pictures, choose ...")."""
        def released(row):
            return min(other["releaseDate"] for other in ROWS.values() if other["repo"] == row["repo"])

        def place(job, pick):  # a higher rank first, then a newer model, then nothing at all
            if pick is None:
                return (2, 0)
            ranks = [index for index, rank in enumerate(ADVICE_JOBS[job]["ranks"]) if pick["id"] in rank["models"]]
            if ranks:
                return (0, ranks[0])
            return (1, -int(released(ROWS[pick["id"]]).replace("-", "")) if pick["id"] in ROWS else 0)

        def mac(gb):
            return {"platform": "darwin", "arch": "arm64", "totalMemoryGb": gb}

        def pc(gb, **card):
            return {"platform": "win32", "arch": "amd64", "totalMemoryGb": gb, **card}

        kinds = {
            "Mac": {(gb, 0): mac(gb) for gb in (8, *MACS)},
            "NVIDIA": {(ram, gb): pc(ram, gpuVramTotalGb=gb) for ram in (16, 32, 64) for gb in (6, *CARDS, 80, 96)},
            "AMD or Intel": {(gb, 0): pc(gb, vulkanGraphics=True) for gb in (8, 16, 24, 32, 48, 64, 96, 128)},
            "no card": {(gb, 0): pc(gb) for gb in (8, 16, 24, 32, 48, 64, 96, 128)},
        }
        for missing in ((), ("sdcpp",)):
            for kind, computers in kinds.items():
                with cannot_install("sdcpp"), mock.patch("backend_service.helpers.hardware_class._is_this_machine", return_value=False):
                    picks = {size: picks_on(hardware_class(facts), missing=missing) for size, facts in computers.items()}
                for size, jobs in picks.items():
                    for job, pick in ((job, both["best"]) for job, both in jobs.items()):
                        for other, less in ((o, p[job]["best"]) for o, p in picks.items() if o != size and all(a <= b for a, b in zip(o, size))):
                            self.assertLessEqual(place(job, pick), place(job, less), (kind, missing, job, other, less, size, pick))
                    words, picture = jobs["clip-from-words"]["best"], jobs["clip-from-picture"]["best"]
                    if picture and place("clip-from-picture", picture)[0] == 1:
                        self.assertEqual(words["id"], picture["id"], (kind, missing, size))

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

    def test_the_picks_follow_what_the_app_can_install_on_every_kind_of_computer(self):
        """Without stable-diffusion.cpp: where the app has a build its models stay the picks and carry the way to
        install it, where it has none they are no picks. The builds and the classes are the real ones."""
        linux = sdcpp_release.Host("linux", "x86_64", glibc=(2, 39), vulkan=True)
        nvidia, other = {"gpuVramTotalGb": 24}, {"vulkanGraphics": True}
        for name, facts, can, cannot in (
            ("Mac", {"platform": "darwin", "arch": "arm64", "totalMemoryGb": 24}, MAC, OLD_MAC),
            ("Windows, NVIDIA", {"platform": "win32", "arch": "amd64", **nvidia}, WINDOWS, replace(WINDOWS, vulkan=False, nvidia=None)),
            ("Windows, AMD or Intel", {"platform": "win32", "arch": "amd64", **other}, OTHER_CARD, replace(OTHER_CARD, machine="arm64")),
            ("Linux, NVIDIA", {"platform": "linux", "arch": "x86_64", **nvidia}, linux, replace(linux, glibc=(2, 35))),
            ("Linux, AMD or Intel", {"platform": "linux", "arch": "x86_64", **other}, linux, replace(linux, vulkan=False)),
        ):
            with self.subTest(name):
                machine = hardware_class({"totalMemoryGb": 64, **facts})
                there = picked(picks_on(machine))
                with on(can):
                    offered = picked(picks_on(machine, missing={"sdcpp"}))
                with on(cannot):
                    left = picked(picks_on(machine, missing={"sdcpp"}))
                self.assertEqual({k: p["id"] for k, p in offered.items()}, {k: p["id"] for k, p in there.items()})
                waits = [p for p in offered.values() if engine_presence.engine_of(ROWS.get(p["id"]) or {}) == "sdcpp"]
                self.assertTrue(waits)
                self.assertEqual([p["engineMissing"]["installable"] for p in waits], [True] * len(waits))
                self.assertTrue(left)
                self.assertEqual([p["id"] for p in left.values() if engine_presence.engine_of(ROWS.get(p["id"]) or {}) == "sdcpp"], [])
                self.assertEqual([p["engineMissing"] for p in left.values() if p["engineMissing"]], [])

    def test_a_computer_without_a_card_gets_picks_that_need_no_install(self):
        linux = sdcpp_release.Host("linux", "x86_64", glibc=(2, 39), vulkan=False)
        for host, facts in ((replace(OTHER_CARD, vulkan=False), {"platform": "win32", "arch": "amd64"}),
                            (linux, {"platform": "linux", "arch": "x86_64"})):
            with self.subTest(facts["platform"]), on(host):
                machine = hardware_class({"totalMemoryGb": 64, **facts})
                self.assertEqual((machine.label, sdcpp_release.choose(host)[0]), ("CPU only, 64 GB RAM", None))
                picks = picked(picks_on(machine, missing={"sdcpp"}))
                self.assertTrue(picks)
                self.assertEqual([p["id"] for p in picks.values() if p["engineMissing"] or engine_presence.engine_of(ROWS.get(p["id"]) or {}) == "sdcpp"], [])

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

        mac = MACHINES["Mac 96 GB"]
        with absent(*missing), mock.patch.object(engine_presence, "_outdated", return_value=None), \
                mock.patch("backend_service.helpers.images._image_variant_available_locally", return_value=False), \
                mock.patch("backend_service.helpers.images.is_apple_silicon", return_value=True), \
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


class VulkanTests(unittest.TestCase):
    """D0297: the ready-made build of a PC with an AMD or Intel card, and of every Linux PC, runs on Vulkan. What was
    timed and measured on an NVIDIA card with CUDA does not hold there."""

    TURBO = "unsloth/Qwen-Image-2.1-Turbo-GGUF-q4km"
    FIGURES = ("estimatedGenerationSeconds", "estimatedGenerationSecondsCuda", "runtimeFootprintCudaGb", "runtimeFootprintGb",
               "footprintBasis", "footprintMeasuredOn", "fit", "recommendedSettings")

    def rows(self, machine, host, program=None):
        """Both catalogues on that computer. ``program`` is the device of an ``sd`` that is there; none by default."""
        from backend_service.helpers.images import _image_model_payloads
        from backend_service.helpers.video import _video_model_payloads

        found = ("own", Path("sd")) if program else None
        with on(host), mock.patch.object(sdcpp_release, "resolve", return_value=found), \
                mock.patch("backend_service.sdcpp_video_runtime.sd_binary_device", return_value=program), \
                mock.patch("backend_service.helpers.images.is_apple_silicon", return_value=machine.kind == "apple"), \
                mock.patch("backend_service.helpers.video.is_apple_silicon", return_value=machine.kind == "apple"):
            families = _image_model_payloads([], machine, live=False) + _video_model_payloads([], machine, live=False)
        return {v["id"]: v for f in families for v in f["variants"]}

    def test_the_device_is_that_of_the_program_in_use_else_of_the_build_the_app_would_install(self):
        for host, device in ((MAC, "mps"), (WINDOWS, "cuda"), (OTHER_CARD, "vulkan"), (OLD_MAC, None)):
            with self.subTest(host=host), on(host), mock.patch.object(sdcpp_release, "resolve", return_value=None):
                self.assertEqual(engine_presence.sdcpp_device(), device)
        with on(OTHER_CARD), mock.patch.object(sdcpp_release, "resolve", return_value=("own", Path("sd"))), \
                mock.patch("backend_service.sdcpp_video_runtime.sd_binary_device", return_value="cpu"):
            self.assertEqual(engine_presence.sdcpp_device(), "cpu")

    def test_no_figure_of_an_nvidia_card_is_shown_for_a_vulkan_build(self):
        linux = sdcpp_release.Host("linux", "x86_64", glibc=(2, 39), vulkan=True)
        pc = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64, "vulkanGraphics": True})
        for machine, host in ((pc, OTHER_CARD), (MACHINES["NVIDIA 24 GB"], linux)):
            for program in (None, "vulkan"):  # before and after the install
                with self.subTest(machine=machine.label, program=program):
                    rows = self.rows(machine, host, program)
                    sd = [row for row in rows.values() if engine_presence.engine_of(row) == "sdcpp"]
                    self.assertGreaterEqual(len(sd), 6)
                    for row in sd:
                        self.assertEqual(row["engineDevice"], "vulkan", row["id"])
                        self.assertIsNone(row.get("estimatedGenerationSeconds"), row["id"])
                        self.assertIsNone(row.get("estimatedGenerationSecondsCuda"), row["id"])
                        self.assertEqual((row["fit"]["basis"], row.get("footprintMeasuredOn")), ("estimated", None), row["id"])
                        settings = (row["recommendedSettings"] or {}).get("settings") or {}
                        self.assertNotEqual(settings.get("width"), 512, row["id"])
                        self.assertNotIn("CPU only", str(row["recommendedSettings"]))
                    # The card's peak is still the best guess: 1.3 times the download would say 5.5 GB for it.
                    self.assertEqual((rows[self.TURBO]["runtimeFootprintGb"], rows[self.TURBO].get("runtimeFootprintCudaGb")), (14.5, None))
                    self.assertEqual(rows[self.TURBO]["fit"]["needGb"], 14.5)

    def test_every_model_says_what_it_takes_whole(self):
        """A Mac, a PC without an NVIDIA card and a Vulkan build have only the figure for the whole model to go by; without
        one they would fall back to a guess from the download's size."""
        sd = [row for row in ROWS.values() if engine_presence.engine_of(row) == "sdcpp"]
        self.assertGreaterEqual(len(sd), 9)
        for row in sd:
            whole, card = row.get("runtimeFootprintGb"), row.get("runtimeFootprintCudaGb")
            self.assertTrue(whole, f"{row['id']} has no runtimeFootprintGb (on a card: {card} GB)")
            self.assertGreaterEqual(whole, card or 0, row["id"])

    def test_a_vulkan_computer_is_never_judged_by_a_cards_figure(self):
        """A figure measured on a card holds for its CUDA build alone (Ideogram: 10.5 GB there, 12 for the whole model)."""
        from backend_service.helpers.fit import media_need_gb

        linux = sdcpp_release.Host("linux", "x86_64", glibc=(2, 39), vulkan=True)
        pc = {"platform": "win32", "arch": "amd64", "vulkanGraphics": True}
        checked = set()
        # The film and the agent ask with the catalogue's own row, card's figure and all, the hidden rows included.
        for row in ROWS.values():
            if engine_presence.engine_of(row) == "sdcpp":
                self.assertEqual(media_need_gb(row, hardware_class({**pc, "totalMemoryGb": 64})), row["runtimeFootprintGb"], row["id"])
        for machine, host in ((hardware_class({**pc, "totalMemoryGb": 32}), OTHER_CARD), (hardware_class({**pc, "totalMemoryGb": 64}), OTHER_CARD),
                              (MACHINES["NVIDIA 12 GB"], linux), (MACHINES["NVIDIA 24 GB"], linux)):
            for program in (None, "vulkan"):  # before and after the install
                for row in self.rows(machine, host, program).values():
                    if engine_presence.engine_of(row) == "sdcpp":
                        with self.subTest(machine=machine.label, program=program, row=row["id"]):
                            self.assertEqual(row["fit"]["needGb"], ROWS[row["id"]]["runtimeFootprintGb"])
                            checked.add(bool(ROWS[row["id"]].get("runtimeFootprintCudaGb")))
        self.assertEqual(checked, {True, False})  # some row has a card's figure of its own, or this test proves nothing

    def test_other_engines_and_other_computers_keep_their_figures(self):
        pc = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64})
        vulkan, cpu = self.rows(pc, OTHER_CARD, "vulkan"), self.rows(pc, OTHER_CARD, "cpu")
        for ident, row in vulkan.items():
            if engine_presence.engine_of(row) != "sdcpp":
                self.assertEqual({k: row.get(k) for k in self.FIGURES}, {k: cpu[ident].get(k) for k in self.FIGURES}, ident)
                self.assertNotIn("engineDevice", row)
        self.assertEqual(cpu[self.TURBO]["recommendedSettings"]["settings"]["width"], 512)
        card = self.rows(MACHINES["NVIDIA 24 GB"], WINDOWS)
        self.assertEqual((card[self.TURBO]["estimatedGenerationSeconds"], card[self.TURBO]["runtimeFootprintGb"]), (7.5, 14.5))
        self.assertEqual(card[self.TURBO]["fit"]["basis"], "measured")
        self.assertEqual(card["leejet/Qwen-Image-2.1-GGUF-q4k"]["estimatedGenerationSeconds"], 21.0)

    def test_a_film_and_the_agent_get_no_time_of_an_nvidia_card_either(self):
        """They work from the catalogue's own row, not from the payload."""
        from backend_service.helpers.time_estimate import variant_seconds

        card = mock.patch("backend_service.helpers.hardware_class.host_hardware_class",
                          return_value=MACHINES["NVIDIA 24 GB"])  # without one no time is shown at all
        with mock.patch.object(sdcpp_release, "resolve", return_value=None), card:
            for host, known in ((WINDOWS, True), (OTHER_CARD, False)):
                with self.subTest(host=host), on(host):
                    self.assertEqual(variant_seconds(ROWS[self.TURBO], "image", 1024, 1024) is not None, known)
                    self.assertIsNotNone(variant_seconds(ROWS["black-forest-labs/FLUX.1-dev"], "image", 1024, 1024))
        from backend_service.helpers.fit import variant_fit

        pc = hardware_class({"platform": "win32", "arch": "amd64", "totalMemoryGb": 64, "vulkanGraphics": True})
        self.assertEqual(variant_fit(dict(ROWS[self.TURBO]), "image", pc)["needGb"], 14.5)  # as the Studio says

    def test_that_pc_is_not_called_cpu_only(self):
        facts = {"platform": "win32", "arch": "amd64", "totalMemoryGb": 32}
        plain, graphics = hardware_class(facts), hardware_class({**facts, "vulkanGraphics": True})
        self.assertEqual((plain.label, graphics.label), ("CPU only, 32 GB RAM", "Vulkan graphics, 32 GB RAM"))
        self.assertEqual((graphics.kind, graphics.bucket, graphics.usable_gb), (plain.kind, plain.bucket, plain.usable_gb))
        # The memory rule reads that label (``fit._without_card``): the card's memory is not known, so 60 % of the RAM
        # stays the limit for pictures and clips, where the processor alone may take more (D0305).
        from backend_service.helpers.fit import media_usable_gb, variant_fit

        self.assertEqual((media_usable_gb(plain), media_usable_gb(graphics)), (24.0, 19.2))
        between = {"id": "x", "runtimeFootprintCpuGb": 22.0}
        fits = [variant_fit(between, "image", pc) for pc in (plain, graphics)]
        self.assertEqual([fit["status"] for fit in fits], ["tight", "wont-fit"])
        self.assertEqual([fit.get("onProcessor") for fit in fits], [True, None])  # "Slow without a graphics card" is not said there
        from backend_service.helpers import hardware_class as module

        for system, vram, loader, expected in (("win32", None, True, True), ("linux", None, True, True), ("linux", None, False, False),
                                               ("win32", 24.0, True, False), ("darwin", None, True, False)):
            with self.subTest(system=system, vram=vram, loader=loader), mock.patch.object(module.sys, "platform", system), \
                    mock.patch.object(sdcpp_release, "has_vulkan", return_value=loader):
                self.assertIs(module.vulkan_graphics(vram), expected)


class FilmTimeTests(StoreCase):
    def test_the_film_price_has_no_time_for_a_vulkan_build(self):
        from backend_service.storyboard.estimate import estimate

        project = self.new(shots=2)
        mac_time = ROWS[VulkanTests.TURBO]  # its only time was taken on a computer without a card
        card_time = {**mac_time, "estimatedGenerationSecondsCuda": 20.0}
        with mock.patch.object(sdcpp_release, "resolve", return_value=None):
            for host, row, known in ((WINDOWS, card_time, True), (WINDOWS, mac_time, False), (OTHER_CARD, card_time, False)):
                with self.subTest(host=host, row=row is card_time), on(host):
                    told = estimate(project, self.folder(project), what="still", image_variant=row, video_variant=None, missing=[],
                                    hardware=MACHINES["NVIDIA 24 GB"])
                    self.assertEqual((told["stills"], told["seconds"] is not None), (2, known))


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

        inside: list[str] = []  # a row that waits for a licence asks once more, for what the computer itself says

        def counted(variant, kind, *args, **kwargs):
            checks[variant["id"]] += not inside
            inside.append(variant["id"])
            try:
                return fit_of(variant, kind, *args, **kwargs)
            finally:
                inside.pop()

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

        for card, kind, catalogue, name in ((6, "image", IMAGE_MODEL_FAMILIES, "FLUX 3 Image Klein · sd.cpp Q4_K"), (8, "image", IMAGE_MODEL_FAMILIES, "FLUX 3 Image Klein · sd.cpp Q4_K"),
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
                             ("mlx-video", "importlib.util.find_spec"),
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
