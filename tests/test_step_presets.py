"""Each model runs at its authors' steps and guidance unless the user sets others (M4, M5; D0298).

One module answers it (``helpers/step_presets.py``) for the generate routes, the Studios' quality presets, the draft
clips of a film and the tiers in Chat. Nothing here loads a model: the engines are stand-ins that record what they are
asked to run.
"""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend_service import app as app_module
from backend_service import media_artifacts
from backend_service.catalog import IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES
from backend_service.models import ImageGenerationRequest, VideoGenerationRequest
from tests.storyboard_fixtures import on_a_mac

IMAGES = [v for f in IMAGE_MODEL_FAMILIES for v in f["variants"]]
VIDEOS = [v for f in VIDEO_MODEL_FAMILIES for v in f["variants"]]
KLEIN = "leejet/flux-3-image-klein-GGUF-q8"
SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
WAN22 = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
LTX_DISTILLED = "OzzyGT/LTX-2.3-Distilled-bnb-nf4"


def row(rows, variant_id):
    return next(v for v in rows if v["id"] == variant_id)


def run_image(variant, **fields):
    """(what the engine was asked for, what the gallery was given) for one request."""
    seen, saved = [], []
    picture = SimpleNamespace(seed=1, bytes=b"x", mimeType="image/png", extension="png", durationSeconds=1.0,
                              runtimeLabel="test", runtimeNote=None, timings={})
    manager = SimpleNamespace(generate=lambda config: (seen.append(config), ([picture], {}))[1])
    body = ImageGenerationRequest(modelId=variant["id"], prompt="a pier", **fields)
    with mock.patch.object(media_artifacts, "_require_engine"), \
            mock.patch.object(app_module, "_save_image_artifact", side_effect=lambda a: (saved.append(a), a)[1]):
        app_module._generate_image_artifacts(body, variant, manager)
    return seen[0], saved[0]


def run_video(variant, **fields):
    seen, saved = [], []

    def generate(config):
        seen.append(config)
        clip = SimpleNamespace(seed=1, bytes=b"x", mimeType="video/mp4", extension="mp4", durationSeconds=1.0,
                               runtimeLabel="test", runtimeNote=None, timings={}, frameCount=config.numFrames,
                               fps=config.fps, width=config.width, height=config.height, effectiveSteps=None,
                               effectiveGuidance=None)
        return clip, {}

    body = VideoGenerationRequest(modelId=variant["id"], prompt="a pier", **fields)
    with mock.patch.object(media_artifacts, "_require_engine"), \
            mock.patch.object(app_module, "_save_video_artifact", side_effect=lambda a: (saved.append(a), a)[1]):
        app_module._generate_video_artifact(body, variant, SimpleNamespace(generate=generate))
    return seen[0], saved[0]


class CatalogueTests(unittest.TestCase):
    def test_every_row_names_steps_and_guidance_a_request_may_carry(self) -> None:
        for variant in [*IMAGES, *VIDEOS]:
            with self.subTest(variant=variant["id"]):
                self.assertIn(variant.get("defaultSteps"), range(1, 101))
                self.assertGreaterEqual(variant.get("cfgOverride") or 0, 1.0)  # the request's own lower limit

    def test_the_time_a_row_gives_is_for_its_own_steps(self) -> None:
        for variant in [*IMAGES, *VIDEOS]:
            reference = variant.get("estimateRef")
            if reference and not reference.get("ignoresSteps"):
                with self.subTest(variant=variant["id"]):
                    self.assertEqual(reference["steps"], variant["defaultSteps"])

    def test_values_from_the_model_cards(self) -> None:
        for variant_id, steps, guidance in (
            ("black-forest-labs/FLUX.1-schnell", 4, 1.0), ("black-forest-labs/FLUX.1-dev", 50, 3.5),
            ("stabilityai/stable-diffusion-3.5-medium", 40, 4.5), ("stabilityai/stable-diffusion-3.5-large-turbo", 4, 1.0),
            ("lightx2v/Qwen-Image-Lightning", 8, 1.0), ("Tongyi-MAI/Z-Image-Turbo", 9, 1.0),
            ("black-forest-labs/FLUX.2-klein-4B", 4, 1.0), (KLEIN, 8, 1.0), ("leejet/flux-3-image-klein-GGUF-q4k", 8, 1.0),
            ("Wan-AI/Wan2.1-T2V-14B-Diffusers", 50, 5.0), (WAN22, 50, 5.0), ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", 40, 4.0),
            ("THUDM/CogVideoX-5b", 50, 6.0), (LTX_DISTILLED, 8, 1.0),
        ):
            with self.subTest(variant=variant_id):
                variant = row([*IMAGES, *VIDEOS], variant_id)
                self.assertEqual((variant["defaultSteps"], variant["cfgOverride"]), (steps, guidance))


class GuidanceOffTests(unittest.TestCase):
    """Guidance 1 is the app's "off" (the request's lower limit; the Studios hide the control at 1). Each pipeline has a
    switch of its own: most turn guidance on above 1, Z-Image and Krea 2 above 0, where a 1 would run a second pass a
    step that the distilled model was never trained for. The rule is read from diffusers, not repeated here."""

    # Every diffusers row at guidance 1: part of its repo -> the pipeline class that runs it. Not listed because they
    # have no such switch: FLUX.3 (takes no guidance at all) and LTX-2 (its sound has a guidance of its own).
    PIPELINES = {
        "FLUX.1-schnell": "FluxPipeline", "stable-diffusion-3.5": "StableDiffusion3Pipeline",
        "Qwen-Image-Lightning": "QwenImagePipeline", "Qwen/Qwen-Image-2.1": "QwenImage21Pipeline",
        "Z-Image": "ZImagePipeline", "FLUX.2-klein": "Flux2KleinPipeline", "causvid": "WanPipeline",
        "Kandinsky-6.0": "Kandinsky6TI2VAPipeline",
    }
    NO_SWITCH = ("flux-3-image-klein", "LTX-2")

    @staticmethod
    def _pipeline_class(name):
        try:
            import diffusers

            cls = getattr(diffusers, name)
            return None if hasattr(cls, "_backends") else cls  # without transformers diffusers has only a stand-in for it
        except (ImportError, AttributeError, RuntimeError):
            return None

    def _guided(self, cls, kwargs) -> bool:
        """Whether this pipeline would run its guidance pass, by its own rule."""
        rule = getattr(cls, "do_classifier_free_guidance", None)
        if rule is None:  # FLUX.1 and Qwen-Image decide in the call: "true_cfg_scale > 1 and a negative prompt"
            self.assertIn("true_cfg_scale > 1", inspect.getsource(cls.__call__))
            return kwargs.get("true_cfg_scale", 1.0) > 1
        return bool(rule.fget(SimpleNamespace(
            _guidance_scale=kwargs["guidance_scale"], _guidance_scale_2=None, config=SimpleNamespace(is_distilled=True))))

    def test_guidance_1_is_off_in_every_pipeline_that_runs_such_a_row(self) -> None:
        from backend_service.image_runtime.pipeline_helpers import build_pipeline_kwargs
        from backend_service.image_runtime.types import ImageGenerationConfig

        checked = 0
        for variant in [*IMAGES, *VIDEOS]:
            if variant.get("engine") or "diffus" not in variant["runtime"].lower() or variant["cfgOverride"] != 1.0:
                continue
            with self.subTest(variant=variant["id"]):
                if any(part in variant["id"] for part in self.NO_SWITCH):
                    continue
                name = next(cls for part, cls in self.PIPELINES.items() if part in variant["id"])
                cls = self._pipeline_class(name)
                if cls is None:
                    continue  # diffusers is not installed here, or is older than this pipeline
                kwargs = {"guidance_scale": 1.0}
                if variant in IMAGES:
                    config = ImageGenerationConfig(
                        modelId=variant["id"], modelName=variant["name"], repo=variant["repo"], prompt="a pier",
                        negativePrompt="", width=1024, height=1024, steps=4, guidance=1.0, batchSize=1, seed=1)
                    kwargs = build_pipeline_kwargs(config, None, cls.__new__(cls))
                self.assertFalse(self._guided(cls, kwargs), f"{name} would run guidance at {kwargs}")
                checked += 1
        if self._pipeline_class("ZImagePipeline") is None:
            self.skipTest("diffusers is not installed")
        self.assertGreater(checked, 5)

    def test_every_pipeline_that_switches_above_zero_is_known(self) -> None:
        """A diffusers upgrade that brings another pipeline with this rule fails here, not in someone's picture."""
        import importlib.util
        import re

        from backend_service.image_runtime.pipeline_helpers import guidance_for_pipeline

        spec = importlib.util.find_spec("diffusers")
        if spec is None:
            self.skipTest("diffusers is not installed")
        found = set()
        for path in (Path(spec.origin).parent / "pipelines").rglob("pipeline_*.py"):
            text = path.read_text(encoding="utf-8")
            if re.search(r"return self\._guidance_scale > 0(?:\.0)?\s*$", text, re.MULTILINE):
                found.update(re.findall(r"^class (\w+Pipeline)\(", text, re.MULTILINE))
        self.assertIn("ZImagePipeline", found)
        for name in sorted(found):
            with self.subTest(pipeline=name):
                pipeline = type(name, (), {})()
                self.assertEqual(guidance_for_pipeline(pipeline, 1.0), 0.0)
                self.assertEqual(guidance_for_pipeline(pipeline, 3.5), 3.5)  # asked for: left alone
        self.assertEqual(guidance_for_pipeline(type("FluxPipeline", (), {})(), 1.0), 1.0)


class PayloadTests(unittest.TestCase):
    def test_a_row_that_sets_its_own_steps_offers_no_guidance(self) -> None:
        from backend_service.helpers.images import _image_variant_inputs

        fixed = [v for v in IMAGES if v.get("fixedSteps")]
        self.assertTrue(fixed)
        for variant in fixed:
            self.assertFalse(_image_variant_inputs(variant)["acceptsGuidance"], variant["id"])


class PresetTests(unittest.TestCase):
    def test_presets_scale_from_the_row(self) -> None:
        from backend_service.helpers.step_presets import step_presets

        self.assertEqual(step_presets({"defaultSteps": 50}), {"fast": 25, "balanced": 50, "quality": 75})
        self.assertEqual(step_presets({"defaultSteps": 4}), {"fast": 4, "balanced": 4, "quality": 4})  # distilled
        self.assertEqual(step_presets({"defaultSteps": 8, "authorSteps": 16}), {"fast": 8, "balanced": 8, "quality": 16})
        self.assertEqual(step_presets({"defaultSteps": 50, "fastSteps": 20})["fast"], 20)
        self.assertEqual(step_presets({"defaultSteps": 80})["quality"], 100)  # the request's own upper limit
        self.assertIsNone(step_presets({"id": "a repo of the user's own"}))

    def test_every_payload_row_carries_them(self) -> None:
        from backend_service.helpers.images import _image_model_payloads
        from backend_service.helpers.video import _video_model_payloads

        with mock.patch("backend_service.helpers.video._image_repo_live_metadata", return_value={}):
            families = [*_image_model_payloads([], live=False), *_video_model_payloads([])]
        for variant in (v for f in families for v in f["variants"]):
            with self.subTest(variant=variant["id"]):
                presets = variant["stepPresets"]
                self.assertEqual(presets["balanced"], variant["defaultSteps"])
                self.assertLessEqual(presets["fast"], presets["balanced"])
                self.assertGreaterEqual(presets["quality"], max(presets["balanced"], variant.get("authorSteps") or 0))

    def test_the_recommended_settings_never_disagree_with_the_row(self) -> None:
        from backend_service.helpers.hardware_class import HardwareClass
        from backend_service.helpers.recommendations import recommended_settings

        machines = (HardwareClass("apple", "apple-64", "Mac", 64.0, 51.8), HardwareClass("cuda", "cuda-16", "PC", 32.0, 16.0))
        for kind, rows in (("image", IMAGES), ("video", VIDEOS)):
            for variant in rows:
                for machine in machines:
                    settings = (recommended_settings(variant, kind, machine, chip="") or {}).get("settings", {})
                    with self.subTest(variant=variant["id"], machine=machine.bucket):
                        if "sampler" not in settings:  # Align Your Steps carries a schedule of its own
                            self.assertEqual(settings.get("steps", variant["defaultSteps"]), variant["defaultSteps"])
                        self.assertEqual(settings.get("guidance", variant["cfgOverride"]), variant["cfgOverride"])


class RunTests(unittest.TestCase):
    """What the engine is asked to run, and what the gallery then says it ran."""

    def _both(self, kind, variant, **fields):
        config, artifact = (run_image if kind == "image" else run_video)(variant, **fields)
        self.assertEqual((config.steps, config.guidance), (artifact["steps"], artifact["guidance"]))
        return config.steps, config.guidance

    def test_a_request_that_names_neither_runs_the_row(self) -> None:
        for kind, rows in (("image", IMAGES), ("video", VIDEOS)):
            for variant in rows:
                with self.subTest(variant=variant["id"]):
                    self.assertEqual(self._both(kind, variant), (variant["defaultSteps"], variant["cfgOverride"]))

    def test_a_request_that_names_the_old_defaults_runs_them(self) -> None:
        """24 steps, or guidance 5.5, or 50 and 3 for a clip, were taken as "nobody chose this" and swapped."""
        self.assertEqual(self._both("image", row(IMAGES, "black-forest-labs/FLUX.1-dev"), steps=24, guidance=5.5), (24, 5.5))
        self.assertEqual(self._both("video", row(VIDEOS, "Wan-AI/Wan2.2-T2V-A14B-Diffusers"), steps=50, guidance=3.0), (50, 3.0))

    def test_a_model_that_ignores_a_setting_says_what_it_ran(self) -> None:
        self.assertEqual(self._both("image", row(IMAGES, KLEIN), steps=16, guidance=6.0), (16, 6.0))
        self.assertEqual(self._both("image", row(IMAGES, "black-forest-labs/FLUX.2-klein-4B"), steps=6, guidance=6.0), (6, 1.0))
        self.assertEqual(self._both("image", row(IMAGES, "speridlabs/iris-3b-mflux"), steps=30, guidance=6.0), (4, 1.0))
        self.assertEqual(self._both("video", row(VIDEOS, LTX_DISTILLED), steps=30, guidance=5.0), (8, 1.0))

    def test_an_align_your_steps_sampler_counts_its_own_ten(self) -> None:
        self.assertEqual(self._both("image", row(IMAGES, SDXL), sampler="ays_dpmpp_2m_sdxl", steps=40)[0], 10)
        self.assertEqual(self._both("image", row(IMAGES, "black-forest-labs/FLUX.1-dev"), sampler="ays_dpmpp_2m_sdxl")[0], 50)

    def test_the_makers_count_is_never_called_too_many(self) -> None:
        _, artifact = run_image(row(IMAGES, KLEIN), steps=16)
        self.assertNotIn("steps", artifact["runtimeNote"] or "")


class FilmTests(unittest.TestCase):
    """What a film's pictures and clips are asked to run, in the draft pass and at full size."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.still = self.folder / "still.png"
        self.still.write_bytes(b"x")

    def _made(self, half, variant, draft, says=True, still=None, **shot_fields):
        """(the request's own steps or None, the steps the take records) for one shot. ``says`` False: an engine whose
        result names no step count."""
        from backend_service.storyboard import batch, generators
        from backend_service.storyboard.models import Project, Shot

        shot = Shot(**{"id": "s1", "seconds": 3, "stillPrompt": "a harbour", "motionPrompt": "waves", "startFrom": "text",
                       **shot_fields})
        project = Project(id="0123456789abcdef", name="Film", shots=[shot])
        seen = []

        def ran(kind):
            def locked(_request, body):
                seen.append(body)
                rows = IMAGES if kind == "image" else VIDEOS
                art = {"steps": (body.steps if "steps" in body.model_fields_set else row(rows, body.modelId)["defaultSteps"]),
                       "imagePath": "a.png", "videoPath": "a.mp4", "numFrames": 73, "fps": 24}
                if not says:
                    del art["steps"]
                return {"artifacts": [art], "artifact": art}
            return locked

        running = SimpleNamespace(_pass=lambda shot_id: "draft" if draft else "final")
        with mock.patch.dict(batch.BATCHES, {"b1": running}), \
                mock.patch.object(generators, "_variant", return_value=variant), \
                mock.patch("backend_service.routes.images._generate_image_locked", side_effect=ran("image")), \
                mock.patch("backend_service.routes.video._generate_video_locked", side_effect=ran("video")):
            wiring = generators.studio_generators(SimpleNamespace(), "b1", self.folder)
            _, info = wiring["make_still"](shot, project) if half == "still" else wiring["make_clip"](shot, project, still)
        asked = seen[0].steps if "steps" in seen[0].model_fields_set else None
        self.assertNotIn("steps" if half == "clip" else "clipSteps", info["settings"])  # a bare "steps" is the still's
        return asked, info["settings"][f"{half}Steps"]

    def test_a_draft_clip_is_quick_and_a_full_size_clip_runs_the_row(self) -> None:
        wan = row(VIDEOS, WAN22)
        self.assertEqual(self._made("clip", wan, draft=True), (20, 20))
        self.assertEqual(self._made("clip", wan, draft=False), (None, 50))

    def test_a_picture_runs_the_row_in_both_passes(self) -> None:
        dev = row(IMAGES, "black-forest-labs/FLUX.1-dev")
        self.assertEqual(self._made("still", dev, draft=True), (None, 50))
        self.assertEqual(self._made("still", dev, draft=False), (None, 50))

    def test_a_lip_sync_clip_records_its_own_count_in_a_draft_too(self) -> None:
        (self.folder / "media").mkdir()
        (self.folder / "media" / "vocal.wav").write_bytes(b"x")
        made = self._made("clip", row(VIDEOS, LTX_DISTILLED), draft=True, still=self.still, startFrom="generate", vocalClip="media/vocal.wav")
        self.assertEqual(made, (None, 8))

    def test_an_engine_that_names_no_count_records_none(self) -> None:
        self.assertEqual(self._made("still", row(IMAGES, "black-forest-labs/FLUX.1-dev"), draft=False, says=False), (None, None))
        self.assertEqual(self._made("clip", row(VIDEOS, WAN22), draft=False, says=False), (None, None))

    def test_a_take_made_before_the_change_stays_fresh(self) -> None:
        """A take that ran 20 steps, or an older one that recorded none, is not out of date because a row now runs 50."""
        from backend_service.storyboard import deps
        from backend_service.storyboard.models import Project, Shot, Take

        for settings in ({"clipModel": "Wan 2.2", "stillSteps": 8, "clipSteps": 20}, {"clipModel": "Wan 2.2", "steps": 20},
                         {"clipModel": "Wan 2.2"}):
            shot = Shot(id="s1", seconds=3, stillPrompt="a harbour", motionPrompt="waves")
            project = Project(id="0123456789abcdef", name="Film", shots=[shot])
            basis = deps.fingerprint(project, shot)
            shot.takes = [Take(id="t1", clip="media/s1/t1/clip.mp4", settings=settings, basis=basis)]
            shot.activeTake = "t1"
            self.assertEqual(deps.fingerprint(project, shot), basis)
            shot.takes[0].settings.update(steps=50, stillSteps=50, clipSteps=50)
            self.assertEqual(deps.fingerprint(project, shot), basis)


class ChatTierTests(unittest.TestCase):
    def _apply(self, tier, name, variant, **args):
        from backend_service.tools.studio_tiers import apply_tier

        return apply_tier(tier, name, {"prompt": "x", **args}, variant)

    def test_a_draft_clip_takes_the_fast_count_and_says_so(self) -> None:
        wan = row(VIDEOS, WAN22)
        args, notes = self._apply("draft", "generate_video", wan)
        self.assertEqual(args["steps"], 20)
        self.assertTrue(any("20 steps" in n for n in notes), notes)
        args, notes = self._apply("draft", "generate_video", wan, steps=40)
        self.assertEqual(args["steps"], 20)
        self.assertTrue(any("steps 40 brought to 20" in n for n in notes), notes)
        self.assertEqual(self._apply("draft", "generate_video", wan, steps=10)[0]["steps"], 10)

    def test_equal_counts_and_pictures_get_no_step_note(self) -> None:
        for name, variant in (("generate_video", row(VIDEOS, LTX_DISTILLED)), ("generate_image", row(IMAGES, "black-forest-labs/FLUX.1-dev"))):
            for tier in ("draft", "standard", "final"):
                with self.subTest(name=name, tier=tier):
                    args, notes = self._apply(tier, name, variant)
                    self.assertNotIn("steps", args)
                    self.assertFalse([n for n in notes if "steps" in n])

    def test_final_is_never_held_below_the_authors_count(self) -> None:
        klein = row(IMAGES, KLEIN)
        self.assertEqual(self._apply("final", "generate_image", klein, steps=16)[0]["steps"], 16)
        self.assertEqual(self._apply("final", "generate_image", klein)[0]["steps"], 16)
        self.assertEqual(self._apply("standard", "generate_image", klein, steps=16)[0]["steps"], 8)

    def test_the_card_prices_the_count_that_runs(self) -> None:
        on_a_mac(self)
        from backend_service.helpers.time_estimate import variant_seconds
        from backend_service.tools import studio_gate

        wan = row(VIDEOS, WAN22)
        with mock.patch("backend_service.tools.studio_tiers.variant_for", return_value=wan):
            options = studio_gate._tier_options("generate_video", "video", WAN22, {"prompt": "x", "frames": 121}, object())
        draft = self._apply("draft", "generate_video", wan, frames=121)[0]
        self.assertEqual(options["draft"]["estimatedSeconds"],
                         round(variant_seconds(wan, "video", draft["width"], draft["height"], 121, 20)))
        item = {}
        studio_gate._price_settings(item, "video", WAN22, draft)
        self.assertEqual(item["steps"], 20)
        item = {}
        studio_gate._price_settings(item, "image", "speridlabs/iris-3b-mflux", {"prompt": "x", "steps": 30})
        self.assertEqual(item["steps"], 4)  # its engine runs four whatever is asked


if __name__ == "__main__":
    unittest.main()
