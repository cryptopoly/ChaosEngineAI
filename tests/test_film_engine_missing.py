"""M1: a film whose model is on the disk but whose engine is not says so on every screen, in the words of the one engine
check (``mcp_bridge.models.waiting_model``), and never that no model is installed. Nothing here loads a model."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from backend_service.helpers import engine_presence
from backend_service.mcp_bridge import models as bridge_models
from backend_service.storyboard import failure
from backend_service.storyboard.models import BatchResult
from tests.test_clip_runtime_status import on_computer
from tests.test_storyboard_routes import StoryboardRouteCase

_ON_DISK = {"availableLocally": True, "fit": {"status": "fits"}}
IMAGE = {**_ON_DISK, "id": "leejet/Qwen-Image-2.1-GGUF-q4k", "name": "Qwen-Image-2.1", "engine": "sdcpp",
         "repo": "Qwen/Qwen-Image-2.1", "taskSupport": ["txt2img"]}
VIDEO = {**_ON_DISK, "id": "dgrauet/ltx-2.5-mlx-q4", "name": "LTX-2.5", "repo": "dgrauet/ltx-2.5-mlx-q4",
         "runtime": "ltx-2-mlx (MLX native)", "taskSupport": ["txt2video"]}


class FilmWithoutItsEngineTests(StoryboardRouteCase):
    def setUp(self):
        super().setUp()
        rows = {"image": [IMAGE], "video": [VIDEO]}
        for patch in (
            mock.patch.object(bridge_models, "_families", side_effect=lambda _s, kind: [{"name": "F", "variants": rows.get(kind, [])}]),
            mock.patch.object(engine_presence, "installed", side_effect=lambda name: name not in self.absent),
            mock.patch.object(engine_presence, "_outdated", return_value=None),  # this computer's own sd may be an old one
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.absent = {"sdcpp", "ltx2-mlx"}

    def named(self, pid, data):
        """The film with both models chosen, not left on Automatic."""
        return self.op(pid, data["project"]["revision"], "edit_project",
                       {"defaults": {"imageModel": IMAGE["id"], "videoModel": VIDEO["id"]}})

    def test_the_ready_check_names_the_model_and_its_engine(self):
        pid, data = self.create()
        for chosen in (False, True):
            if chosen:
                self.named(pid, data)
            ready = self.get(f"/projects/{pid}/lead/ready")
            lines = {line["id"]: line for line in ready["lines"]}
            for line_id, row, engine in (("pictures", IMAGE, "stable-diffusion.cpp"), ("clips", VIDEO, "LTX-2.3 MLX")):
                line = lines[line_id]
                self.assertEqual((line["level"], line["code"], line["model"], line["modelId"]),
                                 ("stop", "engine-missing", row["name"], row["id"]))
                self.assertEqual(line["waiting"]["engineMissing"]["name"], engine)
            self.assertFalse(ready["canStart"])

    def test_with_no_model_on_the_disk_it_still_says_none_is_installed(self):
        pid, _data = self.create()
        with mock.patch.object(bridge_models, "_families", return_value=[]):
            lines = {line["id"]: line for line in self.get(f"/projects/{pid}/lead/ready")["lines"]}
            estimate = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        self.assertEqual((lines["pictures"]["code"], lines["clips"]["code"]), ("missing", "missing"))
        self.assertEqual(estimate["waiting"], {})

    def test_the_estimates_say_what_the_model_waits_for(self):
        pid, data = self.create()
        out = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        self.assertEqual({kind: (w["name"], w["engineMissing"]["engine"]) for kind, w in out["waiting"].items()},
                         {"image": ("Qwen-Image-2.1", "sdcpp"), "video": ("LTX-2.5", "ltx2-mlx")})
        self.assertFalse(any("is installed" in line for line in out["missing"]), out["missing"])
        style = self.op(pid, data["project"]["revision"], "add_reference", {"kind": "style", "description": "puppets"})
        ref = style["project"]["references"]["styles"][0]["id"]
        price = self.get(f"/projects/{pid}/candidates/estimate", refId=ref, count=4)
        self.assertEqual((price["waiting"]["name"], price["waiting"]["engineMissing"]["engine"]), ("Qwen-Image-2.1", "sdcpp"))
        self.assertIn("It needs the stable-diffusion.cpp engine", price["missing"][0])
        self.assertNotIn("No image model is installed", price["missing"][0])
        self.absent = set()
        self.assertEqual(self.post(f"/projects/{pid}/estimate", {"what": "both"})["waiting"], {})

    def test_each_engine_missing_on_its_own_stops_only_its_models(self):
        """Every engine in turn, over the real catalogue with every model on the disk."""
        from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
        from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES

        catalogue = {kind: [{**row, **_ON_DISK} for family in families for row in family["variants"]]
                     for kind, families in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES))}
        with mock.patch.object(bridge_models, "_families", side_effect=lambda _s, kind: [{"name": "F", "variants": catalogue[kind]}]), \
                on_computer("cuda"):  # the rows that need an NVIDIA card: test_clip_needs_nvidia
            for engine in engine_presence.ENGINES:
                self.absent = {engine}
                for kind, rows in catalogue.items():
                    waits = {row["id"] for row in rows if bridge_models.waiting_model(None, kind, row["id"])}
                    self.assertEqual(waits, {row["id"] for row in rows if engine_presence.engine_of(row) == engine}, engine)
                    if waits:
                        self.assertEqual(bridge_models.waiting_model(None, kind)["engineMissing"]["engine"], engine)

    def test_the_agent_is_told_what_is_missing(self):
        from backend_service.mcp_bridge import tools

        ctx = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        with self.assertRaises(tools.ToolError) as refused:
            tools._pick_variant(ctx, "image", IMAGE["id"])
        self.assertTrue(str(refused.exception).startswith("Qwen-Image-2.1 is downloaded, but it cannot run here."),
                        str(refused.exception))


TOO_LARGE = {"fit": {"status": "wont-fit", "needGb": 60.2, "usableGb": 48.0}}
BIG_IMAGE = {**IMAGE, **TOO_LARGE, "id": "Tongyi-MAI/Z-Image-Turbo", "name": "Z-Image Turbo", "repo": "Tongyi-MAI/Z-Image-Turbo",
             "engine": "diffusers"}
BIG_VIDEO = {**VIDEO, **TOO_LARGE, "id": "Lightricks/LTX-Video", "name": "LTX-Video", "repo": "Lightricks/LTX-Video",
             "runtime": "diffusers"}
FIGURES = {"needGb": 60.2, "usableGb": 48.0}


class FilmWithATooLargeModelTests(StoryboardRouteCase):
    """A model on the disk is never called "not installed". Automatic leaves one that is too large on paper alone and says
    so; one the person chose for the film is used, with the figures."""

    def setUp(self):
        super().setUp()
        self.rows = {"image": [BIG_IMAGE], "video": [BIG_VIDEO]}
        patch = mock.patch.object(bridge_models, "_families",
                                  side_effect=lambda _s, kind: [{"name": "F", "variants": self.rows.get(kind, [])}])
        patch.start()
        self.addCleanup(patch.stop)
        self.request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))

    def choose(self, pid, data, **models):
        return self.op(pid, data["project"]["revision"], "edit_project", {"defaults": models})

    def assertSaysTooLarge(self, text, name):
        for part in (f"{name} is downloaded", "probably too large for this computer", "60.2 GB", "48 GB", "choose it"):
            self.assertIn(part, text)
        self.assertNotIn("installed", text)

    def test_automatic_leaves_it_out_and_says_that_it_can_be_chosen(self):
        from backend_service.mcp_bridge import tools

        pid, data = self.create()
        lines = {line["id"]: line for line in self.get(f"/projects/{pid}/lead/ready")["lines"]}
        for line_id, row in (("pictures", BIG_IMAGE), ("clips", BIG_VIDEO)):
            self.assertEqual((lines[line_id]["level"], lines[line_id]["code"], lines[line_id]["model"]), ("stop", "too-large", row["name"]))
            self.assertEqual(lines[line_id]["waiting"], {"id": row["id"], "name": row["name"], "tooLarge": FIGURES})
        estimate = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        self.assertEqual({kind: w["tooLarge"] for kind, w in estimate["waiting"].items()}, {"image": FIGURES, "video": FIGURES})
        for text, row in zip(estimate["missing"], (BIG_IMAGE, BIG_VIDEO), strict=True):
            self.assertSaysTooLarge(text, row["name"])
        style = self.op(pid, data["project"]["revision"], "add_reference", {"kind": "style", "description": "puppets"})
        price = self.get(f"/projects/{pid}/candidates/estimate", refId=style["project"]["references"]["styles"][0]["id"], count=4)
        self.assertSaysTooLarge(price["missing"][0], "Z-Image Turbo")
        self.assertEqual(price["waiting"]["tooLarge"], FIGURES)
        ctx = SimpleNamespace(app=self.request.app)
        with self.assertRaises(tools.ToolError) as refused:
            tools._pick_variant(ctx, "image", None)
        self.assertSaysTooLarge(str(refused.exception), "Z-Image Turbo")
        listed = tools.list_models(ctx, {"kind": "image"})
        self.assertEqual((listed["ids"], [row["id"] for row in listed["tooLarge"]]), ([], [BIG_IMAGE["id"]]))
        self.assertSaysTooLarge(listed["hint"], "Z-Image Turbo")
        # The lead takes a film's models from the same answer: nothing until the person chooses one.
        from backend_service.lead.guard import project_models
        self.assertEqual(project_models(self.request, pid)("image"), [])

    def test_chosen_for_the_film_it_is_used_everywhere(self):
        from backend_service.lead.guard import project_models
        from backend_service.lead.ready import pin_models
        from backend_service.routes import storyboard
        from backend_service.tools import studio_gate, studio_tiers

        pid, data = self.create()
        # Only the picture model is named: the final pass has no other model to take, so it uses the same one.
        self.choose(pid, data, imageModel=BIG_IMAGE["id"], videoModel=BIG_VIDEO["id"])
        ready = self.get(f"/projects/{pid}/lead/ready")
        lines = {line["id"]: line for line in ready["lines"]}
        self.assertEqual((lines["pictures"]["level"], lines["pictures"]["modelId"], lines["pictures"]["tooLarge"]),
                         ("warn", BIG_IMAGE["id"], FIGURES))
        self.assertEqual(lines["pictures"]["finalModelId"], BIG_IMAGE["id"])
        self.assertEqual((lines["clips"]["modelId"], lines["clips"]["tooLarge"]), (BIG_VIDEO["id"], FIGURES))
        self.assertNotEqual(lines["clips"]["level"], "ok")
        estimate = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        self.assertEqual((estimate["missing"], estimate["waiting"]), ([], {}))
        self.assertEqual(estimate["tooLarge"], {"image": FIGURES, "video": FIGURES})
        self.assertEqual((estimate["imageModel"], estimate["videoModel"]), ("Z-Image Turbo", "LTX-Video"))
        self.assertEqual(project_models(self.request, pid)("image"), [BIG_IMAGE["id"]])
        project = storyboard.get_store().load(pid)
        self.assertEqual(pin_models(self.request, project), {"finalImageModel": BIG_IMAGE["id"]})
        self.assertEqual(studio_tiers.variant_for("generate_image", BIG_IMAGE["id"], object())["id"], BIG_IMAGE["id"])
        self.assertEqual(studio_gate._model_row(object(), "image", BIG_IMAGE["id"])["id"], BIG_IMAGE["id"])
        listed = self.get("/still-models")
        self.assertEqual(([(r["id"], r["fit"]) for r in listed["models"]], listed["fast"]), ([(BIG_IMAGE["id"], "wont-fit")], None))

    def test_one_larger_than_all_the_memory_cannot_run_and_says_so_whoever_chose_it(self):
        """The memory gate refuses it whatever the person says, so no screen offers to run it anyway."""
        from backend_service.mcp_bridge import tools

        over = {**TOO_LARGE["fit"], "needGb": 90.2, "overTotal": True}
        missing_engine = {**IMAGE, "id": BIG_IMAGE["id"], "name": BIG_IMAGE["name"], "engine": "sdcpp", "fit": over}
        pid, data = self.create()
        for row, chosen in (({**BIG_IMAGE, "fit": over}, None), (missing_engine, None), (missing_engine, BIG_IMAGE["id"]),
                            ({**BIG_IMAGE, "fit": over}, BIG_IMAGE["id"])):
            self.rows["image"] = [row]
            data = self.choose(pid, data, imageModel=chosen)
            with mock.patch.object(engine_presence, "installed", side_effect=lambda name: name != "sdcpp"):
                lines = {line["id"]: line for line in self.get(f"/projects/{pid}/lead/ready")["lines"]}
                estimate = self.post(f"/projects/{pid}/estimate", {"what": "both"})
                with self.assertRaises(tools.ToolError) as refused:
                    tools._pick_variant(SimpleNamespace(app=self.request.app), "image", chosen)
            self.assertEqual((lines["pictures"]["level"], lines["pictures"]["code"]), ("stop", "too-large"))
            waiting = {"id": row["id"], "name": row["name"], "tooLarge": {**FIGURES, "needGb": 90.2, "overTotal": True}}
            self.assertEqual((lines["pictures"]["waiting"], estimate["waiting"]["image"]), (waiting, waiting))
            for text in (estimate["missing"][0], str(refused.exception)):
                self.assertIn("It takes about 90.2 GB, more than all the memory of this computer, so it cannot run here.", text)
                self.assertNotIn("anyway", text)
                self.assertNotIn("installed", text)

    def test_a_model_that_fits_is_what_automatic_takes(self):
        self.rows["image"] = [BIG_IMAGE, {**BIG_IMAGE, "id": "stabilityai/stable-diffusion-xl-base-1.0", "name": "SDXL",
                                          "repo": "stabilityai/stable-diffusion-xl-base-1.0", "fit": {"status": "tight"}}]
        pid, _data = self.create()
        lines = {line["id"]: line for line in self.get(f"/projects/{pid}/lead/ready")["lines"]}
        self.assertEqual((lines["pictures"]["modelId"], lines["pictures"].get("tooLarge")), ("stabilityai/stable-diffusion-xl-base-1.0", None))

    def test_the_plan_card_keeps_the_too_large_model_the_person_named(self):
        """The card's model list holds the models that fit, and the named one; its Expert settings take that one too."""
        from backend_service.tools import studio_gate

        small = {**BIG_IMAGE, "id": "stabilityai/stable-diffusion-xl-base-1.0", "name": "SDXL",
                 "repo": "stabilityai/stable-diffusion-xl-base-1.0", "fit": {"status": "fits"}}
        self.rows["image"] = [BIG_IMAGE, small]
        for named, listed in ((None, [small]), (BIG_IMAGE["id"], [BIG_IMAGE, small]), (small["id"], [small])):
            row = studio_gate._model_row(object(), "image", named)
            self.assertEqual([m["id"] for m in studio_gate._model_options("image", object(), row)], [r["id"] for r in listed])
        plan = studio_gate.PendingPlan(id="p", session_id="s", memory=None, items=[{"callId": "c1", "tool": "generate_image"}],
                                       call_args={"c1": {"prompt": "waves"}})
        chosen = {"c1": {"model": BIG_IMAGE["id"]}}
        self.assertEqual(studio_gate.clean_overrides(plan, chosen, object()), chosen)
        with self.assertRaisesRegex(ValueError, "not an installed image model"):
            studio_gate.clean_overrides(plan, {"c1": {"model": "org/none"}}, object())


class FilmWithAModelThatIsNotHereTests(StoryboardRouteCase):
    """The film names a model that is not on the disk: it left the catalogue, or was removed. Every answer says that of
    this film's model, by its name, and never that no model is installed: others are."""

    OLD = "some-maker/Old-Picture-1"

    def setUp(self):
        super().setUp()
        rows = {"image": [{**BIG_IMAGE, "fit": {"status": "fits"}}],
                "video": [{**BIG_VIDEO, "fit": {"status": "fits"}},
                          {**BIG_VIDEO, "id": "org/removed", "name": "Removed Clips", "availableLocally": False}]}
        patch = mock.patch.object(bridge_models, "_families", side_effect=lambda _s, kind: [{"name": "F", "variants": rows.get(kind, [])}])
        patch.start()
        self.addCleanup(patch.stop)
        self.request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))

    def test_every_answer_names_it_and_says_what_happened_to_it(self):
        from backend_service.mcp_bridge import tools
        from backend_service.storyboard import candidates
        from backend_service.storyboard.store import default_store

        pid, data = self.create()
        self.op(pid, data["project"]["revision"], "edit_project",
                {"defaults": {"imageModel": self.OLD, "finalImageModel": self.OLD, "videoModel": "org/removed"}})
        lines = {line["id"]: line for line in self.get(f"/projects/{pid}/lead/ready")["lines"]}
        estimate = self.post(f"/projects/{pid}/estimate", {"what": "both"})
        old = {"id": self.OLD, "name": "Old-Picture-1", "absent": "not-offered"}
        removed = {"id": "org/removed", "name": "Removed Clips", "absent": "not-installed"}
        self.assertEqual((estimate["waiting"], lines["pictures"]["waiting"], lines["clips"]["waiting"]),
                         ({"image": old, "video": removed}, old, removed))
        self.assertEqual([(lines[i]["level"], lines[i]["code"], lines[i]["model"]) for i in ("pictures", "clips")],
                         [("stop", "not-offered", "Old-Picture-1"), ("stop", "not-installed", "Removed Clips")])
        self.assertEqual(estimate["missing"], [
            "The project's image model, Old-Picture-1, cannot run. It is no longer offered on this computer. Choose another one for the film.",
            "The project's video model, Removed Clips, cannot run. It is not installed. Install it, or choose another one for the film."])
        self.assertEqual([failure.classify(text) for text in estimate["missing"]], ["model-missing"] * 2)
        # An agent that names it is told what is installed, never that it is downloaded.
        with self.assertRaisesRegex(tools.ToolError, "'some-maker/Old-Picture-1' is not an installed image model. Installed: Tongyi-MAI/Z-Image-Turbo"):
            tools._pick_variant(SimpleNamespace(app=self.request.app), "image", self.OLD)
        # Style and Cast price their pictures with the same model.
        self.op(pid, self.get(f"/projects/{pid}")["project"]["revision"], "add_reference", {"kind": "style", "name": "", "description": "wood"})
        project = default_store().load(pid)
        with mock.patch.object(candidates, "plan", side_effect=candidates.NoPictureModel("none")):
            priced = candidates.price(self.request, project, project.references.styles[0].id, 4)
        self.assertEqual((priced["waiting"], priced["missing"]),
                         (old, ["This film uses Old-Picture-1. It is no longer offered on this computer. Choose another one for the film."]))

    def test_automatic_and_a_model_that_can_run_wait_for_nothing(self):
        for model in (None, BIG_IMAGE["id"]):
            self.assertIsNone(bridge_models.waiting_model(None, "image", model))


class OnlyJustFitsTests(unittest.TestCase):
    def test_the_reason_says_how_little_is_left_and_is_still_known_as_a_size_reason(self):
        from backend_service.storyboard.failure import classify

        # SF-14: "it takes about 20.8 GB, and a model can use about 21.4 GB here" said that it fits.
        text = bridge_models.waiting_reason({"tooLarge": {"needGb": 20.8, "usableGb": 21.4}})
        self.assertIn("it takes about 20.8 GB of the 21.4 GB a model can use here, which leaves too little for the rest", text)
        self.assertEqual(classify(text), "model-too-large")
        self.assertIn("a model can use about 48 GB here", bridge_models.waiting_reason({"tooLarge": {"needGb": 60.2, "usableGb": 48}}))


class FilmWithAModelThatLacksItsEngineAndIsTooLargeTests(StoryboardRouteCase):
    """Both at once: it fell between the two checks, and every screen said that no model is installed."""

    def setUp(self):
        super().setUp()
        self.rows = {"image": [{**IMAGE, **TOO_LARGE}], "video": [{**VIDEO, **TOO_LARGE}]}
        for patch in (
            mock.patch.object(bridge_models, "_families",
                              side_effect=lambda _s, kind: [{"name": "F", "variants": self.rows.get(kind, [])}]),
            mock.patch.object(engine_presence, "installed", side_effect=lambda name: name not in {"sdcpp", "ltx2-mlx"}),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def assertSaysBoth(self, text, row, engine):
        self.assertIn(row["name"], text)
        self.assertLess(text.index(f"It needs the {engine} engine, which is not installed."),
                        text.index("It is also probably too large for this computer: it takes about 60.2 GB"), text)
        self.assertNotIn("model is installed", text)

    def test_every_answer_gives_both_reasons_the_engine_first(self):
        from backend_service.mcp_bridge import tools

        ctx = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        pid, data = self.create()
        for chosen in (False, True):
            if chosen:
                self.op(pid, data["project"]["revision"], "edit_project",
                        {"defaults": {"imageModel": IMAGE["id"], "videoModel": VIDEO["id"]}})
            lines = {line["id"]: line for line in self.get(f"/projects/{pid}/lead/ready")["lines"]}
            estimate = self.post(f"/projects/{pid}/estimate", {"what": "both"})
            for kind, line_id, row, engine, key, text in (
                ("image", "pictures", IMAGE, "stable-diffusion.cpp", "sdcpp", estimate["missing"][0]),
                ("video", "clips", VIDEO, "LTX-2.3 MLX", "ltx2-mlx", estimate["missing"][1]),
            ):
                line = lines[line_id]
                self.assertEqual((line["code"], line["modelId"]), ("engine-missing", row["id"]))
                for waiting in (line["waiting"], estimate["waiting"][kind]):
                    self.assertEqual((waiting["engineMissing"]["engine"], waiting["tooLarge"]), (key, FIGURES))
                self.assertSaysBoth(text, row, engine)
        for model in (None, IMAGE["id"]):
            with self.assertRaises(tools.ToolError) as refused:
                tools._pick_variant(ctx, "image", model)
            self.assertSaysBoth(str(refused.exception), IMAGE, "stable-diffusion.cpp")
        self.assertSaysBoth(tools.list_models(ctx, {"kind": "video"})["hint"], VIDEO, "LTX-2.3 MLX")
        text = bridge_models.nothing_automatic(None, "image")
        self.assertEqual(failure.classify(text), "engine-missing")

    def test_the_model_named_is_the_one_nearest_to_running(self):
        """An engine to install, before a model to choose oneself, before both; among too large ones the smallest."""
        def large(name, need, engine):
            return {**IMAGE, "id": name, "name": name, "engine": engine, "fit": {"status": "wont-fit", "needGb": need, "usableGb": 48.0}}

        both, both_less = large("both", 90.0, "sdcpp"), large("both-less", 70.0, "sdcpp")
        big, big_less = large("big", 80.0, "diffusers"), large("big-less", 60.0, "diffusers")
        order = [both, both_less, big, big_less, {**IMAGE, "id": "waits", "name": "waits"}]
        for expected in ("waits", "big-less", "big", "both-less", "both"):
            self.rows["image"] = order
            waiting = bridge_models.waiting_model(None, "image")
            self.assertEqual(waiting["id"], expected)
            self.assertEqual(("engineMissing" in waiting, "tooLarge" in waiting), ("big" not in expected, expected != "waits"))
            order = [row for row in order if row["id"] != expected]


class FailedShotTests(StoryboardRouteCase):
    def test_a_shot_that_failed_because_only_a_too_large_model_is_there_says_so(self):
        rows = [{"name": "F", "variants": [BIG_IMAGE]}]
        with mock.patch.object(bridge_models, "_families", return_value=rows):
            text = bridge_models.nothing_automatic(None, "image")
        got = failure.result_failure(BatchResult(shotId="s1", kind="still", state="failed", error=text))
        self.assertEqual((got["code"], got["action"]), ("model-too-large", "open-models"))
        self.assertNotIn("not installed", got["message"])

    def test_a_shot_that_failed_for_its_engine_says_so(self):
        """Its text has "is not installed" in it, which read as "The model this shot needs is not installed."."""
        with mock.patch.object(engine_presence, "installed", return_value=False):
            for row, engine in ((IMAGE, "stable-diffusion.cpp"), (VIDEO, "LTX-2.3 MLX")):
                gate = engine_presence.missing_engine(row)["message"]
                for text in (gate, f"No image model can run yet. {row['name']} is downloaded. {gate}"):
                    got = failure.result_failure(BatchResult(shotId="s1", kind="clip", state="failed", error=text))
                    self.assertEqual((got["code"], got["action"], got["engine"]), ("engine-missing", "open-models", engine))
        plain = failure.result_failure(BatchResult(shotId="s1", kind="clip", state="failed", error="Wan is not installed locally."))
        self.assertEqual((plain["code"], plain.get("engine")), ("model-missing", None))
