"""M1: a film whose model is on the disk but whose engine is not says so on every screen, in the words of the one engine
check (``mcp_bridge.models.waiting_model``), and never that no model is installed. Nothing here loads a model."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

from backend_service.helpers import engine_presence
from backend_service.mcp_bridge import models as bridge_models
from backend_service.storyboard import failure
from backend_service.storyboard.models import BatchResult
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
        with mock.patch.object(bridge_models, "_families", side_effect=lambda _s, kind: [{"name": "F", "variants": catalogue[kind]}]):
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


class FailedShotTests(StoryboardRouteCase):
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
