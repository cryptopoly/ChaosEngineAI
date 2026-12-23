"""MiniMax-H3-Image through stable-diffusion.cpp (D-76, B1373): the catalog row, its sd.cpp command line and its
territory gate.

No weights are downloaded and nothing real runs: the command line is recorded by a fake ``sd`` script, and the gate
is checked against a throwaway data folder. The maintainers are in an excluded territory, so no real image was made.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service import licence_gate
from backend_service.app import create_app
from backend_service.catalog.image_minimax_h3 import (
    H3_IMAGE_DIT_FILE,
    H3_IMAGE_GGUF_REPO,
    H3_IMAGE_ID,
    H3_IMAGE_VAE_FILE,
    H3_IMAGE_VAE_REPO,
)
from backend_service.catalog.video_minimax_h3 import H3_GGUF_REPO, H3_ID, H3_TEXT_ENCODER_FILE
from backend_service.image_runtime import ImageGenerationConfig
from backend_service.sdcpp_image_runtime import SdCppImageEngine, _SUPPORTED_REPOS

H = {"Authorization": "Bearer app-token"}
KEY = licence_gate.H3_IMAGE_KEY
SENTENCE = licence_gate.TERRITORY_MODELS[KEY]["confirmSentence"]


def _row() -> dict:
    from backend_service.catalog import IMAGE_MODEL_FAMILIES

    return next(v for f in IMAGE_MODEL_FAMILIES for v in f["variants"] if v["id"] == H3_IMAGE_ID)


def _config(row: dict, **overrides) -> ImageGenerationConfig:
    values = dict(
        modelId=row["id"], modelName=row["name"], repo=row["repo"], prompt="a lighthouse at dusk",
        negativePrompt="blur", width=1024, height=1024, steps=row["defaultSteps"], guidance=row["cfgOverride"],
        batchSize=1, seed=7, ggufRepo=row["ggufRepo"], ggufFile=row["ggufFile"], sdcppAux=row["sdcppAux"],
        sdcppArgs=row["sdcppArgs"], runtime=row["engine"],
    )
    values.update(overrides)
    return ImageGenerationConfig(**values)


class CatalogRowTests(unittest.TestCase):
    def test_row_routes_to_sdcpp_with_its_three_files(self):
        row = _row()
        self.assertEqual(row["engine"], "sdcpp")
        self.assertIn(row["repo"], _SUPPORTED_REPOS)
        self.assertEqual((row["ggufRepo"], row["ggufFile"]), (H3_IMAGE_GGUF_REPO, H3_IMAGE_DIT_FILE))
        self.assertEqual(row["sdcppAux"]["--vae"], {"repo": H3_IMAGE_VAE_REPO, "file": H3_IMAGE_VAE_FILE})
        # The same text encoder file the H3 video row downloads: one copy serves both.
        self.assertEqual(row["sdcppAux"]["--llm"], {"repo": H3_GGUF_REPO, "file": H3_TEXT_ENCODER_FILE})
        from backend_service.helpers.video import _find_video_variant

        self.assertIn(H3_TEXT_ENCODER_FILE, _find_video_variant(H3_ID)["downloadFiles"])

    def test_row_is_gated_honest_and_has_no_time(self):
        row = _row()
        self.assertEqual(row["territoryGate"], KEY)
        self.assertTrue(row["licence"]["territoryRestricted"])
        self.assertEqual(row["licence"]["url"], licence_gate.H3_IMAGE_LICENCE_URL)
        self.assertNotIn("estimatedGenerationSeconds", row)
        self.assertNotIn("estimateRef", row)
        self.assertEqual(row["footprintBasis"], "estimated")
        note = row["note"].lower()
        self.assertIn("not tested by the maintainers", note)
        self.assertIn("US$1 million", row["note"])
        self.assertIn(licence_gate.H3_IMAGE_NOTICE, row["note"])

    def test_sizes_come_from_the_hub_file_list(self):
        row = _row()
        self.assertAlmostEqual(row["sizeGb"], 12.7, places=1)
        # 12.72 GB DiT + 18.22 GB encoder + 1.17 GB VAE, all held at once on a unified-memory Mac, and 2 GB to work in.
        self.assertAlmostEqual(row["runtimeFootprintGb"], 34.1, places=1)
        self.assertAlmostEqual(row["loadMemoryGb"], 32.1, places=1)
        self.assertEqual(row["runtimeFootprintCudaGb"], 20.0)
        self.assertEqual((row["maxSide"], row["maxPixels"], row["nativeSide"]), (6272, 4096 * 4096, 1024))
        self.assertEqual(row["recommendedResolution"], "1024x1024")

    def test_download_fetches_only_the_gguf_file(self):
        from backend_service.helpers.images import _image_repo_allow_patterns

        self.assertEqual(_image_repo_allow_patterns(H3_IMAGE_GGUF_REPO), [H3_IMAGE_DIT_FILE, "*.md", "LICENSE*"])

    def test_the_studio_hides_guidance_and_the_negative_prompt(self):
        from backend_service.helpers.images import _image_variant_inputs

        self.assertEqual(
            _image_variant_inputs(_row()),
            {"acceptsGuidance": False, "acceptsNegativePrompt": False, "maxReferenceImages": 0,
             "pictureInput": {"use": "none", "count": 0, "endFrame": False, "soundGuide": False}},
        )


class CommandLineTests(unittest.TestCase):
    """The exact argument list, recorded by a fake ``sd`` script (never the real binary, never real weights)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.record = self.dir / "args.json"
        script = (
            "import json, sys, pathlib\n"
            f"pathlib.Path({str(self.record)!r}).write_text(json.dumps(sys.argv[1:]))\n"
            "out = sys.argv[sys.argv.index('-o') + 1]\n"
            "print('step 1/6', flush=True)\n"
            "pathlib.Path(out).write_bytes(b'png')\n"
        )
        if os.name == "nt":
            # Windows cannot run a shebang script: a .cmd wrapper calls the same Python body.
            (self.dir / "sd_fake.py").write_text(script, encoding="utf-8")
            fake = self.dir / "sd.cmd"
            fake.write_text(f'@"{sys.executable}" "%~dp0sd_fake.py" %*\r\n', encoding="utf-8")
        else:
            fake = self.dir / "sd"
            fake.write_text(f"#!{sys.executable}\n" + script, encoding="utf-8")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        self.files = {}
        for name in (H3_IMAGE_DIT_FILE, H3_IMAGE_VAE_FILE, H3_TEXT_ENCODER_FILE):
            path = self.dir / Path(name).name
            path.write_bytes(b"")
            self.files[name] = str(path)
        env = mock.patch.dict(os.environ, {"CHAOSENGINE_SDCPP_BIN": str(fake)})
        env.start()
        self.addCleanup(env.stop)
        # Asked whether it starts, the stand-in would record that as its run.
        starts = mock.patch("backend_service.sdcpp_image_runtime.sd_starts", return_value=True)
        starts.start()
        self.addCleanup(starts.stop)

    def _run(self, system: str, **overrides) -> list[str]:
        with mock.patch("backend_service.sdcpp_image_runtime._fetch_file", lambda repo, name: self.files[name]), \
                mock.patch("backend_service.sdcpp_image_runtime.platform.system", return_value=system):
            images = SdCppImageEngine().generate(_config(_row(), **overrides))
        self.assertEqual(images[0].bytes, b"png")
        return json.loads(self.record.read_text())

    def test_arguments_follow_the_pinned_doc(self):
        args = self._run("Windows")
        out = args[args.index("-o") + 1]
        self.assertEqual(args, [
            "--diffusion-model", self.files[H3_IMAGE_DIT_FILE],
            "-p", "a lighthouse at dusk",
            "-W", "1024", "-H", "1024",
            "--steps", "6",
            "--cfg-scale", "1",
            "--seed", "7",
            "-o", out,
            "--disable-image-metadata",
            "--vae", self.files[H3_IMAGE_VAE_FILE],
            "--llm", self.files[H3_TEXT_ENCODER_FILE],
            "--sampling-method", "euler", "--sigmas", "minimax-h3-image", "--rng", "cpu",
            "--diffusion-fa", "--vae-tiling",
            "--offload-to-cpu",
        ])

    def test_no_offload_on_macos(self):
        self.assertNotIn("--offload-to-cpu", self._run("Darwin"))

    def test_guidance_stays_off_whatever_the_request_says(self):
        args = self._run("Linux", guidance=6.0, negativePrompt="ugly")
        self.assertEqual(args[args.index("--cfg-scale") + 1], "1")
        self.assertNotIn("--negative-prompt", args)

    def test_a_reference_image_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "cannot take a reference image"):
            self._run("Linux", referenceImagePaths=[str(self.dir / "ref.png")])
        self.assertFalse(self.record.exists())

    def test_a_failed_run_is_an_error_not_a_diffusers_fallback(self):
        from backend_service.image_runtime import _NO_DIFFUSERS_PIPELINE

        self.assertIn(H3_IMAGE_GGUF_REPO, _NO_DIFFUSERS_PIPELINE)


class GateTests(unittest.TestCase):
    """The image row goes through the same territory confirm as the H3 video row, under its own licence key."""

    released = True

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        for patcher in (
            mock.patch.object(licence_gate, "_data_dir", lambda: self.data),
            mock.patch.object(licence_gate, "H3_RELEASED", self.released),
            mock.patch("backend_service.helpers.images._image_repo_live_metadata", lambda repo: {}),
            mock.patch("backend_service.helpers.video._image_repo_live_metadata", lambda repo: {}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(api_token="app-token"))

    def image_ids(self):
        from backend_service.helpers.images import _image_model_payloads

        return {str(v.get("id")) for f in _image_model_payloads([]) for v in f.get("variants") or []}

    def confirm(self, key=KEY, code=200):
        sentence = licence_gate.TERRITORY_MODELS[key]["confirmSentence"]
        response = self.client.post(
            "/api/licence-gate/confirm", json={"key": key, "confirmed": True, "sentence": sentence}, headers=H,
        )
        self.assertEqual(response.status_code, code, response.text)
        return response.json()

    def test_the_image_model_has_its_own_licence_and_tick(self):
        model = licence_gate.TERRITORY_MODELS[KEY]
        self.assertEqual(model["kinds"], ["image"])
        self.assertIn("MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE", model["liveLicenceUrl"])
        self.assertIn("MiniMax-H3-Image Community License and its Acceptable Use Policy", SENTENCE)
        self.assertIn("MiniMax H3 Community License for the text encoder", SENTENCE)
        self.assertIn("section IV.1", model["note"])

    def test_hidden_and_refused_until_confirmed(self):
        self.assertNotIn(H3_IMAGE_ID, self.image_ids())
        with mock.patch("backend_service.state.ChaosEngineState._library", return_value=[]):
            payload = self.client.get("/api/images/catalog", headers=H).json()
        self.assertEqual(payload["territoryLimited"], [KEY])
        post = self.client.post
        for path, body in (
            ("/api/images/download", {"repo": H3_IMAGE_GGUF_REPO}),
            ("/api/images/download", {"repo": H3_IMAGE_VAE_REPO}),
            ("/api/images/preload", {"modelId": H3_IMAGE_ID}),
            ("/api/images/generate", {"modelId": H3_IMAGE_ID, "prompt": "a cat"}),
        ):
            response = post(path, json=body, headers=H)
            self.assertEqual(response.status_code, 403, f"{path}: {response.text}")
            self.assertIn("Image > Models", response.json()["detail"])

    def test_the_video_tick_does_not_unlock_the_image_row(self):
        self.confirm(licence_gate.H3_KEY)
        self.assertNotIn(H3_IMAGE_ID, self.image_ids())
        self.confirm()
        self.assertIn(H3_IMAGE_ID, self.image_ids())
        # Past the gate: the weights are not here, so preload says so (409), not 403.
        response = self.client.post("/api/images/preload", json={"modelId": H3_IMAGE_ID}, headers=H)
        self.assertEqual(response.status_code, 409, response.text)

    def test_the_authorisation_statement_unlocks_only_the_image_row(self):
        sentence = licence_gate.TERRITORY_MODELS[KEY]["authorisationSentence"]
        self.assertIn("MiniMax-H3-Image Community License and its Acceptable Use Policy", sentence)
        self.assertIn("MiniMax H3 Community License for the text encoder", sentence)
        response = self.client.post(
            "/api/licence-gate/confirm", json={"key": KEY, "confirmed": True, "sentence": sentence}, headers=H,
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(licence_gate.record(KEY)["statement"], "authorisation")
        self.assertIn(H3_IMAGE_ID, self.image_ids())
        self.assertFalse(licence_gate.is_confirmed(licence_gate.H3_KEY))
        # The video row's authorisation sentence does not confirm the image row.
        other = licence_gate.TERRITORY_MODELS[licence_gate.H3_KEY]["authorisationSentence"]
        self.assertEqual(licence_gate.statement_for(KEY, other), None)

    def test_the_shared_encoder_repo_keeps_the_video_key(self):
        self.assertEqual(licence_gate.key_for_repo(H3_GGUF_REPO), licence_gate.H3_KEY)
        self.assertEqual(licence_gate.key_for_repo(H3_IMAGE_GGUF_REPO), KEY)
        self.assertEqual(licence_gate.key_for_repo(H3_IMAGE_VAE_REPO), KEY)

    def test_images_are_tagged_machine_generated(self):
        from backend_service.helpers.output_metadata import generation_settings

        tagged = generation_settings({"modelId": H3_IMAGE_ID, "prompt": "a fox"})
        self.assertIs(tagged["machine_generated"], True)
        self.assertEqual(tagged["model"], "MiniMax-H3-Image")


class UnreleasedGateTests(GateTests):
    released = False

    def test_unreleased_lists_and_confirms_nothing(self):
        self.assertEqual(licence_gate.status(), {"models": []})
        self.assertNotIn(H3_IMAGE_ID, self.image_ids())
        self.assertIn("not available in this version", self.confirm(code=403)["detail"])

    # The released-only cases do not apply while the switch is off.
    test_hidden_and_refused_until_confirmed = None
    test_the_video_tick_does_not_unlock_the_image_row = None
    test_the_authorisation_statement_unlocks_only_the_image_row = None


if __name__ == "__main__":
    unittest.main()
