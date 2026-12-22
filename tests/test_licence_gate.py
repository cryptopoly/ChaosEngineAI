"""Territory gate (D-76, FU-166, D0099): MiniMax H3 is released, and hidden and refused until the user confirms one of
its two licence statements (territory, or MiniMax's written authorisation).

No weights are downloaded and nothing runs: downloads are refused before they start, and the sd.cpp command line
is checked against a fake ``sd`` script that only records its arguments.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service import licence_gate
from backend_service.app import create_app
from backend_service.catalog.video_minimax_h3 import (
    H3_AUDIO_VAE_FILE,
    H3_DIT_FILE,
    H3_GGUF_REPO,
    H3_ID,
    H3_TEXT_ENCODER_FILE,
    H3_VAE_REPO,
    H3_VIDEO_VAE_FILE,
)

H = {"Authorization": "Bearer app-token"}
KEY = licence_gate.H3_KEY
SENTENCE = licence_gate.TERRITORY_MODELS[KEY]["confirmSentence"]
AUTH_SENTENCE = licence_gate.TERRITORY_MODELS[KEY]["authorisationSentence"]
ROOT = Path(__file__).resolve().parent.parent


def _ids(families):
    return {str(v.get("id")) for f in families for v in f.get("variants") or []}


class GateCase(unittest.TestCase):
    """A throwaway data directory; ``released`` decides the switch for the test."""

    released = True

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        for patcher in (
            mock.patch.object(licence_gate, "_data_dir", lambda: self.data),
            mock.patch.object(licence_gate, "H3_RELEASED", self.released),
            # The catalog payload fetches live Hub metadata; keep the tests offline.
            mock.patch("backend_service.helpers.video._image_repo_live_metadata", lambda repo: {}),
            mock.patch("backend_service.helpers.images._image_repo_live_metadata", lambda repo: {}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(api_token="app-token"))

    def video_payload_ids(self):
        from backend_service.helpers.video import _video_model_payloads

        return _ids(_video_model_payloads([]))

    def confirm(self, code=200, headers=None, **overrides):
        body = {"key": KEY, "confirmed": True, "sentence": SENTENCE, **overrides}
        response = self.client.post("/api/licence-gate/confirm", json=body, headers=headers or H)
        self.assertEqual(response.status_code, code, response.text)
        return response.json()


class ReleaseSwitchTests(GateCase):
    released = False

    def test_the_committed_switch_is_on(self):
        # D0099 (2026-12-18): released; each user is responsible for following the licence.
        source = (ROOT / "backend_service" / "licence_gate.py").read_text(encoding="utf-8")
        self.assertRegex(source, r"(?m)^H3_RELEASED = True$")

    def test_unreleased_hides_everything_and_nothing_can_be_confirmed(self):
        self.assertEqual(licence_gate.status(), {"models": []})
        self.assertNotIn(H3_ID, self.video_payload_ids())
        # Even a record left on disk does not count while the switch is off.
        (self.data / "licence-gate.json").write_text(json.dumps({KEY: {"sentence": SENTENCE}}), encoding="utf-8")
        self.assertFalse(licence_gate.is_confirmed(KEY))
        self.assertNotIn(H3_ID, self.video_payload_ids())
        detail = self.confirm(code=403)["detail"]
        self.assertIn("not available in this version", detail)
        response = self.client.post("/api/video/download", json={"repo": H3_GGUF_REPO, "modelId": H3_ID}, headers=H)
        self.assertEqual(response.status_code, 403)

    def test_flipping_the_switch_lists_the_rows_after_confirmation(self):
        with mock.patch.object(licence_gate, "H3_RELEASED", True):
            self.assertEqual([m["key"] for m in licence_gate.status()["models"]], [KEY, licence_gate.H3_IMAGE_KEY])
            self.assertNotIn(H3_ID, self.video_payload_ids())
            self.confirm()
            self.assertIn(H3_ID, self.video_payload_ids())
        self.assertNotIn(H3_ID, self.video_payload_ids())


class ConfirmTests(GateCase):
    def test_hidden_by_default_with_one_neutral_notice(self):
        self.assertNotIn(H3_ID, self.video_payload_ids())
        with mock.patch("backend_service.state.ChaosEngineState._library", return_value=[]):
            payload = self.client.get("/api/video/catalog", headers=H).json()
        self.assertNotIn(H3_ID, _ids(payload["families"]))
        self.assertEqual(payload["territoryLimited"], [KEY])
        status = self.client.get("/api/licence-gate", headers=H).json()
        self.assertEqual(status["models"][0]["confirmed"], False)
        self.assertEqual(status["models"][0]["confirmSentence"], SENTENCE)

    def test_confirm_records_the_statement_and_withdraw_hides_again(self):
        status = self.confirm()
        self.assertTrue(status["models"][0]["confirmed"])
        self.assertIn(H3_ID, self.video_payload_ids())
        record = json.loads((self.data / "licence-gate.json").read_text(encoding="utf-8"))[KEY]
        self.assertEqual(record["key"], KEY)
        self.assertEqual(record["sentence"], SENTENCE)
        self.assertTrue(record["appVersion"])
        self.assertRegex(record["confirmedAt"], r"^\d{4}-\d\d-\d\dT")
        response = self.client.post("/api/licence-gate/withdraw", json={"key": KEY}, headers=H)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["models"][0]["confirmed"])
        self.assertNotIn(H3_ID, self.video_payload_ids())
        audit = [json.loads(line) for line in (self.data / "licence-gate-audit.jsonl").read_text().splitlines()]
        self.assertEqual([entry["event"] for entry in audit], ["confirm", "withdraw"])

    def test_confirm_needs_the_tick_and_the_exact_sentence(self):
        self.confirm(code=400, confirmed=False)
        self.confirm(code=400, sentence="I am fine.")
        self.confirm(code=404, key="someone-else")
        self.assertFalse(licence_gate.is_confirmed(KEY))

    def test_a_changed_sentence_needs_a_new_tick(self):
        self.confirm()
        changed = {**licence_gate.TERRITORY_MODELS[KEY], "confirmSentence": "A new statement."}
        with mock.patch.dict(licence_gate.TERRITORY_MODELS, {KEY: changed}):
            self.assertFalse(licence_gate.is_confirmed(KEY))

    def test_the_sentence_accepts_the_licence_and_the_old_territory_only_tick_lapses(self):
        self.assertTrue(SENTENCE.startswith("I am not in the European Union, the United Kingdom, the Republic of Korea"))
        self.assertIn("I accept the MiniMax H3 Community License, including its Acceptable Use Policy", SENTENCE)
        old = (
            "I confirm that I am not in the European Union, the United Kingdom, the Republic of Korea or the "
            "United States, and that I will not use this model or what it makes there."
        )
        self.confirm()
        # A record made under the old sentence no longer counts, and the row hides until a new tick.
        data = json.loads((self.data / "licence-gate.json").read_text(encoding="utf-8"))
        data[KEY]["sentence"] = old
        (self.data / "licence-gate.json").write_text(json.dumps(data), encoding="utf-8")
        self.assertFalse(licence_gate.is_confirmed(KEY))
        self.assertNotIn(H3_ID, self.video_payload_ids())
        self.confirm(sentence=old, code=400)
        # The audit trail keeps every earlier entry; the new tick is appended, nothing is rewritten.
        self.confirm()
        audit = [json.loads(line) for line in (self.data / "licence-gate-audit.jsonl").read_text().splitlines()]
        self.assertEqual([e["event"] for e in audit], ["confirm", "confirm"])
        self.assertTrue(licence_gate.is_confirmed(KEY))

    def test_the_hosted_service_notice_and_live_licence_link(self):
        model = licence_gate.TERRITORY_MODELS[KEY]
        for text in (model["note"], licence_gate.H3_NOTICE):
            self.assertIn("does not include or distribute MiniMax H3", text)
            self.assertIn("sections V.2 and V.5", text)
        from backend_service.catalog.video_minimax_h3 import MINIMAX_H3_FAMILY

        self.assertIn(licence_gate.H3_NOTICE, MINIMAX_H3_FAMILY["variants"][0]["note"])
        self.assertIn("MiniMaxAI/MiniMax-H3/blob/main/LICENSE", model["liveLicenceUrl"])
        self.assertNotEqual(model["liveLicenceUrl"], model["licenceUrl"])
        self.assertEqual(self.confirm()["models"][0]["liveLicenceUrl"], model["liveLicenceUrl"])

    def test_h3_videos_are_tagged_machine_generated(self):
        from backend_service.helpers.output_metadata import generation_settings

        tagged = generation_settings({"modelId": H3_ID, "prompt": "a fox"})
        self.assertIs(tagged["machine_generated"], True)
        self.assertEqual(tagged["model"], "MiniMax H3")
        other = generation_settings({"modelId": "Lightricks/LTX-Video", "prompt": "a fox"})
        self.assertNotIn("machine_generated", other)

    def test_only_the_app_window_can_confirm(self):
        from backend_service.mcp_bridge import access

        # The gate's own 403 is what is under test, so the bearer middleware must not answer 401 first. A fresh
        # data folder has requireApiAuth on (the default); the owner's Mac has it off. Pin it for this test.
        with mock.patch.dict(os.environ, {"CHAOSENGINE_REQUIRE_AUTH": "0"}):
            self.client = TestClient(create_app(api_token="app-token"))
        with mock.patch.dict(os.environ, {"CHAOSENGINE_REQUIRE_AUTH": "0"}), \
                mock.patch.object(access, "token_ok", lambda token: token == "agent-token"):
            self.confirm(code=403, headers={"Authorization": "Bearer agent-token"})
            response = self.client.post("/api/licence-gate/withdraw", json={"key": KEY},
                                        headers={"Authorization": "Bearer agent-token"})
            self.assertEqual(response.status_code, 403)
        remote = TestClient(create_app(api_token="app-token"), client=("192.168.1.20", 5000))
        response = remote.post("/api/licence-gate/confirm", json={"key": KEY, "confirmed": True, "sentence": SENTENCE},
                               headers=H)
        self.assertEqual(response.status_code, 403)
        self.assertFalse(licence_gate.is_confirmed(KEY))


class TwoStatementTests(GateCase):
    """D0099: the user confirms either the territory statement or that they hold MiniMax's written authorisation."""

    def audit(self):
        return [json.loads(line) for line in (self.data / "licence-gate-audit.jsonl").read_text().splitlines()]

    def test_released_by_default(self):
        self.assertTrue(licence_gate.is_released(KEY))
        self.assertTrue(licence_gate.is_released(licence_gate.H3_IMAGE_KEY))
        self.assertEqual([m["key"] for m in licence_gate.status()["models"]], [KEY, licence_gate.H3_IMAGE_KEY])

    def test_both_statements_accept_the_licence_and_its_policy(self):
        for key in (KEY, licence_gate.H3_IMAGE_KEY):
            model = licence_gate.TERRITORY_MODELS[key]
            territory, authorisation = model["confirmSentence"], model["authorisationSentence"]
            self.assertNotEqual(territory, authorisation)
            self.assertTrue(territory.startswith("I am not in the European Union"))
            self.assertTrue(authorisation.startswith("I have written authorisation from MiniMax"))
            for sentence in (territory, authorisation):
                self.assertIn("Acceptable Use Policy", sentence)
                self.assertIn("Community License", sentence)
                self.assertIn("I am responsible for following", sentence)
            self.assertEqual(licence_gate.statements(key), {"territory": territory, "authorisation": authorisation})
        status = self.client.get("/api/licence-gate", headers=H).json()
        self.assertEqual(status["models"][0]["authorisationSentence"], AUTH_SENTENCE)
        self.assertIsNone(status["models"][0]["statement"])

    def test_the_authorisation_statement_unlocks_the_row_and_is_recorded(self):
        status = self.confirm(sentence=AUTH_SENTENCE)
        self.assertTrue(status["models"][0]["confirmed"])
        self.assertEqual(status["models"][0]["statement"], "authorisation")
        self.assertIn(H3_ID, self.video_payload_ids())
        record = json.loads((self.data / "licence-gate.json").read_text(encoding="utf-8"))[KEY]
        self.assertEqual(record["statement"], "authorisation")
        self.assertEqual(record["sentence"], AUTH_SENTENCE)
        self.assertEqual(self.audit()[-1]["statement"], "authorisation")
        self.assertEqual(self.audit()[-1]["sentence"], AUTH_SENTENCE)
        # Past the gate: the weights are not here, so the route says so (409), not 403.
        response = self.client.post("/api/video/preload", json={"modelId": H3_ID}, headers=H)
        self.assertEqual(response.status_code, 409, response.text)

    def test_the_territory_statement_is_recorded_as_such(self):
        self.assertEqual(self.confirm()["models"][0]["statement"], "territory")
        record = json.loads((self.data / "licence-gate.json").read_text(encoding="utf-8"))[KEY]
        self.assertEqual(record["statement"], "territory")
        self.assertEqual(self.audit()[-1]["statement"], "territory")

    def test_switching_statement_replaces_the_record_and_appends_to_the_audit(self):
        self.confirm()
        self.confirm(sentence=AUTH_SENTENCE)
        self.assertEqual([e["statement"] for e in self.audit()], ["territory", "authorisation"])
        self.assertEqual(licence_gate.record(KEY)["statement"], "authorisation")

    def test_an_older_territory_record_without_a_statement_field_stays_valid(self):
        (self.data / "licence-gate.json").write_text(
            json.dumps({KEY: {"key": KEY, "confirmedAt": "2026-11-20T10:00:00+0000", "sentence": SENTENCE}}),
            encoding="utf-8")
        self.assertTrue(licence_gate.is_confirmed(KEY))
        self.assertEqual(licence_gate.status()["models"][0]["statement"], "territory")
        self.assertIn(H3_ID, self.video_payload_ids())

    def test_a_changed_authorisation_sentence_needs_a_new_tick(self):
        self.confirm(sentence=AUTH_SENTENCE)
        changed = {**licence_gate.TERRITORY_MODELS[KEY], "authorisationSentence": "A new statement."}
        with mock.patch.dict(licence_gate.TERRITORY_MODELS, {KEY: changed}):
            self.assertFalse(licence_gate.is_confirmed(KEY))
            self.assertNotIn(H3_ID, self.video_payload_ids())

    def test_the_authorisation_statement_is_ui_only_too(self):
        remote = TestClient(create_app(api_token="app-token"), client=("192.168.1.20", 5000))
        response = remote.post("/api/licence-gate/confirm",
                               json={"key": KEY, "confirmed": True, "sentence": AUTH_SENTENCE}, headers=H)
        self.assertEqual(response.status_code, 403)
        self.assertFalse(licence_gate.is_confirmed(KEY))

    def test_the_summary_keeps_the_attribution_and_names_the_authorisation(self):
        lines = licence_gate.TERRITORY_MODELS[KEY]["summaryLines"]
        self.assertTrue(any('show "MiniMax H3" in its interface' in line for line in lines))
        self.assertTrue(any("written authorisation" in line for line in lines))

    def test_the_e2e_terms_check_passes_on_the_released_route(self):
        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from e2e_phases import rtx4090_pass

        def fake_call(h, method, path, payload=None):
            response = self.client.request(method, path, headers=H)
            return response.status_code, response.json()

        with mock.patch.object(rtx4090_pass, "_call", fake_call):
            for key in (KEY, licence_gate.H3_IMAGE_KEY):
                result = rtx4090_pass.h3_notice_terms(None, key)
                self.assertEqual(result[0], "pass", result)
            with mock.patch.object(licence_gate, "H3_RELEASED", False):
                self.assertEqual(rtx4090_pass.h3_notice_terms(None)[0], "fail")


class RefusalTests(GateCase):
    def assert_refused(self, response):
        self.assertEqual(response.status_code, 403, response.text)
        self.assertIn("limited by territory", response.json()["detail"])

    def test_every_route_refuses_without_confirmation(self):
        post = self.client.post
        self.assert_refused(post("/api/video/download", json={"repo": H3_GGUF_REPO, "modelId": H3_ID}, headers=H))
        self.assert_refused(post("/api/video/download", json={"repo": H3_GGUF_REPO}, headers=H))
        self.assert_refused(post("/api/video/preload", json={"modelId": H3_ID}, headers=H))
        self.assert_refused(post("/api/video/generate", json={"modelId": H3_ID, "prompt": "a cat"}, headers=H))
        # The image download takes a bare repo: the H3 repos are refused there too.
        self.assert_refused(post("/api/images/download", json={"repo": H3_GGUF_REPO}, headers=H))
        self.assert_refused(post("/api/images/download", json={"repo": H3_VAE_REPO}, headers=H))

    def test_any_download_of_the_weights_is_refused_whichever_route_asks(self):
        from fastapi import HTTPException

        from backend_service.state.downloads import start_download

        for repo in (H3_GGUF_REPO, H3_VAE_REPO):
            with self.assertRaises(HTTPException) as caught:
                start_download(mock.Mock(_downloads={}), repo)
            self.assertEqual(caught.exception.status_code, 403)

    def test_after_confirming_the_gate_lets_the_route_continue(self):
        self.confirm()
        # Past the gate: the weights are not here, so the route says so (409), not 403.
        response = self.client.post("/api/video/preload", json={"modelId": H3_ID}, headers=H)
        self.assertEqual(response.status_code, 409, response.text)


class BridgeTests(GateCase):
    def test_no_agent_tool_can_confirm(self):
        from backend_service.mcp_bridge.tools import HANDLERS, TOOLS

        names = set(HANDLERS) | {str(t.get("name")) for t in TOOLS}
        self.assertFalse([n for n in names if re.search(r"licen|territor|confirm", n)])

    def test_agents_neither_see_nor_get_the_row_by_default(self):
        from backend_service.mcp_bridge import models as bridge_models
        from backend_service.mcp_bridge.tools import ToolError, _pick_variant

        state = mock.Mock(_library=lambda: [])
        rows = bridge_models.recommend(state, "video", limit=50)["models"]
        self.assertNotIn(H3_ID, {r["id"] for r in rows})
        ctx = mock.Mock(app=mock.Mock(state=mock.Mock(chaosengine=state)))
        with self.assertRaises(ToolError):
            _pick_variant(ctx, "video", H3_ID)

    def test_a_confirmed_row_is_flagged_and_never_the_default(self):
        from backend_service.mcp_bridge import models as bridge_models

        self.confirm()
        family = {"name": "MiniMax H3"}
        row = bridge_models._row(family, {"id": H3_ID, "territoryGate": KEY}, "video")
        self.assertTrue(row["territoryRestricted"])
        rows = [{"id": H3_ID, "fit": "fits", "territoryRestricted": True}]
        with mock.patch.object(bridge_models, "installed_models", return_value=rows):
            self.assertIsNone(bridge_models.default_model(mock.Mock(), "video"))

    def test_best_fit_never_picks_a_gated_row(self):
        from backend_service.helpers.fit import best_fit_variant_id

        fits = {"status": "fits", "needGb": 1}
        variants = [
            {"id": "gated", "territoryGate": KEY, "releaseDate": "2026-08", "fit": fits},
            {"id": "open", "releaseDate": "2025-01", "fit": fits},
        ]
        self.assertEqual(best_fit_variant_id(variants, "video"), "open")
        self.assertIsNone(best_fit_variant_id(variants[:1], "video"))


class H3CommandLineTests(unittest.TestCase):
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
            "print('step 1/20', flush=True)\n"
            "pathlib.Path(out).write_bytes(b'webm')\n"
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
        for flag, name in (("--diffusion-model", H3_DIT_FILE), ("--llm", H3_TEXT_ENCODER_FILE),
                           ("--vae", H3_VIDEO_VAE_FILE), ("--audio-vae", H3_AUDIO_VAE_FILE)):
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

    def _fake_download(self, repo_id, filename, local_files_only=False):
        assert local_files_only, "generate must never download"
        return self.files[filename]

    def test_h3_arguments_follow_the_pinned_doc(self):
        from backend_service.sdcpp_video_runtime import SdCppVideoEngine
        from backend_service.video_runtime import VideoGenerationConfig

        config = VideoGenerationConfig(
            modelId=H3_ID, modelName="MiniMax H3", repo=H3_GGUF_REPO, prompt="a cat surfs", negativePrompt="blur",
            width=860, height=470, numFrames=48, fps=16, guidance=5.0, steps=20, seed=7,
        )
        with mock.patch("huggingface_hub.hf_hub_download", self._fake_download), \
                mock.patch("backend_service.sdcpp_video_runtime.platform.system", return_value="Darwin"):
            video = SdCppVideoEngine().generate(config)
        args = json.loads(self.record.read_text())
        out = args[args.index("-o") + 1]
        self.assertEqual(args, [
            "-M", "vid_gen",
            "--diffusion-model", self.files[H3_DIT_FILE],
            "--vae", self.files[H3_VIDEO_VAE_FILE],
            "--audio-vae", self.files[H3_AUDIO_VAE_FILE],
            "--llm", self.files[H3_TEXT_ENCODER_FILE],
            "-p", "a cat surfs",
            "--cfg-scale", "1",
            "-W", "864", "-H", "480",
            "--steps", "20",
            "--seed", "7",
            "--diffusion-fa",
            "--rng", "cpu",
            "--fps", "24",
            "--video-frames", "56",
            "-o", out,
        ])
        self.assertEqual((video.width, video.height, video.frameCount, video.fps), (864, 480, 56, 24))
        self.assertEqual(video.bytes, b"webm")

    def _config(self, **extra):
        from backend_service.video_runtime import VideoGenerationConfig

        return VideoGenerationConfig(
            modelId=H3_ID, modelName="MiniMax H3", repo=H3_GGUF_REPO, prompt="the singer walks", negativePrompt="",
            width=864, height=480, numFrames=56, fps=24, guidance=1.0, steps=8, seed=3, **extra,
        )

    def _still(self, name, size=(1000, 700)):
        from PIL import Image

        path = self.dir / name
        Image.new("RGB", size, (200, 30, 30)).save(path)
        return str(path)

    def _run(self, config):
        from backend_service.sdcpp_video_runtime import SdCppVideoEngine

        seen = {}
        real_run = SdCppVideoEngine._run_subprocess

        def run(engine, *, args, config, output_path, env=None):
            # The resized stills live in the run's temp folder: read their size before it is removed.
            from PIL import Image

            for flag in ("--init-img", "--end-img"):
                if flag in args:
                    with Image.open(args[args.index(flag) + 1]) as picture:
                        seen[flag] = picture.size
            return real_run(engine, args=args, config=config, output_path=output_path, env=env)

        with mock.patch("huggingface_hub.hf_hub_download", self._fake_download), \
                mock.patch("backend_service.sdcpp_video_runtime.platform.system", return_value="Darwin"), \
                mock.patch.object(SdCppVideoEngine, "_run_subprocess", run):
            SdCppVideoEngine().generate(config)
        return json.loads(self.record.read_text()), seen

    def test_a_start_still_is_i2va_at_the_clip_size(self):
        args, seen = self._run(self._config(startImagePath=self._still("start.png")))
        self.assertIn("--init-img", args)
        self.assertNotIn("--end-img", args)
        self.assertEqual(seen["--init-img"], (864, 480))
        # The text-to-video command is unchanged around it.
        self.assertEqual(args[args.index("-o") + 2:], ["--init-img", args[args.index("--init-img") + 1]])

    def test_start_and_end_stills_are_fl2va(self):
        args, seen = self._run(self._config(startImagePath=self._still("start.png"),
                                            endImagePath=self._still("end.png", (480, 864))))
        self.assertLess(args.index("--init-img"), args.index("--end-img"))
        self.assertEqual(seen, {"--init-img": (864, 480), "--end-img": (864, 480)})

    def test_an_end_still_alone_is_refused_before_sd_runs(self):
        from backend_service.sdcpp_video_runtime import SdCppVideoEngine

        with mock.patch("huggingface_hub.hf_hub_download", self._fake_download):
            with self.assertRaisesRegex(RuntimeError, "needs a start frame"):
                SdCppVideoEngine().generate(self._config(endImagePath=self._still("end.png")))
        self.assertFalse(self.record.exists())

    def test_offload_only_off_macos(self):
        from backend_service.sdcpp_video_runtime import SdCppVideoEngine
        from backend_service.video_runtime import VideoGenerationConfig

        config = VideoGenerationConfig(
            modelId=H3_ID, modelName="MiniMax H3", repo=H3_GGUF_REPO, prompt="p", negativePrompt="",
            width=864, height=480, numFrames=56, fps=24, guidance=1.0, steps=8, seed=1,
        )
        with mock.patch("huggingface_hub.hf_hub_download", self._fake_download), \
                mock.patch("backend_service.sdcpp_video_runtime.platform.system", return_value="Linux"):
            SdCppVideoEngine().generate(config)
        self.assertEqual(json.loads(self.record.read_text())[-1], "--offload-to-cpu")

    def test_a_missing_file_is_an_error_not_a_download(self):
        from backend_service.sdcpp_video_runtime import SdCppVideoEngine
        from backend_service.video_runtime import VideoGenerationConfig

        def missing(repo_id, filename, local_files_only=False):
            assert local_files_only
            raise FileNotFoundError(filename)

        config = VideoGenerationConfig(
            modelId=H3_ID, modelName="MiniMax H3", repo=H3_GGUF_REPO, prompt="p", negativePrompt="",
            width=864, height=480, numFrames=56, fps=24, guidance=1.0, steps=8, seed=1,
        )
        with mock.patch("huggingface_hub.hf_hub_download", missing):
            with self.assertRaisesRegex(RuntimeError, "Download it from Video > Models"):
                SdCppVideoEngine().generate(config)
        self.assertFalse(self.record.exists())

    def test_frame_and_size_alignment(self):
        from backend_service.sdcpp_video_runtime import h3_shape

        self.assertEqual(h3_shape(864, 480, 1), (864, 480, 5))
        self.assertEqual(h3_shape(864, 480, 22), (864, 480, 22))
        self.assertEqual(h3_shape(865, 481, 23), (896, 512, 39))

    def test_h3_takes_a_start_and_an_end_still(self):
        from backend_service.helpers.media_input import picture_input, start_frame_support
        from backend_service.helpers.video import _find_video_variant

        row = _find_video_variant(H3_ID)
        self.assertIn("img2video", row["taskSupport"])
        self.assertEqual(start_frame_support(row), (True, True))
        self.assertEqual(picture_input(row, "video")["use"], "start")

    def test_shot_frames_cover_the_shot_at_24_fps_on_the_17k5_grid(self):
        from backend_service.helpers.generation_limits import shot_clip_frames

        # Counted at 24 fps whatever the project rate, rounded up so the beat cut trims rather than falls short.
        self.assertEqual(shot_clip_frames(H3_GGUF_REPO, 2.0, 30), 56)
        self.assertEqual(shot_clip_frames(H3_GGUF_REPO, 2.0, 24), 56)
        self.assertEqual(shot_clip_frames(H3_GGUF_REPO, 3.2, 24), 90)
        self.assertEqual(shot_clip_frames(H3_GGUF_REPO, 0.1, 24), 5)
        for seconds in (0.5, 1.0, 2.37, 4.0, 7.9, 10.0):
            frames = shot_clip_frames(H3_GGUF_REPO, seconds, 24)
            self.assertEqual((frames - 5) % 17, 0)
            self.assertGreaterEqual(frames / 24, seconds)
        # Past the 257-frame cap: the largest grid count under it (243 frames, about 10.1 s).
        self.assertEqual(shot_clip_frames(H3_GGUF_REPO, 12.0, 24), 243)

    def test_the_manager_sends_h3_to_sdcpp(self):
        from backend_service.sdcpp_video_runtime import requires_sdcpp

        self.assertTrue(requires_sdcpp(H3_GGUF_REPO))
        self.assertFalse(requires_sdcpp("Wan-AI/Wan2.1-T2V-1.3B-Diffusers"))


class StudioClipTests(unittest.TestCase):
    """A Studio film shot on MiniMax H3 goes in from its still (and end still), and its frames cover the shot."""

    def make(self, shot, still):
        from types import SimpleNamespace

        from backend_service.helpers.video import _find_video_variant
        from backend_service.storyboard import generators
        from backend_service.storyboard.models import Project

        project = Project(id="0123456789abcdef", name="p", shots=[shot])
        project.defaults.fps = 30
        sent = {}

        def locked(_request, body):
            sent["body"] = body
            return {"artifact": {"videoPath": "x.webm", "numFrames": body.numFrames, "fps": 24}}

        with mock.patch.object(generators, "_variant", return_value=_find_video_variant(H3_ID)), \
                mock.patch("backend_service.mcp_bridge.tools._recommended", return_value={}), \
                mock.patch("backend_service.routes.video._generate_video_locked", side_effect=locked):
            out = generators.studio_generators(SimpleNamespace(), "b1", self.folder)["make_clip"](shot, project, still)
        return sent["body"], out

    def setUp(self):
        from tests.storyboard_fixtures import png

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "proj"
        (self.folder / "media" / "s1").mkdir(parents=True)
        self.still = png(self.folder / "media" / "s1" / "still.png")
        png(self.folder / "media" / "s1" / "end.png")

    def test_a_shot_starts_from_its_still_and_ends_on_its_end_still(self):
        from backend_service.storyboard.models import Shot

        body, out = self.make(Shot(id="s1", seconds=3.2, motionPrompt="the singer turns", endImage="media/s1/end.png"),
                              self.still)
        self.assertEqual(body.modelId, H3_ID)
        self.assertEqual(body.startImagePath, str(self.still))
        self.assertTrue(body.endImagePath.endswith("end.png"))
        # A 3.2 s beat cut at 24 fps on the 17k+5 grid: 90 frames (3.75 s), trimmed back by the timeline.
        self.assertEqual(body.numFrames, 90)
        self.assertGreaterEqual(out[1]["measuredSeconds"], 3.2)

    @unittest.skipIf(os.name == "nt", "the E2E check reads the command line only off Windows")
    def test_the_e2e_image_to_video_check_passes(self):
        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from e2e_phases import rtx4090_pass

        with mock.patch("backend_service.storyboard.ffmpeg_bin.find_ffmpeg", return_value=("ffmpeg", "test")):
            self.assertEqual(rtx4090_pass.h3_image_to_video(None)[0], "pass")

    def test_a_text_shot_sends_no_still(self):
        from backend_service.storyboard.models import Shot

        body, _ = self.make(Shot(id="s1", seconds=2.0, motionPrompt="a city at night", startFrom="text"), self.still)
        self.assertIsNone(body.startImagePath)
        self.assertEqual(body.numFrames, 56)


class CatalogRowTests(unittest.TestCase):
    def test_row_carries_licence_gate_and_no_time(self):
        from backend_service.helpers.video import _find_video_variant, _video_repo_allow_patterns

        row = _find_video_variant(H3_ID)
        self.assertEqual(row["territoryGate"], KEY)
        self.assertTrue(row["licence"]["territoryRestricted"])
        self.assertEqual(row["licence"]["url"], licence_gate.H3_LICENCE_URL)
        self.assertNotIn("estimatedGenerationSeconds", row)
        self.assertNotIn("estimateRef", row)
        self.assertIn("not tested by the maintainers", row["note"].lower())
        self.assertIn("US$20 million", row["note"])
        # Pinned files only (about 35 GB), never the whole repo.
        self.assertEqual(_video_repo_allow_patterns(H3_GGUF_REPO), [H3_DIT_FILE, H3_TEXT_ENCODER_FILE, "README.md"])
        self.assertAlmostEqual(row["sizeGb"], 35.5, places=1)


if __name__ == "__main__":
    unittest.main()
