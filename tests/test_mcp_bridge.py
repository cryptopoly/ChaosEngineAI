import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.mcp_bridge import access
from backend_service.mcp_bridge.tools import TOOLS, validate


def rpc(client, method, params=None, rid=1, headers=None):
    body = {"jsonrpc": "2.0", "id": rid, "method": method}
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body, headers=headers or {})


def call(client, name, arguments=None, headers=None):
    response = rpc(client, "tools/call", {"name": name, "arguments": arguments or {}}, headers=headers)
    result = response.json()["result"]
    return result["isError"], result["content"][0]["text"]


class McpBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        patcher = mock.patch.object(access, "_path", lambda: Path(self.tmp.name) / "agent_access.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.client = TestClient(create_app(api_token="app-token"))

    def auth(self):
        return {"Authorization": f"Bearer {access.get_token()}"}

    def test_off_by_default_answers_without_token(self):
        init = rpc(self.client, "initialize", {"protocolVersion": "2025-03-26"}).json()["result"]
        self.assertEqual(init["protocolVersion"], "2025-03-26")
        self.assertEqual(len(rpc(self.client, "tools/list").json()["result"]["tools"]), len(TOOLS))
        is_error, text = call(self.client, "system_status")
        self.assertTrue(is_error)
        self.assertIn("Settings > Integrations > Agent access", text)

    def test_on_requires_token(self):
        access.set_enabled(True)
        self.assertEqual(rpc(self.client, "tools/list").status_code, 401)
        self.assertEqual(rpc(self.client, "tools/list", headers={"Authorization": "Bearer nope"}).status_code, 401)
        self.assertEqual(rpc(self.client, "tools/list", headers=self.auth()).status_code, 200)
        self.assertEqual(rpc(self.client, "ping", headers={"Authorization": "Bearer app-token"}).status_code, 200)

    def test_notification_and_unknown_method(self):
        response = self.client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(rpc(self.client, "nope").json()["error"]["code"], -32601)
        self.assertEqual(self.client.get("/mcp").status_code, 405)

    def test_a_token_with_odd_letters_is_refused_not_a_500(self):
        """AA-16: the comparison took ASCII only."""
        access.set_enabled(True)
        client = TestClient(create_app(api_token="app-token"), raise_server_exceptions=False)
        for token in ("caf\u00e9".encode(), "\u20ac\u00fc".encode(), b"\xff\xfe"):
            headers = {"Authorization": b"Bearer " + token}
            for method, path in (("POST", "/mcp"), ("GET", "/api/workspace"), ("GET", "/v1/models"), ("GET", "/api/agent/files?path=x")):
                self.assertEqual(client.request(method, path, headers=headers, json={}).status_code, 401, (path, token))

    def test_an_own_key_with_such_letters_works(self):
        client = TestClient(create_app(api_token="schl\u00fcssel-\u20ac"))
        for sent, code in (("schl\u00fcssel-\u20ac".encode(), 200), (b"schl?ssel-?", 401)):
            self.assertEqual(client.get("/v1/models", headers={"Authorization": b"Bearer " + sent}).status_code, code)

    def test_an_own_key_may_end_in_a_byte_that_reads_as_a_space(self):
        access.set_enabled(True)
        for key in ("cl\u00e9-voil\u00e0", "token\u00c5"):
            client = TestClient(create_app(api_token=key))
            for headers in ({"Authorization": b"Bearer " + key.encode()}, {"X-ChaosEngine-Token": key.encode()}):
                self.assertEqual(client.get("/v1/models", headers=headers).status_code, 200, (key, headers))
                self.assertEqual(rpc(client, "ping", headers=headers).status_code, 200, (key, headers))

    def test_waits_leave_the_threads_of_the_app_to_others(self):
        """A wait takes up to a minute. As many as the app has threads held up every other request, the health check too."""
        import asyncio
        import threading

        import anyio.to_thread
        import httpx

        from backend_service.mcp_bridge.jobs import STORE
        from backend_service.routes import agent

        access.set_enabled(True)
        over, waiting = threading.Event(), threading.Event()
        self.addCleanup(over.set)
        job = STORE.submit("storyboard", "a stand-in", lambda: (over.wait(60) and {} or {}, []))
        real = agent.handle_message

        def handle(message, request):
            if message["method"] == "tools/call":
                waiting.set()
            return real(message, request)

        async def ask() -> None:
            anyio.to_thread.current_default_thread_limiter().total_tokens = 1
            transport = httpx.ASGITransport(self.client.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1", headers=self.auth(), timeout=60) as client:
                wait = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": "wait_for_job", "arguments": {"job_id": job.id, "timeout_seconds": 60}}}
                for body in (wait, [wait]):
                    waiting.clear()
                    asked = asyncio.create_task(client.post("/mcp", json=body))
                    while not waiting.is_set():
                        await asyncio.sleep(0.01)
                    ping = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "ping"})
                    self.assertEqual((await asyncio.wait_for(ping, 20)).json()["result"], {})
                    self.assertEqual((await asyncio.wait_for(client.get("/api/health"), 20)).status_code, 200)
                    self.assertFalse(asked.done())
                    waits.append(asked)
                over.set()
                for asked in waits:
                    self.assertIn('\\"state\\": \\"done\\"', (await asked).text)

        waits: list[asyncio.Task] = []
        with mock.patch.object(agent, "handle_message", handle):
            asyncio.run(ask())

    def test_a_call_that_is_no_good_is_answered(self):
        """AA-16: a list or a text as ``params``, and brackets nested deep, ended in a 500."""
        access.set_enabled(True)
        client = TestClient(create_app(api_token="app-token"), raise_server_exceptions=False)
        for method in ("initialize", "ping", "tools/list", "tools/call", "resources/list"):
            for params in ([1], "text", 5):
                answer = rpc(client, method, params, headers=self.auth())
                self.assertEqual((answer.status_code, answer.json()["error"]["code"]), (200, -32602), (method, params))
        for arguments in ([1], "text", 5):
            answer = rpc(client, "tools/call", {"name": "system_status", "arguments": arguments}, headers=self.auth())
            self.assertTrue(answer.json()["result"]["isError"], arguments)
        deep = client.post("/mcp", content=b"[" * 100_000, headers=self.auth())
        self.assertEqual((deep.status_code, deep.json()["error"]["code"]), (400, -32700))

    def test_access_endpoint_round_trip(self):
        headers = {"Authorization": "Bearer app-token"}
        state = self.client.get("/api/agent/access", headers=headers).json()
        self.assertFalse(state["enabled"])
        self.assertEqual(state["stdioCommand"][-3:], ["--port", str(self.client.app.state.chaosengine.server_port), "mcp"])
        self.assertTrue(Path(state["stdioCommand"][-4]).is_file())
        on = self.client.post("/api/agent/access", json={"enabled": True}, headers=headers).json()
        self.assertTrue(on["enabled"])
        rotated = self.client.post("/api/agent/access", json={"rotateToken": True}, headers=headers).json()
        self.assertNotEqual(rotated["token"], on["token"])
        self.assertTrue(rotated["mcpUrl"].endswith("/mcp"))

    def test_the_access_card_says_whether_other_computers_reach_the_server(self):
        """AA-21: the Settings card told everybody "only on this computer", with LAN access on too."""
        headers = {"Authorization": "Bearer app-token"}
        self.assertFalse(self.client.get("/api/agent/access", headers=headers).json()["remoteAccess"])
        self.client.app.state.chaosengine_check_host = False  # what a bind to every address sets
        self.assertTrue(self.client.get("/api/agent/access", headers=headers).json()["remoteAccess"])

    def test_bad_input_is_a_readable_tool_error(self):
        access.set_enabled(True)
        for name, args, needle in (
            ("generate_image", {}, "missing required argument 'prompt'"),
            ("generate_image", {"prompt": "x", "width": 99999}, "between"),
            ("recommend_models", {"kind": "audio"}, "one of"),
            ("job_status", {"job_id": 5}, "must be string"),
            ("system_status", {"extra": 1}, "unknown argument"),
        ):
            is_error, text = call(self.client, name, args, self.auth())
            self.assertTrue(is_error, name)
            self.assertIn(needle, text)

    def test_every_schema_is_well_formed(self):
        for tool in TOOLS:
            schema = tool["inputSchema"]
            self.assertEqual(schema["type"], "object")
            for required in schema["required"]:
                self.assertIn(required, schema["properties"])
            self.assertIsNone(validate(schema, {r: _sample(schema["properties"][r]) for r in schema["required"]}))

    def test_system_status_and_recommend(self):
        access.set_enabled(True)
        is_error, text = call(self.client, "system_status", headers=self.auth())
        self.assertFalse(is_error)
        self.assertIn("freeMemoryGb", text)
        is_error, text = call(self.client, "recommend_models", {"kind": "image"}, self.auth())
        self.assertFalse(is_error)
        self.assertIn('"models"', text)
        self.assertIn("Images > Models", text)

    def test_generate_image_runs_job_to_a_path(self):
        access.set_enabled(True)
        row = {"id": "black-forest-labs/FLUX.1-schnell", "fit": "fits"}
        artifact = {"imagePath": "/tmp/x.png", "width": 512, "height": 512, "seed": 4,
                    "modelName": "FLUX", "durationSeconds": 1.0, "runtimeNote": "Rendered at 512x512"}
        with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[row]), \
                mock.patch("backend_service.routes.images._generate_image_locked", return_value={"artifacts": [artifact]}):
            is_error, text = call(self.client, "generate_image", {"prompt": "red cube", "width": 500}, self.auth())
            self.assertFalse(is_error, text)
            job_id = _field(text, "jobId")
            is_error, text = call(self.client, "wait_for_job", {"job_id": job_id, "timeout_seconds": 5}, self.auth())
        self.assertIn('"state": "done"', text)
        self.assertIn("/tmp/x.png", text)
        self.assertIn("Rendered at 512x512", text)

    def test_image_steps_fall_back_to_the_rows_own_default(self):
        # B1333: Storyboard stills on FLUX 3 Klein ran the request's 24 steps when the row had no recommended settings.
        access.set_enabled(True)
        row = {"id": "black-forest-labs/FLUX.1-dev-hyper-sd-8step", "fit": "fits"}
        seen = {}

        def fake(request, body):
            seen["body"] = body
            return {"artifacts": [{"imagePath": "/tmp/i.png", "width": 1, "height": 1}]}

        with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[row]), \
                mock.patch("backend_service.mcp_bridge.tools._recommended", return_value={}), \
                mock.patch("backend_service.routes.images._generate_image_locked", side_effect=fake):
            _, text = call(self.client, "generate_image", {"prompt": "x"}, self.auth())
            call(self.client, "wait_for_job", {"job_id": _field(text, "jobId"), "timeout_seconds": 5}, self.auth())
        self.assertEqual(seen["body"].steps, 8)

    def test_model_name_from_list_models_is_taken_for_its_id(self):
        # A chat model passed "LTX-2.5" (the name list_models shows) and the render was refused (review F).
        from backend_service.mcp_bridge.tools import _id_for_model_name

        rows = [
            {"id": "dgrauet/ltx-2.5-mlx-q4", "name": "LTX-2.5 · distilled q4 (ltx-2-mlx)", "family": "LTX-2"},
            {"id": "other/wan", "name": "Wan 2.1 I2V", "family": "Wan"},
        ]
        self.assertEqual(_id_for_model_name(rows, "LTX-2.5"), "dgrauet/ltx-2.5-mlx-q4")
        self.assertEqual(_id_for_model_name(rows, "ltx-2.5 · distilled q4 (ltx-2-mlx)"), "dgrauet/ltx-2.5-mlx-q4")
        self.assertEqual(_id_for_model_name(rows, "Flux"), "Flux")  # no match: unchanged, the caller refuses
        two = rows + [{"id": "x/ltx-q8", "name": "LTX-2.5 q8", "family": "LTX-2"}]
        self.assertEqual(_id_for_model_name(two, "LTX-2.5"), "LTX-2.5")  # ambiguous: unchanged

    def test_generate_image_without_model_points_to_recommend(self):
        access.set_enabled(True)
        with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[]):
            is_error, text = call(self.client, "generate_image", {"prompt": "x"}, self.auth())
        self.assertTrue(is_error)
        self.assertIn("recommend_models", text)
        self.assertIn("Images > Models", text)

    def test_failed_job_carries_the_refusal(self):
        from fastapi import HTTPException

        access.set_enabled(True)
        row = {"id": "black-forest-labs/FLUX.1-schnell", "fit": "fits"}
        refusal = HTTPException(status_code=503, detail="Only 2.0 GB free; need 9.0 GB.")
        with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[row]), \
                mock.patch("backend_service.routes.images._generate_image_locked", side_effect=refusal):
            _, text = call(self.client, "generate_image", {"prompt": "x"}, self.auth())
            _, text = call(self.client, "wait_for_job", {"job_id": _field(text, "jobId"), "timeout_seconds": 5}, self.auth())
        self.assertIn('"state": "failed"', text)
        self.assertIn("Only 2.0 GB free", text)

    def test_video_seconds_become_valid_frames(self):
        access.set_enabled(True)
        row = {"id": "Lightricks/LTX-Video", "fit": "fits"}
        seen = {}

        def fake(request, body):
            seen["frames"] = body.numFrames
            return {"artifact": {"videoPath": "/tmp/c.mp4", "width": 768, "height": 512,
                                 "clipDurationSeconds": 4.0, "hasAudio": False}}

        with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[row]), \
                mock.patch("backend_service.routes.video._generate_video_locked", side_effect=fake):
            _, text = call(self.client, "generate_video", {"prompt": "waves", "seconds": 3}, self.auth())
            _, text = call(self.client, "wait_for_job", {"job_id": _field(text, "jobId"), "timeout_seconds": 5}, self.auth())
        self.assertEqual((seen["frames"] - 1) % 8, 0)
        self.assertIn("Frame count 72 changed", text)

    def test_video_start_image_is_passed_and_shapes_the_clip(self):
        from PIL import Image

        access.set_enabled(True)
        row = {"id": "dgrauet/ltx-2.5-mlx-q4", "fit": "fits"}
        seen = {}

        def fake(request, body):
            seen["body"] = body
            return {"artifact": {"videoPath": "/tmp/c.mp4", "width": 1, "height": 1}}

        with tempfile.TemporaryDirectory() as tmp:
            poster = Path(tmp) / "poster.png"
            Image.new("RGB", (768, 1152), "blue").save(poster)  # portrait 2:3
            with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[row]), \
                    mock.patch("backend_service.mcp_bridge.files.output_roots", return_value=[Path(tmp).resolve()]), \
                    mock.patch("backend_service.routes.video._generate_video_locked", side_effect=fake):
                _, text = call(self.client, "generate_video", {"prompt": "x", "seconds": 3, "start_image": str(poster)}, self.auth())
                _, done = call(self.client, "wait_for_job", {"job_id": _field(text, "jobId"), "timeout_seconds": 5}, self.auth())
        body = seen["body"]
        self.assertEqual(body.startImagePath, str(poster.resolve()))
        self.assertLess(body.width, body.height)  # portrait follows the image
        self.assertEqual((body.width % 64, body.height % 64), (0, 0))
        self.assertIn("follows the start image", done)

    def test_video_image_errors_are_readable(self):
        access.set_enabled(True)
        ltx = {"id": "dgrauet/ltx-2.5-mlx-q4", "fit": "fits"}
        other = {"id": "Lightricks/LTX-Video", "fit": "fits"}
        with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[ltx]):
            is_error, text = call(self.client, "generate_video", {"prompt": "x", "start_image": "/nope.png"}, self.auth())
            self.assertTrue(is_error)
            self.assertIn("upload_file", text)
            is_error, text = call(self.client, "generate_video", {"prompt": "x", "end_image": "upload:000000000000"}, self.auth())
            self.assertTrue(is_error)
            self.assertIn("not found", text)
        with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[other]):
            is_error, text = call(self.client, "generate_video", {"prompt": "x", "start_image": "/nope.png"}, self.auth())
            self.assertTrue(is_error)
            self.assertIn("cannot start from an image", text)

    def test_image_reference_is_passed_and_shapes_the_image(self):
        from PIL import Image

        access.set_enabled(True)
        row = {"id": "black-forest-labs/flux-3-image-klein-mflux", "fit": "fits"}
        seen = {}

        def fake(request, body):
            seen["body"] = body
            return {"artifacts": [{"imagePath": "/tmp/i.png", "width": 1, "height": 1}]}

        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.png"
            Image.new("RGB", (768, 1152), "blue").save(ref)
            with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[row]), \
                    mock.patch("backend_service.mcp_bridge.files.output_roots", return_value=[Path(tmp).resolve()]), \
                    mock.patch("backend_service.routes.images._generate_image_locked", side_effect=fake):
                _, text = call(self.client, "generate_image", {"prompt": "x", "reference_images": [str(ref)]}, self.auth())
                _, done = call(self.client, "wait_for_job", {"job_id": _field(text, "jobId"), "timeout_seconds": 5}, self.auth())
        body = seen["body"]
        self.assertEqual(body.referenceImagePaths, [str(ref.resolve())])
        self.assertLess(body.width, body.height)
        self.assertIn("follows the first reference", done)

    def test_image_reference_errors_are_readable(self):
        access.set_enabled(True)
        for model, refs, needle in (
            ("speridlabs/iris-3b-mflux", ["upload:000000000000"], "cannot take a reference image"),
            ("black-forest-labs/FLUX.1-dev-mflux", ["upload:000000000000"], "not found"),
            ("black-forest-labs/FLUX.1-dev-mflux", ["/nope.png"], "upload_file"),
            ("black-forest-labs/FLUX.1-dev-mflux", ["upload:000000000000", "upload:000000000001"], "takes 1 reference image"),
        ):
            with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[{"id": model, "fit": "fits"}]):
                is_error, text = call(self.client, "generate_image", {"prompt": "x", "reference_images": refs}, self.auth())
            self.assertTrue(is_error)
            self.assertIn(needle, text)

    def test_agent_inputs_outside_the_output_folders_are_refused(self):
        # Security review 2026-12-02: an agent naming any picture or sound on the disk could have it read into a job.
        # Like the Storyboard tools, only upload handles and the app's own outputs go in, and a file that exists
        # outside them gets the same answer as one that does not.
        from PIL import Image

        access.set_enabled(True)
        rows = {"image": {"id": "black-forest-labs/flux-3-image-klein-mflux", "fit": "fits"},
                "video": {"id": "dgrauet/ltx-2.5-mlx-q4", "fit": "fits"}}
        with tempfile.TemporaryDirectory() as outputs, tempfile.TemporaryDirectory() as private:
            secret = Path(private) / "secret.png"
            Image.new("RGB", (64, 64), "red").save(secret)
            sound = Path(private) / "secret.wav"
            sound.write_bytes(b"RIFF0000WAVE")
            missing = str(Path(private) / "missing.png")
            cases = (
                ("video", "generate_video", {"prompt": "x", "start_image": str(secret)}, {"prompt": "x", "start_image": missing}),
                ("video", "generate_video", {"prompt": "x", "end_image": str(secret)}, {"prompt": "x", "end_image": missing}),
                ("image", "generate_image", {"prompt": "x", "reference_images": [str(secret)]},
                 {"prompt": "x", "reference_images": [missing]}),
                ("image", "transcribe", {"path": str(sound)}, {"path": missing}),
            )
            with mock.patch("backend_service.mcp_bridge.files.output_roots", return_value=[Path(outputs).resolve()]), \
                    mock.patch("backend_service.mcp_bridge.jobs.STORE.submit") as submit:
                for kind, name, present, absent in cases:
                    with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[rows[kind]]):
                        is_error, text = call(self.client, name, present, self.auth())
                        self.assertTrue(is_error, name)
                        self.assertIn("upload_file", text)
                        _, other = call(self.client, name, absent, self.auth())
                        self.assertEqual(text, other, name)  # nothing says whether the outside file exists
                submit.assert_not_called()

    def test_legacy_access_file_is_moved_not_copied(self):
        # D0157 copied the data-folder file into the profile but left the token behind in a possibly synced folder.
        import json

        legacy = Path(self.tmp.name) / "data" / "agent_access.json"
        legacy.parent.mkdir()
        legacy.write_text(json.dumps({"enabled": True, "token": "old-token"}), encoding="utf-8")
        with mock.patch.object(access, "_legacy_path", return_value=legacy):
            self.assertEqual(access.get_token(), "old-token")
            self.assertTrue(access.is_enabled())
            self.assertFalse(legacy.exists())
            # A copy an earlier build already carried over and left behind goes too.
            legacy.write_text(json.dumps({"token": "stale"}), encoding="utf-8")
            self.assertEqual(access.get_token(), "old-token")
            self.assertFalse(legacy.exists())
            # An unreadable legacy file with no profile file is left alone and gives nothing.
            (Path(self.tmp.name) / "agent_access.json").unlink()
            legacy.write_text("not json", encoding="utf-8")
            self.assertFalse(access.is_enabled())
            self.assertTrue(legacy.exists())

    def test_list_models_flags_image_input(self):
        from backend_service.mcp_bridge import models as bridge_models

        variants = [{"id": "dgrauet/ltx-2.5-mlx-q4", "repo": "dgrauet/ltx-2.5-mlx-q4", "name": "LTX", "availableLocally": True, "fit": {"status": "fits"}, "taskSupport": ["txt2video"]},
                    {"id": "Lightricks/LTX-Video", "repo": "Lightricks/LTX-Video", "name": "Old", "availableLocally": True, "fit": {"status": "fits"}, "taskSupport": ["txt2video"]}]
        with mock.patch.object(bridge_models, "_families", return_value=[{"name": "F", "variants": variants}]):
            rows = {r["id"]: r for r in bridge_models.installed_models(object(), "video")}
        self.assertTrue(rows["dgrauet/ltx-2.5-mlx-q4"]["acceptsImageInput"])
        self.assertFalse(rows["Lightricks/LTX-Video"]["acceptsImageInput"])

    def test_installed_image_models_skip_sdcpp_rows_without_the_sd_binary(self):
        """FU-612: weights on disk are not enough for an sd.cpp row; with no `sd` Automatic must pick a runnable one."""
        from backend_service.mcp_bridge import models as bridge_models

        base = {"availableLocally": True, "fit": {"status": "fits"}, "taskSupport": ["txt2img"]}
        variants = [{**base, "id": "a/sdcpp-row", "repo": "a/sdcpp-row", "name": "Sd", "engine": "sdcpp"},
                    {**base, "id": "b/diffusers-row", "repo": "b/diffusers-row", "name": "Df"}]
        with mock.patch.object(bridge_models, "_families", return_value=[{"name": "F", "variants": variants}]):
            with mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=None):
                missing = [r["id"] for r in bridge_models.installed_models(object(), "image")]
            with mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=Path("sd.exe")):
                present = [r["id"] for r in bridge_models.installed_models(object(), "image")]
        self.assertEqual(missing, ["b/diffusers-row"])
        self.assertEqual(present, ["a/sdcpp-row", "b/diffusers-row"])

    def test_installed_image_models_skip_nunchaku_rows_without_the_package(self):
        """A Nunchaku INT4 row has no standard transformer to fall back to: without the package Automatic picked it
        as the fastest still model and every Storyboard draft failed (RTX 4090 E2E phase 20, 2026-12-09)."""
        from types import SimpleNamespace

        from backend_service.mcp_bridge import models as bridge_models
        from backend_service.mcp_bridge import tools as bridge_tools
        from backend_service.mcp_bridge.tools import ToolError

        base = {"availableLocally": True, "fit": {"status": "fits"}, "taskSupport": ["txt2img"]}
        variants = [{**base, "id": "a/int4-row", "repo": "a/base", "name": "Int4", "nunchakuRepo": "a/int4"},
                    {**base, "id": "b/diffusers-row", "repo": "b/diffusers-row", "name": "Df"}]
        ctx = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        with mock.patch.object(bridge_models, "_families", return_value=[{"name": "F", "variants": variants}]):
            with mock.patch("backend_service.inference.accelerators.nunchaku_available", return_value=False):
                missing = [r["id"] for r in bridge_models.installed_models(object(), "image")]
                with self.assertRaises(ToolError) as refused:
                    bridge_tools._pick_variant(ctx, "image", "a/int4-row")
            with mock.patch("backend_service.inference.accelerators.nunchaku_available", return_value=True):
                present = [r["id"] for r in bridge_models.installed_models(object(), "image")]
        self.assertEqual(missing, ["b/diffusers-row"])
        self.assertEqual(present, ["a/int4-row", "b/diffusers-row"])
        self.assertIn("is downloaded, but it cannot run here", str(refused.exception))
        self.assertIn("Nunchaku engine", str(refused.exception))

    def test_a_downloaded_sdcpp_row_without_the_sd_binary_says_the_engine_is_missing(self):
        """The weights are on disk, so "not an installed image model" sent people to download them again."""
        from types import SimpleNamespace

        from backend_service.mcp_bridge import models as bridge_models
        from backend_service.mcp_bridge import tools as bridge_tools
        from backend_service.mcp_bridge.tools import ToolError

        base = {"availableLocally": True, "fit": {"status": "fits"}, "taskSupport": ["txt2img"]}
        variants = [{**base, "id": "a/sdcpp-row", "repo": "a/sdcpp-row", "name": "Sd", "engine": "sdcpp"},
                    {**base, "id": "b/diffusers-row", "repo": "b/diffusers-row", "name": "Df"}]
        ctx = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())))
        with mock.patch.object(bridge_models, "_families", return_value=[{"name": "F", "variants": variants}]), \
                mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=None):
            with self.assertRaises(ToolError) as missing_engine:
                bridge_tools._pick_variant(ctx, "image", "a/sdcpp-row")
            with self.assertRaises(ToolError) as unknown:
                bridge_tools._pick_variant(ctx, "image", "c/not-downloaded")
        self.assertIn("is downloaded, but it cannot run here", str(missing_engine.exception))
        self.assertIn("stable-diffusion.cpp engine, which is not installed", str(missing_engine.exception))
        self.assertIn("is not an installed image model", str(unknown.exception))

    def test_cancel_queued_job(self):
        from backend_service.helpers.job_queue import HEAVY_JOBS

        access.set_enabled(True)
        holder = HEAVY_JOBS.enqueue("video", "ui", "busy")
        HEAVY_JOBS.wait_turn(holder)
        row = {"id": "black-forest-labs/FLUX.1-schnell", "fit": "fits"}
        try:
            with mock.patch("backend_service.mcp_bridge.models.installed_models", return_value=[row]):
                _, text = call(self.client, "generate_image", {"prompt": "x"}, self.auth())
            job_id = _field(text, "jobId")
            _, status = call(self.client, "job_status", {"job_id": job_id}, self.auth())
            self.assertIn('"queuePosition": 1', status)
            _, text = call(self.client, "cancel_job", {"job_id": job_id}, self.auth())
            _, text = call(self.client, "wait_for_job", {"job_id": job_id, "timeout_seconds": 5}, self.auth())
            self.assertIn('"state": "cancelled"', text)
        finally:
            HEAVY_JOBS.release(holder)


def _sample(spec):
    return {"string": "x", "integer": 1, "number": 1, "boolean": True}[spec["type"]] if "enum" not in spec else spec["enum"][0]


def _field(text, name):
    import json

    return json.loads(text)[name]


if __name__ == "__main__":
    unittest.main()


class ToolRoutingDescriptionTests(unittest.TestCase):
    """Section 5 of the RTX 4090 test: a model asked for posters made empty Storyboard projects and claimed renders."""

    def test_generate_image_says_what_it_is_for_and_where_film_stills_come_from(self):
        from backend_service.mcp_bridge.tools import TOOLS

        text = next(t for t in TOOLS if t["name"] == "generate_image")["description"]
        self.assertIn("poster", text)
        self.assertIn("storyboard_generate", text)
        self.assertLessEqual(len(text), 220)

    def test_the_server_instructions_keep_posters_out_of_film_projects(self):
        from backend_service.mcp_bridge.protocol import INSTRUCTIONS

        self.assertIn("A poster or any single picture is generate_image, never a film project", INSTRUCTIONS)
        self.assertIn("starts empty", INSTRUCTIONS)


class TooLargeMusicModelTests(unittest.TestCase):
    """A music model on the disk that is too large here is said to be that, never "Nothing installed" (M1)."""

    TURBO = "ACE-Step/Ace-Step1.5"

    def setUp(self):
        from backend_service.helpers import hardware_class, music
        from backend_service.mcp_bridge import models

        self.models = models
        self.ctx = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(chaosengine=object())), request=None)
        self.submitted = []
        self.memory = 16.0
        real = music.music_model_payloads

        def payloads(hardware=None):
            families = real(hardware_class.HardwareClass("apple", f"apple-{self.memory:.0f}", "Mac", self.memory, self.memory * 2 / 3))
            for variant in (v for family in families for v in family["variants"]):
                variant.update(availableLocally=variant["id"] == self.TURBO, missingRequires=[])
            return families

        for patch in (
            mock.patch.object(music, "music_model_payloads", side_effect=payloads),
            mock.patch("backend_service.music_runtime.readiness_error",
                       side_effect=lambda v: None if v["id"] == self.TURBO else f"{v['name']} is not downloaded yet."),
            mock.patch("backend_service.mcp_bridge.music_tools.STORE", SimpleNamespace(submit=lambda *a, **k: self.submitted.append(a[1]))),
            mock.patch("backend_service.mcp_bridge.music_tools._submitted", side_effect=lambda job: {}),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _make(self, **args):
        from backend_service.mcp_bridge.music_tools import make_music

        return make_music(self.ctx, {"caption": "slow piano", "instrumental": True, "seconds": 30, **args})

    def test_the_agent_hears_that_it_is_too_large_and_only_a_named_one_is_used(self):
        from backend_service.keep_going.project_state import no_music_model
        from backend_service.mcp_bridge.tools import ToolError, list_models

        for self.memory in (24.0, 32.0):
            self.submitted.clear()
            listed = list_models(self.ctx, {"kind": "music"})
            self.assertEqual((listed["ids"], [row["id"] for row in listed["tooLarge"]]), ([], [self.TURBO]))
            with self.assertRaises(ToolError) as refused:
                self._make()
            for reason in (listed["hint"], no_music_model(), str(refused.exception)):
                self.assertRegex(reason, r"ACE-Step 1.5 turbo is downloaded\. It is probably too large for this computer: it takes about "
                                         r"22.9 GB, and a model can use about [\d.]+ GB here\.")
                self.assertNotIn("nstalled", reason)
            self.assertEqual(self.submitted, [])
            self._make(model=self.TURBO)
            self.assertEqual(self.submitted, ["30 s instrumental"])
        self.memory = 16.0  # less than the model takes: the check before the run refuses it always
        self.submitted.clear()
        with self.assertRaisesRegex(ToolError, "more than all the memory of this computer, so it cannot run here"):
            self._make(model=self.TURBO)
        self.assertEqual(self.submitted, [])

    def test_one_that_fits_is_used_and_one_that_is_not_here_is_not_installed(self):
        from backend_service.keep_going.project_state import no_music_model
        from backend_service.mcp_bridge.tools import ToolError

        self.memory = 64.0
        self.assertIsNone(no_music_model())
        self._make()
        self.assertEqual(self.submitted, ["30 s instrumental"])
        with self.assertRaisesRegex(ToolError, "'org/none' is not an installed music model. Installed: ACE-Step/Ace-Step1.5"):
            self._make(model="org/none")


class MusicRefusalPathTests(unittest.TestCase):
    """FU-534: the weight-copy refusal reaches an agent without local folders or drives."""

    def test_the_copy_notice_loses_its_folders_for_an_agent(self):
        from fastapi import HTTPException

        from backend_service.mcp_bridge.jobs import _readable
        from backend_service.mcp_bridge.music_tools import agent_safe_refusals

        detail = {
            "message": "Setting up the music model needs 2 weight file(s) copied into C:\\Users\\someone\\music\\checkpoints",
            "needsCopy": True, "fileCount": 2, "totalBytes": 3 * 1024 ** 3,
            "source": "D:\\hf-cache\\models--x", "target": "C:\\Users\\someone\\music\\checkpoints",
            "sourceDrive": "D:", "targetDrive": "C:",
        }
        with self.assertRaises(RuntimeError) as caught:
            with agent_safe_refusals():
                raise HTTPException(status_code=409, detail=detail)
        text = _readable(caught.exception)
        self.assertIn("2 weight file(s)", text)
        self.assertIn("3.0 GB", text)
        for leak in ("someone", "hf-cache", "C:", "D:", "checkpoints"):
            self.assertNotIn(leak, text)

    def test_other_refusals_pass_through_unchanged(self):
        from fastapi import HTTPException

        from backend_service.mcp_bridge.music_tools import agent_safe_refusals

        with self.assertRaises(HTTPException) as caught:
            with agent_safe_refusals():
                raise HTTPException(status_code=409, detail="The music pack is not installed.")
        self.assertEqual(caught.exception.detail, "The music pack is not installed.")
