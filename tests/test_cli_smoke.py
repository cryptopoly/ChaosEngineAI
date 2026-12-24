"""Smoke tests for scripts/chaosengine-cli.

Exercises argument parsing + happy-path HTTP shape against a mocked server
spun up via ``urllib`` monkeypatch — no real backend boot. The CLI itself
uses only stdlib (urllib + argparse), so we can import it as a module and
drive ``main([...])`` directly.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock


_CLI_PATH = Path(__file__).parent.parent / "scripts" / "chaosengine-cli"


def _load_cli_module():
    # The CLI is shebang-only (no .py extension), so importlib's
    # extension-based detection misses it — use SourceFileLoader directly.
    from importlib.machinery import SourceFileLoader

    loader = SourceFileLoader("chaosengine_cli", str(_CLI_PATH))
    spec = importlib.util.spec_from_loader("chaosengine_cli", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


cli = _load_cli_module()


class _FakeResp:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        for line in self._body.splitlines(keepends=True):
            yield line


def _mock_urlopen(responses: dict[str, _FakeResp]):
    """Return a urlopen replacement that maps URL → response."""

    def _opener(req, timeout=None):  # noqa: ARG001
        url = req.full_url if hasattr(req, "full_url") else req
        if url in responses:
            return responses[url]
        # Wildcard fallback for path-only match
        for key, resp in responses.items():
            if url.endswith(key):
                return resp
        raise AssertionError(f"unexpected URL: {url}")

    return _opener


class CLIParserTests(unittest.TestCase):
    def test_parser_supports_all_subcommands(self) -> None:
        parser = cli.build_parser()
        for cmd in [
            ["serve"],
            ["status"],
            ["health"],
            ["runtime"],
            ["load", "Qwen/Qwen3.5-7B"],
            ["unload"],
            ["unload", "some/ref"],
            ["prompt", "hi"],
            ["chat"],
            ["chat", "Qwen/Qwen3.5-7B", "--system", "Be brief"],
            ["bench", "Qwen/Qwen3.5-7B"],
            ["mtplx-install"],
            ["mtplx-install", "--wait"],
            ["mtplx-status"],
            ["tensorfold-install"],
            ["tensorfold-install", "--wait"],
            ["tensorfold-status"],
            ["mflux-install"],
            ["mflux-install", "--wait"],
            ["mflux-status"],
            ["call", "GET", "/api/health"],
            ["call", "POST", "/api/models/load", "--body", "{}"],
            ["routes"],
            ["routes", "--filter", "/api/images"],
            ["openapi"],
            ["search", "qwen"],
            ["hub-search", "qwen"],
            ["hub-files", "Qwen/Qwen3.6-27B"],
            ["list-weights", "/some/path"],
            ["download", "foo/bar"],
            ["download-status"],
            ["download-cancel", "foo/bar"],
            ["download-delete", "foo/bar"],
            ["convert", "--output", "/tmp/out"],
            ["reveal", "/some/path"],
            ["delete-model", "/some/path"],
            ["quantized-variants", "foo/bar"],
            ["chat-cancel", "session-1"],
            ["session-create"],
            ["session-delete", "s1"],
            ["session-fork", "s1", "--at", "3"],
            ["session-variant", "s1", "--message-index", "2", "--ref", "foo/bar"],
            ["session-delve", "s1", "--message-index", "2"],
            ["session-documents", "s1"],
            ["server-status"],
            ["server-shutdown"],
            ["server-logs"],
            ["server-events"],
            ["image-generate", "neon city"],
            ["image-progress"],
            ["image-cancel"],
            ["image-outputs"],
            ["image-runtime"],
            ["image-unload"],
            ["image-library"],
            ["image-catalog"],
            ["video-generate", "city skyline"],
            ["video-progress"],
            ["video-cancel"],
            ["video-outputs"],
            ["video-runtime"],
            ["video-library"],
            ["video-catalog"],
            ["cuda-torch-install"],
            ["gpu-bundle-install"],
            ["gpu-bundle-status"],
            ["gpu-bundle-info"],
            ["setup-install-package", "sageattention"],
            ["setup-install-system-package", "ffmpeg"],
            ["setup-refresh"],
            ["turbo-update-check"],
            ["diagnostics-snapshot"],
            ["diagnostics-log-tail"],
            ["diagnostics-reextract"],
            ["gpu-status"],
            ["metrics-gpu"],
            ["cache-preview", "foo/bar"],
            ["settings-get"],
            ["settings-storage-get"],
            ["workspaces-list"],
            ["tools-list"],
            ["adapters-list"],
            ["finetuning-status"],
            ["auth-session"],
            # HTML challenges
            ["challenges-list"],
            ["challenges-get", "c1"],
            ["challenges-file", "c1", "a"],
            ["challenges-create", "--body", "{}"],
            ["challenges-open-file", "/some/file"],
            ["challenges-repair", "c1", "a"],
            ["challenges-retry", "c1", "a"],
            ["challenges-validate", "c1", "a", "--body", "{}"],
            ["challenges-delete", "c1"],
            # Image/video download
            ["image-download", "foo/bar"],
            ["image-download-status"],
            ["image-download-cancel", "foo/bar"],
            ["image-download-delete", "foo/bar"],
            ["video-download", "foo/bar"],
            ["video-download-status"],
            ["video-download-cancel", "foo/bar"],
            ["video-download-delete", "foo/bar"],
            # Output artifacts
            ["image-output-get", "a1"],
            ["image-output-delete", "a1"],
            ["video-output-get", "v1"],
            ["video-output-file", "v1"],
            ["video-output-delete", "v1"],
            # Workspaces
            ["workspaces-rename", "w1", "--name", "new"],
            ["workspaces-delete", "w1"],
            ["workspaces-document-delete", "w1", "d1"],
            # Session extras
            ["session-rename", "s1", "--title", "Hi"],
            ["session-document-upload", "s1", "--body", "{}"],
            ["session-document-delete", "s1", "d1"],
            # Misc
            ["image-preload", "--model", "foo"],
            ["settings-storage-set", "--body", "{}"],
            ["settings-storage-move", "--destination", "/tmp"],
            ["settings-storage-move-status"],
            ["video-mlx-runtime"],
            ["v1-models"],
        ]:
            with self.subTest(cmd=cmd):
                args = parser.parse_args(cmd)
                self.assertTrue(callable(args.func))

    def test_load_defaults(self) -> None:
        args = cli.build_parser().parse_args(["load", "foo/bar"])
        self.assertEqual(args.ref, "foo/bar")
        self.assertEqual(args.backend, "auto")
        self.assertEqual(args.context, 32768)
        self.assertEqual(args.cache_strategy, "native")
        self.assertFalse(args.spec)
        self.assertFalse(args.vision)

    def test_load_with_overrides(self) -> None:
        args = cli.build_parser().parse_args([
            "load", "foo/bar", "--backend", "mlx", "--spec",
            "--context", "32768", "--cache-bits", "4",
        ])
        self.assertEqual(args.backend, "mlx")
        self.assertEqual(args.context, 32768)
        self.assertEqual(args.cache_bits, 4)
        self.assertTrue(args.spec)


class CLIStatusTests(unittest.TestCase):
    def test_status_extracts_runtime_and_system_keys(self) -> None:
        workspace_body = {
            "runtime": {
                "state": "loaded",
                "engine": "mtplx",
                "loadedModel": {"ref": "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed"},
                "runtimeNote": "MTPLX MTP speculative decoding active",
            },
            "system": {
                "platform": "Darwin",
                "arch": "arm64",
                "totalMemoryGb": 64.0,
                "availableMemoryGb": 32.0,
                "mtplx": {"available": True, "supportedModels": ["Qwen/Qwen3.6-27B"]},
                "dflash": {"available": False, "supportedModels": []},
            },
            "library": [{"name": "foo"}, {"name": "bar"}],
        }
        resp = _FakeResp(json.dumps(workspace_body).encode("utf-8"))
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/api/workspace": resp})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["status"])
        self.assertEqual(rc, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["runtime"]["state"], "loaded")
        self.assertEqual(payload["runtime"]["engine"], "mtplx")
        self.assertEqual(payload["libraryCount"], 2)
        self.assertTrue(payload["system"]["mtplx"]["available"])


class CLILoadTests(unittest.TestCase):
    def test_load_sends_expected_payload(self) -> None:
        captured: dict[str, dict] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({
                "runtime": {
                    "state": "loaded",
                    "engine": "mtplx",
                    "loadedModel": {
                        "ref": "Qwen/Qwen3.5-7B",
                        "path": "/Users/me/models/qwen",
                        "speculativeDecoding": True,
                    },
                    "runtimeNote": "ok",
                },
            }).encode("utf-8"))

        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main([
                    "load", "Qwen/Qwen3.5-7B",
                    "--backend", "mlx", "--spec", "--context", "16384",
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["url"], "http://127.0.0.1:8876/api/models/load")
        self.assertEqual(captured["body"]["modelRef"], "Qwen/Qwen3.5-7B")
        self.assertEqual(captured["body"]["backend"], "mlx")
        self.assertTrue(captured["body"]["speculativeDecoding"])
        self.assertEqual(captured["body"]["contextTokens"], 16384)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["state"], "loaded")
        self.assertEqual(payload["engine"], "mtplx")

    def test_load_propagates_http_error(self) -> None:
        import urllib.error

        def _opener(req, timeout=None):  # noqa: ARG001
            raise urllib.error.HTTPError(
                url=req.full_url, code=500,
                msg="boom", hdrs=None, fp=io.BytesIO(b'{"detail":"no MLX"}'),
            )

        err = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stderr", err):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(["load", "Qwen/Qwen3.5-7B"])
        self.assertNotEqual(ctx.exception.code, 0)
        self.assertIn("load failed", err.getvalue())


class CLICudaTorchInstallTests(unittest.TestCase):
    """The install request answers when pip is done: the CLI waits for it and prints that answer (SB-17)."""

    def _run(self, argv: list[str], answer) -> tuple[int, str, str, list[tuple[str, float]]]:
        calls: list[tuple[str, float]] = []

        def _opener(req, timeout=None):
            calls.append((req.full_url.split("/api/", 1)[1], timeout))
            if isinstance(answer, Exception):
                raise answer
            return _FakeResp(json.dumps(answer).encode("utf-8"))

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _opener), \
                mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", err):
            try:
                rc = cli.main(argv)
            except SystemExit as exc:
                rc = exc.code
        return rc, out.getvalue(), err.getvalue(), [c for c in calls if c[0].startswith("setup/")]

    def test_waits_as_long_as_the_app_and_prints_its_answer(self) -> None:
        answer = {"ok": True, "indexUrl": "https://download.pytorch.org/whl/cu126", "requiresRestart": True}
        for argv in (["cuda-torch-install"], ["cuda-torch-install", "--wait"]):
            rc, out, _err, calls = self._run(argv, answer)
            self.assertEqual((rc, json.loads(out)), (0, answer))
            self.assertEqual(calls, [("setup/install-cuda-torch", 900.0)])  # src/api/setup.ts installCudaTorch: 900000 ms

    def test_a_failed_install_is_printed_and_exits_1(self) -> None:
        answer = {"ok": False, "output": "No matching distribution", "noWheelForPython": True}
        rc, out, _err, _calls = self._run(["cuda-torch-install"], answer)
        self.assertEqual((rc, json.loads(out)), (1, answer))

    def test_no_answer_in_time_is_a_plain_error(self) -> None:
        rc, out, err, calls = self._run(["cuda-torch-install", "--timeout", "5"], TimeoutError("timed out"))
        self.assertEqual((rc, out, calls[0][1]), (1, "", 5.0))
        self.assertIn("No answer after 5 s", json.loads(err)["error"])

    def test_a_backend_that_goes_away_is_a_plain_error(self) -> None:
        gone = cli.http.client.RemoteDisconnected("Remote end closed connection without response")
        rc, out, err, _calls = self._run(["cuda-torch-install"], gone)
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("Remote end closed connection", json.loads(err)["error"])


class CLITimeoutTests(unittest.TestCase):
    def test_no_answer_in_time_is_a_plain_error_for_every_command(self) -> None:
        for argv in (["setup-refresh"], ["status"], ["gpu-bundle-install"]):
            err = io.StringIO()
            with self.subTest(argv=argv), mock.patch.object(sys, "stderr", err), \
                    mock.patch.object(cli.urllib.request, "urlopen", side_effect=TimeoutError("timed out")):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(argv)
                self.assertEqual(ctx.exception.code, 1)
                self.assertIn("did not answer in time", json.loads(err.getvalue())["error"])


class CLIDocstringTests(unittest.TestCase):
    def test_every_command_in_the_help_text_exists(self) -> None:
        """The list named server-start, server-stop and setup-install, which never existed."""
        listed = cli.__doc__.split("Typed shortcuts", 1)[1].split("All structured output", 1)[0].split(":", 1)[1]
        listed = listed.replace("(stdio relay for MCP clients)", "")
        real = next(a for a in cli.build_parser()._actions if hasattr(a, "choices") and isinstance(a.choices, dict)).choices
        self.assertEqual([word for word in listed.replace("/", " ").split() if word not in real], [])

    def test_bench_takes_the_backends_that_load_takes(self) -> None:
        self.assertEqual(cli.build_parser().parse_args(["bench", "a/b", "--backend", "vllm"]).backend, "vllm")


class CLIPromptTests(unittest.TestCase):
    def test_prompt_non_streaming_prints_text_and_metrics(self) -> None:
        # Real /api/chat/generate shape: { session, runtime, assistant: { text, metrics } }
        body = {
            "session": {"id": "s-1"},
            "runtime": {"state": "loaded"},
            "assistant": {
                "role": "assistant",
                "text": "Hello back!",
                "metrics": {
                    "tokS": 42.5,
                    "promptTokens": 5,
                    "completionTokens": 3,
                    "responseSeconds": 0.07,
                    "runtimeNote": "MTPLX active",
                    "finishReason": "stop",
                },
            },
        }
        resp = _FakeResp(json.dumps(body).encode("utf-8"))
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/api/chat/generate": resp})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["prompt", "hi", "--metrics"])
        self.assertEqual(rc, 0)
        output = out.getvalue()
        self.assertIn("Hello back!", output)
        # Metrics JSON appended after the text
        json_start = output.find("{")
        metrics = json.loads(output[json_start:])
        self.assertEqual(metrics["tokS"], 42.5)
        self.assertEqual(metrics["completionTokens"], 3)
        self.assertIn("MTPLX", metrics["runtimeNote"])

    def test_prompt_streaming_assembles_tokens(self) -> None:
        sse = (
            b"data: " + json.dumps({"phase": "generating"}).encode() + b"\n\n"
            b"data: " + json.dumps({"token": "Hello"}).encode() + b"\n\n"
            b"data: " + json.dumps({"token": " world"}).encode() + b"\n\n"
            b"data: " + json.dumps({"done": True, "tokS": 30.1, "completionTokens": 2}).encode() + b"\n\n"
        )
        resp = _FakeResp(sse)
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/api/chat/generate/stream": resp})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["prompt", "hi", "--stream", "--metrics"])
        self.assertEqual(rc, 0)
        output = out.getvalue()
        self.assertIn("Hello world", output)
        metrics = json.loads(output[output.find("{"):])
        self.assertEqual(metrics["tokS"], 30.1)
        self.assertEqual(metrics["completionTokens"], 2)


class CLIChatTests(unittest.TestCase):
    """The interactive `chat` command: one backend session, each turn sends only the new text."""

    def _run(self, lines: list[str], *, loaded: bool = True) -> tuple[int, str, list[dict[str, Any]]]:
        runtime = {"loadedModel": {"ref": "demo/model", "runtimeNote": "MLX"} if loaded else None}
        sse = (
            b"data: " + json.dumps({"reasoning": "hmm"}).encode() + b"\n\n"
            b"data: " + json.dumps({"token": "Hi"}).encode() + b"\n\n"
            b"data: " + json.dumps({"token": " there"}).encode() + b"\n\n"
            b"data: " + json.dumps({"done": True, "assistant": {"metrics": {"tokS": 12.5, "completionTokens": 2}}}).encode() + b"\n\n"
        )
        sent: list[dict[str, Any]] = []
        responses = {
            "/api/runtime": _FakeResp(json.dumps(runtime).encode()),
            "/api/chat/sessions": _FakeResp(json.dumps({"session": {"id": "s-1"}}).encode()),
            "/api/chat/generate/stream": _FakeResp(sse),
        }
        opener = _mock_urlopen(responses)

        def recording(req, timeout=None):
            if req.full_url.endswith("/api/chat/generate/stream"):
                sent.append(json.loads(req.data))
            return opener(req, timeout)

        out = io.StringIO()
        feed = iter(lines)

        def fake_input(*_args: Any) -> str:
            try:
                return next(feed)
            except StopIteration:
                raise EOFError from None

        with mock.patch.object(cli.urllib.request, "urlopen", recording), \
                mock.patch.object(sys, "stdout", out), \
                mock.patch("builtins.input", fake_input):
            try:
                rc = cli.main(["chat", "--metrics"])
            except SystemExit as exc:
                rc = int(exc.code or 0)
        return rc, out.getvalue(), sent

    def test_turns_reuse_one_session_and_print_the_reply(self) -> None:
        rc, output, sent = self._run(["hello", "again", "/exit"])
        self.assertEqual(rc, 0)
        self.assertEqual([m["prompt"] for m in sent], ["hello", "again"])
        self.assertEqual({m["sessionId"] for m in sent}, {"s-1"})
        self.assertIn("Hi there", output)
        self.assertIn("12.5 tok/s", output)
        self.assertNotIn("hmm", output)  # reasoning stays hidden unless asked for

    def test_system_command_applies_to_next_turn_and_blank_lines_are_skipped(self) -> None:
        _, _, sent = self._run(["/system Be brief", "", "hello", "/exit"])
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["systemPrompt"], "Be brief")

    def test_end_of_input_leaves_cleanly(self) -> None:
        rc, _, sent = self._run([])
        self.assertEqual(rc, 0)
        self.assertEqual(sent, [])

    def test_no_loaded_model_is_an_error(self) -> None:
        rc, _, sent = self._run(["hello"], loaded=False)
        self.assertNotEqual(rc, 0)
        self.assertEqual(sent, [])


class CLIUnloadTests(unittest.TestCase):
    def test_unload_no_ref(self) -> None:
        captured: dict[str, bytes | None] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["data"] = req.data
            return _FakeResp(json.dumps({"runtime": {"state": "idle"}}).encode())

        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["unload"])
        self.assertEqual(rc, 0)
        self.assertIsNone(captured["data"])
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["state"], "idle")

    def test_unload_with_ref_sends_body(self) -> None:
        captured: dict[str, dict] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"runtime": {"state": "idle"}}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["unload", "some/ref"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"], {"ref": "some/ref"})


class CLIMfluxTests(unittest.TestCase):
    def test_mflux_status_passthrough(self) -> None:
        body = {"installed": True, "version": "0.20.0", "supported": True}
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({
            "/api/setup/mflux-status": _FakeResp(json.dumps(body).encode("utf-8")),
        })):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["mflux-status"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["version"], "0.20.0")

    def test_mflux_install_no_wait_returns_the_job(self) -> None:
        body = {"id": "mflux-install", "phase": "preflight", "done": False}
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({
            "/api/setup/install-mflux": _FakeResp(json.dumps(body).encode("utf-8")),
            "/api/setup/install-mflux/status": _FakeResp(json.dumps(body).encode("utf-8")),
        })):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["mflux-install"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["id"], "mflux-install")


class CLITensorFoldTests(unittest.TestCase):
    def test_tensorfold_status_passthrough(self) -> None:
        body = {"installed": True, "version": "0.5.0", "supported": True, "venvPath": "/Users/x/.chaosengine/tensorfold-venv"}
        resp = _FakeResp(json.dumps(body).encode("utf-8"))
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/api/setup/tensorfold-status": resp})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["tensorfold-status"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["version"], "0.5.0")

    def test_tensorfold_install_no_wait_returns_the_job(self) -> None:
        body = {"id": "tensorfold-install", "phase": "preflight", "done": False}
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({
            "/api/setup/install-tensorfold": _FakeResp(json.dumps(body).encode("utf-8")),
            "/api/setup/install-tensorfold/status": _FakeResp(json.dumps(body).encode("utf-8")),
        })):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["tensorfold-install"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["id"], "tensorfold-install")

    def test_tensorfold_install_sends_the_requested_extras(self) -> None:
        bodies: list[dict] = []
        job = _FakeResp(json.dumps({"id": "tensorfold-install", "phase": "preflight", "done": False}).encode("utf-8"))

        def _opener(req, timeout=None):  # noqa: ARG001
            if req.data is not None:
                bodies.append(json.loads(req.data.decode("utf-8")))
            return job

        for argv in (["tensorfold-install"], ["tensorfold-install", "--extras", "vision, grammar"]):
            with mock.patch.object(cli.urllib.request, "urlopen", _opener):
                with mock.patch.object(sys, "stdout", io.StringIO()):
                    self.assertEqual(cli.main(argv), 0)
        self.assertEqual(bodies, [{"extras": []}, {"extras": ["vision", "grammar"]}])

    def test_status_summary_carries_the_tensorfold_block(self) -> None:
        workspace_body = {
            "runtime": {"state": "idle"},
            "system": {"tensorfold": {"available": True, "supportedModels": ["Vontra/Qwen3.8-27B-MLX-4bit"]}},
            "library": [],
        }
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/api/workspace": _FakeResp(json.dumps(workspace_body).encode("utf-8"))})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["status"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(out.getvalue())["system"]["tensorfold"]["available"])

    def test_status_summary_carries_the_splash_block(self) -> None:
        # B-4: the E2E suite reads Splash from ``status``; without it the Splash check always skipped.
        workspace_body = {"runtime": {"state": "idle"}, "system": {"splash": {"available": True}}, "library": []}
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/api/workspace": _FakeResp(json.dumps(workspace_body).encode("utf-8"))})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["status"])
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(out.getvalue())["system"]["splash"]["available"])

    def test_prompt_library_commands_are_gone(self) -> None:
        # B-8: /api/prompts was removed, so its commands would only ever answer 404.
        for command in ("prompts-list", "prompts-create", "prompts-delete"):
            with self.assertRaises(SystemExit), mock.patch.object(sys, "stderr", io.StringIO()):
                cli.main([command])


class CLIMtplxTests(unittest.TestCase):
    def test_mtplx_status_passthrough(self) -> None:
        body = {"installed": True, "version": "0.3.5", "venvPath": "/Users/x/.chaosengine/mtplx-venv"}
        resp = _FakeResp(json.dumps(body).encode("utf-8"))
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/api/setup/mtplx-status": resp})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["mtplx-status"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["version"], "0.3.5")

    def test_mtplx_install_no_wait_returns_initial_payload(self) -> None:
        # New behaviour: POST kicks off the job, then GET the status so we
        # surface whatever phase the worker has advanced to by the time
        # the request returns — usually "preflight" on a synchronous mock.
        body = {"id": "mtplx-install", "phase": "preflight", "done": False}
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({
            "/api/setup/install-mtplx": _FakeResp(json.dumps(body).encode("utf-8")),
            "/api/setup/install-mtplx/status": _FakeResp(json.dumps(body).encode("utf-8")),
        })):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["mtplx-install"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())["phase"], "preflight")


class CLICallDispatcherTests(unittest.TestCase):
    def test_call_get_no_body(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["data"] = req.data
            return _FakeResp(json.dumps({"status": "ok"}).encode())

        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["call", "GET", "/api/health"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["method"], "GET")
        self.assertEqual(captured["url"], "http://127.0.0.1:8876/api/health")
        self.assertIsNone(captured["data"])
        self.assertEqual(json.loads(out.getvalue())["status"], "ok")

    def test_call_post_with_inline_body(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"runtime": {"state": "loaded"}}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main([
                    "call", "POST", "/api/models/load",
                    "--body", '{"modelRef":"foo/bar","backend":"mlx"}',
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"]["modelRef"], "foo/bar")
        self.assertEqual(captured["body"]["backend"], "mlx")

    def test_call_query_params_encoded(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            return _FakeResp(b"{}")

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main([
                    "call", "GET", "/api/models/search",
                    "--query", "q=qwen 3", "limit=5",
                ])
        self.assertEqual(rc, 0)
        self.assertIn("q=qwen+3", captured["url"])
        self.assertIn("limit=5", captured["url"])

    def test_each_query_adds_up(self) -> None:
        """AA-19: the second --query replaced the first."""
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            return _FakeResp(b"{}")

        with mock.patch.object(cli.urllib.request, "urlopen", _opener), mock.patch.object(sys, "stdout", io.StringIO()):
            cli.main(["call", "GET", "/api/models/search", "--query", "q=qwen", "a=1", "--query", "limit=5"])
        self.assertTrue(captured["url"].endswith("?q=qwen&a=1&limit=5"), captured["url"])

    def test_bad_input_ends_with_one_sentence(self) -> None:
        """AA-19: broken JSON, a file that is not there and an impossible port ended in a page of Python."""
        import os
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "bad.json"
            bad.write_text("{oops")
            get = ["call", "GET", "/api/health"]
            for argv, env, says in (
                (["call", "POST", "/x", "--body", "{oops"], {}, "--body is not valid JSON"),
                (["call", "POST", "/x", "--file", str(bad)], {}, "--file is not valid JSON"),
                (["call", "POST", "/x", "--file", str(bad.with_name("none.json"))], {}, "cannot read"),
                (["--port", "abc", *get], {}, "from 1 to 65535"),
                (["--port", "70000", *get], {}, "from 1 to 65535"),
                (["--port", "0", *get], {}, "from 1 to 65535"),
                (get, {"CHAOSENGINE_PORT": "abc"}, "from 1 to 65535"),
            ):
                with self.subTest(argv=argv, env=env):
                    done = subprocess.run([sys.executable, str(_CLI_PATH), *argv], env={**os.environ, **env},
                                          capture_output=True, text=True, timeout=60)
                    self.assertEqual(done.returncode, 1, done.stderr)
                    self.assertIn(says, json.loads(done.stderr)["error"])  # one line of JSON, nothing else
                    self.assertEqual(done.stdout, "")

    def test_a_given_port_wins_over_a_bad_one_in_the_environment(self) -> None:
        with mock.patch.object(cli, "_DEFAULT_PORT", "abc"):
            self.assertEqual(cli.build_parser().parse_args(["--port", "9000", "health"]).port, 9000)
        with mock.patch.object(cli, "_DEFAULT_PORT", "9001"):
            self.assertEqual(cli.build_parser().parse_args(["health"]).port, 9001)

    def test_call_propagates_http_error_with_exit_code_2(self) -> None:
        import urllib.error

        def _opener(req, timeout=None):  # noqa: ARG001
            raise urllib.error.HTTPError(
                url=req.full_url, code=409, msg="conflict", hdrs=None,
                fp=io.BytesIO(b'{"detail":"already running"}'),
            )

        err = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stderr", err):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(["call", "POST", "/api/images/generate", "--body", "{}"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("HTTP 409", err.getvalue())

    def test_call_file_body_reads_path(self) -> None:
        import tempfile

        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(b"{}")

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fp:
            fp.write(json.dumps({"package": "sageattention"}))
            tmp = fp.name

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main([
                    "call", "POST", "/api/setup/install-package",
                    "--file", tmp,
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"]["package"], "sageattention")


class CLIRoutesTests(unittest.TestCase):
    def test_routes_lists_paths_with_filter(self) -> None:
        openapi = {
            "paths": {
                "/api/images/generate": {"post": {"summary": "Generate", "operationId": "img_gen"}},
                "/api/images/progress": {"get": {"summary": "Progress", "operationId": "img_prog"}},
                "/api/models/load": {"post": {"summary": "Load", "operationId": "load"}},
                "/api/health": {"get": {"summary": "Health"}},
            }
        }
        resp = _FakeResp(json.dumps(openapi).encode())
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/openapi.json": resp})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["routes", "--filter", "/api/images"])
        self.assertEqual(rc, 0)
        body = json.loads(out.getvalue())
        self.assertEqual(body["count"], 2)
        paths = sorted(r["path"] for r in body["routes"])
        self.assertEqual(paths, ["/api/images/generate", "/api/images/progress"])

    def test_routes_method_filter(self) -> None:
        openapi = {
            "paths": {
                "/api/models/load": {"post": {"summary": "Load"}},
                "/api/runtime": {"get": {"summary": "Runtime"}},
            }
        }
        resp = _FakeResp(json.dumps(openapi).encode())
        out = io.StringIO()
        with mock.patch.object(cli.urllib.request, "urlopen", _mock_urlopen({"/openapi.json": resp})):
            with mock.patch.object(sys, "stdout", out):
                rc = cli.main(["routes", "--method", "POST"])
        self.assertEqual(rc, 0)
        body = json.loads(out.getvalue())
        self.assertEqual(body["count"], 1)
        self.assertEqual(body["routes"][0]["method"], "POST")


class CLITypedShortcutTests(unittest.TestCase):
    """Spot-check representative typed wrappers from each category."""

    def test_image_generate_builds_body_from_flags(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"jobId": "x", "outputs": []}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main([
                    "image-generate", "neon city",
                    "--model", "FLUX.1-schnell", "--steps", "4",
                    "--width", "1024", "--height", "768", "--seed", "42",
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"]["prompt"], "neon city")
        self.assertEqual(captured["body"]["modelId"], "FLUX.1-schnell")
        self.assertEqual(captured["body"]["steps"], 4)
        self.assertEqual(captured["body"]["seed"], 42)
        # None defaults stripped
        self.assertNotIn("guidance", captured["body"])

    def test_setup_install_package_payload(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"installed": True}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["setup-install-package", "sageattention"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"], {"package": "sageattention"})

    def test_session_fork_sends_at(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"sessionId": "new"}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["session-fork", "s1", "--at", "7", "--title", "fork-of-s1"])
        self.assertEqual(rc, 0)
        self.assertIn("/api/chat/sessions/s1/fork", captured["url"])
        self.assertEqual(captured["body"], {"forkAtMessageIndex": 7, "title": "fork-of-s1"})

    def test_diagnostics_log_tail_passes_lines_query(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            return _FakeResp(json.dumps({"lines": ["..."]}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["diagnostics-log-tail", "--lines", "500"])
        self.assertEqual(rc, 0)
        self.assertIn("lines=500", captured["url"])

    def test_cache_preview_query_assembly(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            return _FakeResp(b"{}")

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main([
                    "cache-preview", "Qwen/Qwen3.5-7B",
                    "--context", "32768", "--cache-strategy", "turboquant", "--cache-bits", "4",
                ])
        self.assertEqual(rc, 0)
        # The route's own parameter names (see CLICachePreviewTests).
        self.assertIn("model_repo=Qwen%2FQwen3.5-7B", captured["url"])
        self.assertIn("context_tokens=32768", captured["url"])
        self.assertIn("strategy=turboquant", captured["url"])
        self.assertIn("bits=4", captured["url"])

    def test_settings_patch_sends_patch_method(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["method"] = req.get_method()
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"ok": True}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["settings-patch", "--body", '{"theme":"dark"}'])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["method"], "PATCH")
        self.assertEqual(captured["body"], {"theme": "dark"})

    def test_video_generate_strips_none_defaults(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"jobId": "v1"}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["video-generate", "tree blowing in wind", "--frames", "16"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"]["prompt"], "tree blowing in wind")
        self.assertEqual(captured["body"]["numFrames"], 16)
        self.assertNotIn("steps", captured["body"])
        self.assertNotIn("width", captured["body"])


class CLIChallengesTests(unittest.TestCase):
    def test_challenges_list_hits_collection(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            return _FakeResp(json.dumps({"challenges": []}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["challenges-list"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["method"], "GET")
        self.assertTrue(captured["url"].endswith("/api/chat/html-challenges"))

    def test_challenges_repair_posts_to_slot_endpoint(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            return _FakeResp(json.dumps({"status": "queued"}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["challenges-repair", "c-123", "a"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["method"], "POST")
        self.assertIn("/api/chat/html-challenges/c-123/slots/a/repair", captured["url"])

    def test_challenges_validate_uses_patch_method(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"validated": True}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main([
                    "challenges-validate", "c-1", "b",
                    "--body", '{"valid":true,"notes":"ok"}',
                ])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["method"], "PATCH")
        self.assertEqual(captured["body"], {"valid": True, "notes": "ok"})

    def test_challenges_file_writes_binary_to_out(self) -> None:
        import tempfile

        class _BinResp(_FakeResp):
            def __init__(self) -> None:
                super().__init__(b"\x89PNG\r\n\x1a\nfakebytes")
                self.headers = {"Content-Type": "image/png"}

        def _opener(req, timeout=None):  # noqa: ARG001
            return _BinResp()

        with tempfile.NamedTemporaryFile(delete=False) as fp:
            out_path = fp.name
        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["challenges-file", "c1", "a", "--out", out_path])
        self.assertEqual(rc, 0)
        self.assertEqual(Path(out_path).read_bytes()[:4], b"\x89PNG")


class CLIDownloadLifecycleTests(unittest.TestCase):
    def test_image_download_sends_repo(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"started": True}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["image-download", "black-forest-labs/FLUX.1-schnell"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"], {"repo": "black-forest-labs/FLUX.1-schnell"})

    def test_video_download_cancel_targets_repo(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"cancelled": True}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["video-download-cancel", "Wan-AI/Wan2.1-T2V-1.3B"])
        self.assertEqual(rc, 0)
        self.assertIn("/api/video/download/cancel", captured["url"])
        self.assertEqual(captured["body"], {"repo": "Wan-AI/Wan2.1-T2V-1.3B"})


class CLIOutputArtifactsTests(unittest.TestCase):
    def test_video_output_file_writes_to_out_path(self) -> None:
        import tempfile

        class _VidResp(_FakeResp):
            def __init__(self) -> None:
                super().__init__(b"\x00\x00\x00 ftypmp42fakebytes")
                self.headers = {"Content-Type": "video/mp4"}

        def _opener(req, timeout=None):  # noqa: ARG001
            return _VidResp()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as fp:
            out_path = fp.name
        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["video-output-file", "v123", "--out", out_path])
        self.assertEqual(rc, 0)
        body = Path(out_path).read_bytes()
        self.assertIn(b"ftypmp42", body)

    def test_image_output_delete_uses_DELETE_method(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["method"] = req.get_method()
            captured["url"] = req.full_url
            return _FakeResp(json.dumps({"deleted": True}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["image-output-delete", "img-42"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["method"], "DELETE")
        self.assertIn("/api/images/outputs/img-42", captured["url"])


class CLIWorkspaceAndSessionTests(unittest.TestCase):
    def test_workspaces_rename_with_name_flag(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["method"] = req.get_method()
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"name": "renamed"}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["workspaces-rename", "w-1", "--name", "renamed"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["method"], "PATCH")
        self.assertEqual(captured["body"], {"name": "renamed"})

    def test_session_rename_with_title_flag(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"title": "New Title"}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["session-rename", "s-1", "--title", "New Title"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"], {"title": "New Title"})


class CLIMiscTests(unittest.TestCase):
    def test_v1_models_openai_compat_endpoint(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            return _FakeResp(json.dumps({"object": "list", "data": []}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["v1-models"])
        self.assertEqual(rc, 0)
        self.assertTrue(captured["url"].endswith("/v1/models"))

    def test_settings_storage_move_with_destination_shorthand(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"queued": True}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["settings-storage-move", "--destination", "/Volumes/External"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"], {"destination": "/Volumes/External"})

    def test_image_preload_with_model_shorthand(self) -> None:
        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp(json.dumps({"preloaded": True}).encode())

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc = cli.main(["image-preload", "--model", "FLUX.1-schnell"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["body"], {"modelRef": "FLUX.1-schnell"})


if __name__ == "__main__":
    unittest.main()


class CLICachePreviewTests(unittest.TestCase):
    """``cache-preview`` must send the route's own parameter names.

    It used to send ``ref`` / ``context`` / ``cacheStrategy`` / ``cacheBits``,
    which the route ignores, so every call returned the default 7B / 8K preview.
    """

    def _query(self, argv: list[str]) -> dict[str, list[str]]:
        import urllib.parse

        captured: dict[str, Any] = {}

        def _opener(req, timeout=None):  # noqa: ARG001
            captured["url"] = req.full_url
            return _FakeResp(json.dumps({"archSource": "config"}).encode("utf-8"))

        with mock.patch.object(cli.urllib.request, "urlopen", _opener):
            with mock.patch.object(sys, "stdout", io.StringIO()):
                self.assertEqual(cli.main(argv), 0)
        return urllib.parse.parse_qs(urllib.parse.urlparse(captured["url"]).query)

    def test_repo_id_and_options(self) -> None:
        query = self._query([
            "cache-preview", "velaia/Kolibri-1-MLX-3bit",
            "--context", "32768", "--cache-strategy", "turboquant", "--cache-bits", "3",
        ])
        self.assertEqual(query["model_repo"], ["velaia/Kolibri-1-MLX-3bit"])
        self.assertEqual(query["context_tokens"], ["32768"])
        self.assertEqual(query["strategy"], ["turboquant"])
        self.assertEqual(query["bits"], ["3"])

    def test_local_path_is_sent_as_model_path(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            query = self._query(["cache-preview", tmp])
        import os

        self.assertEqual(query["model_path"], [os.path.abspath(tmp)])
        self.assertNotIn("model_repo", query)
