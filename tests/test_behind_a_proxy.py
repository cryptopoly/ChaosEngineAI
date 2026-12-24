"""AA-01, AA-20: a web server on the same computer passes its visitors on from 127.0.0.1. They must get neither
the API key nor anything else that is kept for programs on this computer, while those programs work as before.

The first class serves the real app through uvicorn and asks through a small proxy, because uvicorn itself rewrites the
caller's address from ``X-Forwarded-For``.
"""

import http.client
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import uvicorn
from fastapi.testclient import TestClient

from backend_service import voice_clone_safety
from backend_service.app import create_app
from backend_service.helpers.network import behind_proxy
from backend_service.mcp_bridge import access
from tests.fixtures.local_http import LocalHTTPServer

KEY = "app-token"
SITE = "ai.example.org"
VISITOR = "203.0.113.7"
SETTING = "CHAOSENGINE_BEHIND_PROXY"
FULL = {"status", "workspaceRoot", "runtime", "appVersion", "engine", "loadedModel", "nativeBackends"}


def get(port: int, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        connection.request("GET", path, headers=headers or {})
        answer = connection.getresponse()
        body = answer.read()
    finally:
        connection.close()
    return answer.status, json.loads(body) if body[:1] == b"{" else {"text": body.decode()}


class SettingTests(unittest.TestCase):
    def test_only_the_off_words_leave_it_off(self):
        for value, on in (("", False), ("0", False), ("off", False), ("No", False), ("1", True), ("enabled", True)):
            with self.subTest(value=value), mock.patch.dict(os.environ, {SETTING: value}):
                self.assertEqual(behind_proxy(), on)


class ThroughARealProxyTests(unittest.TestCase):
    """``added``: what the proxy of a test adds to each request, as the usual ones do."""

    def setUp(self):
        self.app = create_app(api_token=KEY)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(self.app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 60)
        self.addCleanup(setattr, server, "should_exit", True)
        deadline = time.monotonic() + 60
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(server.started)
        self.added: dict[str, str] = {}
        test = self

        class Proxy(BaseHTTPRequestHandler):
            def do_GET(self):
                passed = {k: v for k, v in self.headers.items() if k.lower() != "connection"} | test.added
                code, body = get(test.port, self.path, passed)
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_args):
                pass

        front = LocalHTTPServer(("127.0.0.1", 0), Proxy)
        self.front = front.server_address[1]
        threading.Thread(target=front.serve_forever, daemon=True).start()
        self.addCleanup(front.server_close)
        self.addCleanup(front.shutdown)

    def test_a_visitor_behind_any_usual_proxy_gets_no_key(self):
        local = f"127.0.0.1:{self.port}"
        for added in (
            {"Host": local, "X-Forwarded-For": VISITOR},
            # A visitor's own header passed on makes uvicorn call him 127.0.0.1.
            {"Host": local, "X-Forwarded-For": "127.0.0.1"},
            {"Host": local, "X-Real-IP": VISITOR},
            {"Host": local, "X-Forwarded-Proto": "https"},
            {"Host": local, "Forwarded": f"for={VISITOR}"},
            {"Host": local, "Via": "1.1 front"},
            {"Host": local, "CF-Connecting-IP": VISITOR},
        ):
            with self.subTest(added=added):
                self.added = added
                code, body = get(self.front, "/api/auth/session")
                self.assertEqual(code, 403, body)
                self.assertNotIn(KEY, json.dumps(body))
                self.assertEqual(set(get(self.front, "/api/health")[1]), {"status", "appVersion"})
                self.assertEqual(get(self.front, "/api/health", {"Authorization": f"Bearer {KEY}"})[1].keys(), FULL)

    def test_the_setting_covers_a_proxy_that_says_nothing(self):
        self.added = {"Host": f"127.0.0.1:{self.port}"}
        with mock.patch.dict(os.environ, {SETTING: "1"}):
            self.assertEqual(get(self.front, "/api/auth/session")[0], 403)
            self.assertEqual(set(get(self.front, "/api/health")[1]), {"status", "appVersion"})
            self.assertEqual(get(self.front, "/v1/models")[0], 401)
            self.assertEqual(get(self.front, "/v1/models", {"Authorization": f"Bearer {KEY}"})[0], 200)

    def test_a_program_on_this_computer_needs_no_setting(self):
        code, body = get(self.port, "/api/auth/session")
        self.assertEqual((code, body["apiToken"]), (200, KEY))
        self.assertEqual(get(self.port, "/api/auth/session", {"Origin": "tauri://localhost"})[0], 200)
        self.assertEqual(get(self.port, "/api/health")[1].keys(), FULL)


class TheSiteNameTests(unittest.TestCase):
    """A proxy that passes the site's own name: refused by the loopback-only bind, unless the setting is on."""

    def ask(self, **env: str) -> int:
        with mock.patch.dict(os.environ, env):
            client = TestClient(create_app(api_token=KEY), base_url=f"http://{SITE}", client=("127.0.0.1", 50_000))
            self.assertIn(client.get("/api/auth/session").status_code, (400, 403))
            return client.get("/v1/models", headers={"Authorization": f"Bearer {KEY}"}).status_code

    def test_the_setting_lets_the_site_name_through(self):
        self.assertEqual(self.ask(), 400)
        self.assertEqual(self.ask(**{SETTING: "1"}), 200)

    def test_the_host_flag_keeps_it(self):
        import backend_service.app as app_module

        served = app_module.app.state
        self.addCleanup(setattr, served, "chaosengine_check_host", getattr(served, "chaosengine_check_host", True))
        with mock.patch.dict(os.environ, {"CHAOSENGINE_HOST": "127.0.0.1", SETTING: "1"}), \
                mock.patch.object(app_module, "DEFAULT_HOST", "127.0.0.1"):
            app_module._apply_bind_host("127.0.0.1")
            self.assertFalse(served.chaosengine_check_host)


class VoiceCloningTests(unittest.TestCase):
    """The other thing kept for this computer: cloned voices, which other computers use only with a tick of their own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(access, "_path", lambda: Path(tmp.name) / "agent_access.json")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(api_token=KEY), base_url="http://127.0.0.1", client=("127.0.0.1", 50_000))
        access.set_enabled(True)
        access.set_scopes([*access.DEFAULT_SCOPES, "clone"])

    def agent_may_clone(self, headers: dict[str, str]) -> bool:
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_cloned_voices", "arguments": {}}}
        answer = self.client.post("/mcp", json=call, headers={"Authorization": f"Bearer {access.get_token()}", **headers})
        return not answer.json()["result"]["isError"]

    def test_an_agent_behind_a_proxy_is_one_on_another_computer(self):
        self.assertTrue(self.agent_may_clone({}))
        self.assertFalse(self.agent_may_clone({"X-Forwarded-For": VISITOR}))
        with mock.patch.dict(os.environ, {SETTING: "1"}):
            self.assertFalse(self.agent_may_clone({}))
        access.set_remote_clone(True)
        self.assertTrue(self.agent_may_clone({"X-Forwarded-For": VISITOR}))

    def test_the_voice_routes_and_the_tick_itself(self):
        def request(**headers: str) -> SimpleNamespace:
            return SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers=headers)

        self.assertEqual(voice_clone_safety.request_origin(request()), "ui")
        self.assertEqual(voice_clone_safety.request_origin(request(via="1.1 front")), "remote")
        # Opening cloning for agents is for the app's own window on this computer.
        body = {"scopes": ["read", "generate", "files", "clone"], "allowRemoteClone": True}
        headers = {"Authorization": f"Bearer {KEY}"}
        access.set_scopes(list(access.DEFAULT_SCOPES))
        refused = self.client.post("/api/agent/access", json=body, headers={**headers, "X-Forwarded-For": VISITOR})
        self.assertEqual(refused.status_code, 403, refused.text)
        self.assertEqual(self.client.post("/api/agent/access", json=body, headers=headers).status_code, 200)


class HealthTests(unittest.TestCase):
    def client(self, computer: str) -> TestClient:
        return TestClient(self.app, base_url="http://127.0.0.1", client=(computer, 50_000))

    def test_only_this_computer_or_the_key_sees_the_folder_and_the_model(self):
        self.app = create_app(api_token=KEY)
        stranger = self.client("192.168.1.9")
        answer = stranger.get("/api/health").json()
        self.assertEqual(answer.keys(), {"status", "appVersion"})
        self.assertEqual(answer["status"], "ok")
        self.assertEqual(stranger.get("/api/health", headers={"Authorization": "Bearer wrong"}).json(), answer)
        self.assertEqual(stranger.get("/api/health", headers={"Authorization": f"Bearer {KEY}"}).json().keys(), FULL)
        self.assertEqual(self.client("127.0.0.1").get("/api/health").json().keys(), FULL)
        self.app.state.chaosengine_require_api_auth = False
        self.assertEqual(stranger.get("/api/health").json().keys(), FULL)


if __name__ == "__main__":
    unittest.main()
