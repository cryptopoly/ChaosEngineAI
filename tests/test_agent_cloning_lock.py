"""D0311: one tick box lets agents use cloned voices ("Allow voice cloning", Settings > Integrations > Agent access).

A second setting (``allowAgentCloning``) lost its switch when the Voice pages were rebuilt, so an agent was refused
whatever was ticked. This is a safety lock, so who may clone is written out here for each caller, before and after.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service import voice_clone, voice_clone_safety, voice_env, voice_library, voice_runtime
from backend_service.app import create_app
from backend_service.mcp_bridge import access, voice_clone_tool
from backend_service.mcp_bridge.tools import ToolError

HERE, ELSEWHERE = "127.0.0.1", "192.168.1.9"
APP = "app-token"

# What the person has set. ``tick``: Allow voice cloning. ``others``: Also allow cloning from other computers.
# ``old``: the voice setting without a switch. ``on``: Allow agents to use ChaosEngineAI.
SETTINGS = {
    "nothing": {},
    "old": {"old": True},
    "tick": {"tick": True},
    "tick, others": {"tick": True, "others": True},
    "tick, old": {"tick": True, "old": True},
    "all, agents off": {"tick": True, "others": True, "old": True, "on": False},
}

# Two letters a cell, in the order of SETTINGS: before D0311, then now. Y: may clone, -: refused.
#   caller: (path, token, computer, the API asks for a token)
TABLE = {
    # The app's own window, and any other program on this computer with the app's own token: always, as before.
    ("api", "app", HERE, True): "YY YY YY YY YY YY",
    ("api", None, HERE, False): "YY YY YY YY YY YY",
    # An agent: the tick, and the second tick when it is on another computer.
    ("mcp", "agent", HERE, True): "-- -- -Y -Y YY --",
    ("mcp", "agent", ELSEWHERE, True): "-- -- -- -Y -- --",
    # The stdio relay sends the app's own token to /mcp. It is an agent all the same.
    ("mcp", "app", HERE, True): "-- Y- -Y -Y YY --",
    ("mcp", "app", ELSEWHERE, True): "-- Y- -- -Y Y- --",
    # An agent that goes to the voice routes itself: stopped by the token check, or by the same ticks without it.
    ("api", "agent", HERE, True): "-- -- -- -- -- --",
    ("api", "agent", HERE, False): "-- -- -Y -Y YY Y-",
    ("api", "agent", ELSEWHERE, False): "-- -- -- -Y -- Y-",
    ("mcp", "read", HERE, True): "-- -- -- -- -- --",
    ("api", "read", HERE, False): "-- -- -- -- -- --",
    # A program on another computer that is no agent: the old setting alone, as before; the ticks do not open it.
    ("api", "app", ELSEWHERE, True): "-- YY -- -- YY YY",
    ("api", None, ELSEWHERE, False): "-- YY -- -- YY YY",
}


class _App(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for patcher in (mock.patch.object(access, "_path", lambda: self.base / "agent_access.json"),
                        mock.patch.object(voice_env, "VOICE_DATA_DIR", self.base / "voice")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = create_app(api_token=APP)
        access.set_enabled(True)
        self.tokens = {"app": APP, "agent": access.get_token(), "read": access.make_read_token()}

    def client(self, computer: str) -> TestClient:
        return TestClient(self.app, base_url="http://127.0.0.1", client=(computer, 50_000))

    def headers(self, token: str | None) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.tokens[token]}"} if token else {}

    def set(self, *, tick: bool = False, others: bool = False, old: bool = False, on: bool = True) -> None:
        access.set_scopes([*access.DEFAULT_SCOPES, *(["clone"] if tick else [])])
        access.set_remote_clone(others)
        access.set_enabled(on)
        voice_runtime.save_settings({"allowAgentCloning": old})

    def may_clone(self, path: str, token: str | None, computer: str, asks: bool) -> bool:
        self.app.state.chaosengine_require_api_auth = asks
        client = self.client(computer)
        if path == "api":
            answer = client.get("/api/voice/clone/voices", headers=self.headers(token))
            self.assertIn(answer.status_code, (200, 401, 403), answer.text)
            return answer.status_code == 200
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_cloned_voices", "arguments": {}}}
        return not client.post("/mcp", json=call, headers=self.headers(token)).json()["result"]["isError"]

    def tick(self, body: dict, token: str | None = "app", computer: str = HERE):
        return self.client(computer).post("/api/agent/access", json=body, headers=self.headers(token))


class WhoMayCloneTests(_App):
    def test_the_table(self):
        for caller, row in TABLE.items():
            cells = row.split()
            self.assertEqual(len(cells), len(SETTINGS), caller)
            for (name, chosen), cell in zip(SETTINGS.items(), cells):
                with self.subTest(caller=caller, settings=name):
                    self.set(**chosen)
                    self.assertEqual(self.may_clone(*caller), cell[1] == "Y")

    def test_without_the_tick_nobody_gets_more_than_before(self):
        for caller, row in TABLE.items():
            for (name, chosen), cell in zip(SETTINGS.items(), row.split()):
                if not chosen.get("tick"):
                    self.assertNotEqual(cell, "-Y", (caller, name))


class TheTickTests(_App):
    AGENT = ("mcp", "agent", HERE, True)

    def test_off_by_default_the_one_tick_opens_and_unticking_closes(self):
        self.assertFalse(self.may_clone(*self.AGENT))
        self.assertEqual(self.tick({"scopes": ["read", "generate", "files", "clone"]}).status_code, 200)
        self.assertTrue(self.may_clone(*self.AGENT))
        self.assertFalse(self.may_clone("mcp", "agent", ELSEWHERE, True))
        self.tick({"scopes": ["read", "generate", "files"]})
        self.assertFalse(self.may_clone(*self.AGENT))

    def test_unticking_closes_the_old_setting_too(self):
        self.set(tick=True, old=True)
        self.assertTrue(self.may_clone("api", "app", ELSEWHERE, True))
        self.tick({"scopes": ["read", "generate", "files"]})
        self.assertFalse(voice_runtime.load_settings()["allowAgentCloning"])
        self.assertFalse(self.may_clone("api", "app", ELSEWHERE, True))

    def test_only_the_app_window_can_tick(self):
        self.app.state.chaosengine_require_api_auth = False
        grants = ({"scopes": ["read", "clone"]}, {"remoteClone": True})
        for token, computer in (("agent", HERE), ("agent", ELSEWHERE), ("app", ELSEWHERE), (None, ELSEWHERE)):
            for body in grants:
                with self.subTest(token=token, computer=computer, body=body):
                    self.assertEqual(self.tick(body, token, computer).status_code, 403)
        self.assertNotIn("clone", access.get_scopes())
        self.assertFalse(access.remote_clone_allowed())
        # Nor can another caller switch agent access back on where the box is still ticked.
        self.set(tick=True, on=False)
        self.assertEqual(self.tick({"enabled": True}, "app", ELSEWHERE).status_code, 403)
        self.assertFalse(access.is_enabled())
        # What does not open cloning is as before: a box that is ticked already stays, and anyone may close it.
        self.assertEqual(self.tick({"scopes": ["read", "clone"]}, "app", ELSEWHERE).status_code, 200)
        self.assertEqual(self.tick({"scopes": ["read", "generate"]}, "app", ELSEWHERE).status_code, 200)
        self.assertEqual(self.tick({"enabled": True}, "app", ELSEWHERE).status_code, 200)

    def test_a_call_that_cannot_say_where_it_comes_from_is_refused(self):
        self.set(tick=True, others=True, old=True)
        with self.assertRaisesRegex(ToolError, "Allow voice cloning"):
            voice_clone_tool.list_cloned_voices(SimpleNamespace(request=None), {})

    def test_a_job_that_waits_is_refused_once_the_box_is_unticked(self):
        request = SimpleNamespace(url=SimpleNamespace(path="/mcp"), headers={}, client=SimpleNamespace(host=HERE))
        args = {"voice_id": "v", "text": "Hi", "permission_confirmed": True}
        self.set(tick=True)
        with mock.patch.object(voice_clone, "get_voice", return_value={"id": "v"}), \
                mock.patch.object(voice_clone, "speak", return_value={"id": "x"}) as speak, \
                mock.patch.object(voice_library, "audio_path", return_value=None), \
                mock.patch.object(voice_clone_tool.STORE, "submit") as submit:
            submit.return_value.describe.return_value = {"jobId": "job-1"}
            voice_clone_tool.speak_cloned(SimpleNamespace(request=request), args)
            turn_comes = submit.call_args.args[2]
            turn_comes()
            speak.assert_called_once()
            self.tick({"scopes": ["read", "generate", "files"]})
            with self.assertRaisesRegex(ToolError, "Allow voice cloning"):
                turn_comes()
            speak.assert_called_once()

    def test_ticks_are_in_the_audit_log(self):
        self.tick({"scopes": ["read", "clone"]})
        self.tick({"scopes": ["read", "files", "clone"]})  # another box: no line
        self.tick({"scopes": ["read"]})
        lines = [json.loads(line) for line in voice_clone_safety.audit_path().read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(line["event"], line["allowVoiceCloning"], line["origin"]) for line in lines],
                         [("setting", True, "ui"), ("setting", False, "ui")])

    def test_the_refusal_names_the_box(self):
        import re

        page = (Path(__file__).resolve().parents[1] / "src/features/settings/AgentAccessPanel.tsx").read_text(encoding="utf-8")
        for label in re.findall(r'"([^"]+)"', voice_clone_safety.REFUSED_MESSAGE):
            self.assertIn(f'defaultValue: "{label}"', page)
        self.assertIn("Settings > Integrations > Agent access > Permissions", voice_clone_safety.REFUSED_MESSAGE)


if __name__ == "__main__":
    unittest.main()
