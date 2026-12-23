"""D0311: one tick box lets agents use cloned voices ("Allow voice cloning", Settings > Integrations > Agent access).

A second setting (``allowAgentCloning``) lost its switch when the Voice pages were rebuilt, so an agent was refused
whatever was ticked. This is a safety lock, so who may clone is written out here for each caller, before and after.

A film is held to the same table (B1649): who may not clone can neither have a film's lines spoken in a cloned voice nor
put one into a film, whatever way in they take. No model runs: the speech and the voice list are stand-ins.
"""

import contextlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from backend_service import voice_clone, voice_clone_safety, voice_env, voice_library, voice_runtime, voice_speak
from backend_service.app import create_app
from backend_service.keep_going import rest
from backend_service.lead import service as lead_service
from backend_service.lead.guard import LeadGuard
from backend_service.mcp_bridge import access, voice_clone_tool
from backend_service.mcp_bridge.tools import ToolError
from backend_service.storyboard import spoken
from backend_service.storyboard.store import default_store
from backend_service.tools.studio import studio_tools
from tests.test_storyboard_voices import wav_bytes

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


REAL_SPEAK = voice_speak.speak
CLONE, OTHER_CLONE, PLAIN = "clone:v1", "clone:v2", "af_heart"
WINDOW = ("api", "app", HERE, True)
AGENT = ("mcp", "agent", HERE, True)
REMOTE = ("api", "app", ELSEWHERE, True)  # a program on another computer that holds the app's own token


class _Film(_App):
    """A film of two shots: Mara, whom the person gave a cloned voice, speaks in the first one, the narrator in the
    second."""

    def setUp(self):
        super().setUp()
        for patcher in (mock.patch.dict(os.environ, {"CHAOSENGINE_STORYBOARDS_DIR": str(self.base / "storyboards")}),
                        mock.patch.object(spoken, "can_speak", return_value=None),
                        mock.patch.object(spoken, "list_voices", return_value=[]),
                        mock.patch.object(voice_speak, "speak", self.speak)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.said: list[tuple[str, str]] = []  # (voice, origin)
        self.speech_fails = False
        self.pid = self.window("/projects", {"name": "Harbour"})["project"]["id"]
        self.op("add_reference", kind="character", name="Mara", description="a woman")
        for text, who in (("Who is there?", "Mara"), ("Nobody answered.", "")):
            self.op("add_shot", title="s", stillPrompt="sea", lines=[{"speaker": who, "text": text}])
        self.mara = self.film().references.characters[0].id
        self.first = self.film().shots[0].id
        self.op("edit_reference", refId=self.mara, voice=CLONE)

    def speak(self, text, voice, *, origin, **_kw):
        self.said.append((voice, origin))
        if self.speech_fails:
            raise RuntimeError("the stand-in stops here")
        return {"wav": wav_bytes(0.2), "durationS": 0.2, "clonedVoice": voice.startswith("clone:")}

    def film(self, pid=None):
        return default_store().load(pid or self.pid)

    def send(self, caller, path, body):
        _way, token, computer, asks = caller
        self.app.state.chaosengine_require_api_auth = asks
        return self.client(computer).post(f"/api/storyboard{path}", json=body, headers=self.headers(token))

    def window(self, path, body, code=200):
        answer = self.send(WINDOW, path, body)
        self.assertEqual(answer.status_code, code, answer.text)
        return answer.json()

    def op(self, op, pid=None, **args):
        return self.window(f"/projects/{pid or self.pid}/ops",
                           {"revision": self.film(pid).revision, "op": op, "args": args})

    def mcp(self, caller, **args):
        _way, token, computer, asks = caller
        self.app.state.chaosengine_require_api_auth = asks
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "storyboard_project", "arguments": args}}
        return self.client(computer).post("/mcp", json=call, headers=self.headers(token)).json()["result"]

    def try_edit(self, caller, op, tool_args, op_args) -> bool:
        """The same edit through the caller's way in; False when the lock (or the token check before it) refused it."""
        revision = self.film().revision
        if caller[0] == "mcp":
            answer = self.mcp(caller, project_id=self.pid, revision=revision, **tool_args)
            if answer["isError"]:
                self.assertRegex(answer["content"][0]["text"], "Allow voice cloning|Agent access is off|does not have the 'generate' scope")
            return not answer["isError"]
        answer = self.send(caller, f"/projects/{self.pid}/ops", {"revision": revision, "op": op, "args": op_args})
        self.assertIn(answer.status_code, (200, 401, 403), answer.text)
        return answer.status_code == 200

    def said_by(self, caller, **body):
        """``(status, the job once it ended or None, what was spoken)`` of the caller's Speak."""
        self.said.clear()
        answer = self.send(caller, f"/projects/{self.pid}/lines/speak", {"permissionConfirmed": True, **body})
        job = None
        if answer.status_code == 200:
            job = answer.json()["job"]["id"]
            self.assertTrue(spoken.wait(job, 30))
        return answer.status_code, spoken.get(job) if job else None, list(self.said)

    def audit(self):
        path = voice_clone_safety.audit_path()
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


class ClonedVoicesInFilmsTests(_Film):
    def test_the_table_for_a_films_lines(self):
        self.speech_fails = True  # the lines stay to be spoken for the next caller
        for caller, row in TABLE.items():
            if caller[0] != "api":  # no agent tool speaks a film's lines
                continue
            for (name, chosen), cell in zip(SETTINGS.items(), row.split()):
                with self.subTest(caller=caller, settings=name):
                    self.set(**chosen)
                    status, _job, said = self.said_by(caller)
                    self.assertEqual([voice for voice, _origin in said], [CLONE] if cell[1] == "Y" else [])
                    self.assertIn(status, (200,) if cell[1] == "Y" else (401, 403))

    def test_the_table_for_giving_a_character_a_cloned_voice(self):
        for caller, row in TABLE.items():
            for (name, chosen), cell in zip(SETTINGS.items(), row.split()):
                with self.subTest(caller=caller, settings=name):
                    self.set(**chosen)
                    done = self.try_edit(caller, "edit_reference",
                                         {"action": "edit_ref", "ref_id": self.mara, "voice": OTHER_CLONE},
                                         {"refId": self.mara, "voice": OTHER_CLONE})
                    self.assertEqual(done, cell[1] == "Y")
                    self.assertEqual(self.film().references.characters[0].voice, OTHER_CLONE if done else CLONE)
                    if done:
                        self.op("edit_reference", refId=self.mara, voice=CLONE)

    def test_every_way_a_voice_gets_into_a_film(self):
        """On the routes from another computer, and over MCP: nothing is written, and no project is left behind."""
        store = default_store()
        bundle = self.base / "storyboards" / self.pid / "exports" / "film.chaosfilm"
        bundle.write_bytes(self.bundle())
        self.op("edit_reference", refId=self.mara, voice=PLAIN)  # Undo would bring the cloned voice back
        before, films = self.film(), len(store.list())
        at = before.revision
        ops = f"/projects/{self.pid}/ops"
        for path, body in (
                (ops, {"revision": at, "op": "edit_reference", "args": {"refId": self.mara, "voice": CLONE}}),
                (ops, {"revision": at, "op": "edit_reference", "args": {"refId": self.mara, "voice": f" {CLONE}"}}),
                (ops, {"revision": at, "op": "set_voices", "args": {"voices": {self.mara: CLONE}}}),
                (ops, {"revision": at, "op": "edit_project", "args": {"defaults": {"voice": CLONE}}}),
                (ops, {"revision": at, "op": "edit_project", "args": {"defaults": {"voice": f" {CLONE}"}}}),
                (f"/projects/{self.pid}/undo", {"revision": at}),
                ("/projects", {"name": "Another", "defaults": {"voice": CLONE}}),
                ("/import", {"path": str(bundle)})):
            with self.subTest(path=path, body=body):
                answer = self.send(REMOTE, path, body)
                self.assertEqual((answer.status_code, answer.json().get("detail")), (403, voice_clone_safety.REFUSED_MESSAGE))
        upload = self.client(ELSEWHERE).post("/api/storyboard/import", content=bundle.read_bytes(), headers=self.headers("app"))
        self.assertEqual(upload.status_code, 403, upload.text[:400])
        for args in ({"action": "edit_ref", "ref_id": self.mara, "voice": CLONE},
                     {"action": "edit", "voice": CLONE},
                     {"action": "edit", "fields": {"defaults": {"voice": CLONE}}},
                     {"action": "undo"}):
            with self.subTest(tool=args):
                answer = self.mcp(AGENT, project_id=self.pid, revision=at, **args)
                self.assertEqual((answer["isError"], answer["content"][0]["text"]), (True, voice_clone_safety.REFUSED_MESSAGE))
        for args in ({"action": "create", "name": "Another", "voice": CLONE},
                     {"action": "create", "name": "Another", "fields": {"defaults": {"voice": CLONE}}},
                     {"action": "import", "project_id": self.pid, "file": bundle.name}):
            with self.subTest(tool=args):
                answer = self.mcp(AGENT, **args)
                self.assertEqual((answer["isError"], answer["content"][0]["text"]), (True, voice_clone_safety.REFUSED_MESSAGE))
        self.assertEqual(self.film(), before)
        self.assertEqual((len(store.list()), len(list(store.root.iterdir()))), (films, films))

    def test_redo_too(self):
        self.window(f"/projects/{self.pid}/undo", {"revision": self.film().revision})  # the person takes the voice back
        self.assertIsNone(self.film().references.characters[0].voice)
        body = {"revision": self.film().revision}
        self.assertEqual(self.send(REMOTE, f"/projects/{self.pid}/redo", body).status_code, 403)
        self.assertTrue(self.mcp(AGENT, action="redo", project_id=self.pid, **body)["isError"])
        self.window(f"/projects/{self.pid}/redo", body)
        self.assertEqual(self.film().references.characters[0].voice, CLONE)

    def bundle(self) -> bytes:
        """The film as it is now, as a ``.chaosfilm`` file."""
        from backend_service.storyboard.bundle import export_bundle

        return export_bundle(default_store(), self.pid).read_bytes()

    def test_the_person_does_all_of_it_in_the_window(self):
        self.op("edit_project", defaults={"voice": OTHER_CLONE})
        made = self.window("/projects", {"name": "Another", "defaults": {"voice": CLONE}})["project"]
        self.assertEqual(made["defaults"]["voice"], CLONE)
        upload = self.client(HERE).post("/api/storyboard/import", content=self.bundle(), headers=self.headers("app"))
        self.assertEqual(upload.status_code, 200, upload.text[:400])
        self.assertEqual(upload.json()["project"]["references"]["characters"][0]["voice"], CLONE)
        self.window(f"/projects/{self.pid}/undo", {"revision": self.film().revision})
        self.window(f"/projects/{self.pid}/redo", {"revision": self.film().revision})
        file = self.base / "film.chaosfilm"
        file.write_bytes(self.bundle())
        by_path = self.window("/import", {"path": str(file)})["project"]
        self.assertEqual(by_path["references"]["characters"][0]["voice"], CLONE)
        self.op("edit_reference", refId=self.mara, voice=PLAIN)
        self.window(f"/projects/{self.pid}/undo", {"revision": self.film().revision})
        self.assertEqual(self.film().references.characters[0].voice, CLONE)
        answer = self.window(f"/projects/{self.pid}/lines/speak", {})  # the page confirms nothing here, as before
        self.assertTrue(spoken.wait(answer["job"]["id"], 30))
        job = spoken.get(answer["job"]["id"])
        self.assertEqual((job.state, job.error, self.said), ("done", None, [(CLONE, "ui"), (OTHER_CLONE, "ui")]))
        self.assertTrue(all(line.clipId for shot in self.film().shots for line in shot.lines))

    def test_the_rest_of_a_film_with_a_cloned_voice_stays_open(self):
        """The voice the person chose stays, and everything else can be changed: also by an edit that sends it back."""
        same = {"refId": self.mara, "voice": CLONE, "description": "an old woman"}
        for n, caller in enumerate((REMOTE, AGENT)):
            with self.subTest(caller=caller):
                self.assertTrue(self.try_edit(caller, "edit_reference", {"action": "edit_ref", "ref_id": self.mara,
                                              "voice": CLONE, "description": f"an old woman {n}"}, same))
                self.assertTrue(self.try_edit(caller, "edit_project", {"action": "edit", "fields": {"name": f"New {n}"}},
                                              {"name": f"New {n}"}))
        self.assertEqual(self.film().references.characters[0].voice, CLONE)
        # Taking it away is no cloning; it is not theirs to give back.
        self.assertTrue(self.try_edit(AGENT, "", {"action": "edit_ref", "ref_id": self.mara, "voice": PLAIN}, {}))
        self.assertFalse(self.try_edit(AGENT, "", {"action": "undo"}, {}))

    def test_another_characters_voice_is_no_leave(self):
        """A cloned voice that is in the film already is still one the caller may not give to somebody else."""
        self.op("add_reference", kind="character", name="Tom", description="a man")
        tom = self.film().references.characters[1].id
        self.assertFalse(self.try_edit(AGENT, "", {"action": "edit_ref", "ref_id": tom, "voice": CLONE}, {}))
        self.assertFalse(self.try_edit(REMOTE, "edit_project", {}, {"defaults": {"voice": CLONE}}))

    def test_no_line_of_a_refused_call_is_spoken(self):
        status, job, said = self.said_by(REMOTE)
        self.assertEqual((status, job, said), (403, None, []))
        self.assertEqual(spoken.of_project(self.pid), [])
        second = self.film().shots[1].id  # the narrator's shot alone asks for no cloned voice
        status, job, said = self.said_by(REMOTE, shotIds=[second])
        self.assertEqual((status, job.state, [origin for _voice, origin in said]), (200, "done", ["remote"]))
        self.assertIsNone(self.film().shots[0].lines[0].clipId)

    def test_a_cloned_voice_given_while_the_job_waits(self):
        """The job began with ready voices; the person then gives Mara a cloned one: it is not the caller's to use."""
        self.op("edit_reference", refId=self.mara, voice=PLAIN)
        speak = voice_speak.speak

        def narrator_first(text, voice, **kw):
            if text == "Who is there?":
                self.op("edit_project", defaults={"voice": CLONE})
            return speak(text, voice, **kw)

        with mock.patch.object(voice_speak, "speak", narrator_first):
            status, job, said = self.said_by(REMOTE)
        self.assertEqual((status, job.state, job.error), (200, "failed", voice_clone_safety.REFUSED_MESSAGE))
        self.assertEqual(said, [(PLAIN, "remote")])

    def test_a_cloned_voice_given_before_the_jobs_turn(self):
        """No line is spoken then, not the ones in ready voices either."""
        self.op("edit_reference", refId=self.mara, voice=PLAIN)

        def turn(*_args):
            self.op("edit_project", defaults={"voice": CLONE})
            return True

        with mock.patch.object(spoken.batch_turn, "join", turn):
            status, job, said = self.said_by(REMOTE)
        self.assertEqual((status, job.state, job.error), (200, "failed", voice_clone_safety.REFUSED_MESSAGE))
        self.assertEqual(said, [])

    def test_an_agent_whose_token_is_replaced_does_not_become_the_window(self):
        """Without API auth a call with an unknown token counts as the window's."""
        self.set(tick=True)
        self.op("edit_project", defaults={"voice": CLONE})
        speak = voice_speak.speak

        def then_replace_the_token(text, voice, **kw):
            result = speak(text, voice, **kw)
            self.set()
            access.rotate_token()
            return result

        with mock.patch.object(voice_speak, "speak", then_replace_the_token):
            status, job, said = self.said_by(("api", "agent", HERE, False))
        self.assertEqual((status, job.state, job.error), (200, "failed", voice_clone_safety.REFUSED_MESSAGE))
        self.assertEqual(said, [(CLONE, "agent")])
        self.assertEqual((self.audit()[-1]["event"], self.audit()[-1]["origin"]), ("refused", "agent"))

    def test_a_box_unticked_while_the_job_waits(self):
        caller = ("api", "agent", HERE, False)
        self.set(tick=True)
        self.op("edit_project", defaults={"voice": CLONE})
        speak = voice_speak.speak

        def then_untick(text, voice, **kw):
            result = speak(text, voice, **kw)
            self.set()
            return result

        with mock.patch.object(voice_speak, "speak", then_untick):
            status, job, said = self.said_by(caller)
        self.assertEqual((status, job.state, job.error), (200, "failed", voice_clone_safety.REFUSED_MESSAGE))
        self.assertEqual(said, [(CLONE, "agent")])

    def test_refusals_are_in_the_audit_log_with_who_asked(self):
        self.said_by(REMOTE)
        self.try_edit(AGENT, "", {"action": "edit_ref", "ref_id": self.mara, "voice": OTHER_CLONE}, {})
        self.assertEqual([(line["event"], line["origin"]) for line in self.audit()], [("refused", "remote"), ("refused", "agent")])


class TheRecordOfACloneTests(_Film):
    """With the real ``voice_speak`` down to the worker: whose voice it is, and who asked, on every path."""

    def setUp(self):
        super().setUp()
        self.record = {"id": "v1", "title": "Mara's voice", "consent": {"speakerName": "Ann"}}
        rendered = SimpleNamespace(wav=wav_bytes(0.2), duration_s=0.2, seconds=0.1, chunks=1, notes=[])
        row = {"repo": "r", "key": "k", "name": "n"}
        saved = self.base / "saved.wav"
        saved.write_bytes(wav_bytes(0.2))
        for patcher in (mock.patch.object(voice_speak, "speak", REAL_SPEAK),
                        mock.patch.object(voice_clone, "get_voice", lambda voice_id: self.record),
                        mock.patch.object(voice_clone, "clone_plan", return_value=(None, row, self.record or {}, [])),
                        mock.patch.object(voice_speak, "render", return_value=rendered),
                        mock.patch.object(voice_clone, "mark_cloned", return_value=wav_bytes(0.2)),
                        mock.patch.object(voice_library, "create", return_value={"id": "x", "durationS": 0.2}),
                        mock.patch.object(voice_library, "audio_path", return_value=saved)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def spoken_lines(self):
        return [(line["origin"], line["permissionConfirmed"]) for line in self.audit() if line["event"] == "speak"]

    def test_the_log_says_who_asked(self):
        for caller, chosen, origin in ((WINDOW, {}, "ui"), (REMOTE, {"old": True}, "remote"),
                                       (("api", "agent", HERE, False), {"tick": True}, "agent")):
            with self.subTest(origin=origin):
                self.set(**chosen)
                self.op("set_lines", shotId=self.first, lines=[{"speaker": "Mara", "text": f"Said for {origin}."}])
                status, job, _said = self.said_by(caller, shotIds=[self.first])
                self.assertEqual((status, job.state, job.error), (200, "done", None))
                self.assertEqual(self.spoken_lines()[-1][0], origin)

    def test_a_caller_other_than_the_window_confirms_the_permission(self):
        """As for speech with a cloned voice anywhere else, and before a job starts."""
        self.set(old=True)
        status, job, _said = self.said_by(REMOTE, permissionConfirmed=False)
        self.assertEqual((status, job, self.spoken_lines()), (400, None, []))
        self.assertEqual(self.said_by(REMOTE)[1].state, "done")
        self.assertEqual(self.spoken_lines(), [("remote", True)])

    def test_no_stored_record_no_speech(self):
        self.record = None
        for caller, chosen in ((WINDOW, {}), (REMOTE, {"old": True})):
            with self.subTest(caller=caller):
                self.set(**chosen)
                _status, job, _said = self.said_by(caller)
                self.assertEqual(job.state, "failed")
                self.assertIn("permission record is missing", job.error)
        self.assertEqual(self.spoken_lines(), [])


class TheLeadAndDoTheRestTests(_Film):
    def request(self, caller=WINDOW, path="/api/storyboard"):
        """What a run keeps of the call that started it."""
        _way, token, computer, _asks = caller
        return SimpleNamespace(app=self.app, url=SimpleNamespace(path=path), headers={k.lower(): v for k, v in self.headers(token).items()},
                               client=SimpleNamespace(host=computer))

    def lead(self, guard=True, **args):
        """The film's lead (or a chat) edits the project. Its tools run inside the app, with the person's own call."""
        tools = studio_tools(self.request(), guard=LeadGuard(self.pid) if guard else None)
        tool = next(t for t in tools if t.name == "storyboard_project")
        return tool.execute_structured(project_id=self.pid, revision=self.film().revision, **args).data

    def test_the_lead_and_a_chat_never_choose_a_cloned_voice(self):
        self.set(tick=True, others=True, old=True)  # the ticks are for agents, not for the app's own models
        for guard in (True, False):
            for args in ({"action": "edit_ref", "ref_id": self.mara, "voice": OTHER_CLONE},
                         {"action": "edit", "voice": CLONE}, {"action": "edit", "fields": {"defaults": {"voice": CLONE}}}):
                with self.subTest(guard=guard, args=args):
                    self.assertIn("Only the person", self.lead(guard, **args).get("error", ""))
        self.assertEqual({line["origin"] for line in self.audit() if line["event"] == "refused"}, {"lead"})
        # What is no choice of a cloned voice goes through: another voice, and other words with the voice as it is.
        self.assertNotIn("error", self.lead(action="edit_ref", ref_id=self.mara, voice=CLONE, description="an old woman"))
        self.assertEqual(self.film().references.characters[0].voice, CLONE)
        self.assertNotIn("error", self.lead(action="edit_ref", ref_id=self.mara, voice=PLAIN))

    def lines_step(self, request):
        """Do the rest at the lines step: the app speaks them for whoever started the run."""
        adapter = rest.RestAdapter(jobs=lambda pid: [], can_make=lambda: "no music model", store=default_store(),
                                   can_speak=lambda: None)
        project, _folder = adapter.load(self.pid)
        step = adapter._lines_step(project, {"steps": [{"id": "timeline", "lines": 2, "speech": None}]})  # noqa: SLF001
        step["act"](request)
        job = spoken.of_project(self.pid)[-1]
        self.assertTrue(spoken.wait(job.id, 30))
        return spoken.get(job.id)

    def test_do_the_rest_speaks_for_the_person_who_started_it(self):
        job = self.lines_step(self.request())
        self.assertEqual((job.state, job.error), ("done", None))
        self.assertEqual([(voice, origin) for voice, origin in self.said][0], (CLONE, "ui"))

    def test_do_the_rest_of_someone_who_may_not_clone_speaks_nothing(self):
        for request in (self.request(REMOTE), None):
            with self.assertRaisesRegex(ValueError, "Allow voice cloning"):
                self.lines_step(request)
        self.assertEqual((self.said, spoken.of_project(self.pid)), ([], []))

    def start(self, caller):
        with mock.patch.object(lead_service, "start") as start, mock.patch.object(lead_service, "snapshot", return_value={}):
            answer = self.send(caller, f"/projects/{self.pid}/lead/start", {"job": "rest"})
        return answer, start.called

    def test_do_the_rest_is_refused_before_anything_is_made(self):
        answer, started = self.start(REMOTE)
        self.assertEqual((answer.status_code, answer.json()["detail"], started), (403, voice_clone_safety.REFUSED_MESSAGE, False))
        self.assertEqual(self.start(WINDOW)[1], True)
        # A film whose shots are still to be written would speak them in the cloned voice later on.
        for shot in self.film().shots:
            self.op("remove_shot", shotId=shot.id)
        self.assertEqual((self.start(REMOTE)[0].status_code, self.start(WINDOW)[1]), (403, True))
        self.op("edit_reference", refId=self.mara, voice=PLAIN)
        self.assertEqual(self.start(REMOTE)[1], True)


if __name__ == "__main__":
    unittest.main()
