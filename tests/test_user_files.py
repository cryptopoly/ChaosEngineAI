"""The files that hold the user's chats, settings and history: a crash, a locked file or a damaged one loses nothing."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.helpers import persistence


def chat(sid: str, **extra) -> dict:
    return {"id": sid, "title": sid, "messages": [{"role": "user", "text": "x"}], **extra}


class _Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class CrashDuringASaveTests(_Folder):
    """BC-22: a save that dies half way leaves the old file whole."""

    def _half_written(self, save, path: Path):
        before = path.read_text(encoding="utf-8")
        files = sorted(path.parent.iterdir())

        def dies(*args, **kwargs):
            stream = open(*args, **kwargs)
            write = stream.write

            def half(text):
                write(text[: len(text) // 2])
                raise OSError("the app was stopped")

            stream.write = half
            return stream

        with mock.patch("backend_service.helpers.atomic_file.open", dies, create=True), self.assertRaises(OSError):
            save()
        self.assertEqual(path.read_text(encoding="utf-8"), before)
        self.assertEqual(sorted(path.parent.iterdir()), files)

    def test_benchmark_history(self):
        path = self.dir / "benchmark-history.json"
        run = {"id": "b1", "label": "one"}
        persistence._save_benchmark_runs([run], path)
        self._half_written(lambda: persistence._save_benchmark_runs([run, {"id": "b2", "label": "two"}], path), path)
        self.assertEqual(persistence._load_benchmark_runs(path), [run])

    def test_voice_and_music_settings(self):
        from backend_service import music_env, music_runtime, voice_env, voice_runtime

        for module, env, name, key in (
            (voice_runtime, voice_env, "VOICE_DATA_DIR", "idleUnloadMinutes"),
            (music_runtime, music_env, "MUSIC_DATA_DIR", "idleUnloadMinutes"),
        ):
            with self.subTest(module.__name__), mock.patch.object(env, name, self.dir / name):
                module.save_settings({key: 7})
                self._half_written(lambda: module.save_settings({key: 9}), self.dir / name / "settings.json")
                self.assertEqual(module.load_settings()[key], 7)


class _Locks(_Folder):
    def setUp(self):
        super().setUp()
        self.chats = self.dir / "chat-sessions.json"
        waits = mock.patch.object(persistence, "_READ_WAIT_S", 0)
        waits.start()
        self.addCleanup(waits.stop)
        self.addCleanup(persistence._BUSY.clear)
        # A reply is refused on a computer without free memory, and the one that runs the tests may be just that.
        memory = mock.patch("backend_service.helpers.memory_gate.snapshot_memory_signals", return_value=(64.0, 10.0))
        memory.start()
        self.addCleanup(memory.stop)

    def _kept(self, name: str) -> list[Path]:
        return sorted(self.dir.glob(f"{name}.unreadable-*"))

    def _locked(self, path: Path, times: int):
        """``path`` refuses to open ``times`` times, as a file a virus scanner holds does on Windows."""
        real, left = Path.read_text, [times]

        def read_text(target, *args, **kwargs):
            if target == path and left[0] > 0:
                left[0] -= 1
                raise PermissionError(13, "used by another process", str(target))
            return real(target, *args, **kwargs)

        return mock.patch.object(Path, "read_text", read_text)

    def _client(self):
        """The real app on this folder's files, with a made-up model loaded."""
        from fastapi.testclient import TestClient

        from backend_service.app import create_app
        from backend_service.state import ChaosEngineState
        from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot

        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
            settings_path=self.dir / "settings.json", benchmarks_path=self.dir / "benchmark-history.json",
            chat_sessions_path=self.chats,
        )
        state.runtime = FakeRuntime()
        state.runtime.load_model(model_ref="org/loaded", backend="mlx")
        return TestClient(create_app(state=state, api_token="t"), headers={"Authorization": "Bearer t"})


class UnreadableFileTests(_Locks):
    """BC-05: a chat or settings file that cannot be read is kept, and the user is told."""

    def test_damaged_chats_survive_the_next_save(self):
        for content in (b'[{"id": "a", "title": "a"', b"\xff\xfe\x00broken", b"", b'{"not": "a list"}'):
            with self.subTest(content=content):
                for old in self.dir.iterdir():
                    old.unlink()
                self.chats.write_bytes(content)
                self.assertEqual(persistence._load_chat_sessions(self.chats), [])
                persistence._save_chat_sessions([chat("new")], self.chats)
                kept = self._kept("chat-sessions")
                self.assertEqual([p.read_bytes() for p in kept], [content])
                self.assertEqual([s["id"] for s in persistence._load_chat_sessions(self.chats)], ["new"])
                notice = persistence.data_notices(self.dir)
                self.assertEqual([(n["kind"], n["file"], n["path"]) for n in notice],
                                 [("unreadable", "chat-sessions.json", str(kept[0]))])

    def test_a_short_lock_at_start_is_waited_out(self):
        persistence._save_chat_sessions([chat("a")], self.chats)
        with self._locked(self.chats, 3):
            self.assertEqual([s["id"] for s in persistence._load_chat_sessions(self.chats)], ["a"])
        self.assertEqual(persistence.data_notices(self.dir), [])

    def test_a_long_lock_brings_the_chats_back_at_a_later_save(self):
        persistence._save_chat_sessions([chat("a"), chat("b")], self.chats)
        before = self.chats.read_bytes()
        with self._locked(self.chats, 10_000):
            sessions = persistence._load_chat_sessions(self.chats)
            self.assertEqual(sessions, [])
            self.assertEqual([n["kind"] for n in persistence.data_notices(self.dir)], ["busy"])
            sessions.insert(0, chat("new"))
            with self.assertRaises(OSError):
                persistence._save_chat_sessions(sessions, self.chats)
            self.assertEqual(self.chats.read_bytes(), before)
        persistence._save_chat_sessions(sessions, self.chats)
        self.assertEqual([s["id"] for s in sessions], ["new", "a", "b"])
        self.assertEqual([s["id"] for s in persistence._load_chat_sessions(self.chats)], ["new", "a", "b"])
        self.assertEqual(persistence.data_notices(self.dir), [])

    def test_damaged_settings_and_keys_are_kept(self):
        from backend_service.helpers.settings import _load_settings, _save_settings

        path = self.dir / "settings.json"
        settings = _load_settings(path, 8876, self.dir)
        settings["remoteProviders"] = [{"id": "p", "label": "p", "apiBase": "https://example.com/v1", "apiKey": "k", "model": ""}]
        _save_settings(settings, path)
        path.write_text("{ damaged", encoding="utf-8")
        fresh = _load_settings(path, 8876, self.dir)
        self.assertEqual(fresh["remoteProviders"], [])
        _load_settings(path, 8876, self.dir)  # read again elsewhere in the app: no second copy
        _save_settings(fresh, path)
        self.assertEqual([p.read_text(encoding="utf-8") for p in self._kept("settings")], ["{ damaged"])
        self.assertEqual([json.loads(p.read_text(encoding="utf-8"))["remoteProviderKeys"] for p in self._kept("secrets")],
                         [{"p": "k"}])

    PROVIDER = {"id": "p", "label": "Mine", "apiBase": "https://example.com/v1", "apiKey": "k-secret", "model": "m"}

    def _saved_settings(self) -> Path:
        """A settings file and a key file as the app left them, both different from the defaults."""
        from backend_service.helpers.settings import _load_settings, _save_settings

        path = self.dir / "settings.json"
        settings = _load_settings(path, 8876, self.dir)
        settings.update(
            theme="light", hfCachePath=str(self.dir / "models"), favoriteModelRefs=["a/one", "a/two"], huggingFaceToken="hf_mine",
            modelDirectories=[{"id": "mine", "label": "Mine", "path": str(self.dir), "enabled": True, "source": "user"}],
            remoteProviders=[dict(self.PROVIDER)],
        )
        _save_settings(settings, path)
        return path

    def _on_disk(self, path: Path) -> tuple[dict, dict]:
        return tuple(json.loads(p.read_text(encoding="utf-8")) for p in (path, path.with_name("secrets.json")))

    def test_settings_locked_only_at_start_come_back_with_the_changes_since(self):
        from backend_service.helpers.settings import _load_settings, _save_settings

        for name in ("settings.json", "secrets.json"):
            with self.subTest(locked=name), mock.patch.dict("os.environ"):
                path = self._saved_settings()
                want, keys = self._on_disk(path)
                files = {p: p.read_bytes() for p in (path, path.with_name("secrets.json"))}
                with self._locked(self.dir / name, 10_000):
                    settings = _load_settings(path, 8876, self.dir)
                    settings["musicEmbedTag"] = False
                    settings["favoriteModelRefs"] = [*settings["favoriteModelRefs"], "a/new"]
                    with self.assertRaises(persistence.HeldFileError) as refused:
                        _save_settings(settings, path)
                    self.assertIn(name, str(refused.exception))
                    self.assertIn("Nothing was written over it", str(refused.exception))
                self.assertEqual({p: p.read_bytes() for p in files}, files)
                _save_settings(settings, path)
                want = {**want, "musicEmbedTag": False, "favoriteModelRefs": ["a/one", "a/two", "a/new"]}
                self.assertEqual(self._on_disk(path), (want, keys))
                # The app itself shows them again too, and the file was never renamed.
                self.assertEqual((settings["theme"], settings["huggingFaceToken"], settings["remoteProviders"][0]["apiKey"]),
                                 ("light", "hf_mine", "k-secret"))
                self.assertEqual(self._kept("settings") + self._kept("secrets"), [])
                settings["theme"] = "dark"  # from now on a plain save
                _save_settings(settings, path)
                self.assertEqual(self._on_disk(path)[0]["theme"], "dark")

    def test_a_list_changed_while_the_settings_were_locked_loses_no_entry(self):
        from backend_service.helpers.settings import _load_settings, _save_settings

        path = self._saved_settings()
        with mock.patch.dict("os.environ"):
            with self._locked(path, 10_000):
                settings = _load_settings(path, 8876, self.dir)
            usual = settings["modelDirectories"][0]["id"]
            settings["remoteProviders"] = [{**self.PROVIDER, "id": "new", "apiKey": "k-new"}]
            settings["modelDirectories"] = settings["modelDirectories"][1:] + [
                {"id": "added", "label": "Added", "path": str(self.dir / "x"), "enabled": True, "source": "user"}]
            _save_settings(settings, path)
        public, keys = self._on_disk(path)
        self.assertEqual([p["id"] for p in public["remoteProviders"]], ["p", "new"])
        self.assertEqual(keys, {"huggingFaceToken": "hf_mine", "remoteProviderKeys": {"p": "k-secret", "new": "k-new"}})
        self.assertEqual([d["id"] for d in public["modelDirectories"]], ["mine", "added"])
        self.assertNotIn(usual, [d["id"] for d in public["modelDirectories"]])

    def test_a_saved_key_is_never_joined_to_another_address(self):
        from backend_service.helpers.settings import _load_settings, _save_settings

        path = self._saved_settings()
        with mock.patch.dict("os.environ"):
            with self._locked(path.with_name("secrets.json"), 10_000):
                settings = _load_settings(path, 8876, self.dir)
            settings["remoteProviders"] = [{**settings["remoteProviders"][0], "apiBase": "https://other.example/v1"}]
            _save_settings(settings, path)
        self.assertEqual(self._on_disk(path)[1]["remoteProviderKeys"], {})

    def test_settings_found_damaged_after_the_lock_are_set_aside(self):
        from backend_service.helpers.settings import _load_settings, _save_settings

        path = self._saved_settings()
        with mock.patch.dict("os.environ"):
            with self._locked(path, 10_000):
                settings = _load_settings(path, 8876, self.dir)
            path.write_text("{ damaged", encoding="utf-8")
            settings["theme"] = "light"
            _save_settings(settings, path)
        self.assertEqual([p.read_text(encoding="utf-8") for p in self._kept("settings")], ["{ damaged"])
        self.assertEqual(self._on_disk(path)[0]["theme"], "light")

    def test_a_reader_that_finds_the_settings_locked_changes_nothing_for_the_app(self):
        """The output folder is read from the file while the app runs: a lock then is no reason to join anything."""
        from backend_service.helpers.settings import _load_settings, _save_settings

        path = self._saved_settings()
        with mock.patch.dict("os.environ"):
            settings = _load_settings(path, 8876, self.dir)
            with self._locked(path, 10_000):
                _load_settings(path, 8876, self.dir)
            self.assertEqual(persistence.data_notices(self.dir), [])
            settings["theme"] = "dark"  # the default, chosen now
            _save_settings(settings, path)
        self.assertEqual(self._on_disk(path)[0]["theme"], "dark")
        self.assertEqual(self._kept("settings"), [])

    def test_one_half_written_read_after_a_lock_is_not_called_damage(self):
        persistence._save_chat_sessions([chat("a")], self.chats)
        real, answers = Path.read_text, [PermissionError(13, "in use"), '[{"id": "a", "ti']

        def read_text(target, *args, **kwargs):
            answer = answers.pop(0) if target == self.chats and answers else None
            if isinstance(answer, OSError):
                raise answer
            return answer if answer is not None else real(target, *args, **kwargs)

        with mock.patch.object(Path, "read_text", read_text):
            self.assertEqual([s["id"] for s in persistence._load_chat_sessions(self.chats)], ["a"])
        self.assertEqual(self._kept("chat-sessions"), [])

    def test_benchmark_results_locked_only_at_start_come_back(self):
        path = self.dir / "benchmark-history.json"
        persistence._save_benchmark_runs([{"id": "b1", "label": "one"}, {"id": "b2", "label": "two"}], path)
        before = path.read_bytes()
        with self._locked(path, 10_000):
            runs = persistence._load_benchmark_runs(path)
            self.assertEqual([n["kind"] for n in persistence.data_notices(self.dir)], ["busy"])
            runs.insert(0, {"id": "b3", "label": "three"})
            with self.assertRaises(persistence.HeldFileError):
                persistence._save_benchmark_runs(runs, path)
            self.assertEqual(path.read_bytes(), before)
        persistence._save_benchmark_runs(runs, path)
        self.assertEqual([r["id"] for r in persistence._load_benchmark_runs(path)], ["b3", "b1", "b2"])
        self.assertEqual([r["id"] for r in runs], ["b3", "b1", "b2"])
        self.assertEqual((self._kept("benchmark-history"), persistence.data_notices(self.dir)), ([], []))

    def test_workspaces_locked_only_at_start_come_back(self):
        from backend_service.helpers.workspaces import WorkspaceRegistry

        path = self.dir / "workspaces.json"
        old = WorkspaceRegistry(path, self.dir / "workspaces").create("Old")
        with self._locked(path, 10_000):
            registry = WorkspaceRegistry(path, self.dir / "workspaces")
            with self.assertRaises(persistence.HeldFileError):
                registry.create("New")
        registry.create("Newer")
        self.assertEqual(sorted(w["title"] for w in WorkspaceRegistry(path, self.dir / "workspaces").list_all()), ["Newer", "Old"])
        self.assertEqual(registry.get(old["id"])["title"], "Old")

    def test_the_running_app_refuses_a_change_while_locked_and_joins_it_after(self):
        path = self._saved_settings()
        with mock.patch.dict("os.environ"), self._locked(path, 10_000):
            client = self._client()
            kinds = lambda: [(n["kind"], n.get("file")) for n in client.get("/api/settings/storage/notices").json()["notices"]]
            self.assertEqual(kinds(), [("busy", "settings.json")])
            refused = client.patch("/api/settings", json={"musicEmbedTag": False})
            self.assertEqual(refused.status_code, 409, refused.text)
            self.assertIn("settings.json", str(refused.json()["detail"]))
            self.assertEqual(client.post("/api/settings/lmstudio-dir", json={"path": ""}).status_code, 409)
        with mock.patch.dict("os.environ"):
            self.assertEqual(client.patch("/api/settings", json={"musicEmbedTag": False}).status_code, 200)
            shown = client.get("/api/settings").json()["settings"]
        self.assertEqual((shown["theme"], shown["musicEmbedTag"], shown["remoteProviders"][0]["hasApiKey"]), ("light", False, True))
        self.assertEqual((self._on_disk(path)[0]["theme"], kinds()), ("light", []))

    def test_a_setting_picked_on_its_own_counts_even_when_it_is_the_one_shown(self):
        """The defaults are shown for a locked file, so picking one of them looks like no change."""
        form = {"requireApiAuth": True, "allowRemoteConnections": False, "preferredServerPort": 8876}
        for sent, theme in (({"theme": "dark"}, "dark"), ({"theme": "dark", **form}, "light"), ({"theme": None}, "light")):
            with self.subTest(sent=sent), mock.patch.dict("os.environ"):
                path = self._saved_settings()
                public = {**self._on_disk(path)[0], "requireApiAuth": False}
                path.write_text(json.dumps(public), encoding="utf-8")
                with self._locked(path, 10_000):
                    client = self._client()
                self.assertEqual(client.patch("/api/settings", json=sent).status_code, 200)
                now = self._on_disk(path)[0]
                self.assertEqual((now["theme"], now["requireApiAuth"]), (theme, False))

    def test_unreadable_keys_are_not_written_over(self):
        from backend_service.helpers.settings import _load_settings, _save_settings

        path, secrets = self.dir / "settings.json", self.dir / "secrets.json"
        secrets.write_text("{ damaged", encoding="utf-8")
        _save_settings(_load_settings(path, 8876, self.dir), path)
        self.assertEqual([p.read_text(encoding="utf-8") for p in self._kept("secrets")], ["{ damaged"])

    def test_benchmarks_and_the_data_folder_pointer(self):
        from backend_service.helpers.settings import _load_data_location

        runs, pointer = self.dir / "benchmark-history.json", self.dir / ".location.json"
        for path in (runs, pointer):
            path.write_text("{ damaged", encoding="utf-8")
        self.assertEqual(persistence._load_benchmark_runs(runs), [])
        self.assertEqual(_load_data_location(pointer, self.dir), self.dir)
        self.assertEqual(sorted(n["file"] for n in persistence.data_notices(self.dir)),
                         [".location.json", "benchmark-history.json"])


def said(role: str, text: str, at: int | None = None, **extra) -> dict:
    return {"role": role, "text": text, **({"createdAt": at} if at else {}), **extra}


class ChatOpenedAgainWhileLockedTests(_Locks):
    """BC-05: a chat opened under an id the locked file already has (a film's lead thread, or a chat a window still
    shows) is joined with the saved one: no message is lost and none is there twice."""

    SAVED = {"id": "s1", "title": "Trip", "pinned": True, "thinkingMode": "auto", "modelRef": "org/saved",
             "modelBackend": "gguf", "contextTokens": 8192, "documents": [{"id": "d1"}, {"id": "d2"}],
             "messages": [said("user", "Where to?", 1), said("assistant", "Lisbon.", 2)]}
    PLAIN = {"id": "s1", "title": "Trip", "messages": SAVED["messages"]}  # it runs on the model that is loaded

    def _refused(self, *chats: dict, saved: dict | None = None) -> list[dict]:
        """The running app's chats, made while the file with ``saved`` was locked; their first save was refused."""
        self.chats.write_text(json.dumps([saved or self.SAVED, chat("other")]), encoding="utf-8")
        with self._locked(self.chats, 10_000):
            sessions = persistence._load_chat_sessions(self.chats)
            sessions.extend(chats)
            with self.assertRaises(persistence.HeldFileError):
                persistence._save_chat_sessions(sessions, self.chats)
        return sessions

    @staticmethod
    def _opened(**extra) -> dict:
        return {"id": "s1", "title": "New chat", "pinned": False, "thinkingMode": "off", "modelRef": "org/loaded",
                "modelBackend": "mlx", "contextTokens": 32768, "messages": [], **extra}

    def _joined(self, sessions: list[dict]) -> dict:
        persistence._save_chat_sessions(sessions, self.chats)
        self.assertEqual(persistence._load_chat_sessions(self.chats), sessions)
        self.assertEqual([s["id"] for s in sessions], ["s1", "other"])
        return sessions[0]

    def test_the_saved_messages_come_first_in_the_objects_the_app_holds(self):
        opened = self._opened()
        messages = opened["messages"]
        sessions = self._refused(opened)
        question = said("user", "And then?", 3)
        messages.append(question)  # a turn has begun
        joined = self._joined(sessions)
        self.assertIs(joined, opened)
        self.assertIs(joined["messages"], messages)
        self.assertTrue(any(m is question for m in messages))
        self.assertEqual([m["text"] for m in messages], ["Where to?", "Lisbon.", "And then?"])
        self.assertEqual({k: joined[k] for k in self.SAVED if k != "messages"},
                         {k: v for k, v in self.SAVED.items() if k != "messages"})
        messages.append(said("assistant", "Porto.", 4))
        self.assertEqual([m["text"] for m in self._joined(sessions)["messages"]],
                         ["Where to?", "Lisbon.", "And then?", "Porto."])

    def test_a_chat_opened_as_the_lock_ends_gets_everything_at_its_first_save(self):
        self.chats.write_text(json.dumps([self.SAVED, chat("other")]), encoding="utf-8")
        with self._locked(self.chats, 10_000):
            sessions = persistence._load_chat_sessions(self.chats)
        sessions.append(self._opened())
        self.assertEqual(self._joined(sessions), self.SAVED)

    def test_what_was_changed_in_the_new_thread_stays(self):
        opened = self._opened()
        sessions = self._refused(opened)
        opened.update(title="Summer", thinkingMode="low", modelRef="org/picked", documents=[{"id": "d3"}])
        opened["messages"].append(said("user", "And then?", 3))
        joined = self._joined(sessions)
        self.assertEqual((joined["title"], joined["thinkingMode"], joined["pinned"]), ("Summer", "low", True))
        # A model goes with how it is loaded: half of the saved one's would load nothing.
        self.assertEqual((joined["modelRef"], joined["modelBackend"], joined["contextTokens"]), ("org/picked", "mlx", 32768))
        self.assertEqual([d["id"] for d in joined["documents"]], ["d1", "d2", "d3"])

    def test_a_name_the_app_made_from_the_new_message_does_not_replace_the_saved_one(self):
        for made in ("plan a trip to Rome", "plan a trip to Rome (2)"):
            opened = self._opened()
            sessions = self._refused(opened)
            opened["title"] = made
            opened["messages"].append(said("user", "Can you plan a trip to Rome", 3))
            self.assertEqual(self._joined(sessions)["title"], "Trip", made)

    def test_no_message_is_there_twice_and_a_repeated_one_is_kept(self):
        """A window that was open before the restart sends the whole thread back."""
        first = [said("user", "Hi"), said("assistant", "Hello."), said("user", "Hi"), said("assistant", "Yes?"),
                 said("user", "Go on", 5, id="m4")]
        for held, expected in (
            ([*first, said("user", "Hi", 9)], ["Hi", "Hello.", "Hi", "Yes?", "Go on", "Hi"]),
            ([first[0], first[1], first[4]], ["Hi", "Hello.", "Hi", "Yes?", "Go on"]),
            ([said("user", "Hi", 9)], ["Hi", "Hello.", "Hi", "Yes?", "Go on", "Hi"]),
            ([said("user", "Go on", 5, id="m4", variants=["b"])], ["Hi", "Hello.", "Hi", "Yes?", "Go on"]),
        ):
            with self.subTest(held=held):
                opened = self._opened()
                sessions = self._refused(opened, saved={**self.SAVED, "messages": first})
                opened["messages"] = json.loads(json.dumps(held))
                joined = self._joined(sessions)
                self.assertEqual([m["text"] for m in joined["messages"]], expected)
                self.assertEqual([m.get("variants") for m in joined["messages"] if m["text"] == "Go on"],
                                 [held[-1].get("variants")])

    def _on_disk_texts(self, sid: str = "s1") -> list[str]:
        threads = [s for s in json.loads(self.chats.read_text(encoding="utf-8")) if s["id"] == sid]
        self.assertEqual(len(threads), 1)
        return [m["text"] for m in threads[0]["messages"]]

    def test_the_next_turn_reads_the_saved_messages(self):
        self.chats.write_text(json.dumps([self.PLAIN]), encoding="utf-8")
        with mock.patch.dict("os.environ"):
            with self._locked(self.chats, 10_000):
                client = self._client()
                state = client.app.state.chaosengine
                self.assertEqual(client.post("/api/chat/generate", json={"sessionId": "s1", "prompt": "One"}).status_code, 200)
            self.assertEqual(self._on_disk_texts(), ["Where to?", "Lisbon."])
            self.assertEqual(client.post("/api/chat/generate", json={"sessionId": "s1", "prompt": "Two"}).status_code, 200)
        reply = state.chat_sessions[0]["messages"][-1]["text"]
        self.assertEqual([m["text"] for m in state.runtime.last_generate_kwargs["history"]],
                         ["Where to?", "Lisbon.", "One", reply])
        self.assertEqual(self._on_disk_texts(), ["Where to?", "Lisbon.", "One", reply, "Two", reply])
        self.assertEqual(state.chat_sessions[0]["title"], "Trip")

    def test_a_lock_that_ends_while_a_reply_is_written(self):
        self.chats.write_text(json.dumps([self.PLAIN]), encoding="utf-8")
        lock = self._locked(self.chats, 10_000)
        with mock.patch.dict("os.environ"):
            lock.start()
            self.addCleanup(mock.patch.stopall)
            client = self._client()
            state = client.app.state.chaosengine
            real = state.runtime.stream_generate

            def stream(**kwargs):
                lock.stop()
                with state._lock:
                    state._persist_sessions()  # another chat was saved meanwhile
                self.assertEqual(self._on_disk_texts(), ["Where to?", "Lisbon.", "One"])
                yield from real(**kwargs)

            with mock.patch.object(state.runtime, "stream_generate", stream):
                answer = client.post("/api/chat/generate/stream", json={"sessionId": "s1", "prompt": "One"})
            self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(self._on_disk_texts(), ["Where to?", "Lisbon.", "One", "Streaming compare output."])

    def test_a_films_lead_thread_keeps_its_messages_and_what_the_lead_has_not_read(self):
        from types import SimpleNamespace

        from backend_service.lead import service

        project = SimpleNamespace(id="p1", name="Film")
        waiting = said("user", "Make it darker", 3)
        saved = {"id": "lead-p1", "title": "Film", "messages": self.SAVED["messages"], "kept": [waiting]}
        for refused in (False, True):
            with self.subTest(refused=refused), mock.patch.dict("os.environ"):
                self.chats.write_text(json.dumps([saved]), encoding="utf-8")
                with self._locked(self.chats, 10_000):
                    client = self._client()
                    state = client.app.state.chaosengine
                    if refused:
                        service.ensure(state, project)["kept"] = [said("user", "And rain", 4)]
                thread = service.ensure(state, project)
                app_request = SimpleNamespace(app=client.app)
                with mock.patch("backend_service.lead.guard.project_models", return_value=lambda kind: ["org/x"]), \
                        mock.patch.object(state, "generate_stream", side_effect=lambda request, **_: state._ensure_session(request.sessionId)):
                    self.assertTrue(service._send(app_request, "lead-p1", thread, "Go on"))
                self.assertEqual(self._on_disk_texts("lead-p1"), ["Where to?", "Lisbon."])
                self.assertIs(service.find(state, "lead-p1"), thread)
                # In the thread before the turn was made up, it went with it; otherwise it is still to be sent.
                self.assertEqual(thread.get("kept") or [], [waiting] if refused else [])


    def test_a_message_to_a_films_lead_finds_its_thread_once_the_file_opens(self):
        """It was refused as never started until something else saved a chat."""
        from types import SimpleNamespace

        from backend_service.lead import service

        self.chats.write_text(json.dumps([{"id": "lead-p1", "title": "Film", "messages": self.SAVED["messages"]}]), encoding="utf-8")
        project = SimpleNamespace(id="p1", name="Film")
        with mock.patch.dict("os.environ"), mock.patch.object(service, "_send", return_value=True) as sent:
            with self._locked(self.chats, 10_000):
                app_request = SimpleNamespace(app=self._client().app)
                with self.assertRaises(service.LeadError):
                    service.message(app_request, project, "Make it darker")
            service.message(app_request, project, "Make it darker")
        self.assertEqual([m["text"] for m in sent.call_args.args[2]["messages"]], ["Where to?", "Lisbon."])


class NamelessChatTests(_Folder):
    """BC-05: a chat without a title or an id is still the user's chat."""

    def test_a_chat_without_a_title_or_an_id_is_kept(self):
        path = self.dir / "chat-sessions.json"
        no_title, no_id = chat("b"), chat("c")
        del no_title["title"], no_id["id"]
        saved = [chat("a", title=""), no_title, no_id, chat("d", title="  ", id=None), chat("e")]
        path.write_text(json.dumps([*saved, {"title": "nothing in it", "messages": []}, "not a chat"]), encoding="utf-8")
        chats = persistence._load_chat_sessions(path)
        self.assertEqual([c["title"] for c in chats], ["New chat", "New chat", "c", "New chat", "e"])
        self.assertEqual([chats[0]["id"], chats[1]["id"], chats[4]["id"]], ["a", "b", "e"])
        self.assertEqual(len({c["id"] for c in chats}), 5)
        for index in (2, 3):
            self.assertRegex(chats[index]["id"], r"^session-[0-9a-f]{8}$")
        persistence._save_chat_sessions(chats, path)
        self.assertEqual(persistence._load_chat_sessions(path), chats)


class ManyChatsTests(_Folder):
    """BC-10: no chat is ever dropped; a large number of them is said, not cut."""

    def test_every_chat_is_kept_pinned_or_not(self):
        path = self.dir / "chat-sessions.json"
        chats = [chat(f"c{i}", pinned=i == 2499) for i in range(2500)]
        persistence._save_chat_sessions(chats, path)
        self.assertEqual([s["id"] for s in persistence._load_chat_sessions(path)], [c["id"] for c in chats])

    def test_the_user_is_told_above_the_limit_and_again_at_each_thousand(self):
        def notice(count):
            return [(n["id"], n["count"]) for n in persistence.data_notices(self.dir, chats=count)]

        self.assertEqual(notice(persistence.MANY_CHATS), [])
        self.assertEqual(notice(1001), [("many-chats-1", 1001)])
        self.assertEqual(notice(1999), [("many-chats-1", 1999)])
        self.assertEqual(notice(2000), [("many-chats-2", 2000)])

    def test_a_save_turns_only_the_changed_chat_into_text_and_misses_no_change(self):
        path = self.dir / "chat-sessions.json"
        chats = [{"id": f"c{i}", "title": "T", "messages": [{"role": "user", "text": f"m{i}", "metrics": {"tokS": 1.5}}]}
                 for i in range(5)]
        persistence._save_chat_sessions(chats, path)
        changes = [
            lambda: chats[1]["messages"].append({"role": "assistant", "text": "answer"}),
            lambda: chats[2]["messages"][0].update(text="edited"),
            lambda: chats[2]["messages"][0]["metrics"].update(tokS=2.5),
            lambda: chats[3]["messages"][0].setdefault("variants", []).append({"text": "other"}),
            lambda: chats[3]["messages"][0]["variants"][0].pop("text"),
            lambda: chats[1]["messages"].pop(),
            lambda: chats.insert(0, chats.pop(4)),
            lambda: chats.pop(1),
        ]
        for index, change in enumerate(changes):
            change()
            with mock.patch.object(persistence.json, "dumps", wraps=json.dumps) as dumps:
                persistence._save_chat_sessions(chats, path)
            self.assertEqual(dumps.call_count, 1 if index < 6 else 0, index)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), chats)
        persistence._save_chat_sessions([], path)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
