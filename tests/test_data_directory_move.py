"""Moving the data folder copies the small state the user made and names the media folders it leaves behind."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import create_app
from backend_service.helpers import data_folder
from backend_service.helpers.settings import DataLocation, _migrate_data_directory
from backend_service.state import ChaosEngineState
from tests.test_backend_service import FakeRuntime
from tests.test_setup_routes import TEST_API_TOKEN, _fake_system_snapshot


def _write(path: Path, text: str = "{}") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class DataDirectoryMoveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.old = Path(tmp.name) / "old"
        self.new = Path(tmp.name) / "new"
        old = self.old
        for name in (
            "settings.json", "benchmark-history.json", "chat-sessions.json", "workspaces.json",
            "licence-gate.json", "licence-gate-audit.jsonl",
            "secrets.json", "agent_access.json", "library_cache.json",
        ):
            _write(old / name, name)
        _write(old / "documents" / "s1" / "a.txt", "doc")
        _write(old / "workspaces" / "w1" / "b.md", "ws")
        _write(old / "html-challenges" / "c1" / "manifest.json")
        project = old / "storyboards" / "p1"
        _write(project / "project.json", '{"id": "p1"}')
        _write(project / "history" / "00000001.json")
        _write(project / "media" / "audio" / "a.wav", "audio")
        _write(project / "cache" / "thumbs" / "t.jpg", "jpg")
        _write(project / "exports" / "film.mp4", "mp4")
        _write(old / "images" / "outputs" / "i.png", "png")
        _write(old / "videos" / "outputs" / "v.mp4", "mp4")
        _write(old / "imported-models" / "gguf" / "m" / "m.gguf", "gguf")
        _write(old / "agent-inbox" / "upload.png", "png")

    def test_copies_small_state(self):
        summary = _migrate_data_directory(self.old, self.new)
        new = self.new
        for name in ("workspaces.json", "licence-gate.json", "licence-gate-audit.jsonl"):
            self.assertEqual((new / name).read_text(encoding="utf-8"), name)
            self.assertIn(name, summary["copied"])
        self.assertTrue((new / "documents" / "s1" / "a.txt").is_file())
        self.assertTrue((new / "workspaces" / "w1" / "b.md").is_file())
        self.assertTrue((new / "html-challenges" / "c1" / "manifest.json").is_file())
        self.assertTrue((new / "storyboards" / "p1" / "project.json").is_file())
        self.assertTrue((new / "storyboards" / "p1" / "history" / "00000001.json").is_file())
        # project.json points into media/ by relative path, so a project moved without it breaks (D0170).
        self.assertEqual((new / "storyboards" / "p1" / "media" / "audio" / "a.wav").read_text(encoding="utf-8"), "audio")
        for folder in ("documents/", "workspaces/", "html-challenges/", "storyboards/"):
            self.assertIn(folder, summary["copied"])

    def test_leaves_media_secrets_and_tokens(self):
        summary = _migrate_data_directory(self.old, self.new)
        new = self.new
        for name in ("secrets.json", "agent_access.json", "library_cache.json"):
            self.assertFalse((new / name).exists(), name)
        for rel in ("images", "videos", "imported-models", "agent-inbox",
                    "storyboards/p1/cache", "storyboards/p1/exports"):
            self.assertFalse((new / rel).exists(), rel)
        expected = {str(self.old.resolve() / rel) for rel in (
            "images", "videos", "imported-models", "agent-inbox",
            "storyboards/p1/cache", "storyboards/p1/exports",
        )}
        self.assertEqual(set(map(str, (Path(p) for p in summary["leftBehind"]))), expected)

    def test_never_deletes_and_skips_what_exists(self):
        _write(self.new / "workspaces.json", "mine")
        _migrate_data_directory(self.old, self.new)
        self.assertEqual((self.new / "workspaces.json").read_text(encoding="utf-8"), "mine")
        self.assertTrue((self.old / "storyboards" / "p1" / "media" / "audio" / "a.wav").is_file())
        self.assertTrue((self.old / "workspaces.json").is_file())
        again = _migrate_data_directory(self.old, self.new)
        self.assertEqual(again["copied"], [])
        self.assertIn("storyboards/", again["skipped"])
        self.assertIn("workspaces.json", again["skipped"])

    def test_same_folder_does_nothing(self):
        summary = _migrate_data_directory(self.old, self.old)
        self.assertEqual((summary["copied"], summary["skipped"], summary["leftBehind"]), ([], [], []))


def _chats(*names: str) -> str:
    return json.dumps([{"id": n, "title": n, "messages": [{"role": "user", "text": n}]} for n in names])


class DataFolderChangeTests(unittest.TestCase):
    """BC-13: through the routes, with the next start played by a new ``DataLocation``."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve() / "home"
        self.old, self.new = self.home / ".chaosengine", self.home / "synced"
        _write(self.old / "settings.json", json.dumps({"modelDirectories": [], "clockFormat": "24h"}))
        _write(self.old / "chat-sessions.json", _chats("one"))
        _write(self.old / "storyboards" / "p1" / "project.json", "p1 v1")
        _write(self.old / "documents" / "one" / "a.txt", "a")
        for patcher in (mock.patch.object(Path, "home", return_value=self.home),
                        mock.patch.object(data_folder, "UNFINISHED", [])):
            patcher.start()
            self.addCleanup(patcher.stop)
        self._start_app()

    def _start_app(self) -> DataLocation:
        location = DataLocation()
        patcher = mock.patch("backend_service.app.DATA_LOCATION", location)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.state = ChaosEngineState(
            system_snapshot_provider=_fake_system_snapshot, library_provider=lambda: [],
            settings_path=location.settings_path, benchmarks_path=location.benchmarks_path,
            chat_sessions_path=location.chat_sessions_path, library_cache_path=self.home / "library.json",
        )
        self.state.runtime = FakeRuntime()
        self.client = TestClient(create_app(state=self.state, api_token=TEST_API_TOKEN),
                                 headers={"Authorization": f"Bearer {TEST_API_TOKEN}"})
        return location

    def _change(self, path, **fields):
        return self.client.post("/api/settings/storage/data-folder", json={"path": str(path), **fields})

    def _check(self, path) -> dict:
        return self.client.post("/api/settings/storage/data-folder/check", json={"path": str(path)}).json()

    def _shown(self) -> list[str]:
        return [chat["id"] for chat in self.state.chat_sessions]

    def _notices(self) -> list[dict]:
        return self.client.get("/api/settings/storage/notices").json()["notices"]

    def _folder(self) -> dict:
        return self.client.get("/api/settings/storage/notices").json()["dataFolder"]

    def test_what_is_written_before_the_restart_comes_along(self):
        self.assertIsNone(self._check(self.new)["existing"])
        self.assertEqual(self._folder(), {"path": str(self.old), "isDefault": True, "nextPath": None, "nextBringsChats": False})
        self.assertTrue(self._change(self.new).json()["restartRequired"])
        self.assertEqual((self._folder()["nextPath"], self._folder()["nextBringsChats"]), (str(self.new), True))
        # "Not now": the app goes on in the old folder.
        _write(self.old / "chat-sessions.json", _chats("two", "one"))
        _write(self.old / "documents" / "two" / "b.txt", "b")
        _write(self.old / "documents" / "one" / "more.txt", "more")
        _write(self.old / "storyboards" / "p1" / "project.json", "p1 v2")
        _write(self.old / "storyboards" / "p2" / "project.json", "p2")
        _write(self.old / "workspaces.json", "[]")
        self.assertEqual(self._start_app().data_dir, self.new)
        self.assertEqual(self._folder(), {"path": str(self.new), "isDefault": False, "nextPath": None, "nextBringsChats": False})
        self.assertEqual(self._shown(), ["two", "one"])
        for rel, text in (("documents/two/b.txt", "b"), ("documents/one/more.txt", "more"), ("documents/one/a.txt", "a"),
                          ("storyboards/p1/project.json", "p1 v2"), ("storyboards/p2/project.json", "p2"),
                          ("workspaces.json", "[]")):
            self.assertEqual((self.new / rel).read_text(encoding="utf-8"), text)
        self.assertEqual(list(self.new.glob("replaced-*")) + list(self.new.glob(".chaosengine-*")), [])
        # Only that first start: what is written from now on is never overwritten from the old folder.
        _write(self.new / "chat-sessions.json", _chats("three"))
        _write(self.old / "chat-sessions.json", _chats("stale"))
        self._start_app()
        self.assertEqual(self._shown(), ["three"])
        self.assertEqual(self._notices(), [])

    def test_what_is_deleted_before_the_restart_does_not_come_back(self):
        for name in ("p2", "p3", "p4"):
            _write(self.old / "storyboards" / name / "project.json", name)
        self._change(self.new)
        shutil.rmtree(self.old / "storyboards" / "p2")
        shutil.rmtree(self.old / "storyboards" / "p3")
        shutil.rmtree(self.old / "documents" / "one")
        # Written there since, by another computer that shares the folder: not this app's copy any more.
        _write(self.new / "storyboards" / "p3" / "project.json", "p3 from the laptop")
        _write(self.new / "storyboards" / "p9" / "project.json", "p9")
        self._start_app()
        self.assertEqual(sorted(os.listdir(self.new / "storyboards")), ["p1", "p3", "p4", "p9"])
        self.assertEqual(os.listdir(self.new / "documents"), [])
        # Set aside, not deleted.
        [aside] = self.new.glob("replaced-*")
        self.assertEqual(sorted(p.relative_to(aside).as_posix() for p in aside.rglob("*") if p.is_file()),
                         ["documents/one/a.txt", "storyboards/p2/project.json"])
        self.assertEqual(self._notices(), [])

    def test_a_document_deleted_before_the_restart_does_not_stay_behind(self):
        _write(self.old / "documents" / "one" / "b.txt", "b")
        _write(self.old / "storyboards" / "p1" / "shots" / "s1.png", "s1")
        self._change(self.new)
        _write(self.old / "documents" / "one" / "c.txt", "c")
        self._change(self.new)  # saved again: the note still knows what it wrote the first time
        _write(self.new / "storyboards" / "p1" / "exports" / "film.mp4", "made there")
        (self.old / "documents" / "one" / "b.txt").unlink()
        (self.old / "documents" / "one" / "c.txt").unlink()
        shutil.rmtree(self.old / "storyboards" / "p1" / "shots")
        _write(self.old / "documents" / "one" / "d.txt", "d")
        self._start_app()
        self.assertEqual(sorted(os.listdir(self.new / "documents" / "one")), ["a.txt", "d.txt"])
        files = lambda folder: sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
        self.assertEqual(files(self.new / "storyboards" / "p1"), ["exports/film.mp4", "project.json"])
        [aside] = self.new.glob("replaced-*")
        self.assertEqual(files(aside), ["documents/one/b.txt", "documents/one/c.txt", "storyboards/p1/shots/s1.png"])

    def test_a_file_the_move_did_not_write_stays(self):
        _write(self.old / "documents" / "one" / "b.txt", "b")
        for name in ("a", "b"):  # there before the move, the same as here
            _write(self.new / "documents" / "one" / f"{name}.txt", name)
        self._change(self.new)
        (self.old / "documents" / "one" / "b.txt").unlink()
        _write(self.old / "documents" / "one" / "c.txt", "c")
        self._start_app()
        self.assertEqual(sorted(os.listdir(self.new / "documents" / "one")), ["a.txt", "b.txt", "c.txt"])
        self.assertEqual(list(self.new.glob("replaced-*")), [])

    def test_a_change_with_the_keys_locked_is_refused_before_anything_is_copied(self):
        from backend_service.helpers import persistence

        secrets = self.old / "secrets.json"
        _write(secrets, json.dumps({"huggingFaceToken": "hf_mine", "remoteProviderKeys": {}}))
        real = Path.read_text

        def read_text(path, *args, **kwargs):
            if path == secrets:
                raise PermissionError(13, "used by another process", str(path))
            return real(path, *args, **kwargs)

        change = lambda: self.client.patch("/api/settings", json={"dataDirectory": str(self.new)})
        with mock.patch.dict("os.environ"), mock.patch.object(persistence, "_READ_WAIT_S", 0):
            with mock.patch.object(Path, "read_text", read_text):
                self._start_app()
                refused = change()
                self.assertEqual(refused.status_code, 409, refused.text)
                self.assertIn("secrets.json", refused.json()["detail"])
            self.assertFalse(self.new.exists() and os.listdir(self.new))
            self.assertEqual((self._folder()["path"], self._folder()["nextPath"]), (str(self.old), None))
            self.assertTrue(change().json()["restartRequired"])
            self.assertEqual(self._start_app().data_dir, self.new)
        self.assertEqual(self.state.settings["huggingFaceToken"], "hf_mine")

    def test_a_folder_that_cannot_be_seen_takes_nothing_away(self):
        self._change(self.new)
        (self.old / "storyboards").rename(self.home / "elsewhere")
        self._start_app()
        self.assertEqual((self.new / "storyboards/p1/project.json").read_text(), "p1 v1")

    def test_saving_twice_before_the_restart_keeps_the_newest(self):
        self._change(self.new)
        _write(self.old / "chat-sessions.json", _chats("two", "one"))
        self.assertIsNone(self._check(self.new)["existing"])
        self.assertEqual(self._change(self.new).status_code, 200)
        _write(self.old / "chat-sessions.json", _chats("three", "two", "one"))
        self._start_app()
        self.assertEqual(self._shown(), ["three", "two", "one"])

    def _used_before(self):
        """``new`` was the data folder once: other chats, other settings, one project that is in both places."""
        _write(self.new / "chat-sessions.json", _chats("x", "y"))
        _write(self.new / "settings.json", json.dumps({"modelDirectories": [], "clockFormat": "12h"}))
        _write(self.new / "benchmark-history.json", "[]")
        _write(self.new / "storyboards" / "p1" / "project.json", "p1 other")
        _write(self.new / "storyboards" / "p9" / "project.json", "p9")
        _write(self.new / "documents" / "my own.txt", "mine")

    def test_a_folder_with_data_asks_first(self):
        self._used_before()
        found = self._check(self.new)["existing"]
        self.assertEqual((found["chats"], found["isAppData"]), (2, True))
        self.assertEqual(self._check(self.new)["filmProjects"], 1)  # p9: p1 is one of the entries asked about
        self.assertEqual(self._change(self.new).status_code, 409)
        self.assertEqual(json.loads((self.new / "chat-sessions.json").read_text())[0]["id"], "x")
        self.assertEqual(self._start_app().data_dir, self.old)

    def test_a_folder_with_only_film_projects_says_they_will_be_shown_too(self):
        for name in ("p8", "p9"):
            _write(self.new / "storyboards" / name / "project.json", name)
        (self.new / "storyboards" / "notes").mkdir()
        check = self._check(self.new)
        self.assertEqual((check["existing"], check["filmProjects"]), (None, 2))
        self._change(self.new)
        # Those the move itself put there are the user's own, before and after one of them is deleted here.
        self.assertEqual(self._check(self.new)["filmProjects"], 2)
        shutil.rmtree(self.old / "storyboards" / "p1")
        self.assertEqual(self._check(self.new)["filmProjects"], 2)
        self._start_app()
        self.assertEqual(sorted(os.listdir(self.new / "storyboards")), ["notes", "p8", "p9"])
        self.assertEqual(self._check(self.new)["filmProjects"], 0)  # the folder in use

    def test_current_data_wins_and_the_other_is_set_aside(self):
        self._used_before()
        summary = self._change(self.new, keep="current").json()["migrationSummary"]
        aside = Path(summary["replaced"])
        self.assertEqual(aside.parent, self.new)
        self._start_app()
        self.assertEqual(self._shown(), ["one"])
        self.assertEqual(self.state.settings["clockFormat"], "24h")
        self.assertEqual([c["id"] for c in json.loads((aside / "chat-sessions.json").read_text())], ["x", "y"])
        self.assertEqual(sorted(p.relative_to(aside).as_posix() for p in aside.rglob("*") if p.is_file()),
                         ["benchmark-history.json", "chat-sessions.json", "settings.json", "storyboards/p1/project.json"])
        self.assertEqual((self.new / "storyboards/p1/project.json").read_text(), "p1 v1")
        self.assertEqual((self.new / "storyboards/p9/project.json").read_text(), "p9")
        self.assertEqual((self.new / "documents/my own.txt").read_text(), "mine")

    def test_existing_data_wins_and_the_current_stays_in_the_old_folder(self):
        self._used_before()
        self.assertEqual(self._change(self.new, keep="existing").status_code, 200)
        self.assertEqual((self._folder()["nextPath"], self._folder()["nextBringsChats"]), (str(self.new), False))
        _write(self.old / "chat-sessions.json", _chats("two", "one"))
        self._start_app()
        self.assertEqual(self._shown(), ["x", "y"])
        self.assertEqual((self.new / "storyboards/p1/project.json").read_text(), "p1 other")
        self.assertEqual((self.new / "documents/one/a.txt").read_text(), "a")
        self.assertEqual([c["id"] for c in json.loads((self.old / "chat-sessions.json").read_text())], ["two", "one"])
        self.assertEqual(list(self.new.glob("replaced-*")), [])

    def test_there_and_back_to_the_default_folder(self):
        self._change(self.new)
        self._start_app()
        _write(self.new / "chat-sessions.json", _chats("newer", "one"))
        self._start_app()
        self.assertEqual(self._check("")["path"], str(self.old))
        self.assertEqual(self._check("")["existing"]["chats"], 1)
        self.assertEqual(self._change("", keep="current").status_code, 200)
        self.assertEqual(self._start_app().data_dir, self.old)
        self.assertEqual(self._shown(), ["newer", "one"])

    def test_choosing_the_folder_in_use_calls_the_move_off(self):
        self._change(self.new)
        self.assertFalse(self._change(self.old).json()["restartRequired"])
        self.assertIsNone(self._folder()["nextPath"])
        self.assertEqual(self._start_app().data_dir, self.old)
        self.assertEqual(self._change(self.old).json(), {"restartRequired": False, "migrationSummary": None})
        self.assertFalse((self.new / data_folder._NOTE).exists())

    def test_a_change_by_another_computer_is_set_aside_not_overwritten(self):
        self._change(self.new)
        _write(self.new / "chat-sessions.json", _chats("from the laptop"))
        _write(self.old / "chat-sessions.json", _chats("two", "one"))
        self._start_app()
        self.assertEqual(self._shown(), ["two", "one"])
        [aside] = self.new.glob("replaced-*/chat-sessions.json")
        self.assertIn("from the laptop", aside.read_text())

    def test_a_failed_copy_leaves_the_new_folder_as_it_was(self):
        self._used_before()
        before = {p: p.read_bytes() for p in self.new.rglob("*") if p.is_file()}
        real = data_folder._copy_entry

        def copy(src, dst, key):
            if key.startswith("storyboards/"):
                raise OSError(28, "No space left on device")
            real(src, dst, key)

        with mock.patch.object(data_folder, "_copy_entry", copy):
            self.assertEqual(self._change(self.new, keep="current").status_code, 400)
        self.assertEqual({p: p.read_bytes() for p in self.new.rglob("*") if p.is_file()}, before)
        rename, calls = os.rename, []

        def second_fails(src, dst):
            calls.append(src)
            if len(calls) == 3:
                raise PermissionError(1, "in use") if os.name != "nt" else OSError("in use")
            rename(src, dst)

        with mock.patch.object(data_folder, "when_free", lambda action: action()), \
                mock.patch.object(data_folder.os, "rename", second_fails):
            self.assertEqual(self._change(self.new, keep="current").status_code, 400)
        self.assertEqual({p: p.read_bytes() for p in self.new.rglob("*") if p.is_file()}, before)
        self.assertEqual(self._start_app().data_dir, self.old)

    def test_another_programs_files_and_a_folder_inside_are_refused(self):
        _write(self.new / "settings.json", json.dumps({"editor.fontSize": 12}))
        self.assertFalse(self._check(self.new)["existing"]["isAppData"])
        self.assertEqual(self._change(self.new, keep="current").status_code, 409)
        self.assertEqual(self._change(self.old / "storyboards" / "p1" / "data").status_code, 400)
        self.assertEqual(self._start_app().data_dir, self.old)

    def test_a_damaged_chat_file_is_kept_and_the_user_is_told(self):
        _write(self.old / "chat-sessions.json", '[{"id": "one", ')
        self._start_app()
        self.assertEqual(self._shown(), [])
        self.client.post("/api/chat/sessions", json={"title": "new"})
        [notice] = self._notices()
        self.assertEqual((notice["kind"], notice["file"]), ("unreadable", "chat-sessions.json"))
        self.assertEqual(Path(notice["path"]).read_text(encoding="utf-8"), '[{"id": "one", ')

    def test_the_user_is_told_when_the_old_or_the_new_folder_is_not_there(self):
        self._change(self.new)
        shutil.move(self.old / "chat-sessions.json", self.home / "kept.json")
        with mock.patch.object(data_folder, "_bring", side_effect=OSError("unplugged")):
            self._start_app()
        self.assertEqual([(n["kind"], n["path"]) for n in self._notices()], [("unfinishedMove", str(self.old))])
        data_folder.UNFINISHED.clear()
        shutil.rmtree(self.new)
        self.new.write_text("in the way")
        self.assertEqual(self._start_app().data_dir, self.old)
        self.assertEqual([(n["kind"], n["path"]) for n in self._notices()], [("missingFolder", str(self.new))])

    def test_a_chosen_folder_that_is_gone_or_empty_is_told_and_not_made_again(self):
        """MS-02: a drive that is not connected, its empty mount point, a sync that has not begun."""
        self._change(self.new)
        self._start_app()
        _write(self.new / "chat-sessions.json", _chats("mine"))
        away = self.home / "unplugged"
        os.rename(self.new, away)
        self.assertEqual(self._start_app().data_dir, self.old)
        self.assertFalse(self.new.exists())
        self.assertEqual([(n["kind"], n["path"]) for n in self._notices()], [("missingFolder", str(self.new))])
        self.new.mkdir()
        (self.new / "holiday.jpg").write_bytes(b"another program's")
        self.assertEqual(self._start_app().data_dir, self.old)
        self.assertEqual(os.listdir(self.new), ["holiday.jpg"])
        self.assertEqual([n["kind"] for n in self._notices()], ["missingFolder"])
        self.assertEqual(self._folder()["nextPath"], None)
        # Another folder chosen meanwhile is the one the next start opens.
        self._change(self.home / "third")
        self.assertEqual(self._folder()["nextPath"], str(self.home / "third"))
        self._change(self.new, keep=None)
        self.assertEqual(self._start_app().data_dir, self.new)  # chosen again, so it is used, empty or not
        shutil.rmtree(self.new)
        os.rename(away, self.new)
        self._start_app()
        self.assertEqual(self._shown(), ["mine"])
        self.assertEqual(self._notices(), [])

    def test_a_first_start_and_a_folder_chosen_before_anything_was_saved_work(self):
        shutil.rmtree(self.old)
        self.assertEqual(self._start_app().data_dir, self.old)
        self.assertEqual(self._notices(), [])
        self._change(self.new)
        self.assertEqual(self._start_app().data_dir, self.new)
        # The start took the note of the move. The list of models is the first file the app writes by itself.
        self.assertEqual(os.listdir(self.new), [])
        _write(self.new / "library_cache.json", "{}")
        self.assertEqual(self._start_app().data_dir, self.new)
        self.assertEqual(self._notices(), [])

    def test_the_desktop_shell_knows_a_data_folder_by_the_same_files(self):
        """It reads the port and the key's settings before the backend runs."""
        rust = (Path(__file__).resolve().parents[1] / "src-tauri/src/settings.rs").read_text(encoding="utf-8")
        names = re.search(r"DATA_FOLDER_FILES: \[&str; \d+\] = \[(.*?)\];", rust, re.S).group(1)
        self.assertEqual(re.findall(r'"([^"]+)"', names),
                         [*data_folder._MOVED_FILES, "library_cache.json", data_folder._NOTE])


if __name__ == "__main__":
    unittest.main()
