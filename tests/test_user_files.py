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
        real = Path.write_text

        def dies(target, text, *args, **kwargs):
            real(target, text[: len(text) // 2], *args, **kwargs)
            raise OSError("the app was stopped")

        with mock.patch.object(Path, "write_text", dies), self.assertRaises(OSError):
            save()
        self.assertEqual(path.read_text(encoding="utf-8"), before)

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


class UnreadableFileTests(_Folder):
    """BC-05: a chat or settings file that cannot be read is kept, and the user is told."""

    def setUp(self):
        super().setUp()
        self.chats = self.dir / "chat-sessions.json"
        waits = mock.patch.object(persistence, "_READ_WAIT_S", 0)
        waits.start()
        self.addCleanup(waits.stop)
        self.addCleanup(persistence._BUSY.clear)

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
