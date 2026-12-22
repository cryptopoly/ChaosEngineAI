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


if __name__ == "__main__":
    unittest.main()
