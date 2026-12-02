"""Moving the data folder copies the small state the user made and names the media folders it leaves behind."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend_service.helpers.settings import _migrate_data_directory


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
            "prompt_templates.json", "licence-gate.json", "licence-gate-audit.jsonl",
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
        for name in ("workspaces.json", "prompt_templates.json", "licence-gate.json", "licence-gate-audit.jsonl"):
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


if __name__ == "__main__":
    unittest.main()
