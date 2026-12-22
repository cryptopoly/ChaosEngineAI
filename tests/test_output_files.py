"""Deleting one saved clip or picture removes that one's own two files and nothing else: the id comes from an address
and the metadata file is user data, so neither may reach another file."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend_service.helpers.image_artifacts import _delete_image_output
from backend_service.helpers.video_artifacts import _delete_video_output

KINDS = (
    ("video", _delete_video_output, "videoPath", ".mp4"),
    ("image", _delete_image_output, "imagePath", ".png"),
)


class DeleteOneOutputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)

    def saved(self, kind: str, key: str, ext: str) -> Path:
        """Three saved clips or pictures over two days, and files of the user's own; returns the outputs folder."""
        root = self.base / kind
        for day, name in (("2026-12-01", "a1"), ("2026-12-01", "b2"), ("2026-12-02", "c3")):
            (root / day).mkdir(parents=True, exist_ok=True)
            self.write(root / day / f"{name}.json", key, root / day / f"{name}{ext}")
            (root / day / f"{name}{ext}").write_bytes(b"media")
        (root / "2026-12-01" / f"a1{ext}.txt").write_text("a note", encoding="utf-8")
        (self.base / f"{kind}-private{ext}").write_bytes(b"outside")
        self.write(self.base / f"{kind}-outside.json", key, self.base / f"{kind}-private{ext}")
        return root

    @staticmethod
    def write(metadata: Path, key: str, media: object) -> None:
        metadata.write_text(json.dumps({"artifactId": metadata.stem, key: str(media)}), encoding="utf-8")

    def files(self) -> set[str]:
        return {path.relative_to(self.base).as_posix() for path in self.base.rglob("*") if path.is_file()}

    def test_only_an_exact_id_deletes(self):
        for kind, delete, key, ext in KINDS:
            root = self.saved(kind, key, ext)
            before = self.files()
            for bad in ("*", "?", "??", "[a-z]*", "[a-z]?", "a*", "**", "..", ".", "", "../a1", f"../{kind}-outside",
                        f"../../{kind}-outside", "2026-12-01/a1", "2026-12-01\\a1", str(root / "2026-12-01" / "a1"),
                        "a1.json", "a1\x00", "A1", "a" * 5000):
                with self.subTest(kind=kind, id=bad[:40]):
                    self.assertFalse(delete(bad, root))
                    self.assertEqual(self.files(), before)
            self.assertTrue(delete("a1", root))
            self.assertEqual(before - self.files(), {f"{kind}/2026-12-01/a1.json", f"{kind}/2026-12-01/a1{ext}"})
            self.assertFalse(delete("a1", root))

    def test_a_path_in_the_metadata_never_picks_the_file(self):
        for kind, delete, key, ext in KINDS:
            root = self.saved(kind, key, ext)
            own = root / "2026-12-01" / f"a1{ext}"
            for named in (self.base / f"{kind}-private{ext}", root / "2026-12-02" / f"c3{ext}",
                          root / "2026-12-01" / f"a1{ext}.txt", f"../../{kind}-private{ext}", root, "/", "", None, 7, ["x"]):
                with self.subTest(kind=kind, named=str(named)):
                    self.write(root / "2026-12-01" / "a1.json", key, own)
                    own.write_bytes(b"media")
                    before = self.files()
                    (root / "2026-12-01" / "a1.json").write_text(
                        json.dumps({"artifactId": "a1", key: str(named) if isinstance(named, Path) else named}), encoding="utf-8")
                    self.assertTrue(delete("a1", root))
                    self.assertLessEqual(before - self.files(), {f"{kind}/2026-12-01/a1.json", f"{kind}/2026-12-01/a1{ext}"})

    def test_a_moved_library_still_deletes_its_own_copy(self):
        for kind, delete, key, ext in KINDS:
            old = self.saved(kind, key, ext)
            for named in (old / "2026-12-01" / f"a1{ext}", f"C:\\Users\\x\\outputs\\2026-12-01\\a1{ext}"):
                with self.subTest(kind=kind, named=str(named)):
                    new = self.base / f"{kind}-moved" / "2026-12-01"
                    new.mkdir(parents=True, exist_ok=True)
                    self.write(new / "a1.json", key, named)
                    (new / f"a1{ext}").write_bytes(b"media")
                    self.assertTrue(delete("a1", new.parent))
                    self.assertEqual(list(new.iterdir()), [])
                    self.assertTrue((old / "2026-12-01" / f"a1{ext}").is_file(), "the folder it was moved from is not touched")

    def test_every_type_a_clip_is_saved_as_goes(self):
        root = self.saved("video", "videoPath", ".webm")
        self.assertTrue(_delete_video_output("a1", root))
        self.assertFalse((root / "2026-12-01" / "a1.webm").exists())

    def test_a_link_goes_and_what_it_points_at_stays(self):
        for kind, delete, key, ext in KINDS:
            root = self.saved(kind, key, ext)
            clip, elsewhere = root / "2026-12-01" / f"a1{ext}", self.base / f"{kind}-private{ext}"
            clip.unlink()
            try:
                clip.symlink_to(elsewhere)
            except OSError:
                self.skipTest("this account may not make links")
            with self.subTest(kind=kind):
                self.assertTrue(delete("a1", root))
                self.assertFalse(clip.is_symlink())
                self.assertTrue(elsewhere.is_file())

    def test_metadata_that_cannot_be_read_goes_with_its_clip(self):
        root = self.saved("video", "videoPath", ".mp4")
        (root / "2026-12-01" / "a1.json").write_text("{not json", encoding="utf-8")
        self.assertTrue(_delete_video_output("a1", root))
        self.assertFalse((root / "2026-12-01" / "a1.mp4").exists())


if __name__ == "__main__":
    unittest.main()
