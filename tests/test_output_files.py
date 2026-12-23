"""A saved clip or picture is the file beside its metadata: deleting removes those two files and nothing else, and
showing it never sends another one. The id comes from an address and the metadata file is user data."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

from backend_service.app import create_app
from backend_service.helpers.image_artifacts import (
    _delete_image_output, _find_image_output, _load_image_outputs, _save_image_artifact,
)
from backend_service.helpers.video_artifacts import (
    _delete_video_output, _find_video_output, _load_video_outputs, _save_video_artifact,
)
from backend_service.routes.image_upscale import ImageUpscaleRequest, _source
from backend_service.routes.video_upscale import resolve_input
from backend_service.state import ChaosEngineState
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot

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

    def test_a_copied_folder_loses_one_copy_at_a_time(self):
        """Two metadata files with one id: a delete takes the one that is shown, never both."""
        for kind, delete, key, ext in KINDS:
            with self.subTest(kind=kind):
                root = self.saved(kind, key, ext)
                shutil.copytree(root / "2026-12-01", root / "copy of 2026-12-01")
                find = _find_video_output if kind == "video" else _find_image_output
                folders = {f"{kind}/2026-12-01", f"{kind}/copy of 2026-12-01"}
                for left in (1, 0):
                    before = self.files()
                    shown = Path(find("a1", root)["metadataPath"]).parent.relative_to(self.base).as_posix()
                    self.assertIn(shown, folders)
                    self.assertTrue(delete("a1", root))
                    self.assertEqual(before - self.files(), {f"{shown}/a1.json", f"{shown}/a1{ext}"})
                    self.assertEqual(len(list(root.rglob("a1.json"))), left)
                self.assertFalse(delete("a1", root))

    def test_a_copy_that_cannot_be_read_is_not_taken_for_the_shown_one(self):
        for kind, delete, key, ext in KINDS:
            with self.subTest(kind=kind):
                root = self.saved(kind, key, ext)
                for name in ("a copy", "z copy"):
                    shutil.copytree(root / "2026-12-01", root / name)
                    (root / name / "a1.json").write_text("{not json", encoding="utf-8")
                before = self.files()
                self.assertTrue(delete("a1", root))
                self.assertEqual(before - self.files(), {f"{kind}/2026-12-01/a1.json", f"{kind}/2026-12-01/a1{ext}"})

    def test_each_of_several_with_one_id_is_listed_shown_and_deleted_as_itself(self):
        """Old versions could save two pictures under one id on different days, and a copied folder holds ids twice."""
        for kind, delete, key, ext in KINDS:
            find, load = ((_find_video_output, _load_video_outputs) if kind == "video" else (_find_image_output, _load_image_outputs))
            root = self.saved(kind, key, ext)
            for day in ("2026-12-02", "2026-12-03"):
                (root / day).mkdir(exist_ok=True)
                self.write(root / day / "a1.json", key, root / day / f"a1{ext}")
                (root / day / f"a1{ext}").write_bytes(b"media")
            by_id = {row["artifactId"]: row["metadataPath"] for row in load(root)}
            self.assertEqual(len(by_id), 5, "every card has an id of its own")
            self.assertTrue({"b2", "c3"} <= set(by_id), "an id that is there once stays as it is")
            shared = [artifact_id for artifact_id in by_id if artifact_id not in ("b2", "c3")]
            # The page keeps the ids it has until it is loaded again, so the last one must still be found by its own.
            for artifact_id in reversed(shared):
                with self.subTest(kind=kind, path=by_id[artifact_id][-20:]):
                    metadata, before = Path(by_id[artifact_id]), self.files()
                    self.assertEqual(find(artifact_id, root)["metadataPath"], str(metadata))
                    self.assertEqual(find(artifact_id, root)["artifactId"], artifact_id)
                    self.assertTrue(delete(artifact_id, root))
                    folder = metadata.parent.relative_to(self.base).as_posix()
                    self.assertEqual(before - self.files(), {f"{folder}/a1.json", f"{folder}/a1{ext}"})
                    self.assertFalse(delete(artifact_id, root), "gone, and its neighbour is not taken for it")

    def test_one_folder_for_pictures_and_clips_deletes_both_files_of_either(self):
        """Both galleries then list both kinds. The file beside the metadata goes with it, and no other one."""
        for named_by, media, delete in (("videoPath", ".mp4", _delete_image_output), ("videoPath", ".webm", _delete_image_output),
                                        ("imagePath", ".png", _delete_video_output), ("imagePath", ".svg", _delete_video_output)):
            for elsewhere in (False, True):
                with self.subTest(deleted=media, elsewhere=elsewhere), tempfile.TemporaryDirectory() as folder:
                    self.base = Path(folder)
                    day = self.base / "both" / "2026-12-01"
                    day.mkdir(parents=True)
                    (day / "note.txt").write_text("a note", encoding="utf-8")
                    for name in ("a1", "b2"):
                        for ext in (".mp4", ".webm", ".png", ".svg"):
                            (day / f"{name}{ext}").write_bytes(b"media")
                    named = self.base / f"b2{media}" if elsewhere else day / f"a1{media}"
                    named.write_bytes(b"media")
                    self.write(day / "a1.json", named_by, named)
                    self.write(day / "b2.json", named_by, day / f"b2{media}")
                    before = self.files()
                    self.assertTrue(delete("a1", self.base / "both"))
                    self.assertEqual(before - self.files(), {"both/2026-12-01/a1.json", f"both/2026-12-01/a1{media}"})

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


def _png(shade: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (16, 16), (shade, 40, 90)).save(out, "PNG")
    return out.getvalue()


class ShowOneOutputTests(unittest.TestCase):
    """The routes that send a saved clip or picture, and the path the lists give to Show in folder and upscale."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.roots = {kind: self.base / kind for kind in ("video", "image")}
        for kind in self.roots:
            self.roots[kind].mkdir()
            patcher = mock.patch(f"backend_service.app._current_{kind}_outputs_dir", side_effect=lambda kind=kind: self.roots[kind])
            patcher.start()
            self.addCleanup(patcher.stop)
        for target, value in (("backend_service.storyboard.ffmpeg_bin.optional_ffmpeg_exe", mock.Mock(return_value="ffmpeg")),
                              ("backend_service.helpers.video_poster.subprocess.run", self.ffmpeg)):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library,
            settings_path=self.base / "settings.json", benchmarks_path=self.base / "bench.json",
            library_cache_path=self.base / "library.json", chat_sessions_path=self.base / "chats.json",
        )
        state.runtime = FakeRuntime()
        self.client = TestClient(create_app(state=state, api_token="t"), base_url="http://127.0.0.1", headers={"Authorization": "Bearer t"})

    @staticmethod
    def ffmpeg(command, **_kwargs):
        """The poster is the clip's own bytes, so a test sees which clip it was made from."""
        if command[0] == "ffmpeg":
            Path(command[-1]).write_bytes(b"poster of " + Path(command[command.index("-i") + 1]).read_bytes())
        return mock.Mock(returncode=0, stdout="", stderr="")

    def save(self, kind: str) -> tuple[Path, bytes]:
        """One saved output named ``one``; returns its file and what is in it."""
        common = {"artifactId": "one", "modelId": "m", "modelName": "M", "prompt": "a pier", "width": 16, "height": 16, "seed": 7,
                  "createdAt": "2026-12-01T10:00:00Z"}
        if kind == "video":
            saved = _save_video_artifact({**common, "videoBytes": b"the clip", "videoExtension": "webm", "hasAudio": False}, self.roots[kind])
            path = Path(saved["videoPath"])
        else:
            saved = _save_image_artifact({**common, "imageBytes": _png(10), "imageExtension": "png"}, self.roots[kind])
            path = Path(saved["imagePath"])
        return path, path.read_bytes()

    def name(self, kind: str, path: object) -> None:
        metadata = next(self.roots[kind].rglob("one.json"))
        metadata.write_text(json.dumps({**json.loads(metadata.read_text()), f"{kind}Path": str(path)}), encoding="utf-8")

    def row(self, kind: str) -> dict:
        rows = self.client.get(f"/api/{kind}s/outputs" if kind == "image" else "/api/video/outputs").json()["outputs"]
        self.assertEqual(len(rows), 1)
        return rows[0]

    def shown(self, kind: str) -> dict[str, tuple[int, bytes]]:
        base = "/api/images/outputs/one" if kind == "image" else "/api/video/outputs/one"
        answers = {part: self.client.get(f"{base}/{part}") for part in ("file", "preview" if kind == "image" else "poster")}
        return {part: (answer.status_code, answer.content) for part, answer in answers.items()}

    def assert_found(self, kind: str, path: Path, data: bytes) -> None:
        """It plays or shows, and every other use of it is given the place it is in."""
        row, shown = self.row(kind), self.shown(kind)
        self.assertEqual(shown["file"], (200, data))
        self.assertEqual(shown["poster"] if kind == "video" else shown["preview"],
                         (200, b"poster of " + data if kind == "video" else data))
        self.assertEqual(row[f"{kind}Path"], str(path))
        self.assertEqual((row["prompt"], row["seed"], row["modelId"]), ("a pier", 7, "m"))
        with mock.patch("backend_service.helpers.discovery._reveal_path_in_file_manager") as reveal:
            self.assertEqual(self.client.post("/api/models/reveal", json={"path": row[f"{kind}Path"]}).status_code, 200)
        self.assertTrue(reveal.call_args.args[0].is_file())
        source = resolve_input(row["videoPath"]) if kind == "video" else _source(ImageUpscaleRequest(artifactId="one"))[0]
        self.assertEqual(source.read_bytes(), data)

    def test_a_saved_one_is_found(self):
        for kind in self.roots:
            with self.subTest(kind=kind):
                self.assert_found(kind, *self.save(kind))

    def test_two_pictures_with_one_id_have_an_address_each(self):
        common = {"artifactId": "one", "modelId": "m", "modelName": "M", "prompt": "a pier", "width": 16, "height": 16, "seed": 7}
        pictures = {f"2026-12-0{day}": _png(day * 40) for day in (1, 2)}
        for day, data in pictures.items():
            _save_image_artifact({**common, "createdAt": f"{day}T10:00:00Z", "imageBytes": data, "imageExtension": "png"}, self.roots["image"])
        rows = self.client.get("/api/images/outputs").json()["outputs"]
        for row in rows:
            saved = Path(row["imagePath"]).read_bytes()
            self.assertEqual(self.client.get(row["previewUrl"]).content, saved)
            self.assertEqual(self.client.get(f"/api/images/outputs/{row['artifactId']}/file").content, saved)
        older = next(row for row in rows if row["createdAt"].startswith("2026-12-01"))
        self.assertEqual(self.client.delete(f"/api/images/outputs/{older['artifactId']}").status_code, 200)
        left = self.client.get("/api/images/outputs").json()["outputs"]
        self.assertEqual([row["createdAt"] for row in left], ["2026-12-02T10:00:00Z"])

    def test_a_moved_library_is_found_in_its_new_place(self):
        for kind, old in list(self.roots.items()):
            path, data = self.save(kind)
            new = self.base / f"moved-{kind}"
            shutil.copytree(old, new)
            path.write_bytes(b"the old copy, still there")
            self.roots[kind] = new
            with self.subTest(kind=kind, old="kept"):
                self.assert_found(kind, new / path.relative_to(old), data)
            shutil.rmtree(old)
            for named in (path, f"C:\\Users\\x\\outputs\\2026-12-01\\one{path.suffix}", f"/home/x/outputs/2026-12-01/one{path.suffix}"):
                with self.subTest(kind=kind, named=str(named)):
                    self.name(kind, named)
                    self.assert_found(kind, new / path.relative_to(old), data)

    def test_one_put_elsewhere_in_the_outputs_folder_is_found_where_the_metadata_says(self):
        for kind, root in self.roots.items():
            path, data = self.save(kind)
            kept = root / "best" / f"pier{path.suffix}"
            kept.parent.mkdir()
            path.rename(kept)
            self.name(kind, kept)
            with self.subTest(kind=kind):
                self.assert_found(kind, kept, data)

    def assert_not_sent(self, kind: str, private: bytes, status: int = 404) -> None:
        shown = self.shown(kind)
        self.assertEqual(shown["file"][0], status)
        if kind == "video":
            self.assertEqual(shown["poster"][0], 404)
        for part, (_, content) in shown.items():
            self.assertNotIn(private, content, part)

    def test_a_file_outside_the_outputs_folder_is_never_sent(self):
        for kind in self.roots:
            path, data = self.save(kind)
            private = _png(200) if kind == "image" else b"a private clip"
            outside = self.base / f"private{path.suffix}"
            outside.write_bytes(private)
            sneaky = path.parent / ".." / ".." / outside.name
            for named in (outside, sneaky):
                with self.subTest(kind=kind, named=str(named), own="there"):
                    self.name(kind, named)
                    self.assert_found(kind, path, data)
            path.unlink()
            for named in (outside, sneaky, self.base / f"no-such-file{path.suffix}"):
                with self.subTest(kind=kind, named=str(named), own="gone"):
                    self.name(kind, named)
                    self.assert_not_sent(kind, private)
                    self.assertIsNone(self.row(kind)[f"{kind}Path"])
            if kind == "image":
                self.assertEqual(self.client.post("/api/images/upscale", json={"artifactId": "one"}).status_code, 404)

    def test_only_a_clip_or_a_picture_is_sent(self):
        for kind, root in self.roots.items():
            path, _ = self.save(kind)
            path.unlink()
            note = root / "note.txt"
            note.write_text("private", encoding="utf-8")
            for named in (note, next(root.rglob("one.json")), root, "\0", "", 7):
                with self.subTest(kind=kind, named=str(named)):
                    self.name(kind, named)
                    self.assert_not_sent(kind, b"private")

    def test_a_link_that_leads_out_is_not_followed(self):
        for kind, root in self.roots.items():
            path, _ = self.save(kind)
            private = _png(200) if kind == "image" else b"a private clip"
            outside = self.base / f"private{path.suffix}"
            outside.write_bytes(private)
            path.unlink()
            other = root / f"link{path.suffix}"
            try:
                path.symlink_to(outside)
                other.symlink_to(outside)
            except OSError:
                self.skipTest("this account may not make links")
            for named in (path, other):
                with self.subTest(kind=kind, named=named.name):
                    self.name(kind, named)
                    self.assert_not_sent(kind, private)

    def test_one_whose_file_was_deleted_says_it_is_gone(self):
        for kind in self.roots:
            path, _ = self.save(kind)
            path.unlink()
            with self.subTest(kind=kind):
                self.assert_not_sent(kind, b"nothing private", status=410)


if __name__ == "__main__":
    unittest.main()
