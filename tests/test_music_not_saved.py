"""A finished track or sound the Music Library cannot take is kept beside it and can be saved again (SND, missed)."""

from __future__ import annotations

import errno
import os
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from backend_service import music_env, music_library
from tests.test_music_routes import INSTRUMENTAL, _RouteBox

FULL = OSError(errno.ENOSPC, "No space left on device")
LOCKED = PermissionError(errno.EACCES, "Permission denied")


def _full_disk():
    """No small file can be written into the library; a rename on the same disk still works."""
    return mock.patch.object(music_library, "write_atomic", side_effect=FULL)


@contextmanager
def _no_block_free():
    """A disk without one free block, as APFS is: a rename fails like a write, and the copy that ``shutil.move`` then
    tries leaves an empty file behind. Only deleting works."""
    def move(source, target):
        Path(target).touch()
        raise FULL

    with mock.patch.object(shutil, "move", side_effect=move), mock.patch.object(os, "replace", side_effect=FULL):
        yield


class KeepTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        patch = mock.patch.object(music_env, "MUSIC_DATA_DIR", self.root / "music")
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(music_library._KEPT.clear)
        self.audio = music_env.tmp_dir() / "mus_1" / "a.flac"
        self.audio.parent.mkdir(parents=True)
        self.audio.write_bytes(b"fLaC" + b"\1" * 100)

    def _fail(self, fault, **fields) -> dict:
        with fault, self.assertRaises(music_library.TrackNotSaved) as caught:
            music_library.create({"caption": "warm piano", "seed": 3, **fields}, self.audio)
        # What the run does next: its folder goes.
        music_library.clear_run_folder(self.audio.parent)
        return caught.exception.item

    def test_a_track_the_library_cannot_take_is_kept_and_saved_again(self) -> None:
        item = self._fail(_full_disk())
        self.assertEqual((item["title"], item["saveError"]["code"]), ("warm piano", "disk-full"))
        self.assertEqual(list(music_library.library_dir().iterdir()), [], "half a track stays in the library")
        self.assertEqual([i["id"] for i in music_library.unsaved_items()], [item["id"]])

        with _full_disk(), self.assertRaises(music_library.TrackNotSaved):
            music_library.save_unsaved(item["id"])
        self.assertEqual(len(music_library.unsaved_items()), 1)

        saved = music_library.save_unsaved(item["id"])
        self.assertEqual((saved["id"], saved["seed"], saved["title"]), (item["id"], 3, "warm piano"))
        self.assertNotIn("saveError", saved)
        self.assertEqual(music_library.get(item["id"]), saved)
        self.assertEqual(music_library.audio_path(item["id"]).read_bytes(), b"fLaC" + b"\1" * 100)
        self.assertEqual(music_library.unsaved_items(), [])
        self.assertEqual(list(music_env.tmp_dir().iterdir()), [])
        self.assertIsNone(music_library.save_unsaved(item["id"]))

    def test_a_folder_that_takes_no_file(self) -> None:
        real = shutil.move

        def locked(source, target):
            if Path(target).parent == music_env.library_dir():
                Path(target).write_bytes(b"fLaC")  # it was begun: the note is written by now
                raise LOCKED
            return real(source, target)

        item = self._fail(mock.patch.object(music_library.shutil, "move", side_effect=locked))
        self.assertEqual(item["saveError"]["code"], "not-writable")
        self.assertEqual(list(music_library.library_dir().iterdir()), [], "half a track or its note stays in the library")
        self.assertIsNotNone(music_library.save_unsaved(item["id"]))

    def test_where_not_even_a_rename_works_the_audio_stays_where_it_is(self) -> None:
        item = self._fail(_no_block_free())
        self.assertEqual((item["saveError"]["code"], "path" in item), ("disk-full", False))
        self.assertEqual(list(music_library.library_dir().iterdir()), [], "half a track stays in the library")
        self.assertEqual(self.audio.read_bytes(), b"fLaC" + b"\1" * 100)
        with _no_block_free():
            self.assertEqual([i["id"] for i in music_library.unsaved_items()], [item["id"]])
            with self.assertRaises(music_library.TrackNotSaved):
                music_library.save_unsaved(item["id"])
        self.assertEqual(list(music_library.library_dir().iterdir()), [])

        self.assertIsNotNone(music_library.save_unsaved(item["id"]))
        self.assertEqual(music_library.audio_path(item["id"]).read_bytes(), b"fLaC" + b"\1" * 100)
        self.assertEqual((music_library.unsaved_items(), list(music_env.tmp_dir().iterdir())), ([], []))

    def test_a_track_that_stayed_in_its_runs_folder_can_be_deleted(self) -> None:
        item = self._fail(_no_block_free())
        self.assertTrue(music_library.delete_unsaved(item["id"]))
        self.assertEqual(list(music_env.tmp_dir().iterdir()), [])

    def test_the_next_track_of_the_run_stays_while_the_first_one_is_kept(self) -> None:
        """The list may be read, or the first one deleted, before the run has saved its second track."""
        second = self.audio.with_name("b.flac")
        second.write_bytes(b"fLaC")
        with _no_block_free(), self.assertRaises(music_library.TrackNotSaved) as caught:
            music_library.create({"caption": "one"}, self.audio)
        self.assertEqual(len(music_library.unsaved_items()), 1)
        self.assertTrue(music_library.delete_unsaved(caught.exception.item["id"]))
        self.assertEqual(music_library.create({"caption": "two"}, second)["title"], "two")
        music_library.clear_run_folder(self.audio.parent)
        self.assertEqual(list(music_env.tmp_dir().iterdir()), [])

    def test_it_is_still_there_after_a_restart(self) -> None:
        for full in (_full_disk, _no_block_free):
            with self.subTest(full.__name__):
                self.audio.parent.mkdir(exist_ok=True)
                self.audio.write_bytes(b"fLaC")
                item = self._fail(full())
                # The note for the next start had no room either; it is written when the list is read with some.
                self.assertEqual(len(music_library.unsaved_items()), 1)
                self.assertFalse(self.audio.parent.exists())
                music_library._KEPT.clear()
                self.assertEqual([(i["id"], i["title"]) for i in music_library.unsaved_items()], [(item["id"], "warm piano")])
                self.assertIsNotNone(music_library.save_unsaved(item["id"]))
                self.assertEqual(list(music_env.tmp_dir().iterdir()), [])

    def test_a_run_without_its_file_is_no_kept_track(self) -> None:
        self.audio.unlink()
        with self.assertRaises(FileNotFoundError):
            music_library.create({"caption": "warm piano"}, self.audio)
        self.assertEqual(music_library.unsaved_items(), [])

    def test_no_cut_off_copy_stays_in_the_chosen_folder(self) -> None:
        chosen = self.root / "chosen"
        with mock.patch.object(shutil, "copyfileobj", side_effect=FULL):
            item = music_library.create({"caption": "warm piano", "exportDir": str(chosen)}, self.audio)
        self.assertIn("No space left", item["exportError"])
        self.assertEqual(list(chosen.iterdir()), [])

    def test_the_copy_in_the_chosen_folder_is_made_once(self) -> None:
        chosen = self.root / "chosen"
        item = self._fail(_full_disk(), exportDir=str(chosen))
        self.assertEqual(list(chosen.iterdir()), [])
        self.assertNotIn("exportDir", item)
        self.assertEqual(Path(music_library.save_unsaved(item["id"])["exportPath"]), chosen / "warm piano.flac")

    def test_it_can_be_deleted(self) -> None:
        item = self._fail(_full_disk())
        self.assertTrue(music_library.delete_unsaved(item["id"]))
        self.assertFalse(music_library.delete_unsaved(item["id"]))
        self.assertEqual(list(music_env.tmp_dir().iterdir()), [])
        for bad in ("../../etc/passwd", "", "1_abc"):
            self.assertFalse(music_library.delete_unsaved(bad))
            self.assertIsNone(music_library.save_unsaved(bad))


class NotSavedRouteTests(_RouteBox):
    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(music_library._KEPT.clear)

    def test_generate_answers_with_the_kept_track(self) -> None:
        with _full_disk():
            made = self.client.post("/api/music/generate", json={**INSTRUMENTAL, "title": "rain"})
        self.assertEqual(made.status_code, 200, made.text)
        body = made.json()
        self.assertEqual((body["items"], [i["title"] for i in body["unsaved"]]), ([], ["rain"]))
        item_id = body["unsaved"][0]["id"]
        listed = self.client.get("/api/music/library").json()
        self.assertEqual((listed["count"], [i["id"] for i in listed["unsaved"]]), (0, [item_id]))

        with _full_disk():
            again = self.client.post(f"/api/music/library/unsaved/{item_id}/save")
        self.assertEqual(again.status_code, 507, again.text)
        saved = self.client.post(f"/api/music/library/unsaved/{item_id}/save")
        self.assertEqual((saved.status_code, saved.json()["id"]), (200, item_id))
        listed = self.client.get("/api/music/library").json()
        self.assertEqual((listed["count"], listed["unsaved"]), (1, []))
        self.assertEqual(self.client.post(f"/api/music/library/unsaved/{item_id}/save").status_code, 404)

    def test_a_disk_without_a_free_block_loses_no_variation(self) -> None:
        with _no_block_free():
            made = self.client.post("/api/music/generate", json={**INSTRUMENTAL, "title": "rain", "variations": 2})
        self.assertEqual(made.status_code, 200, made.text)
        body = made.json()
        self.assertEqual((body["items"], [i["title"] for i in body["unsaved"]]), ([], ["rain (1)", "rain (2)"]))
        self.assertEqual(list(music_env.library_dir().iterdir()), [])
        for item in body["unsaved"]:
            saved = self.client.post(f"/api/music/library/unsaved/{item['id']}/save")
            self.assertEqual(saved.status_code, 200, saved.text)
            self.assertGreater(music_env.library_dir().joinpath(f"{item['id']}.flac").stat().st_size, 1000)
        self.assertEqual(self.client.get("/api/music/library").json()["count"], 2)
        self.assertEqual(list(music_env.tmp_dir().iterdir()), [])

    def test_delete_and_ids(self) -> None:
        with _full_disk():
            item_id = self.client.post("/api/music/generate", json=INSTRUMENTAL).json()["unsaved"][0]["id"]
        self.assertEqual(self.client.delete(f"/api/music/library/unsaved/{item_id}").json(), {"deleted": True})
        self.assertEqual(self.client.delete(f"/api/music/library/unsaved/{item_id}").status_code, 404)
        self.assertEqual(self.client.post("/api/music/library/unsaved/not-an-id/save").status_code, 400)
        self.assertEqual(self.client.delete("/api/music/library/unsaved/not-an-id").status_code, 400)

    def test_a_film_or_an_agent_is_told_when_nothing_was_saved(self) -> None:
        """They take ``items[0]``; the track is kept all the same."""
        from backend_service import music_runtime

        fields = {"model": "ACE-Step/Ace-Step1.5", "caption": "piano", "seconds": 10, "variations": 1, "instrumental": True, "source": "storyboard"}
        with _full_disk(), self.assertRaises(music_library.TrackNotSaved):
            music_runtime.generate(fields)
        self.assertEqual(len(music_library.unsaved_items()), 1)


if __name__ == "__main__":
    unittest.main()
