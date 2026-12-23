"""Decoded copies of a person's voice: gone with the worker that made them, never another worker's, nothing else."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service import voice_ref_copies as copies
from backend_service import voice_worker_torch as wt

# Another worker, started the way the real one is: its siblings are top-level modules.
_WORKER = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import voice_worker_torch as worker
print(worker.readable_audio(sys.argv[2], decode=lambda source, out: Path(out).write_bytes(b"RIFF")), flush=True)
sys.stdin.read()
"""


class VoiceRefCopiesTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.temp = self.base / "temp"
        self.temp.mkdir()
        patched = mock.patch.object(tempfile, "tempdir", str(self.temp))
        patched.start()
        self.addCleanup(patched.stop)
        self.addCleanup(copies.remove_own_copies)
        wt._ref_wavs.clear()
        self.sample = self.base / "memo.m4a"
        self.sample.write_bytes(b"not really aac")

    def own_copy(self) -> Path:
        return Path(wt.readable_audio(str(self.sample), decode=lambda _source, out: Path(out).write_bytes(b"RIFF")))

    def other_worker(self) -> tuple[subprocess.Popen[str], Path]:
        process = subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(Path(copies.__file__).parent), str(self.sample)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env={**os.environ, "TMPDIR": str(self.temp)})
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process, Path(process.stdout.readline().strip())

    def left_behind(self, name: str = "left") -> Path:
        folder = self.temp / f"{copies.PREFIX}{name}"
        folder.mkdir()
        (folder / "in-use").write_text("")
        (folder / "memo-0123abcd.wav").write_bytes(b"RIFF")
        return folder

    def test_the_copies_go_when_the_worker_ends(self) -> None:
        process, copy = self.other_worker()
        self.assertTrue(copy.is_file())
        process.communicate("")
        self.assertEqual(list(self.temp.iterdir()), [])

    def test_a_killed_workers_copies_go_when_the_next_one_loads_a_model(self) -> None:
        process, copy = self.other_worker()
        process.kill()
        process.wait()
        self.assertTrue(copy.is_file())
        with self.assertRaises(ValueError):
            wt._load("no-such-family", "/s", "cuda")
        self.assertEqual(list(self.temp.iterdir()), [])

    def test_two_workers_at_once_keep_their_own_files(self) -> None:
        process, theirs = self.other_worker()
        ours = self.own_copy()
        copies.clear_left_copies()
        self.assertTrue(ours.is_file())
        self.assertTrue(theirs.is_file())
        copies.remove_own_copies()
        self.assertFalse(ours.parent.exists())
        self.assertTrue(theirs.is_file())
        process.communicate("")
        self.assertFalse(theirs.parent.exists())

    def test_the_shared_folder_of_earlier_versions_is_emptied_of_copies_only(self) -> None:
        shared = self.temp / "chaosengine-voice-ref"
        shared.mkdir()
        (shared / "memo-0123abcd.wav").write_bytes(b"RIFF")
        (shared / "my own.wav").write_bytes(b"RIFF")
        copies.clear_left_copies()
        self.assertEqual([path.name for path in shared.iterdir()], ["my own.wav"])
        (shared / "my own.wav").unlink()
        copies.clear_left_copies()
        self.assertFalse(shared.exists())

    def test_nothing_else_is_deleted(self) -> None:
        folder = self.left_behind()
        (folder / "notes.txt").write_text("mine")
        (folder / "songs.wav").mkdir()
        (self.temp / "song-0123abcd.wav").write_bytes(b"RIFF")
        copies.clear_left_copies()
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["notes.txt", "songs.wav"])
        self.assertTrue((self.temp / "song-0123abcd.wav").is_file())

    @unittest.skipIf(os.name == "nt", "a link needs an administrator on Windows")
    def test_a_link_is_never_followed(self) -> None:
        private = self.base / "private"
        private.mkdir()
        (private / "memo-0123abcd.wav").write_bytes(b"RIFF")
        (self.temp / f"{copies.PREFIX}link").symlink_to(private, target_is_directory=True)
        (self.temp / "chaosengine-voice-ref").symlink_to(private, target_is_directory=True)
        folder = self.left_behind()
        (folder / "linked.wav").symlink_to(private / "memo-0123abcd.wav")
        copies.clear_left_copies()
        self.assertTrue((private / "memo-0123abcd.wav").is_file())
        self.assertTrue((folder / "linked.wav").is_symlink())

    def test_windows_leaves_an_open_file_and_tries_again_the_next_time(self) -> None:
        folder = self.left_behind()
        held = {folder / "in-use"}
        unlink = os.unlink

        def windows_unlink(path, *args, **kwargs):
            if Path(path) in held:
                raise PermissionError(13, "The process cannot access the file because it is being used by another process")
            unlink(path, *args, **kwargs)

        with mock.patch.object(copies, "fcntl", None), mock.patch("os.unlink", windows_unlink), \
                mock.patch.object(Path, "unlink", lambda path, missing_ok=False: windows_unlink(path)):
            copies.clear_left_copies()
            self.assertTrue((folder / "memo-0123abcd.wav").is_file())  # its worker is running
            held.clear()
            held.add(folder / "memo-0123abcd.wav")
            copies.clear_left_copies()
            self.assertEqual([path.name for path in folder.iterdir()], ["memo-0123abcd.wav"])  # still being read
        copies.clear_left_copies()
        self.assertFalse(folder.exists())

    def test_a_copy_is_made_again_after_the_temp_folder_was_emptied(self) -> None:
        first = self.own_copy()
        first.unlink()
        (first.parent / "in-use").unlink()
        first.parent.rmdir()
        self.assertTrue(self.own_copy().is_file())


if __name__ == "__main__":
    unittest.main()
