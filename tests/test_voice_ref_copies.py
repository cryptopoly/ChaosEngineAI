"""Decoded copies of a person's voice: gone with the worker that made them, never another worker's, nothing else."""

from __future__ import annotations

import asyncio
import errno
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from backend_service import app as app_module
from backend_service import voice_client, voice_env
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
        copies.remove_own_copies()  # an earlier test file of this run may have made some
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

    def test_a_stopped_workers_copies_go_when_it_has_ended(self) -> None:
        """Stop ends the worker half-way through a sentence, so it cannot delete them itself."""
        script = self.base / "worker.py"
        script.write_text(f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(Path(copies.__file__).parent)!r})
import voice_worker_torch as worker
print(json.dumps({{"ready": True}}), flush=True)
sys.stdin.readline()
worker.readable_audio({str(self.sample)!r}, decode=lambda source, out: Path(out).write_bytes(b"RIFF"))
print("copied", file=sys.stderr, flush=True)
sys.stdin.read()
""", encoding="utf-8")
        with mock.patch.object(voice_client, "_WORKER_SCRIPT", script), \
                mock.patch.object(voice_env, "is_installed", return_value=True), \
                mock.patch.object(voice_env, "venv_python", return_value=Path(sys.executable)), \
                mock.patch.object(voice_env, "worker_env", return_value={**os.environ, "TMPDIR": str(self.temp)}), \
                mock.patch.object(voice_env, "VOICE_DATA_DIR", self.base):
            worker = voice_client.VoiceWorker(log_name="ref-copies.log")
            log = worker._log_path

            def stop_once_copied() -> None:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline and not (log.is_file() and "copied" in log.read_text(encoding="utf-8")):
                    time.sleep(0.02)
                self.assertEqual(len(list(self.temp.iterdir())), 1)
                worker.interrupt()

            stopper = threading.Thread(target=stop_once_copied)
            stopper.start()
            with self.assertRaises(voice_client.VoiceWorkerError):
                worker.request("synthesize", timeout=60)
            stopper.join()
        self.assertEqual(list(self.temp.iterdir()), [])

    def test_what_a_forced_end_left_goes_at_the_next_start_of_the_app(self) -> None:
        """Closing the app on Windows kills the backend and its workers at once, and voice may never be used again."""
        self.left_behind()
        shared = self.temp / "chaosengine-voice-ref"
        shared.mkdir()
        (shared / "memo-0123abcd.wav").write_bytes(b"RIFF")
        process, theirs = self.other_worker()  # of a second copy of the app

        async def start() -> None:
            async with app_module._lifespan(app_module.FastAPI()):
                for thread in threading.enumerate():
                    if thread.name == "voice-copies":
                        thread.join(60)

        with mock.patch.object(app_module, "_reconcile_storyboards"), \
                mock.patch("backend_service.helpers.addon_python.repair_addon_venvs"):
            asyncio.run(start())
        self.assertEqual(list(self.temp.iterdir()), [theirs.parent])
        self.assertTrue(theirs.is_file())
        process.communicate("")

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

    def marked_just_now(self, *_args, **_kwargs) -> None:
        """The clean-up finds no in-use file yet, and the worker marks its new folder and writes to it right then."""
        new = self.temp / f"{copies.PREFIX}new"
        (new / "in-use").write_text("")
        (new / "memo-0123abcd.wav").write_bytes(b"RIFF")
        raise FileNotFoundError(errno.ENOENT, "No such file or directory")

    @unittest.skipIf(os.name == "nt", "Windows has no file locks here, see the next test")
    def test_a_folder_another_worker_marks_this_moment_is_left_alone(self) -> None:
        (self.temp / f"{copies.PREFIX}new").mkdir()
        with mock.patch.object(copies.os, "open", self.marked_just_now):
            copies.clear_left_copies()
        self.assertEqual(len(list((self.temp / f"{copies.PREFIX}new").iterdir())), 2)

    def test_a_folder_another_worker_marks_this_moment_is_left_alone_on_windows(self) -> None:
        (self.temp / f"{copies.PREFIX}new").mkdir()
        with mock.patch.object(copies, "fcntl", None), mock.patch.object(Path, "unlink", self.marked_just_now):
            copies.clear_left_copies()
        self.assertEqual(len(list((self.temp / f"{copies.PREFIX}new").iterdir())), 2)

    def test_a_folder_without_its_in_use_file_goes(self) -> None:
        (self.temp / f"{copies.PREFIX}empty").mkdir()
        (self.left_behind() / "in-use").unlink()
        copies.clear_left_copies()
        self.assertEqual(list(self.temp.iterdir()), [])

    def test_a_new_folder_that_disappears_at_once_is_made_again(self) -> None:
        """macOS can answer "invalid argument" when the folder goes while the file in it is being made."""
        gone: list[Path] = []

        def open_once_gone(path, *args, **kwargs):
            if gone:
                return open(path, *args, **kwargs)
            gone.append(Path(path).parent)
            Path(path).parent.rmdir()
            raise OSError(errno.EINVAL, "Invalid argument")

        with mock.patch.object(copies, "open", open_once_gone, create=True):
            folder = copies.own_folder()
        self.assertTrue((folder / "in-use").is_file())
        self.assertNotEqual(folder, gone[0])

    def test_a_folder_that_cannot_be_written_to_says_so(self) -> None:
        with mock.patch.object(copies, "open", mock.Mock(side_effect=OSError(errno.ENOSPC, "No space left")), create=True), \
                self.assertRaises(OSError):
            copies.own_folder()

    def test_no_temp_folder_at_all_is_nothing_to_clear(self) -> None:
        with mock.patch.object(tempfile, "gettempdir", side_effect=FileNotFoundError(errno.ENOENT, "No usable temporary directory")):
            copies.clear_left_copies()

    def test_a_copy_is_made_again_after_the_temp_folder_was_emptied(self) -> None:
        first = self.own_copy()
        first.unlink()
        if sys.platform != "win32":  # there nothing can delete the file this process holds open, so its folder stays
            (first.parent / "in-use").unlink()
            first.parent.rmdir()
        self.assertTrue(self.own_copy().is_file())


if __name__ == "__main__":
    unittest.main()
