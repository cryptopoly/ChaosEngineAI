"""Every small file the app saves (SB-08): two saves at once, a file another program holds, a save that fails."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from backend_service.app import DATA_LOCATION, app
from backend_service import (
    licence_gate, lipsync_score_addon, music_library, music_weight_copy, sdcpp_release, voice_kokoro_onnx, voice_library,
)
from backend_service.ffmpeg_fetch import install as ffmpeg_install
from backend_service.helpers import (
    atomic_file, audio_metadata, gguf_header, hf_stats, hub_selection, model_import, output_metadata, persistence, secret_store,
    settings,
)
from backend_service.helpers.settings import DataLocation
from backend_service.inference import _tensorfold_native
from backend_service.mcp_bridge import access, jobs
from backend_service.routes.html_challenges import _helpers as html_challenges
from backend_service.routes.setup import tensorfold_native
from backend_service.video_upscale import addon as upscale_addon, pipeline
from tests.music_fakes import make_flac

_REPLACE = os.replace
# These two leave the old file and say nothing; the FLAC tags answer False.
_SILENT = {"agent job", "gguf headers", "flac tags"}
_PRIVATE = {"settings", "keys", "agent token"}


class SaverTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        waits = mock.patch.object(atomic_file, "_BUSY_WAIT_S", 0)
        waits.start()
        self.addCleanup(waits.stop)
        self.addCleanup(gguf_header.use_disk_cache, None)

    def _patch(self, owner: object, name: str, value: object) -> None:
        patcher = mock.patch.object(owner, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def savers(self) -> dict[str, tuple[Path, Callable[[str], object]]]:
        """name -> the file, and a save that puts a given word in it. Each has a folder of its own."""
        made: dict[str, tuple[Path, Callable[[str], object]]] = {}

        def add(name: str, file: str, save: Callable[[str], object]) -> Path:
            folder = self.root / name.replace(" ", "-")
            folder.mkdir()
            made[name] = (folder / file, save)
            return folder

        def path(name: str) -> Path:
            return made[name][0]

        add("settings", "settings.json", lambda w: persistence.write_json_atomic(path("settings"), {"w": w}))
        add("model list", "library.json", lambda w: persistence._save_library_cache([{"w": w}], {}, path("model list")))
        add("keys", "secrets.json", lambda w: secret_store.write_json_private(path("keys"), {"w": w}))
        folder = add("licence", "licence-gate.json", lambda w: licence_gate._write({"w": w}))
        self._patch(licence_gate, "_data_dir", lambda f=folder: f)
        add("agent token", "agent_access.json", lambda w: access._write({"w": w}))
        self._patch(access, "_path", lambda: path("agent token"))
        folder = add("agent job", "job-1.json", lambda w: jobs.JobStore._write(jobs.Job("job-1", "image", w, None)))
        self._patch(jobs, "jobs_dir", lambda f=folder: f)
        folder = add("track", "1_00000000.json", lambda w: music_library._write({"id": "1_00000000", "w": w}))
        self._patch(music_library, "library_dir", lambda f=folder: f)
        folder = add("voice item", "1_00000000.json", lambda w: voice_library._write({"id": "1_00000000", "w": w}))
        self._patch(voice_library, "library_dir", lambda f=folder: f)
        add("challenge", "manifest.json",
            lambda w: html_challenges._write_manifest(path("challenge").parent, {"prompt": w, "slots": []}))
        add("upscale job", "manifest.json", lambda w: pipeline.Manifest(path("upscale job"), {"w": w}).save())
        add("likes", "hf-stats.json",
            lambda w: hf_stats.refresh_stats(["a/b"], path("likes"), fetch=lambda _repo: {"createdAt": w}))
        folder = add("quant note", hub_selection.NOTE_NAME, lambda w: hub_selection.write("a/b", {"w": w}))
        self._patch(hub_selection, "_hf_repo_cache_dir", lambda _repo, f=folder: f)
        add("ffmpeg", "current", lambda w: ffmpeg_install._write_atomic(path("ffmpeg"), w))
        folder = add("tensorfold", "install.json", lambda w: tensorfold_native.record_install(
            version=w, binary=path("tensorfold").parent / "bin", platform="p", sha256=None, source="s"))
        self._patch(_tensorfold_native, "install_root", lambda f=folder: f)
        folder = add("stable-diffusion.cpp", "install.json", lambda w: sdcpp_release.write_record(Path(w), "metal"))
        self._patch(sdcpp_release, "install_root", lambda f=folder: f)

        def headers(word: str) -> None:
            gguf_header.use_disk_cache(path("gguf headers"))
            header = gguf_header.GgufHeader({"w": word}, ())
            with mock.patch.dict(gguf_header._entries, {str(self.root): ((1, 1), header)}, clear=True):
                gguf_header.flush_disk_cache()

        add("gguf headers", "headers.json", headers)
        add("flac tags", "a.flac", lambda w: audio_metadata.embed_flac_tags(path("flac tags"), None, "", title=w))
        make_flac(path("flac tags"))
        return made

    def _each(self, check: Callable[[str, Path, Callable[[str], object], list[Path]], None]) -> None:
        for name, (path, save) in self.savers().items():
            with self.subTest(name):
                save("word-one")
                self.assertIn(b"word-one", path.read_bytes())
                check(name, path, save, sorted(path.parent.iterdir()))

    def test_a_save_during_another_save_does_not_mix_with_it(self) -> None:
        def check(_name, path, save, files) -> None:
            second = ["word-two"]

            def replace(source, target):
                if second:
                    save(second.pop())
                _REPLACE(source, target)

            with mock.patch("os.replace", replace):
                save("word-three")
            self.assertIn(b"word-three", path.read_bytes())
            self.assertNotIn(b"word-two", path.read_bytes())
            self.assertEqual(sorted(path.parent.iterdir()), files)

        self._each(check)

    def test_a_file_held_for_a_moment_is_saved_when_it_is_free(self) -> None:
        def check(_name, path, save, files) -> None:
            held = [1, 2]

            def replace(source, target):
                if held:
                    held.pop()
                    raise PermissionError(13, "in use")
                _REPLACE(source, target)

            with mock.patch("os.replace", replace):
                save("word-two")
            self.assertEqual(held, [])
            self.assertIn(b"word-two", path.read_bytes())
            self.assertEqual(sorted(path.parent.iterdir()), files)

        self._each(check)

    def test_a_failed_save_leaves_the_old_file_and_no_other(self) -> None:
        def check(name, path, save, files) -> None:
            before = path.read_bytes()
            with mock.patch("os.replace", side_effect=OSError(28, "no space")):
                if name in _SILENT:
                    self.assertFalse(save("word-two"))
                else:
                    with self.assertRaises(OSError) as caught:
                        save("word-two")
                    self.assertEqual(caught.exception.errno, 28)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(path.parent.iterdir()), files)

        self._each(check)

    @unittest.skipIf(os.name == "nt", "Windows has no permission bits")
    def test_private_files_stay_private_and_the_others_get_the_usual_permissions(self) -> None:
        umask = os.umask(0o022)
        self.addCleanup(os.umask, umask)
        self._each(lambda name, path, _save, _files: self.assertEqual(
            stat.S_IMODE(path.stat().st_mode), 0o600 if name in _PRIVATE else 0o644))


class DownloadedFileTests(unittest.TestCase):
    """A finished download or a tagged clip is swapped in with the same patience, and its list is never half written."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        held = [1]

        def replace(source, target):
            if held:
                held.pop()
                raise PermissionError(13, "in use")
            _REPLACE(source, target)

        for patcher in (mock.patch.object(atomic_file, "_BUSY_WAIT_S", 0), mock.patch("os.replace", replace)):
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _opener(data: bytes):
        def opener(_url, timeout):
            response = mock.MagicMock()
            response.__enter__.return_value.read.side_effect = [data, b""]
            return response
        return opener

    def test_upscale_weights(self) -> None:
        row = {"file": "tiny.pth", "url": "https://example.invalid/tiny.pth", "sizeBytes": 4, "sha256": None}
        with mock.patch.object(upscale_addon, "addon_dir", lambda: self.root):
            seen = upscale_addon._download_file(row, self._opener(b"data"))
            self.assertEqual((self.root / "weights" / "tiny.pth").read_bytes(), b"data")
            self.assertEqual(upscale_addon._seen_hashes(), {"tiny.pth": seen})
            with mock.patch("os.replace", side_effect=[None, OSError(28, "no space")]), self.assertRaises(OSError):
                upscale_addon._download_file({**row, "file": "other.pth"}, self._opener(b"data"))
            self.assertEqual(upscale_addon._seen_hashes(), {"tiny.pth": seen})

    def test_face_model(self) -> None:
        target = self.root / "face.task"
        with mock.patch.object(lipsync_score_addon, "FACE_MODEL_SHA256", hashlib.sha256(b"data").hexdigest()):
            lipsync_score_addon.download_face_model(target, self._opener(b"data"))
        self.assertEqual([p.name for p in self.root.iterdir()], ["face.task"])

    def test_kokoro_voice(self) -> None:
        with mock.patch.object(voice_kokoro_onnx, "kokoro_dir", lambda: self.root), \
                mock.patch.object(voice_kokoro_onnx, "_FILES", (("voices.bin", "https://example.invalid/voices.bin"),)), \
                mock.patch.dict(voice_kokoro_onnx._status), \
                mock.patch.object(voice_kokoro_onnx.urllib.request, "urlopen", self._opener(b"data")):
            voice_kokoro_onnx._download_worker()
            self.assertEqual(voice_kokoro_onnx.download_status()["state"], "completed")
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, {"voices.bin": b"data"})

    def test_copied_weights(self) -> None:
        (self.root / "real").write_bytes(b"data")
        copied: list[int] = []
        music_weight_copy._copy_file(self.root / "real", self.root / "music", copied.append)
        self.assertEqual(copied, [4])
        with mock.patch("os.symlink", side_effect=OSError(1314, "no rights")), mock.patch("os.link", side_effect=OSError(17, "another drive")), \
                mock.patch("os.replace", side_effect=[PermissionError(13, "in use"), None]) as replace:
            model_import._link_or_copy(self.root / "real", self.root / "model")
        self.assertEqual(replace.call_count, 2)
        self.assertEqual((self.root / "music").read_bytes(), b"data")

    def test_clip_tags(self) -> None:
        clip = self.root / "clip.mp4"
        clip.write_bytes(b"plain")

        def ffmpeg(command, **_kwargs):
            Path(command[-1]).write_bytes(b"tagged")
            return mock.Mock(returncode=0)

        with mock.patch.object(output_metadata, "_ffmpeg_exe", return_value="ffmpeg"), \
                mock.patch.object(output_metadata.subprocess, "run", ffmpeg):
            self.assertTrue(output_metadata.embed_mp4_settings(clip, {"seed": 1}))
        self.assertEqual(clip.read_bytes(), b"tagged")
        self.assertEqual([p.name for p in self.root.iterdir()], ["clip.mp4"])


class AtomicFileTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_text_is_written_as_write_text_writes_it_and_bytes_as_they_are(self) -> None:
        text = "one\ntwo\r\nthrée 日本\n"
        (self.root / "plain").write_text(text, encoding="utf-8")
        atomic_file.write_atomic(self.root / "atomic", text)
        self.assertEqual((self.root / "atomic").read_bytes(), (self.root / "plain").read_bytes())
        atomic_file.write_atomic(self.root / "atomic", b"\x00\r\n\xff\n")
        self.assertEqual((self.root / "atomic").read_bytes(), b"\x00\r\n\xff\n")

    def test_many_threads_leave_one_whole_file(self) -> None:
        path, errors = self.root / "a.json", []

        def save(number: int) -> None:
            try:
                for _ in range(20):
                    atomic_file.write_atomic(path, json.dumps([number] * 5000))
                    self.assertEqual(len(set(json.loads(atomic_file.when_free(path.read_bytes)))), 1)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=save, args=(number,)) for number in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual([p.name for p in self.root.iterdir()], ["a.json"])

    def test_a_missing_folder_is_not_made(self) -> None:
        with self.assertRaises(FileNotFoundError):
            atomic_file.write_atomic(self.root / "gone" / "a.json", "{}")
        self.assertFalse((self.root / "gone").exists())

    def _killed_save(self, target: Path, days: float = 2) -> Path:
        """What is left of a save whose program is killed when all is written, ``days`` ago."""
        target.parent.mkdir(parents=True, exist_ok=True)
        before = set(target.parent.iterdir())
        killed = subprocess.run([sys.executable, "-c", (
            "import os, sys; from pathlib import Path; from backend_service.helpers import atomic_file\n"
            "os.replace = lambda *_: os._exit(9)\natomic_file.write_atomic(Path(sys.argv[1]), 'a private chat')"), str(target)],
            cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(killed.returncode, 9)
        [left] = set(target.parent.iterdir()) - before
        self.assertEqual(left.read_text(encoding="utf-8"), "a private chat")
        then = time.time() - days * 24 * 60 * 60
        os.utime(left, (then, then))
        return left

    def test_what_a_killed_save_left_goes_after_a_day(self) -> None:
        old = [self._killed_save(self.root / name) for name in (
            "chat-sessions.json", ".location.json", "html-challenges/one/manifest.json", "voice/library/1.json")]
        kept = [self._killed_save(self.root / name, days) for name, days in (
            ("chat-sessions.json", 0.9), ("html-challenges/manifest.json", 2), ("html-challenges/one/more/a.json", 2), ("models/a.json", 2))]
        with self.assertLogs(atomic_file.logger) as logged:
            count = atomic_file.remove_leftovers({
                self.root: [".", "html-challenges/*", "voice/library", "voice/never made"], self.root / "never made": [".", "*"]})
        self.assertEqual([path.exists() for path in (*old, *kept)], [False] * 4 + [True] * 4)
        self.assertEqual((count, [line.rpartition(" ")[2] for line in logged.output]), (4, ["4"]))

    def test_a_file_that_cannot_be_deleted_stays_and_the_others_go(self) -> None:
        left = {self._killed_save(self.root / name) for name in ("a.json", "b.json", "c.json")}
        held, unlink = min(left), os.unlink

        def refuse(path, **options):
            if Path(path) == held:
                raise PermissionError(13, "in use")
            unlink(path, **options)

        with mock.patch("os.unlink", refuse):
            self.assertEqual(atomic_file.remove_leftovers({self.root: ["."]}), 2)
        with mock.patch("os.listdir", side_effect=PermissionError(1, "not allowed")):
            self.assertEqual(atomic_file.remove_leftovers({self.root: [".", "*"]}), 0)
        self.assertEqual({path for path in left if path.exists()}, {held})

    def test_only_a_file_of_a_save_is_taken_for_one(self) -> None:
        name = self._killed_save(self.root / "chat-sessions.json").name
        uuid = name.removeprefix(".chat-sessions-").removesuffix(".tmp")
        kept = [self.root / other for other in (
            "chat-sessions.json", name[1:], name.removesuffix(".tmp"), f"{name}.bak", f".{uuid}.tmp", f".-{uuid}.tmp",
            f".notes-{uuid[:-1]}.tmp", f".notes-{uuid}0.tmp", f".notes-{'0' * 32}.tmp", f".notes-{uuid[:-1]}g.tmp", ".notes.tmp")]
        folder = self.root / f"x{name}" / name
        folder.mkdir(parents=True)
        for path in kept:
            path.write_text("mine", encoding="utf-8")
        for path in (*kept, folder):
            os.utime(path, (0, 0))
        self.assertEqual(atomic_file.remove_leftovers({self.root: ["."]}), 1)
        self.assertFalse((self.root / name).exists())
        self.assertEqual([path.name for path in (*kept, folder) if not path.exists()], [])

    @unittest.skipIf(os.name == "nt", "a link needs special rights on Windows")
    def test_no_link_is_followed_or_deleted(self) -> None:
        elsewhere = self._killed_save(self.root / "elsewhere" / "chat.json")
        data = self.root / "data"
        data.mkdir()
        (data / "folder").symlink_to(elsewhere.parent)
        (data / elsewhere.name).symlink_to(elsewhere)
        os.utime(data / elsewhere.name, (0, 0), follow_symlinks=False)
        self.assertEqual(atomic_file.remove_leftovers({data: [".", "*", "folder"]}), 0)
        self.assertTrue(elsewhere.exists())
        self.assertTrue((data / elsewhere.name).is_symlink())

    def test_the_data_folder_and_the_profile_folder_are_looked_at(self) -> None:
        profile, data = self.root / ".chaosengine", self.root / "synced"
        profile.mkdir()
        data.mkdir()
        (data / "settings.json").write_text("{}", encoding="utf-8")
        (profile / ".location.json").write_text(json.dumps({"dataDirectory": str(data)}), encoding="utf-8")
        left = [self._killed_save(folder / "settings.json") for folder in (profile, data)]
        with mock.patch.object(Path, "home", return_value=self.root):
            here = DataLocation()
        self.assertEqual(here.remove_leftovers(), 2)
        self.assertEqual([path.exists() for path in left], [False, False])

    def test_the_app_looks_once_and_only_after_its_first_health_answer(self) -> None:
        looks = mock.Mock()
        with mock.patch.object(DATA_LOCATION, "remove_leftovers", looks), mock.patch.object(app.state, "save_leftovers_looked_for", False), \
                TestClient(app) as client:
            def answers(path: str) -> int:
                self.assertEqual(client.get(path).status_code, 200)
                for thread in threading.enumerate():
                    if thread.name == "save-leftovers":
                        thread.join(60)
                return looks.call_count

            self.assertEqual([answers(path) for path in ("/docs", "/api/health", "/api/health")], [0, 1, 1])

    def test_a_start_looks_in_every_folder_the_app_saves_in_and_in_no_model_folder(self) -> None:
        home = {"HOME": str(self.root), "USERPROFILE": str(self.root)}
        env = {key: value for key, value in os.environ.items() if not key.startswith(("CHAOSENGINE_", "HF_", "HUGGINGFACE_", "PYTEST_", "XDG_"))}
        ran = subprocess.run([sys.executable, "-m", "tests.fixtures.killed_saves"], env={**env, **home}, capture_output=True,
                             text=True, cwd=Path(__file__).resolve().parents[1])
        self.assertEqual(ran.returncode, 0, ran.stderr)
        left, stayed = json.loads(ran.stdout.splitlines()[-1])
        self.assertEqual(stayed, [".cache/huggingface/hub/models--a--b", ".chaosengine/models/a", "Models/a"])
        named = [Path(".chaosengine", name).as_posix() for name in (*settings._SAVED_IN_DATA, *settings._SAVED_IN_PROFILE)]
        self.assertEqual([name for name in named if not fnmatch.filter(left, name)], [], "nothing is saved there")

    def test_sha256_of_a_file_longer_than_one_block(self) -> None:
        data = os.urandom((1 << 20) + 7)
        (self.root / "a.bin").write_bytes(data)
        self.assertEqual(atomic_file.sha256_file(self.root / "a.bin"), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    unittest.main()
