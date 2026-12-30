"""stable-diffusion.cpp's Install button (D0297): the pin, each computer's build, the install and what can go wrong
with it, and which program runs afterwards. Archives here are small made-up ones; nothing is downloaded."""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import io
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
import unittest
import uuid
import zipfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.error import URLError

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend_service import sdcpp_image_runtime, sdcpp_release as release, sdcpp_upscale_runtime, sdcpp_video_runtime
from backend_service.progress import IMAGE_PROGRESS
from backend_service.routes.setup import sdcpp

ROOT = Path(__file__).resolve().parent.parent
MAC = release.Host("darwin", "arm64", macos=(26, 0))
WINDOWS = release.Host("win32", "amd64", vulkan=True)
LINUX = release.Host("linux", "x86_64", glibc=(2, 39), vulkan=True)


def zipped(files: dict[str, bytes]) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as bundle:
        for name, content in files.items():
            if name.endswith("@"):  # a link, stored as zip does it on Linux: the target is the content
                info = zipfile.ZipInfo(name[:-1])
                info.create_system, info.external_attr = 3, 0o120777 << 16
                bundle.writestr(info, content)
            else:
                bundle.writestr(name, content)
    return data.getvalue()


class PinTests(unittest.TestCase):
    def test_the_archives_are_those_of_the_commit_the_scripts_build(self) -> None:
        spec = importlib.util.spec_from_file_location("check_upstreams", ROOT / "scripts" / "check-upstreams.py")
        upstreams = importlib.util.module_from_spec(spec)
        sys.modules["check_upstreams"] = upstreams
        spec.loader.exec_module(upstreams)
        self.assertEqual(release.REF, upstreams.read_pin("scripts/build-sdcpp.sh", upstreams.SDCPP_PIN_PATTERN))
        # A new REF renames every archive, so its old digests would only fail on a user's computer: this line is
        # changed together with them.
        self.assertEqual(release.RELEASE, "master-1352-400a530", "copy names, sizes and digests from the new release")

    def test_every_archive_has_a_digest_and_an_https_address(self) -> None:
        archives = [archive for build in release.BUILDS for archive in build.archives]
        self.assertEqual(len(archives), 6)
        self.assertEqual(len({archive.sha256 for archive in archives}), 6)
        for archive in archives:
            self.assertRegex(archive.sha256, r"^[0-9a-f]{64}$")
            self.assertTrue(archive.url.startswith("https://github.com/leejet/stable-diffusion.cpp/releases/download/"))
            self.assertTrue(release.REF[:7] in archive.name or archive.name.startswith("cudart-"), archive.name)

    def test_the_notices_name_the_same_build(self) -> None:
        notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn(f"`{release.REF[:7]}` (build {release.BUILD})", notices)


class ChoiceTests(unittest.TestCase):
    def test_each_computer(self) -> None:
        rtx = ((8, 9), (610, 12))
        cases = [
            (MAC, release.MAC, None),
            (replace(MAC, macos=(27, 4)), release.MAC, None),
            (replace(MAC, macos=(15, 7, 2)), None, "macTooOld"),
            (replace(MAC, machine="x86_64"), None, "macIntel"),
            (replace(WINDOWS, nvidia=rtx), release.WINDOWS_CUDA, None),
            (replace(WINDOWS, nvidia=((6, 1), (528, 33))), release.WINDOWS_CUDA, None),
            (replace(WINDOWS, nvidia=((5, 2), (582, 0))), release.WINDOWS_VULKAN, None),  # a card before the GTX 10 series
            (replace(WINDOWS, nvidia=((8, 6), (527, 41))), release.WINDOWS_VULKAN, None),  # an old driver
            (WINDOWS, release.WINDOWS_VULKAN, None),
            (replace(WINDOWS, vulkan=False), None, "noVulkanWindows"),
            (replace(WINDOWS, machine="arm64"), None, "windowsArm"),
            (LINUX, release.LINUX_VULKAN, None),
            (replace(LINUX, nvidia=rtx), release.LINUX_CUDA, None),
            (replace(LINUX, nvidia=((6, 1), (525, 60, 13)), vulkan=False), release.LINUX_CUDA, None),  # needs no Vulkan
            (replace(LINUX, nvidia=((5, 2), (580, 95, 5))), release.LINUX_VULKAN, None),
            (replace(LINUX, nvidia=((8, 6), (525, 53))), release.LINUX_VULKAN, None),  # an old driver
            (replace(LINUX, nvidia=rtx, glibc=(2, 38)), None, "linuxTooOld"),
            (replace(LINUX, glibc=(2, 38)), None, "linuxTooOld"),
            (replace(LINUX, glibc=()), None, "linuxTooOld"),
            (replace(LINUX, vulkan=False), None, "noVulkanLinux"),
            (replace(LINUX, machine="aarch64"), None, "linuxArm"),
            (release.Host("freebsd14", "amd64"), None, "unsupported"),
        ]
        for host, build, reason in cases:
            with self.subTest(host=host):
                self.assertEqual(release.choose(host), (build, reason))
                if reason:
                    self.assertTrue(release.REASONS[reason])

    def test_this_computer_is_read(self) -> None:
        host = release.read_host()
        self.assertEqual(host.system, "linux" if sys.platform.startswith("linux") else sys.platform)
        self.assertTrue(host.machine)
        if sys.platform == "darwin":
            self.assertGreaterEqual(host.macos, (11,))

    def test_of_several_nvidia_cards_the_one_the_program_uses_decides(self) -> None:
        """The program takes the card with the most memory, whatever nvidia-smi lists first."""
        cases = [
            ("5.0, 582.10, 2048\n8.9, 582.10, 24564\n", ((8, 9), (582, 10))),
            ("8.9, 582.10, 8188\n5.2, 582.10, 12288\n", ((5, 2), (582, 10))),
            ("5.2, 582.10, 24576\n8.9, 582.10, 24576\n", ((8, 9), (582, 10))),
            ("[N/A], 582.10, [N/A]\n8.6, 582.10, 12288\n", ((8, 6), (582, 10))),
            ("8.6, 582.10, 12288\n", ((8, 6), (582, 10))),
            ("No devices were found\n", None),
            ("", None),
        ]
        for listed, card in cases:
            with self.subTest(listed=listed), mock.patch.object(release, "_NVIDIA", []), \
                 mock.patch.object(release.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=listed)) as run:
                self.assertEqual(release._nvidia(), card)
                self.assertEqual(release._nvidia(), card)
                # In the order the answer is read in, and the memory that is free, not all there is.
                self.assertIn("--query-gpu=compute_cap,driver_version,memory.free", run.call_args.args[0])
                self.assertEqual(run.call_count, 1 if card else 2)  # a card is remembered, "none" is asked again
        for failure in (OSError("no nvidia-smi"), release.subprocess.TimeoutExpired("nvidia-smi", 10)):
            with mock.patch.object(release, "_NVIDIA", []), mock.patch.object(release.subprocess, "run", side_effect=failure):
                self.assertIsNone(release._nvidia())

    def test_macos_26_under_its_other_name(self) -> None:
        with mock.patch.object(release.sys, "platform", "darwin"), \
             mock.patch.object(release.platform, "machine", return_value="arm64"):
            for told, build in (("16.1", release.MAC), ("26.1", release.MAC), ("15.7.2", None)):
                with mock.patch.object(release.platform, "mac_ver", return_value=(told, ("", "", ""), "arm64")):
                    self.assertEqual(release.choose(release.read_host())[0], build, told)


class Net:
    """Stands in for GitHub: serves ``files`` by name, honours Range, and calls ``on_block`` before each block."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.asked: list[tuple[str, str | None]] = []
        self.on_block = lambda: None
        self.error: Exception | None = None

    def __call__(self, request, timeout):  # noqa: ANN001 - the signature of sdcpp._open
        name = request.full_url.rsplit("/", 1)[-1]
        wanted = request.get_header("Range")
        self.asked.append((name, wanted))
        if self.error:
            raise self.error
        start = int(re.search(r"\d+", wanted).group()) if wanted else 0
        body, net = io.BytesIO(self.files[name][start:]), self

        class Response:
            status = 206 if wanted else 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, _size: int) -> bytes:
                net.on_block()
                return body.read(64)

        return Response()


REAL_START = release.run_program


def start_anything(program: Path, flag: str, timeout: float) -> subprocess.CompletedProcess[str]:
    """The made-up programs of these tests count as ones that start; a script is really started."""
    try:
        return REAL_START(program, flag, timeout)
    except OSError:
        return subprocess.CompletedProcess([str(program), flag], 0, "", "")


VERSION = f"stable-diffusion.cpp version unknown, commit {release.REF[:7]}"


class InstallCase(unittest.TestCase):
    """A throwaway home on a computer that gets ``release.MAC`` cut down to a made-up archive."""

    host = MAC
    device = "MTL0\tA graphics card"

    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.root = self.home / ".chaosengine" / "sdcpp-installed-by-app"
        environ = {k: v for k, v in os.environ.items() if k not in ("CHAOSENGINE_SDCPP_BIN", "USERPROFILE")}
        self.patch(mock.patch.dict(os.environ, {**environ, "HOME": str(self.home)}, clear=True))
        self.patch(mock.patch.object(release, "read_host", lambda: self.host))
        self.net = Net({})
        self.patch(mock.patch.object(sdcpp, "_open", self.net))
        self.answers = {"--version": (0, VERSION), "--list-devices": (0, f"{self.device}\nCPU\tA processor\n")}
        self.patch(mock.patch.object(sdcpp, "_run", self.run_program))
        self.patch(mock.patch.object(release, "run_program", start_anything))
        sdcpp._JOB.__init__()
        self.addCleanup(sdcpp._JOB.__init__)
        self.addCleanup(IMAGE_PROGRESS.finish)
        self.program = release.program_name()
        self.publish({self.program: b"new", "libstable-diffusion.dylib": b"lib", "sd-server": b"no", "start-server.sh": b"no",
                      "ggml.txt": b"MIT", "stable-diffusion.cpp.txt": b"MIT"})
        app = FastAPI()
        app.include_router(sdcpp.router)
        self.client = TestClient(app)

    def patch(self, patcher) -> None:  # noqa: ANN001
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_program(self, program: Path, flag: str) -> subprocess.CompletedProcess[str]:
        code, text = self.answers[flag]
        return subprocess.CompletedProcess([str(program), flag], code, text if code == 0 else "", "" if code == 0 else text)

    def publish(self, *archives: dict[str, bytes], digest: str | None = None) -> None:
        """Make ``choose`` offer these archives on this computer."""
        built = []
        for index, files in enumerate(archives):
            data = zipped(files)
            self.net.files[f"part{index}.zip"] = data
            built.append(release.Archive(f"part{index}.zip", len(data), digest or hashlib.sha256(data).hexdigest()))
        build = release.Build("metal", "MTL", tuple(built))
        self.patch(mock.patch.object(release, "choose", lambda _host: (build, None)))

    def install(self) -> dict:
        self.assertEqual(self.client.post("/api/setup/sdcpp/install").status_code, 200)
        return self.wait()

    def wait(self) -> dict:
        deadline = time.time() + 20
        while time.time() < deadline:
            state = self.client.get("/api/setup/sdcpp").json()
            if not state["job"]["running"]:
                return state
            time.sleep(0.01)
        self.fail("the install did not end")

    def older_install(self, build: int = 1200) -> Path:
        """What an earlier version of the app installed."""
        folder = self.root / f"master-{build}-0000000-metal"
        folder.mkdir(parents=True)
        (folder / self.program).write_bytes(b"old")
        (folder / sdcpp._MARKER).write_text("made by the app", encoding="utf-8")
        (self.root / "install.json").write_text(json.dumps(
            {"folder": folder.name, "build": build, "release": folder.name[:-6], "kind": "metal"}), encoding="utf-8")
        return folder / self.program

    def half_made(self, maker: str) -> Path:
        """A folder that the copy of the app with this process id and start time was unpacking into."""
        folder = self.root / "master-1100-0000000-metal"
        folder.mkdir(parents=True)
        (folder / sdcpp._MAKING).write_text(maker, encoding="utf-8")
        (folder / sdcpp._MARKER).write_text("made by the app", encoding="utf-8")
        return folder

    def next_start(self):  # noqa: ANN202
        """The app was started again after the last install."""
        return mock.patch.object(sdcpp, "_STARTED", time.time() + 60)

    def assert_failed(self, state: dict, code: str) -> None:
        self.assertEqual((state["job"]["phase"], state["job"]["errorCode"]), ("error", code), state["job"])
        self.assertTrue(state["job"]["error"])


class InstallTests(InstallCase):
    def test_an_install_is_what_runs_afterwards(self) -> None:
        before = self.client.get("/api/setup/sdcpp").json()
        self.assertEqual((before["source"], before["installed"], before["canInstall"], before["removable"]), (None, False, True, False))
        size = len(self.net.files["part0.zip"])
        self.assertEqual((before["downloadBytes"], before["diskBytes"]), (size, release.DISK_FACTOR * size))
        state = self.install()
        self.assertEqual(state["job"]["phase"], "done", state["job"])
        self.assertEqual((state["source"], state["installedBuild"], state["updateAvailable"]), ("installed", release.BUILD, False))
        program = self.root / f"{release.RELEASE}-metal" / self.program
        self.assertEqual(sorted(p.name for p in program.parent.iterdir()),
                         sorted([self.program, "libstable-diffusion.dylib", "ggml.txt", "stable-diffusion.cpp.txt",
                                 sdcpp._MARKER]))
        if os.name != "nt":
            self.assertTrue(program.stat().st_mode & stat.S_IXUSR)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), sorted([program.parent.name, "install.json"]))
        for runtime in (sdcpp_image_runtime, sdcpp_video_runtime, sdcpp_upscale_runtime):
            self.assertEqual(runtime._resolve_sd_binary(), program)

    def test_the_answer_to_the_click_has_the_size_of_the_download(self) -> None:
        """The screens showed "0 B of 0 B" until the installer had chosen the build."""
        size = len(self.net.files["part0.zip"])
        with mock.patch.object(sdcpp.threading, "Thread"):  # it has not done anything yet
            job = self.client.post("/api/setup/sdcpp/install").json()["job"]
        self.assertEqual((job["phase"], job["bytesDone"], job["bytesTotal"]), ("downloading", 0, size))

    def test_the_cuda_runtime_lands_beside_the_program_even_from_a_folder(self) -> None:
        self.publish({self.program: b"new", "ggml-cuda.dll": b"1"}, {"cudart/cudart64_12.dll": b"2"})
        self.assertEqual(self.install()["job"]["phase"], "done")
        folder = release.resolve_program().parent
        self.assertTrue((folder / "cudart64_12.dll").is_file() and (folder / "ggml-cuda.dll").is_file())

    def test_a_wrong_digest_keeps_nothing(self) -> None:
        old = self.older_install()
        self.publish({self.program: b"tampered"}, digest="0" * 64)
        state = self.install()
        self.assert_failed(state, "checksum")
        self.assertEqual(release.resolve_program(), old)
        self.assertEqual([p.name for p in (self.root / "downloads").iterdir()], [sdcpp._MARKER])

    def test_a_finished_archive_left_on_the_disk_is_used_only_when_it_is_the_pinned_one(self) -> None:
        data = self.net.files["part0.zip"]
        archive = self.root / "downloads" / "part0.zip"
        archive.parent.mkdir(parents=True)
        archive.write_bytes(data)
        self.assertEqual(self.install()["job"]["phase"], "done")
        self.assertEqual(self.net.asked, [])
        self.client.delete("/api/setup/sdcpp")
        archive.parent.mkdir(parents=True)
        archive.write_bytes(data[:-1] + b"?")  # the same size
        self.assertEqual(self.install()["job"]["phase"], "done")
        self.assertEqual(self.net.asked, [("part0.zip", None)])

    def test_an_archive_changed_after_its_download_is_not_unpacked(self) -> None:
        old = self.older_install()
        real = sdcpp._fetch

        def fetch_then_change(build: release.Build, root: Path):  # noqa: ANN202
            fetched = real(build, root)
            (root / "downloads" / "part0.zip").write_bytes(zipped({self.program: b"another program"}))
            return fetched

        with mock.patch.object(sdcpp, "_fetch", fetch_then_change):
            self.assert_failed(self.install(), "checksum")
        self.assertEqual(release.resolve_program(), old)
        self.assertFalse((self.root / f"{release.RELEASE}-metal").exists())
        self.assertEqual(self.install()["job"]["phase"], "done")

    def test_a_path_that_leaves_the_folder_is_refused(self) -> None:
        old = self.older_install()
        for trick in ("../../evil.txt", "/evil.txt", "a/../../../evil.txt"):
            with self.subTest(trick=trick):
                self.publish({self.program: b"new", trick: b"evil"})
                self.assert_failed(self.install(), "archive")
                self.assertEqual(list(self.home.rglob("evil.txt")), [])
                self.assertFalse(Path("/evil.txt").exists())
                self.assertEqual(release.resolve_program(), old)

    def test_an_archive_without_the_program(self) -> None:
        self.publish({"readme.txt": b"hello"})
        self.assert_failed(self.install(), "archive")
        self.assertIsNone(release.resolve_program())

    def test_a_full_disk_is_said_before_anything_is_downloaded(self) -> None:
        with mock.patch.object(sdcpp.shutil, "disk_usage", return_value=mock.Mock(free=10)):
            self.assert_failed(self.install(), "disk")
        self.assertEqual(self.net.asked, [])
        # The Mac archive and what is in it together take 4.06 times the archive's size.
        with mock.patch.object(sdcpp.shutil, "disk_usage", return_value=mock.Mock(free=4 * len(self.net.files["part0.zip"]))):
            self.assert_failed(self.install(), "disk")

    def test_an_archive_that_is_there_already_needs_no_space_again(self) -> None:
        self.publish({self.program: b"new"}, {"cudart64_12.dll": b"2" * 500})
        first, second = (self.net.files[name] for name in ("part0.zip", "part1.zip"))
        downloads = self.root / "downloads"
        downloads.mkdir(parents=True)
        (downloads / "part1.zip").write_bytes(second)
        needed = release.DISK_FACTOR * (len(first) + len(second)) - len(second)
        for free, phase in ((needed - 1, "error"), (needed, "done")):
            with self.subTest(free=free), mock.patch.object(sdcpp.shutil, "disk_usage", return_value=mock.Mock(free=free)):
                self.assertEqual(self.install()["job"]["phase"], phase)

    def test_a_disk_that_fills_up_on_the_way(self) -> None:
        full = OSError(errno.ENOSPC, "No space left on device")
        self.net.on_block = mock.Mock(side_effect=full)
        self.assert_failed(self.install(), "disk")
        self.net.on_block = lambda: None
        with mock.patch.object(sdcpp, "safe_extract", side_effect=full):
            self.assert_failed(self.install(), "disk")

    def test_no_connection_and_try_again(self) -> None:
        old = self.older_install()
        self.net.error = URLError(OSError("nodename nor servname provided"))
        self.assert_failed(self.install(), "network")
        self.assertEqual(release.resolve_program(), old)
        self.net.error = None
        self.assertEqual(self.install()["job"]["phase"], "done")
        self.assertNotEqual(release.resolve_program(), old)

    def test_cancel_keeps_the_previous_one_and_the_next_install_carries_on(self) -> None:
        old = self.older_install()
        blocks = []

        def third_block_cancels() -> None:
            blocks.append(1)
            if len(blocks) == 3:
                self.assertTrue(self.client.post("/api/setup/sdcpp/cancel").json()["job"]["cancelling"])

        self.net.on_block = third_block_cancels
        state = self.install()
        self.assertEqual((state["job"]["phase"], state["job"]["errorCode"], state["removable"]), ("cancelled", None, True))
        self.assertEqual(release.resolve_program(), old)
        self.net.on_block = lambda: None
        self.assertEqual(self.install()["job"]["phase"], "done")
        self.assertEqual([wanted for _name, wanted in self.net.asked], [None, "bytes=128-"])

    def test_cancel_during_the_check_records_nothing(self) -> None:
        old = self.older_install()

        def cancel_then_answer(program: Path, flag: str):
            self.client.post("/api/setup/sdcpp/cancel")
            return self.run_program(program, flag)

        with mock.patch.object(sdcpp, "_run", cancel_then_answer):
            self.assertEqual(self.install()["job"]["phase"], "cancelled")
        self.assertEqual(release.resolve_program(), old)
        self.assertFalse((self.root / f"{release.RELEASE}-metal").exists())

    def test_a_second_install_at_once_joins_the_first(self) -> None:
        go = threading.Event()
        self.net.on_block = lambda: go.wait(10)
        first = self.client.post("/api/setup/sdcpp/install").json()
        second = self.client.post("/api/setup/sdcpp/install").json()
        self.assertTrue(first["job"]["running"] and second["job"]["running"])
        self.assertEqual(first["job"]["startedAt"], second["job"]["startedAt"])
        self.assertEqual(self.client.delete("/api/setup/sdcpp").status_code, 409)
        go.set()
        self.assertEqual(self.wait()["job"]["phase"], "done")
        self.assertEqual(len(self.net.asked), 1)

    def test_a_program_that_does_not_work_here_is_not_recorded(self) -> None:
        old = self.older_install()
        cases = [
            ("start", "--version", (-9, "")),
            ("start", "--version", (0, "stable-diffusion.cpp version unknown, commit 1234567")),
            ("visualCpp", "--version", (0xC0000135, "")),
            ("library", "--version", (127, "sd-cli: error while loading shared libraries: libfoo.so.1: cannot open")),
            ("noGpu", "--list-devices", (0, "CPU\tA processor\n")),
        ]
        for code, flag, answer in cases:
            with self.subTest(code=code, answer=answer):
                kept = dict(self.answers)
                self.answers[flag] = answer
                self.assert_failed(self.install(), code)
                self.answers = kept
                self.assertEqual(release.resolve_program(), old)
        self.answers["--list-devices"] = (0, f"{self.device}\n")  # its processor part could not be loaded
        for platform, code in (("win32", "visualCpp"), ("linux", "library")):
            with self.subTest(platform=platform), mock.patch.object(sdcpp.sys, "platform", platform):
                self.assert_failed(self.install(), code)

    @unittest.skipIf(os.name == "nt", "a shell script stands in for the program")
    def test_the_unpacked_program_is_really_started(self) -> None:
        script = f"#!/bin/sh\n[ \"$1\" = --version ] && echo 'commit {release.REF[:7]}' || printf 'MTL0\\tA card\\nCPU\\tA chip\\n'\n"
        self.publish({"sd-cli": script.encode()})
        with mock.patch.object(sdcpp, "_run", REAL_RUN):
            self.assertEqual(self.install()["job"]["phase"], "done")

    def test_a_computer_without_a_build_gets_the_reason_and_no_download(self) -> None:
        with mock.patch.object(release, "choose", lambda _host: (None, "macTooOld")):
            state = self.client.get("/api/setup/sdcpp").json()
            self.assertEqual((state["canInstall"], state["reasonCode"], state["downloadBytes"]), (False, "macTooOld", None))
            self.assertIn("macOS 26", state["reason"])
            self.assert_failed(self.install(), "unsupported")
        self.assertEqual(self.net.asked, [])

    def test_an_older_install_runs_until_it_is_updated(self) -> None:
        old = self.older_install()
        state = self.client.get("/api/setup/sdcpp").json()
        self.assertEqual((state["source"], state["installedBuild"], state["updateAvailable"]), ("installed", 1200, True))
        self.assertEqual(release.resolve_program(), old)
        self.assertFalse(self.install()["updateAvailable"])
        self.assertNotEqual(release.resolve_program(), old)

    def test_a_build_that_works_is_not_downloaded_again(self) -> None:
        """The button in a window that was drawn before another one installed it."""
        self.install()
        program, asked = release.resolve_program(), len(self.net.asked)
        state = self.install()
        self.assertEqual((state["job"]["phase"], state["source"], state["installed"]), ("done", "installed", True))
        self.assertEqual((release.resolve_program(), len(self.net.asked)), (program, asked))
        self.assertEqual([path.name for path in self.root.glob("master-*")], [program.parent.name])

    def test_a_broken_build_or_one_for_another_card_is_installed_anew(self) -> None:
        self.install()
        for name, spoil in (("no graphics card found", lambda: self.answers.update({"--list-devices": (0, "CPU\tA processor\n")})),
                            ("a library is gone", lambda: self.answers.update({"--version": (127, "error while loading shared libraries: libx.so: gone")}))):
            with self.subTest(name):
                before, asked, good = release.resolve_program(), len(self.net.asked), dict(self.answers)
                spoil()
                real = sdcpp._fetch

                def fetch_a_good_one(build: release.Build, root: Path) -> None:
                    self.answers.update(good)
                    real(build, root)

                with mock.patch.object(sdcpp, "_fetch", fetch_a_good_one):
                    self.assertEqual(self.install()["job"]["phase"], "done")
                self.assertNotEqual(release.resolve_program(), before)
                self.assertEqual(len(self.net.asked), asked + 1)
        other_card = release.Build("vulkan", "MTL", release.choose(None)[0].archives)
        with mock.patch.object(release, "choose", lambda _host: (other_card, None)):
            self.assertEqual(self.install()["job"]["phase"], "done")
        self.assertEqual(release.read_record()["kind"], "vulkan")

    def test_the_older_build_and_the_archives_go_once_nothing_is_being_made(self) -> None:
        first = self.older_install()
        IMAGE_PROGRESS.begin(run_label="a batch", total_steps=4)
        self.assertEqual(self.client.delete("/api/setup/sdcpp").status_code, 409)
        self.install()
        second = release.resolve_program()
        self.assertNotEqual(first, second)
        self.client.get("/api/setup/sdcpp")
        with self.next_start():
            self.client.get("/api/setup/sdcpp")
        self.assertTrue(first.is_file() and (self.root / "downloads" / "part0.zip").is_file())
        IMAGE_PROGRESS.finish()
        self.client.get("/api/setup/sdcpp")
        self.assertFalse((self.root / "downloads").exists())
        self.assertTrue(first.is_file())  # another copy of the app may be making pictures with it
        with self.next_start():
            self.client.get("/api/setup/sdcpp")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), sorted([second.parent.name, "install.json"]))
        self.assertEqual(release.resolve_program(), second)

    def test_a_status_read_leaves_an_unfinished_download_and_a_running_install_alone(self) -> None:
        old = self.older_install()
        gone = subprocess.Popen([sys.executable, "-c", ""])
        gone.wait()
        leftover = self.half_made(f"{gone.pid} {time.time():.0f}")  # an install that was killed
        go, parts = threading.Event(), []

        def stop_after_two() -> None:
            parts.append(1)
            if len(parts) == 2:
                self.client.get("/api/setup/sdcpp")
                self.assertTrue(leftover.is_dir())
                self.client.post("/api/setup/sdcpp/cancel")
                go.set()

        self.net.on_block = stop_after_two
        self.assertEqual(self.install()["job"]["phase"], "cancelled")
        self.assertTrue(go.is_set())
        self.client.get("/api/setup/sdcpp")
        self.assertTrue((self.root / "downloads" / "part0.zip.part").is_file() and old.is_file())
        self.assertFalse(leftover.exists())

    def test_the_folder_another_copy_of_the_app_is_making_is_left_alone(self) -> None:
        folder = self.half_made(sdcpp._process(os.getppid()))
        self.assertFalse(self.client.get("/api/setup/sdcpp").json()["removable"])
        self.install()
        with self.next_start():
            self.client.get("/api/setup/sdcpp")
        self.client.delete("/api/setup/sdcpp")
        self.assertEqual([path.name for path in self.root.iterdir()], [folder.name])
        (folder / sdcpp._MAKING).write_text(sdcpp._process(os.getpid()), encoding="utf-8")  # this copy, which is making nothing now
        self.client.get("/api/setup/sdcpp")
        self.assertFalse(folder.exists())

    def test_a_process_id_that_another_program_has_by_now_does_not_keep_a_folder(self) -> None:
        folder = self.half_made(sdcpp._process(os.getppid()))
        pid, started = (folder / sdcpp._MAKING).read_text(encoding="utf-8").split()
        (folder / sdcpp._MAKING).write_text(f"{pid} {float(started) - 3600}", encoding="utf-8")  # that copy ended long ago
        self.client.get("/api/setup/sdcpp")
        self.assertFalse(folder.exists())

    def test_a_folder_says_who_is_making_it_until_it_is_recorded(self) -> None:
        seen = []

        def look(program: Path, flag: str):  # noqa: ANN202
            seen.append((program.parent / sdcpp._MAKING).read_text(encoding="utf-8"))
            return self.run_program(program, flag)

        with mock.patch.object(sdcpp, "_run", look):
            self.install()
        self.assertEqual(set(seen), {sdcpp._process(os.getpid())})
        self.assertFalse((release.resolve_program().parent / sdcpp._MAKING).exists())

    @unittest.skipIf(os.name == "nt", "the archives with links are the Linux ones")
    def test_a_linked_library_arrives_as_a_link(self) -> None:
        """The Linux CUDA archive holds libcudart.so.12 as a link. Written out as a text file, the program did not start."""
        self.publish({self.program: b"new", "libcudart.so.12@": b"libcudart.so.12.8.90", "libcudart.so.12.8.90": b"library"})
        state = self.install()
        self.assertEqual(state["source"], "installed", state["job"])
        library = Path(state["path"]).parent / "libcudart.so.12"
        self.assertTrue(library.is_symlink())
        self.assertEqual(library.read_bytes(), b"library")

    def test_nothing_is_deleted_while_the_record_cannot_be_used(self) -> None:
        """An unreadable install.json is not "nothing installed": the build it names is one of the folders."""
        record = self.root / "install.json"

        def unreadable() -> None:
            if os.name == "nt" or os.geteuid() == 0:
                self.skipTest("this user reads every file")
            record.chmod(0)

        spoil = {
            "empty": lambda: record.write_text(""),
            "cut off": lambda: record.write_text(record.read_text()[:20]),
            "no text": lambda: record.write_bytes(b"\xff\xfe\x00"),
            "of another shape": lambda: record.write_text("[]"),
            "a program that is gone": lambda: (self.root / json.loads(record.read_text())["folder"] / self.program).unlink(),
            "no permission": unreadable,
        }
        for name, break_it in spoil.items():
            with self.subTest(name):
                self.older_install(1100)
                newer = self.older_install()
                break_it()
                before = sorted(self.root.rglob("*"))
                with self.next_start():
                    state = self.client.get("/api/setup/sdcpp").json()
                self.assertEqual(sorted(self.root.rglob("*")), before)
                self.assertEqual((state["source"], state["installed"], state["canInstall"], state["removable"]), (None, False, True, True))
                self.assertTrue(state["unusedBuild"])  # what Remove deletes is more than a download that was cut short
                state = self.install()
                self.assertEqual((state["source"], state["unusedBuild"]), ("installed", False))
                with self.next_start():
                    self.client.get("/api/setup/sdcpp")
                self.assertFalse(newer.parent.exists())
                self.client.delete("/api/setup/sdcpp")
                self.assertFalse(self.root.exists())

    def test_nothing_the_installer_did_not_make_is_deleted(self) -> None:
        """A person's ``git clone`` in ~/.chaosengine is called stable-diffusion.cpp, and may hold anything."""
        clone = self.home / ".chaosengine" / "stable-diffusion.cpp"
        files = [clone / "src" / "mine.cpp", clone / "build" / "bin" / "sd-cli", self.root / "notes.txt",
                 self.root / "models" / "mine.gguf", self.root / "downloads" / "mine.zip", self.root / "downloads" / "b" / "c"]
        for path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"mine")
        linked = self.root / "linked"
        if os.name != "nt":
            (clone / sdcpp._MARKER).write_text("not a folder of the installer: only linked to")
            linked.symlink_to(clone, target_is_directory=True)
        self.assertFalse(self.client.get("/api/setup/sdcpp").json()["removable"])
        self.install()
        self.install()
        self.assertTrue(self.client.get("/api/setup/sdcpp").json()["removable"])
        state = self.client.delete("/api/setup/sdcpp").json()
        self.assertEqual((state["installed"], state["removable"], state["source"]), (False, False, None))
        for path in files:
            self.assertEqual(path.read_bytes(), b"mine", path)
        left = {"notes.txt", "models", "downloads", *(["linked"] if os.name != "nt" else [])}
        self.assertEqual({p.name for p in self.root.iterdir()}, left)
        self.assertEqual({p.name for p in (self.root / "downloads").iterdir()}, {"mine.zip", "b"})

    def test_a_noted_name_that_leads_out_of_downloads_is_not_deleted(self) -> None:
        files = [self.root / "mine.zip", self.home / "mine.zip", self.root / "downloads" / "sub" / "mine.zip"]
        for path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"mine")
        noted = ["../mine.zip", str(self.home / "mine.zip"), "sub/mine.zip"]
        (self.root / "downloads" / sdcpp._MARKER).write_text("\n".join(noted), encoding="utf-8")
        self.assertFalse(self.client.get("/api/setup/sdcpp").json()["removable"])
        self.client.delete("/api/setup/sdcpp")
        self.assertEqual([path.read_bytes() for path in files], [b"mine"] * 3)

    def test_a_folder_that_could_not_be_deleted_is_deleted_later(self) -> None:
        self.install()
        real = Path.unlink

        def held(path: Path, missing_ok: bool = False) -> None:
            if path.name == self.program:
                raise PermissionError(13, "The file is in use", str(path))
            real(path, missing_ok=missing_ok)

        with mock.patch.object(Path, "unlink", held):
            self.assertEqual(self.client.delete("/api/setup/sdcpp").status_code, 409)
        self.assertFalse(self.client.get("/api/setup/sdcpp").json()["installed"])
        self.assertFalse(any(self.root.glob("master-*")))

    def test_an_archive_of_an_earlier_version_is_deleted_too(self) -> None:
        self.net.on_block = lambda: self.client.post("/api/setup/sdcpp/cancel") if len(self.net.asked) == 1 else None
        self.net.files["old.zip"] = b"x" * 500
        older = release.Build("metal", "MTL", (release.Archive("old.zip", 500, "0" * 64),))
        with mock.patch.object(release, "choose", lambda _host: (older, None)):
            self.assertEqual(self.install()["job"]["phase"], "cancelled")
        self.assertTrue((self.root / "downloads" / "old.zip.part").is_file())
        self.assertEqual(self.install()["job"]["phase"], "done")
        self.assertFalse((self.root / "downloads").exists())

    def test_remove_takes_only_what_was_installed(self) -> None:
        self.install()
        (self.root / f".install-{uuid.uuid4().hex}.tmp").write_text("{")  # a save of the record that was killed
        own = self.home / ".chaosengine" / "bin" / "sd"
        own.parent.mkdir()
        own.write_bytes(b"mine")
        with mock.patch.object(sdcpp_image_runtime, "_sd_version", return_value=(0, None)):
            state = self.client.delete("/api/setup/sdcpp").json()
        self.assertEqual((state["installed"], state["removable"], state["source"]), (False, False, "own"))
        self.assertFalse(self.root.exists())
        self.assertTrue(own.is_file())


REAL_RUN = sdcpp._run


class WhichProgramRunsTests(InstallCase):
    def own(self) -> Path:
        path = self.home / ".chaosengine" / "bin" / "sd"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"mine")
        return path

    def number(self, value: int | None, code: int = 0):  # noqa: ANN202
        """What the own build answers to ``--version``; an installed one starts and does not say."""
        return mock.patch.object(sdcpp_image_runtime, "_sd_version", lambda sd: (code, value) if sd.name == "sd" else (0, None))

    def test_order(self) -> None:
        self.assertIsNone(release.resolve())
        installed = self.older_install(1250)
        self.assertEqual(release.resolve(), ("installed", installed))
        own = self.own()
        with self.number(1243):
            self.assertEqual(release.resolve(), ("own", own))
        with self.number(None):  # it does not say: it is let through, as before
            self.assertEqual(release.resolve(), ("own", own))
        named = self.home / "sd-elsewhere"
        named.write_bytes(b"x")
        with mock.patch.dict(os.environ, {"CHAOSENGINE_SDCPP_BIN": str(named)}):
            self.assertEqual(release.resolve(), ("bundled", named))

    def test_an_outdated_own_build_gives_way_to_a_newer_install_only(self) -> None:
        oldest_needed = max(sdcpp_image_runtime._MIN_SD_BUILDS.values())
        own = self.own()
        with self.number(oldest_needed - 14):
            self.assertEqual(release.resolve(), ("own", own))  # nothing else is there
            self.assertEqual(self.client.get("/api/setup/sdcpp").json()["ownBuildOutdated"], oldest_needed - 14)
            older = self.older_install(oldest_needed - 20)
            self.assertEqual(release.resolve(), ("own", own))
            self.install()
            self.assertEqual(release.resolve()[0], "installed")
            self.assertNotEqual(release.resolve_program(), older)
            # Run from source, the desktop shell names the own build in the variable.
            with mock.patch.dict(os.environ, {"CHAOSENGINE_SDCPP_BIN": str(own)}):
                self.assertEqual(release.resolve()[0], "installed")

    def test_an_own_build_that_cannot_run_gives_way_and_the_card_offers_the_install(self) -> None:
        own = self.own()
        # Killed at its start, a library is missing (Linux, Windows), not executable.
        for code in (-6, 127, 0xC0000135, 126):
            with self.subTest(code=code), self.number(None, code):
                self.assertIsNone(release.resolve())
                state = self.client.get("/api/setup/sdcpp").json()
                self.assertEqual((state["source"], state["brokenOwnBuild"], state["ownBuildOutdated"]), (None, str(own), None))
        installed = self.older_install()
        with self.number(None, 127):
            self.assertEqual(release.resolve(), ("installed", installed))
            with mock.patch.dict(os.environ, {"CHAOSENGINE_SDCPP_BIN": str(own)}):  # named by the desktop shell
                self.assertEqual(release.resolve(), ("installed", installed))
        for code in (0, 1):  # 1: an old build that does not know --version
            with self.subTest(code=code), self.number(None, code):
                self.assertEqual(release.resolve(), ("own", own))
                self.assertIsNone(self.client.get("/api/setup/sdcpp").json()["brokenOwnBuild"])

    def test_requests_that_come_together_start_the_own_build_once(self) -> None:
        self.own()
        starts, together = [], threading.Barrier(6)

        def start(program: Path, flag: str, _timeout: float) -> subprocess.CompletedProcess[str]:
            starts.append(flag)
            time.sleep(0.2)
            return subprocess.CompletedProcess([str(program), flag], 0, "version master-1250-abcdef0", "")

        def ask() -> None:
            together.wait()
            found.append(release.resolve())

        found: list = []
        threads = [threading.Thread(target=ask) for _ in range(6)]
        with mock.patch.object(release, "run_program", start):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual((starts, [source for source, _path in found]), (["--version"], ["own"] * 6))

    def test_an_own_build_that_does_not_answer_is_not_refused_and_asked_again_later(self) -> None:
        """A busy computer can take longer than the 20 s: that is no reason to say there is no engine."""
        own = self.own()
        asked: list[Path] = []

        def start(program: Path, *_args: object) -> subprocess.CompletedProcess[str]:
            asked.append(program)
            if program == own:
                raise subprocess.TimeoutExpired("sd", 20)
            return subprocess.CompletedProcess([], 0, "", "")

        with mock.patch.object(release, "run_program", start):
            self.assertEqual(release.resolve(), ("own", own))
            self.assertIsNone(self.client.get("/api/setup/sdcpp").json()["brokenOwnBuild"])
            installed = self.older_install()
            self.assertEqual(release.resolve(), ("installed", installed))  # one that is known to run goes first
            self.assertEqual(asked, [own, installed])
        done = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(release, "run_program", return_value=done), \
             mock.patch.object(sdcpp_image_runtime.time, "monotonic", return_value=time.monotonic() + 3600):
            self.assertEqual(release.resolve()[0], "own")  # the computer was only busy

    def test_windows_opens_no_dialog_about_a_missing_library(self) -> None:
        kernel32 = mock.Mock()
        kernel32.GetErrorMode.return_value = 0x8002
        done = subprocess.CompletedProcess([], 0xC0000135, "", "")
        with mock.patch.object(release.sys, "platform", "win32"), \
             mock.patch.object(release.ctypes, "windll", mock.Mock(kernel32=kernel32), create=True), \
             mock.patch.object(release.subprocess, "run", side_effect=lambda *_a, **_k: order.append("start") or done):
            order: list[str] = []
            kernel32.SetErrorMode.side_effect = lambda mode: order.append(hex(mode))
            self.assertFalse(sdcpp_image_runtime.sd_starts(self.own()))
            self.assertEqual(REAL_RUN(self.own(), "--version").returncode, 0xC0000135)
        self.assertEqual(order, ["0x8003", "start"] * 2)

    @unittest.skipIf(os.name == "nt", "shell scripts stand in for the program")
    def test_the_own_build_is_started_once(self) -> None:
        own = self.own()
        count = self.home / "starts"
        for script, runs in ((f"#!/bin/sh\necho x >> '{count}'\nexit 127\n", False), (f"#!/bin/sh\necho x >> '{count}'\n", True)):
            count.write_text("")
            own.write_text(script)
            own.chmod(0o755)
            os.utime(own, (1_700_000_000 + runs, 1_700_000_000 + runs))
            for _ in range(3):
                self.assertEqual(release.resolve() is not None, runs)
            self.assertEqual(count.read_text(), "x\n")
        with mock.patch.object(release, "run_program", REAL_START):
            own.chmod(0o644)  # nothing else changed
            self.assertIsNone(release.resolve())
            own.chmod(0o755)
            self.assertEqual(release.resolve(), ("own", own))  # made executable: seen without a restart

    @unittest.skipIf(os.name == "nt", "Windows has no permission to run a file")
    def test_a_build_without_permission_to_run_is_not_an_installed_engine(self) -> None:
        """Wherever it is: the one a variable names, the own one, or the one this button installed."""
        named = self.home / "sd-elsewhere"
        for path in (named, self.own(), self.older_install()):
            path.write_text("#!/bin/sh\n")
            path.chmod(0o755)
        own = release.own_build()
        with mock.patch.object(release, "run_program", REAL_START), mock.patch.dict(os.environ, {"CHAOSENGINE_SDCPP_BIN": str(named)}):
            self.assertEqual(release.resolve(), ("bundled", named))
            named.chmod(0o644)
            self.assertEqual(release.resolve(), ("own", own))
            self.assertEqual(self.client.get("/api/setup/sdcpp").json()["brokenOwnBuild"], str(named))
            own.chmod(0o644)
            source, program = release.resolve()
            self.assertEqual((source, program.parent.parent), ("installed", self.root))
            self.assertIn("does not start", sdcpp_image_runtime.missing_binary_message())
            program.chmod(0o644)
            self.assertIsNone(release.resolve())
            state = self.client.get("/api/setup/sdcpp").json()
            self.assertEqual((state["source"], state["installed"], state["unusedBuild"], state["removable"], state["canInstall"]),
                             (None, False, True, True, True))
        # The button repairs it: the new one goes beside the broken one, which is deleted later.
        for path in (named, own):
            path.unlink()
        state = self.install()
        self.assertEqual((state["source"], state["unusedBuild"]), ("installed", False))
        self.assertNotEqual(release.resolve_program(), program)

    def test_a_record_that_points_elsewhere_or_at_nothing_counts_as_not_installed(self) -> None:
        self.older_install()
        record = self.root / "install.json"
        data = json.loads(record.read_text())
        (self.home / self.program).write_bytes(b"x")
        for folder in ("../..", "gone", "", 7):
            record.write_text(json.dumps({**data, "folder": folder}))
            self.assertIsNone(release.resolve(), folder)
        record.write_text("not json")
        self.assertIsNone(release.resolve())


if __name__ == "__main__":
    unittest.main()
