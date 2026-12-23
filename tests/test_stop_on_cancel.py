"""Cancel stops an engine's program also while it prints nothing (BC-09), in every engine that runs one per job."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import psutil

from backend_service.image_runtime.mflux_engine import MfluxImageEngine
from backend_service.image_runtime.types import ImageGenerationConfig
from backend_service.ltx2_mlx_runtime import Ltx2MlxVideoEngine
from backend_service.mlx_video_runtime import MlxVideoEngine
from backend_service.progress import IMAGE_PROGRESS, VIDEO_PROGRESS, GenerationCancelled
from backend_service.sdcpp_image_runtime import SdCppImageEngine
from backend_service.sdcpp_video_runtime import SdCppVideoEngine

# (name, progress tracker, run(argv, output path))
ENGINES = [
    ("sd.cpp image", IMAGE_PROGRESS,
     lambda argv, out: SdCppImageEngine()._run_subprocess(args=argv, config=None, output_path=out)),
    ("sd.cpp video", VIDEO_PROGRESS,
     lambda argv, out: SdCppVideoEngine()._run_subprocess(args=argv, config=None, output_path=out)),
    ("mlx-video", VIDEO_PROGRESS, lambda argv, out: MlxVideoEngine()._launch(argv, out.parent, None)),
    ("ltx-2-mlx", VIDEO_PROGRESS, lambda argv, out: Ltx2MlxVideoEngine()._run(argv, out)),
    ("mflux", IMAGE_PROGRESS, lambda argv, out: MfluxImageEngine()._run(argv, out)),
]

# How long a cancel may take here. Not a promise of speed (it takes about a second): a busy computer may need far more,
# and it is still well inside the time the programs below would sleep, so only a cancel can have ended them.
LIMIT_S = 30

# Each writes its pids to argv[1], prints one line and then stays silent.
SILENT = """
import os, sys, time
open(sys.argv[1], "w").write(str(os.getpid()))
print("loading", flush=True)
time.sleep(120)
"""
IGNORES_SIGTERM = """
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w").write(str(os.getpid()))
print("loading", flush=True)
time.sleep(120)
"""
# The child inherits stdout, so the pipe stays open after its parent is gone.
WITH_A_CHILD = """
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
open(sys.argv[1], "w").write(f"{os.getpid()} {child.pid}")
print("loading", flush=True)
time.sleep(120)
"""
CLOSES_ITS_OUTPUT = """
import os, sys, time
open(sys.argv[1], "w").write(str(os.getpid()))
print("saving", flush=True)
os.close(1); os.close(2)
time.sleep(120)
"""
# Writes its file (argv[1], unless that is empty), notes its start in argv[2], and ends well once argv[3] appears.
FINISHES_WHILE_CANCELLED = """
import os, sys, time
open(sys.argv[2], "a").write("started\\n")
if sys.argv[1]:
    open(sys.argv[1], "wb").write(b"the result")
print("saved", flush=True)
open(sys.argv[3] + ".ready", "w").close()
while not os.path.exists(sys.argv[3]):
    time.sleep(0.01)
"""


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def _watchers() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == "stop-on-cancel"]


class StopOnCancelTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _cancel_run(self, progress, run, script: str) -> float:
        """Cancel ``script`` once it has gone silent; the seconds until the engine gave up."""
        pids_file = self.tmp / "pids"
        pids_file.unlink(missing_ok=True)
        cancelled_at: list[float] = []

        def cancel_when_silent() -> None:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and not (pids_file.exists() and pids_file.read_text()):
                time.sleep(0.02)
            time.sleep(0.4)
            cancelled_at.append(time.monotonic())
            progress.request_cancel()

        canceller = threading.Thread(target=cancel_when_silent)
        progress.begin(total_steps=4)
        try:
            canceller.start()
            with self.assertRaises(GenerationCancelled):
                run([sys.executable, "-c", script, str(pids_file)], self.tmp / "out.bin")
            ended_at = time.monotonic()
        finally:
            canceller.join()
            progress.finish()
            pids = [int(pid) for pid in pids_file.read_text().split()]
            deadline = time.monotonic() + LIMIT_S
            while time.monotonic() < deadline and not all(map(_gone, pids)):
                time.sleep(0.02)
            left = [pid for pid in pids if not _gone(pid)]
            for pid in left:
                psutil.Process(pid).kill()
        self.assertEqual(left, [], "the engine left a process running")
        self.assertEqual(_watchers(), [])
        return ended_at - cancelled_at[0]

    def test_a_silent_program_stops(self) -> None:
        for name, progress, run in ENGINES:
            with self.subTest(name):
                self.assertLess(self._cancel_run(progress, run, SILENT), LIMIT_S)

    @unittest.skipIf(os.name == "nt", "Windows ends a program at once; there is no signal to ignore")
    def test_a_program_that_ignores_the_first_signal_is_killed(self) -> None:
        with mock.patch("backend_service.helpers.stop_on_cancel.KILL_AFTER_S", 0.5):
            for name, progress, run in ENGINES:
                with self.subTest(name):
                    self.assertLess(self._cancel_run(progress, run, IGNORES_SIGTERM), LIMIT_S)

    def test_what_the_program_started_stops_too(self) -> None:
        for name, progress, run in ENGINES:
            with self.subTest(name):
                self.assertLess(self._cancel_run(progress, run, WITH_A_CHILD), LIMIT_S)

    def test_a_program_that_closed_its_output_but_hangs_stops(self) -> None:
        for name, progress, run in ENGINES:
            with self.subTest(name):
                self.assertLess(self._cancel_run(progress, run, CLOSES_ITS_OUTPUT), LIMIT_S)

    def _cancelled_as_it_ends(self, progress, run, *, writes: bool = True):
        """``run(argv, output)`` with a program that has written its file and exits 0, Cancel pressed in between."""
        out, starts, go = self.tmp / "out.mp4", self.tmp / "starts", self.tmp / "go"
        for file in (out, starts, go, Path(f"{go}.ready")):
            file.unlink(missing_ok=True)

        def cancel_once_saved() -> None:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and not Path(f"{go}.ready").exists():
                time.sleep(0.01)
            progress.request_cancel()
            go.touch()

        canceller = threading.Thread(target=cancel_once_saved)
        # The cancel is seen too late to end the program: it ends by itself.
        with mock.patch("backend_service.helpers.stop_on_cancel.stop_process"):
            canceller.start()
            try:
                return run([sys.executable, "-c", FINISHES_WHILE_CANCELLED, str(out) if writes else "", str(starts), str(go)], out)
            finally:
                canceller.join()

    def test_a_result_that_was_already_saved_is_kept(self) -> None:
        for name, progress, run in ENGINES:
            with self.subTest(name):
                progress.begin(total_steps=1)
                try:
                    self._cancelled_as_it_ends(progress, run)
                finally:
                    progress.finish()
                self.assertEqual((self.tmp / "out.mp4").read_bytes(), b"the result")

    def test_a_cancelled_program_that_ends_well_without_a_file_is_cancelled(self) -> None:
        for name, progress, run in ENGINES:
            with self.subTest(name):
                progress.begin(total_steps=1)
                try:
                    with self.assertRaises(GenerationCancelled):
                        self._cancelled_as_it_ends(progress, run, writes=False)
                finally:
                    progress.finish()

    def test_a_batch_cancelled_after_its_first_picture_keeps_that_one_and_starts_no_other(self) -> None:
        config = ImageGenerationConfig(
            modelId="m", modelName="Model", repo="black-forest-labs/FLUX.1-dev", prompt="p", negativePrompt="",
            width=64, height=64, steps=1, guidance=1.0, batchSize=3, seed=7, ggufRepo="repo", ggufFile="m.gguf",
        )

        def sdcpp(argv, out):
            engine = SdCppImageEngine()
            with mock.patch.object(engine, "_resolve_gguf_path", return_value="m.gguf"), \
                    mock.patch.object(engine, "_resolve_aux_paths", return_value={}), \
                    mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=Path("sd")), \
                    mock.patch("backend_service.sdcpp_image_runtime.outdated_binary_message", return_value=None), \
                    mock.patch.object(engine, "_build_cli_args", side_effect=lambda **k: [*argv[:3], str(k["output_path"]), *argv[4:]]):
                return engine.generate(config)

        def mflux(argv, out):
            engine = MfluxImageEngine()
            with mock.patch.object(engine, "probe", return_value={"available": True, "version": "0.25.0"}), \
                    mock.patch("backend_service.image_runtime.mflux_engine.warm_worker_wanted", return_value=False), \
                    mock.patch.object(engine, "_build_command", side_effect=lambda *a, **k: [*argv[:3], str(k["output_path"]), *argv[4:]]):
                return engine.generate(config)

        for name, generate in (("sd.cpp", sdcpp), ("mflux", mflux)):
            with self.subTest(name):
                images = self._cancelled_as_it_ends(IMAGE_PROGRESS, generate)
                self.assertEqual([(image.seed, image.bytes) for image in images], [(7, b"the result")])
                self.assertEqual((self.tmp / "starts").read_text().splitlines(), ["started"])

    def test_sdcpp_keeps_the_first_picture_and_one_that_was_saved_whole_when_cancel_stops_the_second(self) -> None:
        png = b"\x89PNG\r\n\x1a\n" + b"pixels" + b"\x00\x00\x00\x00IEND\xaeB`\x82"
        # Saves the first picture and ends; saves argv[3] as the second one and hangs while it closes.
        script = """
import os, sys, time
first = not os.path.exists(sys.argv[2])
open(sys.argv[2], "a").write("started\\n")
open(sys.argv[1], "wb").write(bytes.fromhex(sys.argv[4] if first else sys.argv[3]))
if not first:
    open(sys.argv[2] + ".second", "w").close()
    time.sleep(60)
"""
        config = ImageGenerationConfig(
            modelId="m", modelName="Model", repo="black-forest-labs/FLUX.1-dev", prompt="p", negativePrompt="",
            width=64, height=64, steps=1, guidance=1.0, batchSize=3, seed=7, ggufRepo="repo", ggufFile="m.gguf",
        )
        for second, seeds in ((png, [7, 8]), (png[:-1], [7])):
            starts = self.tmp / f"starts-{len(second)}"

            def cancel_in_the_second() -> None:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline and not Path(f"{starts}.second").exists():
                    time.sleep(0.01)
                IMAGE_PROGRESS.request_cancel()

            engine = SdCppImageEngine()
            canceller = threading.Thread(target=cancel_in_the_second)
            with self.subTest(size=len(second)), \
                    mock.patch.object(engine, "_resolve_gguf_path", return_value="m.gguf"), \
                    mock.patch.object(engine, "_resolve_aux_paths", return_value={}), \
                    mock.patch("backend_service.sdcpp_image_runtime._resolve_sd_binary", return_value=Path("sd")), \
                    mock.patch("backend_service.sdcpp_image_runtime.outdated_binary_message", return_value=None), \
                    mock.patch.object(engine, "_build_cli_args", side_effect=lambda **k: [
                        sys.executable, "-c", script, str(k["output_path"]), str(starts), second.hex(), png.hex()]):
                canceller.start()
                try:
                    images = engine.generate(config)
                finally:
                    canceller.join()
                self.assertEqual([image.seed for image in images], seeds)

    def test_a_run_that_is_not_cancelled_leaves_no_thread(self) -> None:
        script = "import sys; print('step 1/1'); open(sys.argv[1], 'wb').write(b'x')"
        for name, progress, run in ENGINES:
            with self.subTest(name):
                out = self.tmp / "out.bin"
                progress.begin(total_steps=1)
                try:
                    run([sys.executable, "-c", script, str(out)], out)
                finally:
                    progress.finish()
                self.assertEqual(_watchers(), [])


if __name__ == "__main__":
    unittest.main()
