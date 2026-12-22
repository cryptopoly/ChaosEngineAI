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

# Each writes its pids to argv[1], prints one line and then stays silent.
SILENT = """
import os, sys, time
open(sys.argv[1], "w").write(str(os.getpid()))
print("loading", flush=True)
time.sleep(60)
"""
IGNORES_SIGTERM = """
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w").write(str(os.getpid()))
print("loading", flush=True)
time.sleep(60)
"""
# The child inherits stdout, so the pipe stays open after its parent is gone.
WITH_A_CHILD = """
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(f"{os.getpid()} {child.pid}")
print("loading", flush=True)
time.sleep(60)
"""
CLOSES_ITS_OUTPUT = """
import os, sys, time
open(sys.argv[1], "w").write(str(os.getpid()))
print("saving", flush=True)
os.close(1); os.close(2)
time.sleep(60)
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
            deadline = time.monotonic() + 20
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
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not all(map(_gone, pids)):
                time.sleep(0.02)
            left = [pid for pid in pids if not _gone(pid)]
            for pid in left:
                psutil.Process(pid).kill()
        self.assertEqual(left, [], "the engine left a process running")
        self.assertEqual(_watchers(), [])
        return ended_at - cancelled_at[0]

    def test_a_silent_program_stops_within_about_a_second(self) -> None:
        for name, progress, run in ENGINES:
            with self.subTest(name):
                self.assertLess(self._cancel_run(progress, run, SILENT), 1.5)

    @unittest.skipIf(os.name == "nt", "Windows ends a program at once; there is no signal to ignore")
    def test_a_program_that_ignores_the_first_signal_is_killed(self) -> None:
        with mock.patch("backend_service.helpers.stop_on_cancel.KILL_AFTER_S", 0.5):
            for name, progress, run in ENGINES:
                with self.subTest(name):
                    self.assertLess(self._cancel_run(progress, run, IGNORES_SIGTERM), 2.5)

    def test_what_the_program_started_stops_too(self) -> None:
        for name, progress, run in ENGINES:
            with self.subTest(name):
                self.assertLess(self._cancel_run(progress, run, WITH_A_CHILD), 1.5)

    def test_a_program_that_closed_its_output_but_hangs_stops(self) -> None:
        for name, progress, run in ENGINES:
            with self.subTest(name):
                self.assertLess(self._cancel_run(progress, run, CLOSES_ITS_OUTPUT), 1.5)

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
