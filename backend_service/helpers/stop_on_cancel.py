"""Stops an engine's program when the user cancels, also while it prints nothing.

The engines that run one program per job (sd.cpp, mlx-video, ltx-2-mlx, mflux) read its output line by line, and a
line may be minutes away: loading, decoding, or a program that hangs. ``stop_on_cancel`` watches the cancel flag
beside that read, for as long as the program runs.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import psutil

CHECK_EVERY_S = 0.25
# A program that has not ended this long after the first signal is killed.
KILL_AFTER_S = 5.0


@contextmanager
def stop_on_cancel(proc: subprocess.Popen[str], is_cancelled: Callable[[], bool]) -> Iterator[None]:
    """Read ``proc``'s output and wait for it inside this block; a cancel ends it, and what it started.

    The read and the wait then return as for any program that ended, so ask ``cancelled_without_result`` after the block.
    """
    finished = threading.Event()

    def watch() -> None:
        while not is_cancelled():
            if finished.wait(CHECK_EVERY_S):
                return
        _stop(proc)

    watcher = threading.Thread(target=watch, name="stop-on-cancel", daemon=True)
    watcher.start()
    try:
        yield
    finally:
        finished.set()
        watcher.join()


def cancelled_without_result(is_cancelled: Callable[[], bool], returncode: int, output: Path) -> bool:
    """Whether the run counts as cancelled. A program that had saved its file and ended well when Cancel came is not:
    the minutes it took are spent, so its result is kept."""
    return is_cancelled() and (returncode != 0 or not output.exists())


def _stop(proc: subprocess.Popen[str]) -> None:
    # A child (ffmpeg, a launcher's real interpreter) would keep the output pipe open, and the reader waiting.
    children = _children(proc)
    deadline = time.monotonic() + KILL_AFTER_S
    proc.terminate()
    for child in children:
        with suppress(psutil.Error):
            child.terminate()
    try:
        proc.wait(timeout=KILL_AFTER_S)
    except subprocess.TimeoutExpired:
        proc.kill()
    _, alive = psutil.wait_procs(children, timeout=max(0.0, deadline - time.monotonic()))
    for child in alive:
        with suppress(psutil.Error):
            child.kill()


def _children(proc: subprocess.Popen[str]) -> list[psutil.Process]:
    if proc.poll() is not None:
        return []  # gone, and its pid may be another program's by now
    try:
        return psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        return []
