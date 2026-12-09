"""System-package installs (llama.cpp through Homebrew, the llama-server-turbo build, LongLive) as background jobs.

These installers run for minutes (the turbo build clones about 200 MB and compiles llama.cpp with CUDA), so the
install runs in a daemon thread that reads the child's output line by line (stdout and stderr merged) into a job the
UI polls: the install terminal shows the lines as they come, the elapsed time and the current step (the newest
``==>`` line the build scripts print). There is no time limit, so a slow but healthy build is never cut off; a
Cancel stops the child's whole process group. One job per package; a second start while one runs returns it.

``POST /api/setup/install-system-package`` (the older synchronous call) runs the same job and waits for it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from backend_service.helpers.homebrew_path import with_homebrew_path

# The terminal keeps the newest lines; a CUDA compile prints thousands.
MAX_LINES = 4000


@dataclass
class SystemInstallJob:
    package: str
    command: list[str]
    status: str = "running"  # running | success | failed | cancelled
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=MAX_LINES))
    dropped: int = 0
    step: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    returncode: int | None = None
    cancel_requested: bool = False
    process: subprocess.Popen[str] | None = None
    thread: threading.Thread | None = None
    done: threading.Event = field(default_factory=threading.Event)

    def add_line(self, line: str) -> None:
        line = line.rstrip("\r\n")
        if len(self.lines) == self.lines.maxlen:
            self.dropped += 1
        self.lines.append(line)
        stripped = line.strip()
        if stripped.startswith("==>"):
            self.step = stripped[3:].strip() or self.step

    def output(self) -> str:
        head = [f"[{self.dropped} earlier lines not kept]"] if self.dropped else []
        return "\n".join([*head, *self.lines]).strip()

    def to_dict(self) -> dict[str, Any]:
        end = self.finished_at if self.finished_at is not None else time.time()
        return {
            "package": self.package,
            "command": list(self.command),
            "status": self.status,
            "ok": self.status == "success",
            "done": self.status != "running",
            "step": self.step,
            "output": self.output(),
            "lineCount": len(self.lines) + self.dropped,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "elapsedSeconds": round(max(0.0, end - self.started_at), 1),
            "returncode": self.returncode,
        }


_JOBS: dict[str, SystemInstallJob] = {}
_LOCK = threading.Lock()


def _missing_program_message(program: str) -> str:
    # The Homebrew hint only fits a ``brew`` command: Windows LongLive installs used to get a macOS error.
    if program == "brew":
        return f"'{program}' is not installed. Install Homebrew first: https://brew.sh"
    return f"'{program}' is not available on PATH. Check that the backend runtime was staged correctly and retry."


def _child_env() -> dict[str, str]:
    # A Finder-opened Mac app has no Homebrew on PATH: ``brew`` and the turbo builder's cmake (D0156).
    env = with_homebrew_path()
    env["PYTHONUNBUFFERED"] = "1"  # LongLive's installer is Python: print lines as they happen
    return env


def _run(job: SystemInstallJob, on_finish: Callable[[SystemInstallJob], None] | None) -> None:
    try:
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": _child_env(),
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            # Its own process group, so Cancel also stops git, cmake and the compilers it started.
            popen_kwargs["start_new_session"] = True
        try:
            process = subprocess.Popen(job.command, **popen_kwargs)
        except FileNotFoundError:
            job.add_line(_missing_program_message(job.command[0]))
            job.status = "failed"
            return
        except OSError as exc:
            job.add_line(str(exc))
            job.status = "failed"
            return
        job.process = process
        if process.stdout is not None:
            for line in process.stdout:
                job.add_line(line)
        job.returncode = process.wait()
        if job.cancel_requested:
            job.status = "cancelled"
            job.add_line("Cancelled.")
        else:
            job.status = "success" if job.returncode == 0 else "failed"
            if job.returncode != 0:
                job.add_line(f"Exited with code {job.returncode}.")
    except Exception as exc:  # a reader failure must still finish the job
        job.add_line(f"Install stopped: {exc}")
        job.status = "failed"
    finally:
        job.process = None
        job.finished_at = time.time()
        if on_finish is not None:
            try:
                on_finish(job)
            except Exception:
                pass
        job.done.set()


def start_job(
    package: str,
    command: list[str],
    on_finish: Callable[[SystemInstallJob], None] | None = None,
) -> SystemInstallJob:
    """Start ``command`` for ``package``, or return the job already running for it."""
    with _LOCK:
        current = _JOBS.get(package)
        if current is not None and current.status == "running":
            return current
        job = SystemInstallJob(package=package, command=list(command))
        _JOBS[package] = job
        job.thread = threading.Thread(target=_run, args=(job, on_finish), name=f"system-install-{package}", daemon=True)
        job.thread.start()
        return job


def running_pids() -> set[int]:
    """Process ids of the installs running now (kept out of the backend's orphan pruning)."""
    with _LOCK:
        jobs = list(_JOBS.values())
    return {job.process.pid for job in jobs if job.process is not None and job.status == "running"}


def get_job(package: str) -> SystemInstallJob | None:
    with _LOCK:
        return _JOBS.get(package)


def cancel_job(package: str) -> SystemInstallJob | None:
    """Stop a running install (its whole process group). Returns the job, or None when there is none."""
    job = get_job(package)
    if job is None or job.status != "running":
        return job
    job.cancel_requested = True
    process = job.process
    if process is not None and process.poll() is None:
        try:
            if sys.platform == "win32":
                process.terminate()
            else:
                os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    return job


def reset_jobs() -> None:
    """Tests: forget finished jobs."""
    with _LOCK:
        _JOBS.clear()
