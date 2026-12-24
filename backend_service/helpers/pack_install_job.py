"""A pack install as a background job: its state, the commands it runs and its cancel.

The voice, music, sounds and ACE Music packs each build an environment of their own with a few commands. Their modules
keep what is their own (the phases, the steps, the marker, the checks); what is the same for all stands here. A start
runs the steps in a thread and answers at once, the status is polled, and a start while the job runs answers with the
running state: ``idle -> <the pack's phases> -> done | error | cancelled``.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, ClassVar

import psutil

from backend_service.helpers.stop_on_cancel import KILL_AFTER_S, children_of, stop_process

_ENDED = ("idle", "done", "error", "cancelled")
# In the environment of every command of a job, with the job's own mark, and so of all that a command starts.
_MARK = "CHAOSENGINE_INSTALL_JOB"

# What a person can do something about: the code (the page has the sentence in its own language) and the sentence.
CAUSES = {
    "offline": "No connection to the download server. Check the network and try again.",
    "disk-full": "The disk is full. Free some space and try again.",
    "no-version": "A package that this needs has no version for this computer.",
}
# The signs of each, lower case, as pip, the Hugging Face client and the systems say them in their last lines.
_NO_ROOM = ("no space left on device", "[errno 28]", "[winerror 112]", "not enough space on the disk", "disk quota exceeded")
_OFFLINE = (
    "after connection broken by", "max retries exceeded", "failed to establish a new connection", "getaddrinfo failed",
    "nodename nor servname provided", "name or service not known", "temporary failure in name resolution",
    "network is unreachable", "connection refused", "connection reset", "[winerror 10060]", "[winerror 10061]",
    "check your connection", "read timed out",
)
_NO_VERSION = ("no matching distribution found", "could not find a version that satisfies")
_VERSIONS_LISTED = re.compile(r"\(from versions: (?!none)")
_LAST_LINES = 25  # pip's five retries for one package, their end and a notice about pip itself


def known_cause(output: str) -> str | None:
    """The key in ``CAUSES`` for why a step failed, from its last lines; None for all else."""
    said = "\n".join(output.splitlines()[-_LAST_LINES:]).lower()
    if any(sign in said for sign in _NO_ROOM):
        return "disk-full"
    if _VERSIONS_LISTED.search(said):  # the server answered
        return "no-version"
    if any(sign in said for sign in _OFFLINE):  # before the next: without a server pip also finds no version
        return "offline"
    return "no-version" if any(sign in said for sign in _NO_VERSION) else None


class StepFailed(RuntimeError):
    """A command of an install that ended with an error; ``output`` is what it printed."""

    def __init__(self, message: str, output: str) -> None:
        super().__init__(message)
        self.output = output


@dataclass
class PackInstallJob:
    """The install of one pack that runs or ran last. Each pack has a subclass with its own phases."""

    PHASES: ClassVar[dict[str, str]]  # name -> what the user reads

    phase: str = "idle"
    message: str = ""
    error: str | None = None
    # The key in ``CAUSES`` when ``error`` is its sentence, and what failed in the system's own words.
    error_code: str | None = None
    error_details: str | None = None
    percent: float = 0.0
    log: list[str] = field(default_factory=list)
    started_at: float = 0.0
    finished_at: float = 0.0
    cancel: threading.Event = field(default_factory=threading.Event)
    process: subprocess.Popen | None = None
    mark: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def running(self) -> bool:
        return self.phase not in _ENDED

    def to_dict(self) -> dict[str, Any]:
        phase, phases = self.phase, list(self.PHASES)  # read first: the end is set last, when all the rest is there
        return {
            "phase": phase,
            "phaseLabel": self.PHASES.get(phase, phase),
            "phaseIndex": phases.index(phase) + 1 if phase in phases else 0,
            "phaseTotal": len(phases),
            "percent": round(self.percent, 1),
            "message": self.message,
            "error": self.error,
            "errorCode": self.error_code,
            "errorDetails": self.error_details,
            "log": self.log[-40:],
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "running": phase not in _ENDED,
        }

    def start(self, install: Callable[..., None], *args: Any, **fields: Any) -> None:
        """Run ``install(*args)`` in a thread, on a record made new. The caller holds the pack's lock and has asked ``running``."""
        self.__init__(phase="preflight", started_at=time.time(), **fields)  # type: ignore[misc]
        threading.Thread(target=install, args=args, daemon=True).start()

    def stop(self) -> dict[str, Any]:
        """Ask the install to stop and end the command it runs now, with all that command started. The command itself may
        have ended: a program it left behind still holds the output open, and the job waits for that."""
        self.cancel.set()
        process = self.process
        if process is not None:
            stop_process(process, wait_s=KILL_AFTER_S, children=self._started_by(process))
        return self.to_dict()

    def _started_by(self, command: subprocess.Popen) -> set[psutil.Process]:
        """All that ``command`` started, by the job's mark too: the one trace of it once that has ended. macOS hides the
        environment of its own programs (``/bin/sh``, ``/usr/bin/tar``), so one of those left behind is not found."""
        started = set(children_of(command))
        for program in psutil.process_iter():
            with suppress(psutil.Error, OSError):  # another user's, or gone
                if program.pid != command.pid and program.environ().get(_MARK) == self.mark:
                    started.add(program)
        return started

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("Install cancelled.")

    def enter(self, phase: str) -> None:
        self.phase = phase
        self.percent = list(self.PHASES).index(phase) / len(self.PHASES) * 100
        self.message = self.PHASES[phase]

    def finish(self, message: str) -> None:
        self.percent, self.message = 100.0, message

    def run(self, command: list[str], env: dict[str, str], name: str | None = None, **options: Any) -> str:
        """Run one command, its output streamed into the log; returns the output. ``name`` is what an error calls it."""
        self.check_cancel()
        self.log.append("$ " + " ".join(command))
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", env={**env, _MARK: self.mark}, **options,
        )
        self.process = process
        if self.cancel.is_set():  # asked for while the command was being started, when there was nothing to end yet
            self.stop()
        lines: list[str] = []
        for line in process.stdout or []:
            line = line.rstrip()
            if line:
                lines.append(line)
                self.log.append(line)
                del self.log[:-400]
        process.wait()
        self.process = None
        self.check_cancel()
        if process.returncode != 0:
            raise StepFailed(f"`{name or ' '.join(command[:4]) + ' ...'}` exited with code {process.returncode}.", "\n".join(lines))
        return "\n".join(lines)

    @contextmanager
    def steps(self) -> Iterator[None]:
        """Around the steps of an install: how they end becomes the end of the job, with its reason."""
        try:
            yield
            outcome = "done"
        except InterruptedError as exc:
            outcome, self.error = "cancelled", str(exc)
        except Exception as exc:  # noqa: BLE001 - shown to the user with the log
            outcome, self.error = "error", str(exc)
            cause = known_cause(f"{getattr(exc, 'output', '')}\n{exc}")
            if cause:
                self.error, self.error_code, self.error_details = CAUSES[cause], cause, str(exc)
        self.process, self.finished_at = None, time.time()
        self.phase = outcome  # last: from here on the next install may have the record


def reported_versions(output: str, pack: str) -> dict[str, Any]:
    """The versions a pack's import check prints: the last line that is a JSON object."""
    for line in reversed(output.splitlines()):
        try:
            found = json.loads(line)
        except ValueError:
            continue
        if isinstance(found, dict):
            return found
    raise RuntimeError(f"The {pack} check printed no versions.")
