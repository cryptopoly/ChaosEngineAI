"""Subprocess JSON-RPC bridge for the MLX worker.

The MLX inference path runs in a subprocess (mlx_lm import is heavy
and segfaulty if it cohabits with PyTorch in the same address space).
``JsonRpcProcess`` owns the worker's lifecycle:

- ``start()`` — spawn or no-op if already alive.
- ``request()`` / ``stream_request()`` — send a JSON line on stdin,
  wait for matching response lines on stdout. ``stream_request`` is
  used for token-stream generation; ``request`` is used for one-shot
  ops (load, status, unload).
- ``close()`` — graceful terminate, escalate to SIGKILL after 5 s.
- ``is_alive()`` — for health probes.

The worker answers one request at a time, in the order they were written. So
each request waits for its turn, gets its own queue of lines, and the thread
that reads stdout ends the turn when the last line of the answer is in. Nobody
holds a lock while reading: a caller that stops reading, or that asks the
worker something else in the middle of a reply, can neither block the others
nor receive their lines.

A caller that stops reading before the last line, or whose reply is stopped
while the worker is silent, has the worker told so (a ``cancel`` line with the
request's id). The worker looks for it after every token, ends the answer, and
the next request gets its turn. Everything is written to stdin on one thread:
a long prompt can fill the pipe, and a cancel may come from any thread, even
from the garbage collector.

Everything that belongs to one process is in ``_Worker``. A request keeps to
the worker it was made for: after ``close()`` it fails, and never reaches the
next process.

Stderr is read all the time too, keeping only its last part for the error
text. Left unread, a worker that prints more than the pipe holds (64 KB)
blocks in that print and never answers.

Extracted from ``inference.py`` as part of the v0.8.0 refactor.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import time
from queue import Empty, Queue, SimpleQueue
from threading import Condition, Lock, Thread
from typing import Any, Callable, Iterator

from backend_service.inference._constants import (
    DEFAULT_MLX_TIMEOUT_SECONDS,
    STREAM_READ_TIMEOUT_SECONDS,
    WORKSPACE_ROOT,
)
from backend_service.inference._reply_stop import ReplyStopped, behind_stopped_reply, can_be_stopped, stop_asked


_STDERR_TAIL_BYTES = 16 * 1024
_STOP_CHECK_SECONDS = 0.25  # how often a reply that waits, for its turn or for a line, looks whether it was stopped
_UNLOADED = "The model was unloaded before the reply was finished."


def _ends_the_answer(response: dict[str, Any]) -> bool:
    return not response.get("ok", False) or bool(response.get("done")) or "result" in response


_Lines = Queue["dict[str, Any] | str | None"]  # responses, a line that is not JSON as it came, None at the end


class _Worker:
    """One worker process, its pipes, and whose turn it is."""

    def __init__(self, process: subprocess.Popen[str]) -> None:
        self.process = process
        self.ended: str | None = None  # why no more answers will come
        self._turn = Condition(Lock())
        self._answers: _Lines | None = None  # of the request whose turn it is
        self._running_id = 0
        self._left: _Lines | None = None  # of the last request whose caller stopped reading
        self._ids = itertools.count(1)
        self._to_write: SimpleQueue[str | None] = SimpleQueue()
        # How long the worker may be silent before its first line of the answer, and after each line.
        self._patience = self._patience_after = 0.0
        self._heard = 0.0
        self._stderr_tail = bytearray()
        self._stderr_thread = Thread(target=self._pump_stderr, daemon=True)
        self._stderr_thread.start()
        self._stdout_thread = Thread(target=self._pump_stdout, daemon=True)
        self._stdout_thread.start()
        Thread(target=self._pump_stdin, daemon=True).start()

    def _pump_stdin(self) -> None:
        stdin = self.process.stdin
        assert stdin is not None
        try:
            while (line := self._to_write.get()) is not None:
                stdin.write(line)
                stdin.flush()
        except (OSError, ValueError) as exc:  # ValueError: closed under us
            self._stdout_thread.join(timeout=0.5)  # a worker that died says why there
            self.end(f"Native worker stdin failed: {exc}")
        finally:
            try:
                stdin.close()
            except (OSError, ValueError):
                pass

    def _pump_stdout(self) -> None:
        assert self.process.stdout is not None
        try:
            for line in self.process.stdout:
                self._heard = time.monotonic()
                with self._turn:
                    self._patience = self._patience_after
                    answers = self._answers
                    if answers is None:
                        continue  # nobody asked
                    try:
                        response = json.loads(line)
                    except json.JSONDecodeError:
                        answers.put(line.rstrip("\n"))
                        continue
                    if _ends_the_answer(response):  # before its reader gets it, see ``leave``
                        self._answers = None
                        self._turn.notify_all()
                    answers.put(response)
        except (OSError, ValueError):  # closed under us
            pass
        self.end(None if self.ended else f"MLX worker exited unexpectedly: {self._exit_detail()}")

    def _pump_stderr(self) -> None:
        # Bytes, not text: one undecodable character must not end this thread.
        assert self.process.stderr is not None
        try:
            while chunk := self.process.stderr.buffer.read1(65536):
                self._stderr_tail += chunk
                del self._stderr_tail[:-_STDERR_TAIL_BYTES]
        except (OSError, ValueError):  # closed under us
            pass

    def _exit_detail(self) -> str:
        """What the worker last printed to stderr, or how it ended; call it once the worker has ended."""
        self._stderr_thread.join(timeout=2)
        stderr = bytes(self._stderr_tail).decode("utf-8", "replace").strip()
        if stderr:
            return stderr
        try:
            return_code = self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            return_code = None
        if return_code == -9:
            return (
                "worker was SIGKILLed by the OS. This usually means memory pressure "
                "during MLX model load or startup."
            )
        return f"worker exited with code {return_code}"

    def end(self, why: str | None) -> None:
        """No more answers: the request being answered and every one that waits fail now, with the first reason given."""
        with self._turn:
            self.ended = self.ended or why
            answers, self._answers = self._answers, None
            self._turn.notify_all()
        if answers is not None:
            answers.put(None)
        self._to_write.put(None)

    def leave(self, answers: _Lines) -> None:
        """Nobody reads these answers any more: the worker ends them as soon as it can. Takes no lock, since the garbage
        collector may close a reply on a thread that holds one."""
        running_id = self._running_id
        if self._answers is answers:
            self._left = answers
            self._to_write.put(json.dumps({"op": "cancel", "id": running_id}) + "\n")

    def ask(self, payload: dict[str, Any], *, first: float, after: float) -> _Lines:
        """Wait for this request's turn, write it, and return the queue its answer comes in on. ``first`` and
        ``after``: how long the worker may take for the first line of the answer and for each one after it."""
        answers: _Lines = Queue()
        request_id = next(self._ids)
        line = json.dumps({**payload, "id": request_id}) + "\n"
        waited = behind = False
        while True:
            # Asked with no lock of this worker held: the answer takes the app's state lock, and whoever holds that one
            # may be ending this worker, which takes ``_turn``.
            if waited and stop_asked():
                raise ReplyStopped("Stopped while waiting for the model to finish another reply.")
            if waited and behind != (self._left is not None and self._left is self._answers):
                behind = not behind
                behind_stopped_reply(behind)
            with self._turn:
                if self.ended is not None:
                    raise RuntimeError(self.ended)
                if self._answers is None:
                    self._running_id = request_id
                    self._answers, self._heard = answers, time.monotonic()
                    self._patience, self._patience_after = first, after
                    self._to_write.put(line)
                    break
                # The caller whose turn it is may have stopped reading, so its time limit is kept here too.
                if time.monotonic() - self._heard > self._patience:
                    raise Empty
                self._turn.wait(_STOP_CHECK_SECONDS)
            waited = True
        if behind:
            behind_stopped_reply(False)
        return answers


class JsonRpcProcess:
    def __init__(self, command: list[str], *, timeout: float = DEFAULT_MLX_TIMEOUT_SECONDS) -> None:
        self.command = command
        self.timeout = timeout
        self.process: subprocess.Popen[str] | None = None
        self._worker: _Worker | None = None
        self._lock = Lock()  # held only to start or to let go of a worker

    def start(self) -> None:
        self._running_worker()

    def _running_worker(self) -> _Worker:
        with self._lock:
            if self._worker is None or self._worker.ended is not None or self._worker.process.poll() is not None:
                self.process = subprocess.Popen(
                    self.command,
                    cwd=str(WORKSPACE_ROOT),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
                self._worker = _Worker(self.process)
            return self._worker

    def close(self, *, force: bool = False) -> None:
        self._close(self._worker, _UNLOADED, force=force)

    def _close(self, worker: _Worker | None, why: str, *, force: bool = False) -> None:
        if worker is None:
            return

        # Let go of the worker up-front so a TimeoutExpired below
        # cannot leave us with a half-closed engine pointing at a dying
        # PID. The MLX HTML-challenge dual-load bug came from exactly that
        # path: ``wait(timeout=5)`` raised on a 47 GB unmap, the exception
        # propagated to the swallow-all blocks in the route, ``self.process``
        # never got nulled, and the next load spawned a second worker
        # while the first was still resident. Mirrors the pattern in
        # ``LlamaCppEngine._cleanup_process``.
        with self._lock:
            if self._worker is worker:
                self._worker = None
                self.process = None
        worker.end(why)

        process = worker.process
        if process.poll() is None:
            if force:
                process.kill()
            else:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                # Don't block the request thread on a 47 GB vm_map teardown.
                # SIGKILL is uninterruptible — the kernel reaps when it's
                # done. ``prune_stale_backend_children`` mops up any zombie
                # on the next ``/api/server/status`` poll.
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass

    def is_alive(self) -> bool:
        """Return True if the worker process is running."""
        return self.process is not None and self.process.poll() is None

    def request(self, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """A reply in one piece. Stopped while the worker writes it: ``ReplyStopped``."""
        return self._result(payload, None, timeout, stops=True)

    def request_with_progress(
        self,
        payload: dict[str, Any],
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """A load, a profile, an eval: Stop of a chat does not end it."""
        return self._result(payload, on_progress, timeout, stops=False)

    def _result(self, payload: dict[str, Any], on_progress: Callable[[dict[str, Any]], None] | None,
                timeout: float | None, *, stops: bool) -> dict[str, Any]:
        for response in self._answers(self._running_worker(), payload, timeout if timeout is not None else self.timeout,
                                      stops=stops):
            # Intermediate progress message — keep reading.
            if "result" not in response and "progress" in response:
                if on_progress is not None:
                    try:
                        on_progress(response.get("progress") or {})
                    except Exception:
                        pass
                continue

            result = response.get("result")
            if not isinstance(result, dict):
                break
            return result
        raise RuntimeError("MLX worker returned an invalid result payload.")

    def stream_request(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """The lines of the answer. A caller may stop reading at any point: the worker is told, and the next request
        waits until it has let go of this one. Stopped while the worker is silent: ``ReplyStopped``.

        The worker says nothing while it reads the prompt, which can take many minutes on a modest Mac, so the first
        line may take as long as a model server's (BC-03). A worker that dies meanwhile is noticed at once."""
        return self._answers(self._running_worker(), payload, self.timeout, stops=True,
                             first=max(self.timeout, STREAM_READ_TIMEOUT_SECONDS))

    def _answers(self, worker: _Worker, payload: dict[str, Any], timeout: float, *, stops: bool,
                 first: float | None = None) -> Iterator[dict[str, Any]]:
        after, timeout = timeout, timeout if first is None else first
        try:
            answers = worker.ask(payload, first=timeout, after=after)
        except Empty:
            self._close(worker, f"Timed out waiting for the MLX worker after {timeout:.0f}s.")
            raise RuntimeError(worker.ended) from None

        try:
            while True:
                try:
                    response = self._next_line(answers, timeout, stops=stops)
                except Empty as exc:
                    self._close(worker, f"Timed out waiting for the MLX worker after {timeout:.0f}s.")
                    raise RuntimeError(worker.ended) from exc

                if response is None:
                    self._close(worker, _UNLOADED)
                    raise RuntimeError(worker.ended)
                timeout = after

                if isinstance(response, str):
                    self._close(worker, f"MLX worker returned invalid JSON: {response}")
                    raise RuntimeError(worker.ended)

                if not response.get("ok", False):
                    raise RuntimeError(str(response.get("error") or "MLX worker returned an unknown error."))

                yield response
                if _ends_the_answer(response):
                    return
        finally:
            worker.leave(answers)

    @staticmethod
    def _next_line(answers: _Lines, timeout: float, *, stops: bool) -> dict[str, Any] | str | None:
        if not stops or not can_be_stopped():
            return answers.get(timeout=timeout)
        give_up = time.monotonic() + timeout
        while True:
            try:
                return answers.get(timeout=min(_STOP_CHECK_SECONDS, max(0.0, give_up - time.monotonic())))
            except Empty:
                if stop_asked():
                    raise ReplyStopped("Stopped before the model had written anything more.") from None
                if time.monotonic() >= give_up:
                    raise
