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

Stdout reads run on a daemon ``Thread`` so the request-side timeout
fires precisely instead of blocking on a slow line. ``_lock`` serialises
requests so two callers can't interleave their JSON-RPC traffic on the
same pipe.

Stderr is read all the time too, keeping only its last part for the error
text. Left unread, a worker that prints more than the pipe holds (64 KB)
blocks in that print and never answers.

Extracted from ``inference.py`` as part of the v0.8.0 refactor.
"""

from __future__ import annotations

import json
import subprocess
from queue import Empty, Queue
from threading import Lock, Thread
from typing import Any, Callable, Iterator

from backend_service.inference._constants import (
    DEFAULT_MLX_TIMEOUT_SECONDS,
    WORKSPACE_ROOT,
)


_STDERR_TAIL_BYTES = 16 * 1024


class JsonRpcProcess:
    def __init__(self, command: list[str], *, timeout: float = DEFAULT_MLX_TIMEOUT_SECONDS) -> None:
        self.command = command
        self.timeout = timeout
        self.process: subprocess.Popen[str] | None = None
        self._stdout_queue: Queue[str | None] = Queue()
        self._reader_thread: Thread | None = None
        self._stderr_tail = bytearray()
        self._stderr_thread: Thread | None = None
        self._lock = Lock()

    def _pump_stdout(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            self._stdout_queue.put(line.rstrip("\n"))
        self._stdout_queue.put(None)

    @staticmethod
    def _pump_stderr(stream: Any, tail: bytearray) -> None:
        # Bytes, not text: one undecodable character must not end this thread.
        try:
            while chunk := stream.read1(65536):
                tail += chunk
                del tail[:-_STDERR_TAIL_BYTES]
        except (OSError, ValueError):  # closed under us
            pass

    def _stderr_text(self) -> str:
        """The last part of what the worker printed to stderr; call it once the worker has ended."""
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2)
        return bytes(self._stderr_tail).decode("utf-8", "replace").strip()

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return

        self.process = subprocess.Popen(
            self.command,
            cwd=str(WORKSPACE_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._stdout_queue = Queue()
        self._reader_thread = Thread(target=self._pump_stdout, daemon=True)
        self._reader_thread.start()
        self._stderr_tail = bytearray()
        self._stderr_thread = Thread(
            target=self._pump_stderr, args=(self.process.stderr.buffer, self._stderr_tail), daemon=True,
        )
        self._stderr_thread.start()

    def close(self, *, force: bool = False) -> None:
        if self.process is None:
            return

        # Capture + null the reference up-front so a TimeoutExpired below
        # cannot leave us with a half-closed engine pointing at a dying
        # PID. The MLX HTML-challenge dual-load bug came from exactly that
        # path: ``wait(timeout=5)`` raised on a 47 GB unmap, the exception
        # propagated to the swallow-all blocks in the route, ``self.process``
        # never got nulled, and the next load spawned a second worker
        # while the first was still resident. Mirrors the pattern in
        # ``LlamaCppEngine._cleanup_process``.
        process = self.process
        self.process = None

        try:
            if process.stdin is not None and process.poll() is None:
                process.stdin.close()
        except OSError:
            pass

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

    @staticmethod
    def _exit_detail(stderr: str, return_code: int | None) -> str:
        if stderr:
            return stderr
        if return_code == -9:
            return (
                "worker was SIGKILLed by the OS. This usually means memory pressure "
                "during MLX model load or startup."
            )
        return f"worker exited with code {return_code}"

    def request(self, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        return self.request_with_progress(payload, on_progress=None, timeout=timeout)

    def request_with_progress(
        self,
        payload: dict[str, Any],
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        effective_timeout = timeout if timeout is not None else self.timeout
        with self._lock:
            self.start()
            assert self.process is not None and self.process.stdin is not None

            try:
                self.process.stdin.write(json.dumps(payload) + "\n")
                self.process.stdin.flush()
            except OSError as exc:
                self.close()
                raise RuntimeError(f"Native worker stdin failed: {exc}") from exc

            while True:
                try:
                    line = self._stdout_queue.get(timeout=effective_timeout)
                except Empty as exc:
                    self.close()
                    raise RuntimeError(
                        f"Timed out waiting for the MLX worker after {effective_timeout:.0f}s."
                    ) from exc

                if line is None:
                    stderr = self._stderr_text()
                    return_code = self.process.poll() if self.process else None
                    self.close()
                    detail = self._exit_detail(stderr, return_code)
                    raise RuntimeError(f"MLX worker exited unexpectedly: {detail}")

                try:
                    response = json.loads(line)
                except json.JSONDecodeError as exc:
                    self.close()
                    raise RuntimeError(f"MLX worker returned invalid JSON: {line}") from exc

                if not response.get("ok", False):
                    raise RuntimeError(str(response.get("error") or "MLX worker returned an unknown error."))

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
                    raise RuntimeError("MLX worker returned an invalid result payload.")
                return result

    def stream_request(self, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        with self._lock:
            self.start()
            assert self.process is not None and self.process.stdin is not None

            try:
                self.process.stdin.write(json.dumps(payload) + "\n")
                self.process.stdin.flush()
            except OSError as exc:
                self.close()
                raise RuntimeError(f"Native worker stdin failed: {exc}") from exc

        for response in self._stream_responses():
            try:
                yield response
            except GeneratorExit:
                # The consumer stopped early (runaway guard, a client that
                # disconnected). The worker cannot be interrupted and keeps
                # writing this reply; left in the queue, those lines were read
                # as the answer to the next request ("invalid result payload").
                if not response.get("done"):
                    self._drain_abandoned_stream()
                raise
            if response.get("done"):
                return

    def _drain_abandoned_stream(self) -> None:
        """Discard the rest of an abandoned stream, up to its ``done`` line."""
        while self.process is not None:
            try:
                line = self._stdout_queue.get(timeout=self.timeout)
            except Empty:
                self.close()
                return
            if line is None:
                self.close()
                return
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                self.close()
                return
            if response.get("done") or not response.get("ok", False):
                return

    def _stream_responses(self) -> Iterator[dict[str, Any]]:
        while True:
            try:
                line = self._stdout_queue.get(timeout=self.timeout)
            except Empty as exc:
                self.close()
                raise RuntimeError("Timed out waiting for the MLX worker.") from exc

            if line is None:
                stderr = self._stderr_text()
                return_code = self.process.poll() if self.process else None
                self.close()
                detail = self._exit_detail(stderr, return_code)
                raise RuntimeError(f"MLX worker exited unexpectedly: {detail}")

            try:
                response = json.loads(line)
            except json.JSONDecodeError as exc:
                self.close()
                raise RuntimeError(f"MLX worker returned invalid JSON: {line}") from exc

            if not response.get("ok", False):
                raise RuntimeError(str(response.get("error") or "MLX worker returned an unknown error."))

            yield response
            if response.get("done"):
                return
