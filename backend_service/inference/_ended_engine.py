"""An engine that ended by itself: the error it leaves, and taking its model off the loaded list."""

from __future__ import annotations

import subprocess
from typing import Any

from backend_service.inference._utils import _read_text_tail


class EngineLost(RuntimeError):
    """The engine ended, or dropped the connection in the middle of a reply. ``log`` is what it printed last: it goes
    to the app's log, never to the person who waits for the reply."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


def _has_ended(engine: Any, wait: float) -> bool:
    worker = getattr(engine, "worker", None)  # MLX
    if worker is not None:
        return not worker.is_alive()
    process = getattr(engine, "process", None)
    if process is None:  # an engine without a process of its own
        return False
    if wait:
        try:
            process.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            pass
    return process.poll() is not None


def forget_ended_engine(runtime: Any, *, wait: float = 0.0) -> tuple[str, str] | None:
    """When the loaded model's engine has ended by itself, mark the model as not loaded and return its name and what
    the engine printed last. ``wait``: a connection breaks a moment before the process counts as ended. While a load
    or an unload is at work nothing is done: that one has the last word."""
    info = runtime.loaded_model
    if info is None or not _has_ended(runtime.engine, wait):
        return None
    if not runtime._load_lock.acquire(blocking=False):  # noqa: SLF001
        return None
    try:
        if runtime.loaded_model is not info:
            return None
        log = _read_text_tail(getattr(runtime.engine, "log_path", None))
        runtime.unload_model(reason="error")
        return info.name, log
    finally:
        runtime._load_lock.release()  # noqa: SLF001
