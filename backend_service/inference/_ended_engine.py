"""An engine that ended by itself: the error it leaves, and taking its model off the loaded list."""

from __future__ import annotations

import subprocess
from typing import Any

from backend_service.inference._utils import _read_text_tail
from backend_service.model_event_hooks import emit_unloaded


class EngineLost(RuntimeError):
    """The engine ended, or dropped the connection in the middle of a reply. ``log`` is what it printed last: it goes
    to the app's log, never to the person who waits for the reply."""

    def __init__(self, message: str, log: str = "") -> None:
        super().__init__(message)
        self.log = log


def has_ended(engine: Any, wait: float = 0.0) -> bool:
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
    the engine printed last. ``wait``: a connection breaks a moment before the process counts as ended.

    A status poll may call this at any time, so it stays out of the way of a load: it never waits for the load lock,
    keeps it only for the clean-up after a process that is already gone (nothing to stop, nothing to wait for), and
    unlike ``unload_model`` leaves a load that is queued behind it alone."""
    info, engine = runtime.loaded_model, runtime.engine
    if info is None or not has_ended(engine, wait):
        return None
    log = _read_text_tail(getattr(engine, "log_path", None))
    if not runtime._load_lock.acquire(blocking=False):  # noqa: SLF001
        return None
    try:
        if runtime.loaded_model is not info or runtime.engine is not engine:
            return None
        engine.unload_model()
        runtime.loaded_model = None
        runtime._loaded_key = None  # noqa: SLF001
        runtime.runtime_note = None
    finally:
        runtime._load_lock.release()  # noqa: SLF001
    emit_unloaded(runtime.events, info, "error")
    return info.name, log
