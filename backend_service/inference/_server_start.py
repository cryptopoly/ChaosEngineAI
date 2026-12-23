"""What every engine asks while it waits for the server it has just started."""

from __future__ import annotations

from typing import Any


def load_cancelled(engine: Any) -> bool:
    """The controller gives an engine its ``abort_event`` and sets it when the user cancels or a newer load comes."""
    event = getattr(engine, "abort_event", None)
    return event is not None and event.is_set()


def ended_while_starting(engine: Any) -> bool:
    """Whether the server ended by itself. Raises when nobody wants it any more, also when that was so before it was
    started, and when it was taken away: then no answer will ever come."""
    process = engine.process  # read once: another thread may take it away at any moment
    if process is None or engine.port is None or load_cancelled(engine):
        raise RuntimeError("Model load cancelled.")
    return process.poll() is not None
