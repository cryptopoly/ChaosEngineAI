"""What every engine asks while it waits for the server it has just started."""

from __future__ import annotations

from typing import Any


def ended_while_starting(engine: Any) -> bool:
    """Whether the server ended by itself. Raises when it was taken away: a cancel, an unload or a newer load can do
    that at any moment, also between the choice of the port and the start, and then no answer will ever come."""
    process = engine.process  # read once, for the same reason
    if process is None or engine.port is None:
        raise RuntimeError("Model load cancelled.")
    return process.poll() is not None
