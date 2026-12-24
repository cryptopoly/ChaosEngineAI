"""What a picture run that failed says first: one plain sentence, and what to do, for the two failures a person can do
something about (no memory, no room on the disk). The engine's own words follow it. Also the sentence for a batch of
which only some pictures were finished.

``storyboard/failure.py`` sorts a film's failed shots by the same signs.
"""

from __future__ import annotations

import dataclasses
import errno
import logging
import re
from typing import Any

# Lower case, as the engines, PyTorch, MLX, the graphics drivers and the systems say it.
_NO_MEMORY = (
    "out of memory", "outofmemory", "not enough memory", "insufficient memory", "failed to allocate", "unable to allocate",
    "cannot allocate memory", "[metal::malloc]", "bad_alloc", "outofdevicememory", "outofhostmemory",
    "paging file is too small",
)
# How a program ends when the system stops it, which it does for its memory (137 through a shell).
_KILLED = re.compile(r"exited with code (?:-9|137)\b")
# A crash: abort, bus error, segmentation fault, and an access violation or abort on Windows.
_CRASHED = re.compile(r"exited with code (?:-6|-10|-11|134|138|139|3221225477|3221226505)\b")
_ADVICE = "Choose a smaller size or a smaller model, or close other apps, then try again."
_REASON_CHARS = 300


def memory_failure(exc: BaseException) -> str | None:
    """The sentence for a run that ended for lack of memory, else None."""
    text = str(exc)
    if isinstance(exc, MemoryError) or any(sign in text.lower() for sign in _NO_MEMORY):
        return f"There was not enough memory to make this picture. {_ADVICE}"
    if _KILLED.search(text):
        return f"The system stopped the engine, which it does when there is not enough memory. {_ADVICE}"
    if _CRASHED.search(text):
        return f"The engine crashed, which often means that there was not enough memory. {_ADVICE}"
    return None


def disk_full(exc: BaseException) -> bool:
    return isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))


def no_room(folder: Any) -> str:
    return (f"The disk is full: there is no room for a picture in {folder}. Free some space, or choose another images "
            "folder in Settings under Storage, then generate again.")


def short_reason(exc: BaseException) -> str:
    """Why it failed on one line: the plain sentence, or the first and the last line of what the engine said."""
    plain = memory_failure(exc)
    if plain:
        return plain
    lines = [" ".join(line.split()) for line in str(exc).splitlines() if line.strip()] or [type(exc).__name__]
    text = lines[0] if len(lines) == 1 else f"{lines[0]} {lines[-1]}"
    return text if len(text) <= _REASON_CHARS else f"{text[:_REASON_CHARS].rstrip()} ..."


def with_note(note: str, old: str | None) -> str:
    """``note`` in front of what a picture's note says already."""
    return f"{note} · {old}" if old else note


def keep_finished(images: list[Any], wanted: int, exc: BaseException) -> list[Any]:
    """The pictures (``GeneratedImage``) finished before ``exc`` ended the batch, each with a note that says so."""
    logging.getLogger(__name__).warning("The batch ended after %d of %d pictures", len(images), wanted, exc_info=exc)
    note = f"Only {len(images)} of {wanted} pictures were made: {short_reason(exc)}"
    return [dataclasses.replace(image, runtimeNote=with_note(note, image.runtimeNote)) for image in images]
