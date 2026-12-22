"""One safe way to save a file, and the SHA-256 of one. Standard library only, so any module or worker may import it.

A reader finds the old file or the new one, never half of one. The new content is written beside the file under a name
of its own (two saves at once must not write into, or rename away, each other's file) and swapped in when it is whole.
"""
from __future__ import annotations

import hashlib
import os
import time
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TypeVar

# Windows refuses to replace a file another thread or program has open, and to open one being replaced.
_BUSY_ATTEMPTS = 40
_BUSY_WAIT_S = 0.05

_T = TypeVar("_T")


def when_free(action: Callable[[], _T]) -> _T:
    """``action()``, tried again for about two seconds while the file is busy."""
    for attempt in range(_BUSY_ATTEMPTS - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(_BUSY_WAIT_S)
    return action()


def _owner_only(name: str, flags: int) -> int:
    return os.open(name, flags, 0o600)


def write_atomic(path: Path, data: str | bytes, *, private: bool = False) -> None:
    """Save ``data`` as ``path``, whose folder must exist; an error leaves the old file and nothing else behind.

    ``private``: readable by the owner only, where the file system supports it. Otherwise the permissions of any new
    file. Not synced to the disk: that can take seconds during a large download, and most callers hold a lock.
    """
    tmp = path.with_name(f".{path.stem}-{uuid.uuid4().hex}.tmp")
    text = isinstance(data, str)
    try:
        with open(tmp, "x" if text else "xb", encoding="utf-8" if text else None,
                  opener=_owner_only if private else None) as stream:
            stream.write(data)
        when_free(lambda: os.replace(tmp, path))
    except BaseException:
        with suppress(OSError):
            tmp.unlink()
        raise


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
