"""One safe way to save a file, and the SHA-256 of one. Standard library only, so any module or worker may import it.

A reader finds the old file or the new one, never half of one. The new content is written beside the file under a name
of its own (two saves at once must not write into, or rename away, each other's file) and swapped in when it is whole.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
import uuid
from collections.abc import Callable, Iterable
from contextlib import suppress
from pathlib import Path
from typing import TypeVar

# Windows refuses to replace a file another thread or program has open, and to open one being replaced.
_BUSY_ATTEMPTS = 40
_BUSY_WAIT_S = 0.05
# What ``write_atomic`` calls the file it writes, and nothing else: a name and a random UUID (4 and 8 to b at their places).
_LEFTOVER = re.compile(r"\..+-[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}\.tmp", re.DOTALL)
_LEFTOVER_AGE_S = 24 * 60 * 60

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


def remove_leftovers(folders: Iterable[Path | str], levels: int = 2) -> None:
    """Delete what saves that were killed left in ``folders`` and ``levels`` of folders below: it can hold whole chats.

    Only files with the name ``write_atomic`` gives and older than a day, so none that is being written. No link is
    followed or deleted, and what cannot be read or deleted stays.
    """
    for folder in folders:
        below: list[str] = []
        with suppress(OSError):
            with os.scandir(folder) as found:
                entries = list(found)
            for entry in entries:
                with suppress(OSError):
                    if entry.is_dir(follow_symlinks=False):
                        if not getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0):  # a junction on Windows
                            below.append(entry.path)
                    elif _LEFTOVER.fullmatch(entry.name) and entry.is_file(follow_symlinks=False) \
                            and time.time() - entry.stat(follow_symlinks=False).st_mtime > _LEFTOVER_AGE_S:
                        os.unlink(entry.path)
        if levels:
            remove_leftovers(below, levels - 1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
