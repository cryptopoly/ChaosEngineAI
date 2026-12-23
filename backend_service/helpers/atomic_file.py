"""One safe way to save a file, and the SHA-256 of one. Standard library only, so any module or worker may import it.

A reader finds the old file or the new one, never half of one. The new content is written beside the file under a name
of its own (two saves at once must not write into, or rename away, each other's file) and swapped in when it is whole.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import stat
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import TypeVar

logger = logging.getLogger(__name__)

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


def remove_leftovers(places: Mapping[Path, Iterable[str]]) -> int:
    """Delete what saves that were killed left behind, and return how many there were: such a file can hold whole chats.

    ``places`` names the folders by the one they are in, ``.`` for that itself and ``*`` for any one name:
    ``{data: [".", "storyboards/*/exports"]}``. No other folder is looked at. Only a file with the name ``write_atomic``
    gives and older than a day goes, so none that is being written. No link inside a place is followed or deleted, and
    what cannot be read or deleted stays: this never raises.
    """
    count = 0
    for folder in [folder for root, names in places.items() for name in names for folder in _folders(root, name)]:
        for name in filter(_LEFTOVER.fullmatch, _names_in(folder)):
            with suppress(OSError):
                path = os.path.join(folder, name)
                info = os.lstat(path)
                if stat.S_ISREG(info.st_mode) and time.time() - info.st_mtime > _LEFTOVER_AGE_S:
                    os.unlink(path)
                    count += 1
    # The server shows warnings only: a start with nothing to delete adds no line to its output.
    logger.log(logging.WARNING if count else logging.INFO, "Unfinished files of saves that were killed, deleted: %d", count)
    return count


def _folders(root: Path, name: str) -> list[str]:
    """The folders called ``name`` (see ``remove_leftovers``) in ``root``, without those that only a link leads to."""
    found = [str(root)]
    for part in Path(name).parts:
        found = [path for folder in found for one in (_names_in(folder) if part == "*" else [part])
                 if _is_own_folder(path := os.path.join(folder, one))]
    return found


def _is_own_folder(path: str) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and not getattr(info, "st_reparse_tag", 0)  # a junction on Windows


def _names_in(folder: str) -> list[str]:
    try:
        return os.listdir(folder)
    except OSError:
        return []


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
