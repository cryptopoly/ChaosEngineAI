"""Decoded copies of a person's voice sample, for speech models that cannot read the sample's own format.

A copy is a recording of somebody's voice, so it goes when the worker ends, and what a killed worker left (on Windows
every worker that runs when the app is closed) goes at the next start of the app or of a worker. Each worker has a
folder of its own and keeps the ``in-use`` file in it open: that tells a folder in use from one that was left behind,
with no process ids to guess from. Standard library only: the voice worker imports this as a sibling module.
"""

from __future__ import annotations

import atexit
import os
import re
import tempfile
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: a file another program holds open cannot be deleted, so no lock is needed
    fcntl = None  # type: ignore[assignment]

PREFIX = "chaosengine-voice-ref-"
_IN_USE = "in-use"
# Up to v0.9 every worker wrote to this one folder and nothing emptied it.
_OLD_FOLDER = "chaosengine-voice-ref"
_OLD_COPY = re.compile(r"-[0-9a-f]{8}\.wav\Z")
_OURS = re.compile(r"\Ain-use\Z|\.wav\Z")

_own: dict[str, object] = {"folder": None, "handle": None}


def own_folder() -> Path:
    """This worker's folder, made on first use and again when something emptied the temp folder."""
    folder = _own["folder"]
    if isinstance(folder, Path) and folder.is_dir():
        return folder
    remove_own_copies()
    while True:
        folder = Path(tempfile.mkdtemp(prefix=PREFIX))
        try:
            handle = open(folder / _IN_USE, "w", encoding="utf-8")  # noqa: SIM115 - open for as long as the worker runs
        except OSError:
            if os.path.isdir(folder):
                raise
            continue  # another worker cleared the folder before it was marked
        try:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()  # the same, a moment later
            continue
        except OSError:
            pass  # a disk without locks: nobody clears a folder there but its own worker
        if (folder / _IN_USE).exists():
            _own["folder"], _own["handle"] = folder, handle
            return folder
        handle.close()


def remove_own_copies() -> None:
    folder, handle = _own["folder"], _own["handle"]
    _own["folder"], _own["handle"] = None, None
    if handle is not None:
        handle.close()  # type: ignore[attr-defined] - first, or Windows keeps the file
    if isinstance(folder, Path):
        _empty(folder)


atexit.register(remove_own_copies)


def clear_left_copies() -> None:
    """Delete the copies of workers that were killed. What cannot be deleted now is tried again the next time."""
    try:
        root = Path(tempfile.gettempdir())
        names = [name for name in os.listdir(root) if name == _OLD_FOLDER or name.startswith(PREFIX)]
    except OSError:
        return
    for name in names:
        folder = root / name
        if not _is_ours(root, folder):
            continue
        if name == _OLD_FOLDER:
            _empty(folder, _OLD_COPY)
        else:
            _empty_unless_in_use(folder)


def _is_ours(root: Path, folder: Path) -> bool:
    """A real folder of this person's: not a link or a junction to another place, not another account's."""
    try:
        if os.path.normcase(os.path.realpath(folder)) != os.path.normcase(os.path.join(os.path.realpath(root), folder.name)):
            return False
        return folder.is_dir() and (not hasattr(os, "getuid") or folder.stat().st_uid == os.getuid())
    except OSError:
        return False


def _empty_unless_in_use(folder: Path) -> None:
    mark = folder / _IN_USE
    handle = None
    try:
        if fcntl is None:
            mark.unlink()
        else:
            handle = os.open(mark, os.O_RDWR | os.O_NOFOLLOW)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _empty(folder)
    except FileNotFoundError:
        _empty_unmarked(folder)
    except OSError:
        pass  # its worker is running
    finally:
        if handle is not None:
            os.close(handle)


def _empty_unmarked(folder: Path) -> None:
    """A folder with no in-use file was left half cleared, or a worker made it this moment and marks it next. That one
    is still empty: when it goes, the worker makes another."""
    try:
        os.rmdir(folder)
    except OSError:
        if not (folder / _IN_USE).exists():
            _empty(folder)


def _empty(folder: Path, ours: re.Pattern[str] = _OURS) -> None:
    """Delete the copies in ``folder`` and the folder itself when nothing else is in it."""
    try:
        with os.scandir(folder) as entries:
            paths = [entry.path for entry in entries if entry.is_file(follow_symlinks=False) and ours.search(entry.name)]
    except OSError:
        return
    for path in paths:
        try:
            os.unlink(path)
        except OSError:
            pass  # still open on Windows
    try:
        os.rmdir(folder)
    except OSError:
        pass
