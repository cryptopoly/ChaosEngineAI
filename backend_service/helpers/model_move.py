"""Moves the Hugging Face model folder to another place (BC-04).

Copy, check every entry at the new place, save that place as the setting, and only then, when the user asked for it,
delete the old copies: one by one, each only while it is still exactly what was copied. A link is copied and deleted as
a link and never followed. If anything is not as expected before the setting is saved, nothing is deleted and the app
keeps using the old folder; pressing Move again goes on from the files already copied.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import stat
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from backend_service.helpers.hf_cache_paths import hub_dir_for_home
from backend_service.helpers.hub_selection import BEFORE_NAME
from backend_service.helpers.persistence import write_json_atomic
from backend_service.helpers.atomic_file import when_free

_CHUNK = 8 * 1024 * 1024
_HEADROOM = 1_000_000_000  # left free on the new drive
_PARTIAL = ".moving"
_JUNCTION = 0xA0000003  # a Windows folder junction: ``os.walk`` and ``rmtree`` go through it, this module does not
_REPO_PREFIXES = ("models--", "datasets--", "spaces--", "kernels--")
_MARKERS = {"CACHEDIR.TAG", "Thumbs.db", "desktop.ini", "version.txt", "version_diffusers_cache.txt"}
_WORKING = ("preflight", "copying", "verifying", "saving", "cleanup")


class MoveError(Exception):
    """A move that stopped before anything was deleted. ``code`` picks the sentence the app shows."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Cancelled(Exception):
    pass


@dataclass
class MoveJob:
    id: str = ""
    phase: str = "idle"  # idle | preflight | copying | verifying | saving | cleanup | done | cancelled | error
    message: str = ""
    sourcePath: str | None = None
    destinationPath: str | None = None
    bytesTotal: int = 0
    bytesCopied: int = 0
    filesTotal: int = 0
    filesCopied: int = 0
    currentEntry: str | None = None
    error: str | None = None
    errorCode: str | None = None
    # The old copies were to be deleted; the ones that were not (changed since, or in use) are named in ``leftBehind``.
    deleteSource: bool = False
    leftBehind: list[str] = field(default_factory=list)
    # What else is in the old folder: not from Hugging Face, so neither copied nor deleted.
    notMoved: list[str] = field(default_factory=list)
    startedAt: float = 0.0
    finishedAt: float = 0.0
    done: bool = False

    def to_dict(self) -> dict[str, Any]:
        percent = min(100.0, self.bytesCopied / self.bytesTotal * 100.0) if self.bytesTotal > 0 else 0.0
        return {**vars(self), "leftBehind": list(self.leftBehind), "notMoved": list(self.notMoved),
                "percent": round(percent, 1)}


JOB = MoveJob()
_LOCK = threading.Lock()
_CANCEL = threading.Event()


def blocks_downloads() -> str | None:
    """Why no download may start now: it would write into the folder that is being, or has just been, moved."""
    if JOB.phase in _WORKING:
        return "The models are being moved to another folder. Start the download when the move is done."
    if JOB.phase == "done":
        return "The models were moved to another folder. Restart the backend, then start the download."
    return None


_RESTART_FIRST = "The models were moved to {}. Restart the backend first, then choose another folder."


def blocks_change(home: str) -> str | None:
    """Why the model folder may not be set to ``home`` now: the next start would look where the models are not."""
    if JOB.phase not in (*_WORKING, "done") or (home and str(hub_dir_for_home(Path(home))) == JOB.destinationPath):
        return None
    if JOB.phase == "done":
        return _RESTART_FIRST.format(JOB.destinationPath)
    return "The models are being moved to another folder. Wait for the move to end, then choose another folder."


def cancel() -> bool:
    """Stop a running copy. False when none runs, or when it is past the point where cancelling changes anything."""
    with _LOCK:
        if JOB.phase not in ("preflight", "copying", "verifying"):
            return False
        _CANCEL.set()
        return True


def overlaps(first: Path, second: Path) -> bool:
    """True when the two are one folder or one lies inside the other, also through links and other spellings."""
    a, b = first.resolve(), second.resolve()
    for inner, outer in ((a, b), (b, a)):
        for folder in (inner, *inner.parents):
            if folder == outer:
                return True
            try:
                if os.path.samefile(folder, outer):
                    return True
            except OSError:  # one of them does not exist yet
                continue
    return False


def stopped_in(marker: Path, hub: Path) -> str | None:
    """The folder that still holds old copies because the app was stopped while it deleted them. ``hub`` is in use."""
    if JOB.phase in _WORKING or not marker.exists():
        return None
    try:
        old = str(json.loads(marker.read_text(encoding="utf-8"))["path"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if old != str(hub.resolve()) and _names(old):
        return old
    marker.unlink(missing_ok=True)
    return None


def start(source: Path, home: Path, dest: Path, *, delete_source: bool, linked_from: list[Path], marker: Path,
          save: Callable[[], None], log: Callable[[str, str], None]) -> MoveJob:
    """Move the hub folder ``source`` to ``dest``, the hub folder of ``home``. ``save`` makes ``home`` the app's
    setting. The old copy of a model that a link in one of the folders ``linked_from`` leads to stays. The file
    ``marker`` is there while the old copies are deleted, so the next start can tell (``stopped_in``). A move that
    runs already is returned as it is. After a finished one ``source`` is the folder the models left, so another
    move has to wait for the restart."""
    global JOB
    with _LOCK:
        if JOB.phase in _WORKING:
            return JOB
        if JOB.phase == "done":
            raise MoveError("restart", _RESTART_FIRST.format(JOB.destinationPath))
        _CANCEL.clear()
        JOB = MoveJob(
            id=f"model-move-{int(time.time() * 1000)}", phase="preflight", message="Checking sizes and free space",
            sourcePath=str(source), destinationPath=str(dest), deleteSource=delete_source, startedAt=time.time(),
        )
        job = JOB
    threading.Thread(target=_run, args=(job, source, home, dest, linked_from, marker, save, log),
                     name="chaosengine-model-move", daemon=True).start()
    return job


def _run(job: MoveJob, source: Path, home: Path, dest: Path, linked_from: list[Path], marker: Path,
         save: Callable[[], None], log: Callable[[str, str], None]) -> None:
    try:
        _move(job, source, home, dest, linked_from, marker, save)
        log("info", f"Model move finished: {job.message}")
    except _Cancelled:
        job.message = "Cancelled. Nothing was deleted and the app keeps using the old folder."
        job.phase = "cancelled"
        log("info", f"Model move cancelled: {source} -> {dest}")
    except Exception as exc:  # noqa: BLE001 - every failure is the job's answer
        full = isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC))
        job.errorCode = exc.code if isinstance(exc, MoveError) else "noSpace" if full else "other"
        job.error = job.message = str(exc) or type(exc).__name__
        job.phase = "error"
        log("error", f"Model move stopped, nothing was deleted: {job.error}")
    finally:
        with contextlib.suppress(OSError):
            marker.unlink(missing_ok=True)
        job.currentEntry = None
        job.finishedAt = time.time()
        job.done = True


def _move(job: MoveJob, source: Path, home: Path, dest: Path, linked_from: list[Path], marker: Path,
          save: Callable[[], None]) -> None:
    source_is_link = source.exists() and _entry(str(source)).kind == "link"
    old, new = str(source.resolve()), str(dest.resolve())
    names = _names(old)
    job.notMoved = _others(old)
    plan = _scan(old, names)
    links = {rel: _link_text(old, names, rel, entry.link) for rel, entry in plan.items() if entry.kind == "link"}
    files = [entry for entry in plan.values() if entry.kind == "file"]
    job.filesTotal = len(files) + len(links)
    job.bytesTotal = sum(entry.size for entry in files)

    missing = _missing(job, old, new, plan, links)
    needed = sum(plan[rel].size for rel in missing)
    free = _free_bytes(Path(new))
    if needed and free is not None and free < needed + _HEADROOM:
        raise MoveError("noSpace", f"The new drive has {free / 1e9:.1f} GB free and the move needs "
                                   f"{(needed + _HEADROOM) / 1e9:.1f} GB.")
    os.makedirs(new, exist_ok=True)
    if any(rel in links for rel in missing):
        _check_links_work(new)

    job.phase, job.message = "copying", f"Copying {job.filesTotal:,} files to {new}"
    for rel in missing:
        _raise_if_cancelled()
        job.currentEntry = rel
        target = os.path.join(new, rel)
        if plan[rel].kind == "dir":
            os.mkdir(target)
            continue
        if rel in links:
            os.symlink(links[rel], target, target_is_directory=os.path.isdir(os.path.join(old, rel)))
        else:
            _copy_file(job, os.path.join(old, rel), target, plan[rel])
        job.filesCopied += 1

    job.phase, job.message, job.currentEntry = "verifying", "Checking the copies", None
    _verify(old, new, plan, links)
    for name in names:  # copied by a move that stopped, and the download it speaks of has ended since
        if plan[name].kind == "dir" and os.path.join(name, BEFORE_NAME) not in plan:
            Path(new, name, BEFORE_NAME).unlink(missing_ok=True)

    with _LOCK:  # from here on a cancel is refused
        _raise_if_cancelled()
        job.phase, job.message = "saving", f"Setting {home} as the model folder"
    if job.deleteSource and not source_is_link:
        write_json_atomic(marker, {"path": old})
    save()

    if job.deleteSource and source_is_link:
        # The folder itself is a link to somewhere else: what it leads to is not the app's to delete.
        job.leftBehind = names
    elif job.deleteSource:
        job.phase, job.message = "cleanup", f"Deleting the old copies in {old}"
        linked = _linked(old, linked_from)
        rest = {rel: entry for rel, entry in plan.items() if rel.split(os.sep)[0] not in linked}
        job.leftBehind = sorted([*linked.intersection(names), *_delete(old, rest)])
    job.message = f"{len(names):,} models and {job.bytesTotal / 1e9:.1f} GB are in {new}. Restart the backend to use them there."
    job.phase = "done"


def _raise_if_cancelled() -> None:
    if _CANCEL.is_set():
        raise _Cancelled


def _free_bytes(path: Path) -> int | None:
    while not path.exists():
        if path.parent == path:
            return None
        path = path.parent
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


# -- reading the folder ----------------------------------------------------------


class Entry(NamedTuple):
    """One file, folder or link as it was read; two equal ones are the same unchanged file."""

    kind: str  # file | dir | link
    size: int = 0
    mtime_ns: int = 0
    inode: int = 0
    link: str = ""


def _entry(path: str) -> Entry:
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) == _JUNCTION:
        return Entry("link", link=os.readlink(path))
    if stat.S_ISDIR(info.st_mode):
        return Entry("dir")
    if stat.S_ISREG(info.st_mode):
        return Entry("file", info.st_size, info.st_mtime_ns, info.st_ino)
    raise MoveError("other", f"{path} is not a file, a folder or a link, so it cannot be moved.")


def _names(hub: str) -> list[str]:
    """The Hugging Face repo folders in the hub folder, which is all the app and Hugging Face itself put there. A
    person can keep files of their own beside them."""
    return sorted(name for name in os.listdir(hub) if name.startswith(_REPO_PREFIXES)) if os.path.isdir(hub) else []


def has_models(hub: Path) -> bool:
    """Whether there is anything a move would take along."""
    try:
        return bool(_names(str(hub)))
    except OSError:
        return False


def _others(hub: str) -> list[str]:
    """What else is there, without the small files that caches and file managers leave."""
    return sorted(name for name in os.listdir(hub) if not name.startswith((*_REPO_PREFIXES, "."))
                  and name not in _MARKERS) if os.path.isdir(hub) else []


def _scan(hub: str, names: list[str]) -> dict[str, Entry]:
    """Every entry of ``names`` and below, by its path in the hub. Links are read, not followed."""
    found: dict[str, Entry] = {}
    todo = list(names)
    while todo:
        rel = todo.pop()
        found[rel] = _entry(os.path.join(hub, rel))
        if found[rel].kind == "dir":
            todo += [os.path.join(rel, name) for name in os.listdir(os.path.join(hub, rel))]
    return found


def _plain(link: str) -> str:
    """A link's text without the long-path prefix Windows adds."""
    if link.startswith("\\\\?\\UNC\\"):
        return "\\\\" + link[8:]
    return link[4:] if link.startswith("\\\\?\\") else link


def _link_text(hub: str, names: list[str], rel: str, link: str) -> str:
    """What the link must say at the new place: relative when it leads to something that moves along, else the full
    path it leads to now."""
    text = _plain(link)
    folder = os.path.dirname(os.path.join(hub, rel))
    target = os.path.normpath(os.path.join(folder, text))
    for path in (target, os.path.realpath(target)):
        inside = Path(path).is_relative_to(hub) and Path(path) != Path(hub)
        if inside and Path(path).relative_to(hub).parts[0] in names:
            return text if path == target and not os.path.isabs(text) else os.path.relpath(path, folder)
    return target


# -- copying ---------------------------------------------------------------------


def _missing(job: MoveJob, old: str, new: str, plan: dict[str, Entry], links: dict[str, str]) -> list[str]:
    """What is still to copy, folders before their contents. Stops when the new place holds something else under the
    same name: neither copy may be lost, so the user has to choose."""
    missing, other = [], set()
    for rel in sorted(plan):
        _raise_if_cancelled()
        entry, path = plan[rel], os.path.join(new, rel)
        try:
            there = _entry(path)
        except FileNotFoundError:
            missing.append(rel)
            continue
        except NotADirectoryError:  # its parent is a file there, noted already
            continue
        if entry.kind != there.kind or (rel in links and _plain(there.link) != links[rel]):
            other.add(rel.split(os.sep)[0])
        elif entry.kind == "file" and not _same_file(entry, there, os.path.join(old, rel), path):
            other.add(rel.split(os.sep)[0])
        elif entry.kind != "dir":
            job.filesCopied += 1
            job.bytesCopied += entry.size
    if other:
        raise MoveError("conflict", f"{new} already holds another version of: {', '.join(sorted(other))}.")
    return missing


def _same_file(entry: Entry, there: Entry, path: str, other: str) -> bool:
    if entry.size != there.size:
        return False
    # A copy keeps the original's time, so a large file with both the same is one an earlier move finished.
    if entry.size > _CHUNK and abs(entry.mtime_ns - there.mtime_ns) < 2_000_000_000:
        return True
    with open(path, "rb") as a, open(other, "rb") as b:
        while chunk := a.read(_CHUNK):
            _raise_if_cancelled()
            if chunk != b.read(_CHUNK):
                return False
    return True


def _check_links_work(folder: str) -> None:
    probe = os.path.join(folder, ".chaosengine-link-test")
    try:
        os.symlink("nothing", probe)
        os.unlink(probe)
    except OSError as exc:
        raise MoveError("noLinks", f"{folder} cannot hold the links the model folder is built from ({exc}).") from exc


def _copy_file(job: MoveJob, path: str, target: str, entry: Entry) -> None:
    partial = target + _PARTIAL
    try:
        with open(path, "rb") as reader, open(partial, "wb") as writer:
            while chunk := reader.read(_CHUNK):
                _raise_if_cancelled()
                writer.write(chunk)
                job.bytesCopied += len(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        os.utime(partial, ns=(entry.mtime_ns, entry.mtime_ns))
        if os.path.lexists(target):
            raise MoveError("changed", f"{target} appeared while copying.")
        when_free(lambda: os.replace(partial, target))
    except BaseException:
        try:
            os.unlink(partial)
        except OSError:
            pass
        raise


def _verify(old: str, new: str, plan: dict[str, Entry], links: dict[str, str]) -> None:
    """Every entry is at the new place with its size, every link leads somewhere, and the old folder is still what
    was copied."""
    for rel, entry in plan.items():
        _raise_if_cancelled()
        path = os.path.join(new, rel)
        try:
            there = _entry(path)
        except OSError as exc:
            raise MoveError("other", f"The copy of {rel} cannot be read: {exc}") from exc
        good = there.kind == entry.kind and there.size == entry.size
        if rel in links:
            good = good and _plain(there.link) == links[rel] and (
                os.path.exists(path) or not os.path.exists(os.path.join(old, rel)))
        if not good:
            raise MoveError("other", f"The copy of {rel} is not the same as the original.")
    try:
        unchanged = _scan(old, _names(old)) == plan
    except OSError:
        unchanged = False
    if not unchanged:
        raise MoveError("changed", f"{old} changed while it was copied.")


# -- deleting --------------------------------------------------------------------


def _linked(old: str, folders: list[Path]) -> set[str]:
    """What in the old folder a link in one of ``folders`` leads to. Without the old copy that link would be dead."""
    found: set[str] = set()
    for folder in folders:
        for where, dirs, files in os.walk(folder):
            for path in (os.path.join(where, name) for name in dirs + files):
                if os.path.islink(path):
                    target = Path(_plain(os.path.realpath(path)))
                    if target.is_relative_to(old):
                        found.update(target.relative_to(old).parts[:1])
    return found


def _delete(old: str, plan: dict[str, Entry]) -> list[str]:
    """Delete the copied entries and nothing else. Returns the models that stay: one with anything changed or added
    since is not touched, one with a file in use keeps what could not be deleted."""
    groups: dict[str, dict[str, Entry]] = {}
    for rel, entry in plan.items():
        groups.setdefault(rel.split(os.sep)[0], {})[rel] = entry
    left = []
    for name, entries in groups.items():
        try:
            if _scan(old, [name]) != entries:
                left.append(name)
                continue
            for rel in sorted(entries, key=lambda rel: rel.count(os.sep), reverse=True):
                path = os.path.join(old, rel)
                if entries[rel].kind == "dir":
                    os.rmdir(path)  # refuses a folder that is not empty
                elif _entry(path) == entries[rel]:
                    os.unlink(path)
                else:
                    raise OSError(f"{path} changed")
        except (OSError, MoveError):
            left.append(name)
    return left
