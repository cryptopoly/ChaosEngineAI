"""Moves the user's chats, settings, documents and film projects to another data folder (BC-13).

The app keeps writing to the old folder until its next start, so a move is two steps: ``migrate_data_directory`` copies
and leaves a note in the new folder, and ``finish_move`` brings over, at that start, whatever changed since. Nothing is
ever deleted from the old folder. Data that was at the new place already is either used, or set aside in a
``replaced-<time>`` folder there, as the user chose: the two are never mixed into one file and never lost. Film projects
and HTML challenges are one folder each, so those of both places stand side by side.
"""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from backend_service.helpers.persistence import write_json_atomic
from backend_service.helpers.atomic_file import when_free

# Small state the user made. ``secrets.json`` and ``agent_access.json`` are left out on purpose: they stay in the
# profile folder, never in a folder that may be synced.
_MOVED_FILES = (
    "settings.json",
    "benchmark-history.json",
    "chat-sessions.json",
    "workspaces.json",
    "licence-gate.json",
    "licence-gate-audit.jsonl",
)
# Film projects are copied with their media (``project.json`` points into ``media/`` by relative path, so a project
# without it breaks, D0170) but without the render cache and exports, which can be made again.
_STORYBOARDS = "storyboards"
_STORYBOARD_SKIPPED = ("cache", "exports")
# Each holds one folder per chat, workspace, challenge or project, so two data folders merge by those.
_MOVED_FOLDERS = ("documents", "workspaces", "html-challenges", _STORYBOARDS)
# Generated media and model files: too big to copy, so they stay in the old folder and the summary names them.
_MEDIA_FOLDERS = ("images", "videos", "agent-inbox", "imported-models", "embeddings")

_NOTE = ".chaosengine-moved-from.json"
_STAGING = ".chaosengine-incoming"
# What else is the app's in the data folder. ``imported-models`` and ``embeddings`` hold models, which are the person's.
_KEPT_FOLDERS = ("images/outputs", "videos/outputs", "agent-inbox", "agent_jobs", "logs")
# Every state file, a damaged one that was set aside, the notes and the staging folder of a move, and what it replaced.
_KEPT_NAMES = re.compile(r".+\.jsonl?|\.chaosengine-.+|replaced-\d{8}-\d{6}.*", re.IGNORECASE)
_BIG_FILE = 64 * 1024 * 1024

# What ``finish_move`` could not bring over at this start, for ``data_notices``.
UNFINISHED: list[dict[str, Any]] = []


def _left_behind(old: Path) -> list[str]:
    """The media folders under ``old`` that a move does not copy (each film project's cache and exports among them)."""
    left = [str(old / name) for name in _MEDIA_FOLDERS if (old / name).is_dir()]
    storyboards = old / _STORYBOARDS
    for project in sorted(storyboards.iterdir()) if storyboards.is_dir() else ():
        left.extend(str(project / name) for name in _STORYBOARD_SKIPPED if (project / name).is_dir())
    return left


# -- comparing -------------------------------------------------------------------


def _entries(folder: Path) -> list[str]:
    """What moves, one by one: each state file, and each chat's, workspace's or project's own folder."""
    found = [name for name in _MOVED_FILES if (folder / name).is_file()]
    for name in _MOVED_FOLDERS:
        if (folder / name).is_dir():
            found += [f"{name}/{child.name}" for child in sorted((folder / name).iterdir()) if child.name != ".DS_Store"]
    return found


def is_data_folder(folder: Path) -> bool:
    """Whether the app has kept its data in ``folder``, or was told to from this start on (the note of a move, which is
    there even when nothing was copied). ``library_cache.json`` is the first file it writes for someone new. Raises
    ``OSError`` when the folder cannot be opened."""
    return any((folder / name).is_file() for name in (*_MOVED_FILES, "library_cache.json", _NOTE))


def kept_by_the_app(folder: Path) -> list[Path]:
    """The app's own files and folders that are in the data folder ``folder`` now. What else is there is the person's.
    The folder as a whole when it cannot be listed."""
    try:
        found = [name for name in os.listdir(folder) if _KEPT_NAMES.fullmatch(name)]
    except OSError:
        return [folder]
    found += [name for name in (*_MOVED_FOLDERS, *_KEPT_FOLDERS) if os.path.lexists(folder / name)]
    return [folder / name for name in found]


def _skipped_in(key: str) -> tuple[str, ...]:
    return _STORYBOARD_SKIPPED if key.startswith(f"{_STORYBOARDS}/") else ()


def _files(path: Path, skip: tuple[str, ...]) -> dict[str, os.stat_result]:
    """Every file of an entry by its path inside it ("" for an entry that is one file)."""
    if not path.is_dir():
        return {"": path.stat()}
    found = {}
    for folder, dirs, files in os.walk(path):
        if Path(folder) == path:
            dirs[:] = [name for name in dirs if name not in skip]
        for name in files:
            file = Path(folder) / name
            try:
                found[file.relative_to(path).as_posix()] = file.stat()
            except OSError:  # a file the app just replaced, or a link that leads nowhere
                continue
    return found


def _stamp(path: Path, key: str) -> str:
    """Another value once a file of the entry is written, added or removed."""
    lines = sorted(f"{rel}\0{info.st_size}\0{info.st_mtime_ns}" for rel, info in _files(path, _skipped_in(key)).items())
    return hashlib.sha256("\n".join(lines).encode("utf-8", "surrogatepass")).hexdigest()


def _same_file(a: Path, b: Path) -> bool:
    try:
        one, two = a.stat(), b.stat()
    except OSError:
        return False
    if one.st_size != two.st_size:
        return False
    apart = abs(one.st_mtime_ns - two.st_mtime_ns)  # a copy keeps the time; some drives round it to two seconds
    return apart == 0 or (one.st_size > _BIG_FILE and apart < 2_000_000_000) or filecmp.cmp(a, b, shallow=False)


def _same(a: Path, b: Path, key: str) -> bool:
    if a.is_dir() != b.is_dir():
        return False
    one, two = _files(a, _skipped_in(key)), _files(b, _skipped_in(key))
    return one.keys() == two.keys() and all(_same_file(a / rel, b / rel) for rel in one)


def _read_note(new: Path, old: Path) -> dict[str, dict[str, Any]]:
    """The entries an unfinished move from ``old`` copied, each with its two stamps right after the copy and the
    ``files`` in it that the move wrote."""
    try:
        note = json.loads((new / _NOTE).read_text(encoding="utf-8"))
        return dict(note["copied"]) if Path(note["from"]) == old else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def brings_chats(old: Path, new: Path) -> bool:
    """True when chats written to ``old`` before the next start end up in ``new``; false when ``new`` keeps its own."""
    return "chat-sessions.json" in _read_note(new, old) or not (new / "chat-sessions.json").exists()


def drop_note(folder: Path) -> None:
    """Forget an unfinished move into ``folder``: the user went back to the folder in use."""
    (folder / _NOTE).unlink(missing_ok=True)


def existing_data(old: Path, new: Path) -> dict[str, Any] | None:
    """What the app data at ``new`` holds that a move from ``old`` would have to replace or keep. ``None`` for nothing."""
    ours = _read_note(new, old)
    held = [name for name in _MOVED_FILES if (new / name).is_file()]
    held += [key for key in _entries(old) if "/" in key and (new / key).exists()]
    held = [key for key in held if key not in ours and not ((old / key).exists() and _same(old / key, new / key, key))]
    if not held:
        return None
    chats = _json(new / "chat-sessions.json")
    settings = _json(new / "settings.json")
    # A picked folder can hold a settings.json or a workspaces.json of some other program: that is not ours to use.
    other = [key for key in held if key in ("settings.json", "workspaces.json")]
    return {
        "items": held,
        "chats": len(chats) if isinstance(chats, list) else 0,
        "isAppData": len(other) < len(held) or (isinstance(settings, dict) and "modelDirectories" in settings),
    }


def other_film_projects(old: Path, new: Path) -> int:
    """How many film projects at ``new`` are neither in ``old`` nor put there by a move from it. The app shows every
    project in its folder, so these join the user's own, whichever data they choose."""
    known = {*_read_note(new, old), *_entries(old)}
    return sum(1 for file in (new / _STORYBOARDS).glob("*/project.json") if f"{_STORYBOARDS}/{file.parent.name}" not in known)


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# -- copying ---------------------------------------------------------------------


def _copy_entry(src: Path, dst: Path, key: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_dir():
        shutil.copy2(src, dst)
        return
    skip = _skipped_in(key)
    shutil.copytree(src, dst, ignore_dangling_symlinks=True,
                    ignore=lambda folder, names: [n for n in names if n in skip] if Path(folder) == src else [])


def _update_entry(src: Path, dst: Path, key: str) -> list[str]:
    """Write what changed in ``src`` over this move's own earlier copy, file by file. Returns those files."""
    written = []
    for rel in _files(src, _skipped_in(key)):
        source, target = src / rel, dst / rel
        if _same_file(source, target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".moving")
        shutil.copy2(source, partial)
        when_free(lambda: os.replace(partial, target))
        written.append(rel)
    return written


def _bring(old: Path, new: Path, *, replace: bool) -> dict[str, Any]:
    """Copy every entry of ``old`` to ``new``. All or nothing: everything is copied beside its place first, so a full
    drive leaves the new folder as it was."""
    ours = _read_note(new, old)
    here = _entries(old)
    copies, updates, aside, kept, unchanged, theirs = [], [], [], [], [], []
    for key in here:
        src, dst = old / key, new / key
        if not os.path.lexists(dst):
            copies.append(key)
        elif _same(src, dst, key):
            unchanged.append(key)
        elif key in ours:
            if _stamp(src, key) == ours[key]["src"]:
                theirs.append(key)  # changed there only, by another computer that shares the folder
            elif _stamp(dst, key) == ours[key]["dst"]:
                updates.append(key)
            else:
                aside.append(key)
                copies.append(key)
        elif replace:
            aside.append(key)
            copies.append(key)
        else:
            kept.append(key)
    if replace:
        aside += [name for name in _MOVED_FILES if (new / name).is_file() and not (old / name).is_file()]
    # Deleted by the user since the copy: this move's own copy, untouched since, would bring it back.
    aside += [key for key in ours if "/" in key and key not in here and (old / key).parent.is_dir()
              and (new / key).exists() and _stamp(new / key, key) == ours[key]["dst"]]

    staging = new / _STAGING
    shutil.rmtree(staging, ignore_errors=True)
    replaced = new / f"replaced-{time.strftime('%Y%m%d-%H%M%S')}"
    renamed: list[tuple[Path, Path]] = []
    wrote = {key: set(ours[key].get("files", [])) for key in (*updates, *unchanged) if key in ours}

    def rename(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        when_free(lambda: os.rename(src, dst))
        renamed.append((src, dst))

    try:
        for key in copies:
            _copy_entry(old / key, staging / key, key)
        for key in aside:
            rename(new / key, replaced / key)
        for key in copies:
            rename(staging / key, new / key)
            wrote[key] = set(_files(new / key, _skipped_in(key)))
        for key in updates:
            # A file deleted here since the copy, such as one document of a chat, is set aside too.
            for rel in [rel for rel in wrote[key] if not os.path.lexists(old / key / rel)]:
                rename(new / key / rel, replaced / key / rel)
                wrote[key].remove(rel)
            wrote[key].update(_update_entry(old / key, new / key, key))
    except (OSError, shutil.Error) as exc:
        for src, dst in reversed(renamed):
            os.rename(dst, src)
        raise RuntimeError(f"The data could not be copied to {new}: {exc}") from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {
        "copied": copies + updates, "kept": kept,
        "replaced": str(replaced) if any(replaced in dst.parents for _, dst in renamed) else None,
        # Stamps of both sides, so the next start can tell what changed here since, and there.
        "note": {**{key: ours[key] for key in theirs},
                 **{key: {"src": _stamp(old / key, key), "dst": _stamp(new / key, key),
                          "files": sorted(wrote.get(key, ()))} for key in (*copies, *updates, *unchanged)}},
    }


def migrate_data_directory(old: Path, new: Path, *, replace: bool = False) -> dict[str, Any]:
    """Copy the small state files and folders from ``old`` to ``new``.

    With ``replace`` the data already at ``new`` is set aside in a folder there; without it that data is kept in
    place and only what is missing is copied. Generated media and model files are not copied: ``leftBehind`` lists
    the folders that stay in ``old``. Never deletes anything from ``old``. Raises ``RuntimeError`` if ``new`` is
    not writable or the copy fails, with ``new`` as it was.
    """
    old = Path(os.path.expanduser(str(old))).resolve()
    new = Path(os.path.expanduser(str(new))).resolve()
    try:
        new.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f"Cannot create data directory {new}: {exc}") from exc

    probe = new / ".chaosengine-write-probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise RuntimeError(f"Data directory {new} is not writable: {exc}") from exc

    summary: dict[str, Any] = {
        "copied": [], "skipped": [], "kept": [], "leftBehind": [], "replaced": None, "from": str(old), "to": str(new),
    }
    if old == new:
        return summary
    if any(new.is_relative_to(old / name) for name in _MOVED_FOLDERS):
        raise RuntimeError(f"{new} is inside a folder that would be copied into it. Choose another folder.")

    done = _bring(old, new, replace=replace)
    write_json_atomic(new / _NOTE, {"from": str(old), "copied": done["note"]})
    for key in done["copied"]:
        _add_once(summary["copied"], key)
    for key in done["kept"]:  # the new folder's own, which the app will use; ``skipped`` also counts what was the same
        _add_once(summary["kept"], key)
    for key in done["kept"] + [key for key in done["note"] if key not in done["copied"]]:
        _add_once(summary["skipped"], key)
    summary["replaced"] = done["replaced"]
    summary["leftBehind"] = _left_behind(old)
    return summary


def _add_once(names: list[str], key: str) -> None:
    name = f"{key.split('/')[0]}/" if "/" in key else key
    if name not in names:
        names.append(name)


def finish_move(folder: Path) -> None:
    """At the first start in a new data folder: bring over what the app wrote to the old one after the copy.

    Tried once. A later try would put older data over what was written here since.
    """
    note = _json(folder / _NOTE)
    if not isinstance(note, dict) or not isinstance(note.get("from"), str):
        return
    old = Path(note["from"])
    try:
        if not old.is_dir():
            raise RuntimeError(f"{old} is not there")
        _bring(old, folder, replace=False)
    except (OSError, RuntimeError, KeyError, TypeError) as exc:
        UNFINISHED.append({"id": f"unfinished-{old}", "kind": "unfinishedMove", "path": str(old), "error": str(exc)})
    try:
        drop_note(folder)
    except OSError:
        pass
