"""Changes to the list of model folders in Settings (MS-18).

One change at a time, applied to the list as it is saved now: a window that sent its whole list would take out what
another window added meanwhile.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from backend_service.helpers.hf_cache_paths import model_directory_root


def changed_directories(current: list[dict[str, Any]], change: dict[str, Any]) -> list[dict[str, Any]]:
    """``current`` with one ``change`` (``ModelDirectoryChange``): a folder added, edited or taken out."""
    if change["action"] == "remove":  # one that another window took out already is what was asked for
        return [entry for entry in current if entry["id"] != change["id"]]
    path = change["path"].strip() if change["path"] is not None else None
    if change["action"] == "add":
        check_directory(path or "", current)
        return [*current, {"id": f"user-{time.time_ns() // 1_000_000}", "label": change["label"], "path": path}]
    if not any(entry["id"] == change["id"] for entry in current):
        raise _refused("gone", "This folder is no longer in the list. Another window may have removed it.", 404)
    changes = {"enabled": change["enabled"], "path": path}
    changes = {key: value for key, value in changes.items() if value is not None}
    if "path" in changes:
        check_directory(changes["path"], [entry for entry in current if entry["id"] != change["id"]])
    return [{**entry, **changes} if entry["id"] == change["id"] else entry for entry in current]


def check_list(entries: list[dict[str, Any]], current: list[dict[str, Any]]) -> None:
    """The same rules for a program that sends the whole list. What is saved already stays as it is."""
    known = {entry["path"] for entry in current}
    for index, entry in enumerate(entries):
        if entry["path"].strip() not in known:
            check_directory(entry["path"].strip(), entries[:index] + entries[index + 1:])


def check_directory(path: str, others: list[dict[str, Any]]) -> None:
    """Refuse what is no folder to scan. One that is not there now stays allowed: its drive may not be connected."""
    folder = Path(os.path.expanduser(path))
    if not folder.is_absolute():
        raise _refused("relative", "Enter the full path of the folder, or start it with ~.")
    try:
        if folder.exists() and not folder.is_dir():
            raise _refused("file", "This is a file, not a folder. Choose the folder the file is in.")
    except OSError:
        pass
    for entry in others:
        if _same_folder(folder, model_directory_root(entry)):
            raise _refused("listed", f"This folder is in the list already, as {entry['label']}.", 409, name=entry["label"])


def _same_folder(one: Path, other: Path) -> bool:
    try:
        return one.resolve() == other.resolve() or os.path.samefile(one, other)
    except (OSError, RuntimeError):
        return False


def _refused(key: str, message: str, status: int = 400, **values: Any) -> HTTPException:
    # ``say``: the page has the sentence in all its languages (``backendErrorText``).
    return HTTPException(status_code=status, detail={
        "message": message, "localized": message, "say": {"key": f"modelDirectory.{key}", **values}})
