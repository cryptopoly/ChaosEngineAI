"""Which files and folders the app may delete as models (MS-01).

A path counts only after it is resolved and proved to lie inside a model folder of this app.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from backend_service.helpers.hf_cache_paths import model_directory_roots


class NotDeletable(ValueError):
    """The path may not be deleted. Its text says why."""


def deletable_path(raw: str, directories: Iterable[Any] | None, private: Iterable[Path] = ()) -> Path:
    """The real path behind ``raw`` when it is inside an enabled one of the model folders ``directories``.

    Links are resolved first, so a link that leads out of the folder is refused like any other path outside it. Also
    refused: a model folder itself and any folder that holds one (also a disabled one), and whatever holds or belongs
    to one of the ``private`` folders, where the person's chats and settings are. ``FileNotFoundError`` when nothing
    is there.
    """
    try:
        target = Path(os.path.expanduser(raw)).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise FileNotFoundError(raw) from exc
    directories = list(directories or [])
    roots = _resolved(root for _entry, root in model_directory_roots(directories, enabled_only=False))
    if any(_holds(target, root) for root in roots):
        raise NotDeletable("Refusing to delete a configured model directory. Only files/subdirectories inside it may be "
                           "removed.")
    inside = [root for root in _resolved(root for _entry, root in model_directory_roots(directories))
              if root in target.parents]
    if not inside:
        raise NotDeletable(f"Refusing to delete {target}: not inside any configured model directory.")
    for folder in _resolved(private):
        # A model folder inside the data folder (``imported-models``) is still a model folder.
        if _holds(target, folder) or (folder in target.parents and not any(folder in root.parents for root in inside)):
            raise NotDeletable(f"Refusing to delete {target}: chats and settings are kept there.")
    return target


def _resolved(folders: Iterable[Path]) -> list[Path]:
    found = []
    for folder in folders:
        try:
            found.append(folder.resolve())
        except (OSError, RuntimeError):
            continue
    return found


def _holds(target: Path, folder: Path) -> bool:
    """Whether ``folder`` is ``target`` or lies inside it, in whatever spelling (capitals differ on a Mac and on
    Windows)."""
    for path in (folder, *folder.parents):
        if path == target:
            return True
        try:
            if os.path.samefile(path, target):
                return True
        except OSError:  # not there now, such as a folder on a drive that is not connected
            continue
    return False
