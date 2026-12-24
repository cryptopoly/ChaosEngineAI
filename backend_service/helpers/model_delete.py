"""Which files and folders the app may delete as models (MS-01).

A path counts only after it is resolved and proved to lie inside a model folder of this app.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from backend_service.helpers.data_folder import kept_by_the_app
from backend_service.helpers.hf_cache_paths import model_directory_roots


class NotDeletable(ValueError):
    """The path may not be deleted. Its text says why."""


def deletable_path(raw: str, directories: Iterable[Any] | None, *, data: Path | None = None,
                   profile: Path | None = None) -> Path:
    """The real path behind ``raw`` when it is inside an enabled one of the model folders ``directories``.

    Links are resolved first, so a link that leads out of the folder is refused like any other path outside it. Also
    refused: a model folder itself and any folder that holds one (also a disabled one), and the app's own files, with
    whatever holds them: in the ``data`` folder those it keeps there, for the person may have chosen one folder for
    chats and models, and in the ``profile`` folder everything. ``FileNotFoundError`` when nothing is there.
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
    own = _resolved([*([profile] if profile else []), *(kept_by_the_app(data) if data else [])])

    def belongs_to_the_app(folder: Path) -> bool:
        # A model folder inside one of the app's (``imported-models``) is still a model folder.
        return _holds(folder, target) and not any(_holds(folder, root) and not _same(folder, root) for root in inside)

    if (data and _holds(target, data)) or any(_holds(target, folder) or belongs_to_the_app(folder) for folder in own):
        raise NotDeletable(f"Refusing to delete {target}: the app keeps its own files there.")
    return target


def _resolved(folders: Iterable[Path]) -> list[Path]:
    found = []
    for folder in folders:
        try:
            found.append(folder.resolve())
        except (OSError, RuntimeError):
            continue
    return found


def _holds(folder: Path, path: Path) -> bool:
    """Whether ``path`` is ``folder`` or lies inside it."""
    return any(_same(folder, part) for part in (path, *path.parents))


def _same(one: Path, other: Path) -> bool:
    """Also in another spelling: capitals, and on a Mac the two ways to write an accented letter."""
    if one == other:
        return True
    try:
        a, b = one.stat(), other.stat()
    except OSError:  # not there now, such as a folder on a drive that is not connected
        return False
    return a.st_ino != 0 and os.path.samestat(a, b)  # some cloud drives on Windows number every file 0
