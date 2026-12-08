"""Variants (D0224): "Save as variant" copies a project under a new name so another cut can be tried beside it.

The copy gets a new id and folder, ``variantOf`` naming the original (a variant of a variant names the same original,
so the list groups them in one place), and a fresh history: its Undo starts at the copy. ``media/`` and the Editor's
preview copies (``cache/proxies``) are hard linked, so a variant takes no extra disk on the same drive; a file that
cannot be linked is copied. Renders, exports and the history stay with the original. Nothing in the original changes.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from backend_service.storyboard.models import Project, dump, new_project_id
from backend_service.storyboard.store import PROJECT_FILE, ProjectStore, StoreError, _encode, atomic_write

_SHARED = ("media", "cache/proxies")


def _link_tree(src_root: Path, dst_root: Path, sub: str) -> None:
    """Hard link (or copy) every regular file under ``src_root/sub`` to the same place under ``dst_root``."""
    base = (src_root / sub).resolve()
    if not base.is_dir() or not base.is_relative_to(src_root.resolve()):
        return
    for path in base.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue  # a link someone placed in the folder is not followed out of it
        if path.name.endswith(".part"):
            continue  # a copy still being written
        target = dst_root / sub / path.relative_to(base)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copyfile(path, target)


def duplicate(store: ProjectStore, project_id: str, name: str) -> Project:
    """A variant of ``project_id`` named ``name``; the new project."""
    source_folder = store.folder(project_id)
    with store.lock(project_id):
        source = store.load(project_id)
        new_id = new_project_id()
        folder = store.folder(new_id)
        try:
            for sub in ("media/audio", "cache", "history", "exports"):
                (folder / sub).mkdir(parents=True, exist_ok=True)
            for sub in _SHARED:
                _link_tree(source_folder, folder, sub)
            data = dump(source)
            data.update(id=new_id, name=name, createdAt=time.time(), revision=1, variantOf=source.variantOf or source.id,
                        batches=[], undoStack=[], redoStack=[])
            project = Project.model_validate(data)
            atomic_write(folder / PROJECT_FILE, _encode(project))
        except BaseException as exc:
            shutil.rmtree(folder, ignore_errors=True)
            if isinstance(exc, OSError):
                raise StoreError(f"Could not save the variant: {exc.strerror or exc}") from exc
            raise
    return store.load(new_id)
