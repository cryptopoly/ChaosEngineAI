"""Free the disk space of discarded takes that no Undo or Redo can bring back (B1510).

A discarded take (``remove_takes``, a removed shot) keeps its files, so Undo brings it back whole. Undo and Redo replay
history entries, and replaying an older entry also brings back any take its side names (``store._merge_item`` never
drops one). So a take folder ``media/<shot>/<take>/`` is freed only when its take id is written nowhere: not in
``project.json`` (its shots, takes and batch records) and not in any history entry from the oldest revision still on
the Undo or Redo stack onwards. Nothing is freed while a batch of the project is waiting or running, when a history
entry cannot be read, or outside the project's own ``media`` folder; links are never followed.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend_service.storyboard.models import Project

_TAKE_DIR = re.compile(r"^t_[0-9a-f]{8}$")  # ``new_id("t")``


def _reachable_text(project: Project, folder: Path, project_text: str) -> str | None:
    """Everything an Undo or Redo could still read, as one text; None when a history entry cannot be read."""
    texts = [project_text]
    stacks = [*project.undoStack, *project.redoStack]
    history = folder / "history"
    if stacks and history.is_dir():
        oldest = min(stacks)
        for entry in history.glob("*.json"):
            try:
                if entry.stem.isdigit() and int(entry.stem) < oldest:
                    continue  # older than anything Undo can reach
                texts.append(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None  # cannot tell what it names: free nothing
    return "\n".join(texts)


def free_unreachable(project: Project, folder: Path, project_text: str) -> list[str]:
    """Delete the files of take folders no Undo can reach; returns the freed folders (``media/<shot>/<take>``)."""
    from backend_service.storyboard.store import LIVE_BATCHES

    if any(b.id in LIVE_BATCHES or b.state in ("queued", "running") for b in project.batches):
        return []  # a run may be reading a take's picture or writing a new one
    media = folder / "media"
    if media.is_symlink() or not media.is_dir():
        return []
    root = media.resolve()
    reachable = _reachable_text(project, folder, project_text)
    if reachable is None:
        return []
    freed: list[str] = []
    for shot_dir in sorted(media.iterdir()):
        if shot_dir.is_symlink() or not shot_dir.is_dir():
            continue
        for take_dir in sorted(shot_dir.iterdir()):
            name = take_dir.name
            if not _TAKE_DIR.match(name) or name in reachable or take_dir.is_symlink() or not take_dir.is_dir():
                continue
            if not take_dir.resolve().is_relative_to(root):
                continue
            files = list(take_dir.iterdir())
            if any(f.is_symlink() or not f.is_file() for f in files):
                continue  # not a folder the app wrote: leave it whole
            try:
                for f in files:
                    f.unlink()
                take_dir.rmdir()
            except OSError:
                continue  # a file held open (Windows): tried again next time
            freed.append(f"media/{shot_dir.name}/{name}")
    return freed
