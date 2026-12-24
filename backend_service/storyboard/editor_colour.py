"""Colour matching in the clip editor (D0246): a person's own clips stay as they are.

A new project of the editor starts with matching off (``store.create``). An older one was made with Medium; the start-up
pass switches it off when the history shows that nobody ever chose a colour setting in it. What cannot be told stays: a
copy, an imported bundle, a history that is shortened or cannot be read."""

from __future__ import annotations

import json
from pathlib import Path

from backend_service.storyboard.models import ColourSettings, Project


def never_chosen(project: Project, folder: Path) -> bool:
    if not project.editor or project.variantOf is not None or project.export.colour != ColourSettings():
        return False
    files = sorted((folder / "history").glob("*.json"))
    if project.revision > 1 and (not files or files[0].stem != f"{2:08d}"):
        return False  # its first changes are no longer there
    began = {"shots": bool(project.shots), "audio": bool(project.audio)}  # what it was made with: a bundle comes in full
    seen: set[str] = set()
    for path in files:
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            before, after = entry["before"], entry["after"]
            for key in began.keys() & before.keys() - seen:
                began[key] = bool(before[key]["order"])
                seen.add(key)
            if (before.get("export") or {}).get("colour") != (after.get("export") or {}).get("colour"):
                return False
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
    return not any(began.values())
