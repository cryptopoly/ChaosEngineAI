"""Which files one saved picture or clip is made of: its metadata file and the media file saved beside it.

Both are written together under the same name (``<day>/<id>.json`` and ``<day>/<id>.<type>``). The id comes from an
address and the metadata is user data, so neither is ever used as a pattern, or as a path to a file outside the
outputs folder.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any


def metadata_files(artifact_id: str, outputs_dir: Path) -> list[Path]:
    """The metadata files with exactly this name; ``*``, ``..`` or an empty id finds none."""
    if not outputs_dir.exists():
        return []
    return [path for path in outputs_dir.rglob("*.json") if path.stem == artifact_id]


def metadata_to_delete(artifact_id: str, shown: dict[str, Any] | None, outputs_dir: Path) -> Path | None:
    """The one metadata file a delete is about. A folder copied inside the outputs folder holds the same ids again:
    only the output ``shown`` under this id goes. With none shown, its metadata cannot be read."""
    if shown is not None:
        return Path(str(shown["metadataPath"]))
    return next(iter(metadata_files(artifact_id, outputs_dir)), None)


def media_beside(metadata_path: Path, named: Any, types: Collection[str], default: str) -> Path:
    """The media file saved with ``metadata_path``. Of the path the metadata names only the type counts: after a move
    it still names the old folder, and a changed one could name any file."""
    suffix = Path(str(named or "")).suffix
    return metadata_path.with_suffix(suffix if suffix.lower() in types else default)


def saved_path(metadata_path: Path, named: Any, types: Collection[str], default: str, outputs_dir: Path) -> str | None:
    """Where a saved output's media file is: beside its metadata, else where the metadata says when that lies inside
    the outputs folder (it may be gone from there), else None. A link is given as it is: resolve it before sending."""
    beside = media_beside(metadata_path, named, types, default)
    if beside.is_file():
        return str(beside)
    try:
        path = Path(str(named or ""))
        inside = path.suffix.lower() in types and path.resolve().is_relative_to(outputs_dir.resolve())
    except (OSError, RuntimeError, ValueError):  # ValueError: a null character in the path
        return None
    return str(named) if inside else None
