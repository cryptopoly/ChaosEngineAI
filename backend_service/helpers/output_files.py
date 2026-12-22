"""Which files one saved picture or clip is made of: its metadata file and the media file saved beside it.

Both are written together under the same name (``<day>/<id>.json`` and ``<day>/<id>.<type>``). The id comes from an
address and the metadata is user data, so neither is ever used as a pattern or as a path to a file.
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


def media_beside(metadata_path: Path, named: Any, types: Collection[str], default: str) -> Path:
    """The media file saved with ``metadata_path``. Of the path the metadata names only the type counts: after a move
    it still names the old folder, and a changed one could name any file."""
    suffix = Path(str(named or "")).suffix
    return metadata_path.with_suffix(suffix if suffix.lower() in types else default)
