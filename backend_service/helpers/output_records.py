"""One id per card in a gallery, and which kind of file a card stands for.

Two saved pictures or clips can hold the same id: old versions could give it out again on another day, and a folder
copied inside the outputs folder holds every id twice. With one address for both, the page showed one of them on two
cards and a delete took the other. The lists therefore give each of them an id of its own, ``<id>~<mark>``, where the
mark comes from the place of its metadata file. An id that is there once stays as it is.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

_SEPARATOR = "~"


def _mark(record: dict[str, Any], outputs_dir: Path) -> str:
    place = Path(str(record["metadataPath"])).relative_to(outputs_dir).as_posix()
    return hashlib.sha256(place.encode("utf-8", "surrogatepass")).hexdigest()[:12]


def with_own_ids(records: list[dict[str, Any]], outputs_dir: Path) -> list[dict[str, Any]]:
    """``records`` (each with the ``metadataPath`` it was read from) with no id twice."""
    times = Counter(str(record.get("artifactId") or "") for record in records)
    return [
        record if times[(saved := str(record.get("artifactId") or ""))] == 1 or not saved
        else {**record, "artifactId": f"{saved}{_SEPARATOR}{_mark(record, outputs_dir)}"}
        for record in records
    ]


def saved_id(artifact_id: str) -> str:
    """The id in the metadata file, from an id a list gave out."""
    return artifact_id.rpartition(_SEPARATOR)[0] or artifact_id


def is_meant(record: dict[str, Any], artifact_id: str, outputs_dir: Path) -> bool:
    """Whether ``artifact_id`` is this record: by the id it holds, or by the one a list gave it (which stays good when
    it is the last one left)."""
    held = str(record.get("artifactId") or "")
    if not held or held not in (artifact_id, saved_id(artifact_id)):
        return False
    return held == artifact_id or artifact_id == f"{held}{_SEPARATOR}{_mark(record, outputs_dir)}"


def named_as_other_kind(metadata_path: Path, own: str, other: str) -> Any:
    """What the metadata names under ``other`` when it names nothing under ``own`` (``imagePath`` and ``videoPath``):
    with one outputs folder for pictures and clips, each gallery lists the other kind too."""
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload.get(other) if isinstance(payload, dict) and not payload.get(own) else None
