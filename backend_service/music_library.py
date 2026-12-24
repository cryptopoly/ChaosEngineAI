"""Music Library: generated tracks, one JSON file and one audio file per item.

Each item is ``<music data>/library/<id>.json`` plus ``<id>.flac``. IDs are made here and checked with
``is_valid_id`` before any path is built, audio extensions come from a fixed list, and the only way
in is ``create`` (which moves a file the backend itself produced), so every path built from an item is
inside the library folder. List, get, rename, tag and delete, like the Voice Library.

A finished track the library cannot take (a full disk, a folder without write access) is kept as
``<music data>/tmp/<id>.flac``, or in its run's folder while the disk has no room for a rename, until ``save_unsaved`` or
``delete_unsaved``: the run that made it took minutes.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from backend_service import music_env
from backend_service.helpers.atomic_file import write_atomic

logger = logging.getLogger(__name__)

_ID_PATTERN = re.compile(r"^\d+_[0-9a-f]{8}$")
_TAG_PATTERN = re.compile(r"^[^\x00-\x1f]{1,40}$")
AUDIO_EXTENSIONS = (".flac", ".wav")
KINDS = ("track", "sound")
MAX_TAGS = 20
_LOCK = threading.Lock()
# Finished tracks the library did not take, by id, with the ``path`` of the audio. Each also has a note for the next start
# of the app, as soon as the disk takes one.
_KEPT: dict[str, dict[str, Any]] = {}


class TrackNotSaved(RuntimeError):
    """The track is made and kept (``item``, with the reason in ``saveError``), but it is not in the library."""

    def __init__(self, item: dict[str, Any]) -> None:
        super().__init__(f"The audio is made but could not be saved: {item['saveError']['text']}. "
                         "It is kept: save it again from Music and Audio > Library.")
        self.item = item


def library_dir() -> Path:
    path = music_env.library_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_valid_id(item_id: str) -> bool:
    return bool(_ID_PATTERN.fullmatch(str(item_id)))


def _new_id() -> str:
    return f"{int(time.time())}_{uuid.uuid4().hex[:8]}"


def _meta_path(item_id: str) -> Path:
    if not is_valid_id(item_id):
        raise ValueError("Invalid item id.")
    return library_dir() / f"{item_id}.json"


def _write(meta: dict[str, Any]) -> None:
    write_atomic(_meta_path(meta["id"]), json.dumps(meta))


def clean_tags(tags: list[Any]) -> list[str]:
    """Trimmed, de-duplicated, at most ``MAX_TAGS`` tags of up to 40 printable characters."""
    seen: list[str] = []
    for raw in tags:
        tag = " ".join(str(raw).split())
        if tag and _TAG_PATTERN.fullmatch(tag) and tag.lower() not in {t.lower() for t in seen}:
            seen.append(tag)
    return seen[:MAX_TAGS]


def _title_from(text: str, fallback: str = "Untitled track") -> str:
    return " ".join(text.split())[:60].strip() or fallback


def create(fields: dict[str, Any], audio_file: Path, audio_ext: str = ".flac") -> dict[str, Any]:
    """Save a new track; ``audio_file`` (written by the worker) is moved into the library.

    Raises ``TrackNotSaved`` when the library cannot take it; the audio is kept then."""
    from backend_service.helpers.provenance import stamp

    fields = stamp(fields)
    ext = audio_ext.lower()
    if ext not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio type {ext!r}.")
    now = int(time.time())
    caption = str(fields.get("caption") or "")
    kind = fields.get("kind") if fields.get("kind") in KINDS else "track"
    item: dict[str, Any] = {
        "id": _new_id(),
        "kind": kind,
        "title": str(fields.get("title") or _title_from(caption, "Untitled sound" if kind == "sound" else "Untitled track"))[:200],
        "caption": caption,
        "lyrics": str(fields.get("lyrics") or ""),
        "tags": clean_tags(list(fields.get("tags") or [])),
        "createdAt": now,
        "updatedAt": now,
        "audio": ext,
    }
    for key in ("model", "modelName", "engine", "seed", "steps", "durationS", "sampleRate", "channels", "bpm", "key",
                "instrumental", "variation", "jobSeconds", "peakFootprintGb", "source", "sizeBytes", "tagged", "loop", "licence", "projectId", "projectName", "shotId"):
        if fields.get(key) is not None:
            item[key] = fields[key]
    export_dir = str(fields.get("exportDir") or "").strip()
    with _LOCK:
        try:
            return _store(item, audio_file, export_dir)
        except OSError as exc:
            raise TrackNotSaved(_keep(item, audio_file, export_dir, exc)) from exc


def _store(item: dict[str, Any], audio_file: Path, export_dir: str) -> dict[str, Any]:
    """Write the item, then move the audio in. An error leaves nothing of it in the library and ``audio_file`` in place:
    the audio goes last, so that only deletes undo it, the one thing that works on a full disk."""
    ext = item["audio"]
    saved = {**item, "sizeBytes": audio_file.stat().st_size}
    written = [library_dir() / f"{item['id']}{ext}", _meta_path(item["id"])]
    try:
        if export_dir:
            try:
                written.append(export_copy(audio_file, export_dir, item["title"], ext))
                saved["exportPath"] = str(written[-1])
            except (OSError, ValueError) as exc:
                saved["exportError"] = str(exc)
        _write(saved)
        shutil.move(str(audio_file), str(written[0]))
    except OSError:
        for path in written:
            with suppress(OSError):
                path.unlink()
        raise
    return saved


# ---------------------------------------------------------------------------
# Finished tracks the library did not take
# ---------------------------------------------------------------------------

def _save_error(exc: OSError) -> dict[str, str]:
    if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)) or getattr(exc, "winerror", None) in (39, 112):
        code = "disk-full"
    elif isinstance(exc, PermissionError) or exc.errno == errno.EROFS:
        code = "not-writable"
    else:
        code = "other"
    return {"code": code, "text": str(exc)}


def _kept_path(item_id: str, ext: str) -> Path:
    if not is_valid_id(item_id) or ext not in (*AUDIO_EXTENSIONS, ".json"):
        raise ValueError("Invalid item id.")
    return music_env.tmp_dir().resolve() / f"{item_id}{ext}"


def _keep(item: dict[str, Any], audio_file: Path, export_dir: str, exc: OSError) -> dict[str, Any]:
    if not audio_file.is_file():
        raise exc
    kept = {**item, "saveError": _save_error(exc), "exportDir": export_dir, "path": audio_file.resolve()}
    _KEPT[item["id"]] = kept
    _settle(kept)
    logger.warning("A finished %s could not be saved and is kept as %s: %s", item["kind"], kept["path"], exc)
    return _public(kept)


def _settle(kept: dict[str, Any]) -> None:
    """Put the audio beside its run's folder, with a note for the next start of the app. A full disk may take neither:
    the audio then stays where it is, and reading the list tries again."""
    kept_file = _kept_path(kept["id"], kept["audio"])
    with suppress(OSError):
        if kept["path"] != kept_file:
            os.replace(kept["path"], kept_file)
            run_folder, kept["path"] = kept["path"].parent, kept_file
            _drop_empty(run_folder)
        write_atomic(_kept_path(kept["id"], ".json"), json.dumps({k: v for k, v in kept.items() if k != "path"}))


def _drop_empty(run_folder: Path) -> None:
    """A run's folder goes with the last track that had to stay in it. The run may still have others to save."""
    if run_folder != music_env.tmp_dir().resolve():
        with suppress(OSError):
            run_folder.rmdir()


def clear_run_folder(folder: Path) -> None:
    """Delete the folder of a run that is over, unless a finished track had to stay in it."""
    with _LOCK:
        if not any(kept["path"].parent == folder.resolve() for kept in _KEPT.values()):
            shutil.rmtree(folder, ignore_errors=True)


def _public(kept: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in kept.items() if key not in ("exportDir", "path")}


def _read_kept() -> dict[str, dict[str, Any]]:
    """The tracks kept by this start of the app and by earlier ones, whose audio is still there."""
    for path in music_env.tmp_dir().glob("*.json"):
        if path.stem in _KEPT or not is_valid_id(path.stem):
            continue
        try:
            note = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(note, dict) and note.get("id") == path.stem and note.get("audio") in AUDIO_EXTENSIONS:
            _KEPT[path.stem] = {**note, "path": _kept_path(path.stem, note["audio"])}
    there = {item_id: kept for item_id, kept in _KEPT.items() if kept["path"].is_file()}
    for item_id, kept in there.items():
        if not _kept_path(item_id, ".json").is_file():
            _settle(kept)
    return there


def _forget(item_id: str) -> None:
    _drop_empty(_KEPT.pop(item_id)["path"].parent)
    with suppress(OSError):
        _kept_path(item_id, ".json").unlink(missing_ok=True)


def unsaved_items() -> list[dict[str, Any]]:
    """Finished tracks that wait to be saved, newest first."""
    with _LOCK:
        return sorted((_public(kept) for kept in _read_kept().values()), key=lambda m: (m.get("createdAt", 0), m["id"]), reverse=True)


def save_unsaved(item_id: str) -> dict[str, Any] | None:
    """Save a kept track now; None when there is none with this id. Raises ``TrackNotSaved`` when it still fails."""
    with _LOCK:
        kept = _read_kept().get(item_id)
        if kept is None:
            return None
        item = {key: value for key, value in kept.items() if key not in ("exportDir", "saveError", "path")}
        audio_file, export_dir = kept["path"], str(kept.get("exportDir") or "")
        try:
            saved = _store(item, audio_file, export_dir)
        except OSError as exc:
            raise TrackNotSaved(_keep(item, audio_file, export_dir, exc)) from exc
        _forget(item_id)
    return saved


def delete_unsaved(item_id: str) -> bool:
    with _LOCK:
        kept = _read_kept().get(item_id)
        if kept is None:
            return False
        kept["path"].unlink(missing_ok=True)
        _forget(item_id)
    return True


_RESERVED_NAMES = {"con", "prn", "aux", "nul", *(f"com{n}" for n in range(1, 10)), *(f"lpt{n}" for n in range(1, 10))}


def safe_file_stem(title: str, fallback: str = "track") -> str:
    """A file name (without extension) made from a title: no separators or control characters, no leading
    dots, at most 80 characters, never a Windows device name."""
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", " ".join(str(title).split()))
    stem = re.sub(r"_+", "_", stem).strip(" ._")[:80].strip(" ._")
    if not stem or stem.lower() in _RESERVED_NAMES:
        return fallback
    return stem


def validate_output_dir(raw: str) -> Path:
    """The folder a person chose to save tracks into: absolute, made if missing, a folder, writable.
    Raises ``ValueError`` with a sentence for the person."""
    text = str(raw).strip()
    if not text or "\x00" in text:
        raise ValueError("Choose a folder.")
    try:
        path = Path(text).expanduser()
        if not path.is_absolute():
            raise ValueError("The folder must be a full path.")
        path = path.resolve()
        if path.parent == path:
            raise ValueError("Choose a folder, not the top of a drive.")
        if path.exists() and not path.is_dir():
            raise ValueError("That path is a file, not a folder.")
        path.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"The folder cannot be used: {exc}") from exc
    if not os.access(path, os.W_OK):
        raise ValueError("The app cannot write to that folder.")
    return path


def export_copy(source: Path, export_dir: str, title: str, ext: str) -> Path:
    """Copy ``source`` into ``export_dir`` as ``<safe title><ext>`` (``(2)``, ``(3)`` ... when taken)."""
    folder = validate_output_dir(export_dir)
    stem = safe_file_stem(title)
    for n in range(1, 1000):
        target = folder / f"{stem}{'' if n == 1 else f' ({n})'}{ext}"
        if target.resolve().parent != folder:
            raise ValueError("Invalid file name.")
        try:
            with open(target, "xb") as out, open(source, "rb") as src:
                shutil.copyfileobj(src, out)
            return target
        except FileExistsError:
            continue
        except OSError:
            with suppress(OSError):
                target.unlink()  # no cut-off track in the person's folder
            raise
    raise ValueError("Too many files with that name.")


def get(item_id: str) -> dict[str, Any] | None:
    if not is_valid_id(item_id):
        return None
    try:
        meta = json.loads(_meta_path(item_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) and meta.get("id") == item_id else None


def list_items(query: str = "", tag: str = "") -> list[dict[str, Any]]:
    """Items newest first; ``query`` matches title, caption and tags; ``tag`` must be one of its tags."""
    needle = query.strip().lower()
    wanted_tag = tag.strip().lower()
    items = []
    for path in library_dir().glob("*.json"):
        if not is_valid_id(path.stem):
            continue
        meta = get(path.stem)
        if meta is None:
            continue
        tags = [str(t) for t in meta.get("tags") or []]
        if wanted_tag and wanted_tag not in {t.lower() for t in tags}:
            continue
        haystack = f"{meta.get('title', '')}\n{meta.get('caption', '')}\n{' '.join(tags)}".lower()
        if needle and needle not in haystack:
            continue
        items.append(meta)
    items.sort(key=lambda m: (m.get("createdAt", 0), m.get("id", "")), reverse=True)
    return items


def update(item_id: str, *, title: str | None = None, tags: list[Any] | None = None) -> dict[str, Any] | None:
    """Rename and / or replace the tags."""
    with _LOCK:
        meta = get(item_id)
        if meta is None:
            return None
        if title is not None:
            meta["title"] = " ".join(title.split())[:200] or meta.get("title") or "Untitled track"
        if tags is not None:
            meta["tags"] = clean_tags(tags)
        meta["updatedAt"] = int(time.time())
        _write(meta)
    return meta


def set_origin(item_id: str, *, project_id: str, project_name: str = "") -> dict[str, Any] | None:
    """Mark an item as made for a Studio project (``projectId`` / ``projectName``), so the project lists it."""
    with _LOCK:
        meta = get(item_id)
        if meta is None:
            return None
        meta["projectId"] = str(project_id)
        meta["projectName"] = " ".join(str(project_name).split())[:200]
        _write(meta)
    return meta


def audio_path(item_id: str) -> Path | None:
    meta = get(item_id)
    ext = (meta or {}).get("audio")
    if ext not in AUDIO_EXTENSIONS:
        return None
    path = library_dir() / f"{item_id}{ext}"
    return path if path.is_file() else None


def delete(item_id: str) -> bool:
    with _LOCK:
        if get(item_id) is None:
            return False
        path = audio_path(item_id)
        if path is not None:
            path.unlink(missing_ok=True)
        _meta_path(item_id).unlink(missing_ok=True)
    return True


def disk_bytes() -> int:
    return sum(p.stat().st_size for p in library_dir().iterdir() if p.is_file())
