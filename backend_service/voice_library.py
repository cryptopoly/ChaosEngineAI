"""Voice Library: saved transcripts and generated speech.

Each item is ``~/.chaosengine/voice/library/<id>.json``, plus ``<id><ext>``
when it has audio (the recording or file a transcript came from, or the
generated speech). IDs are made here and never taken from the caller, and
audio extensions come from a fixed list, so file paths built from an item
are always inside the library folder.

Items saved by the old Gallery (``voice/gallery``) move here on first use.

Cloned voices are items of kind ``clone`` (the voice sample, its transcript and the permission record
under ``consent``). They are left out of the normal list unless asked for by kind.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from backend_service import voice_env
from backend_service.helpers.atomic_file import write_atomic

_ID_PATTERN = re.compile(r"^\d+_[0-9a-f]{8}$")
AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".webm",
    ".mp4", ".mov", ".mkv", ".m4v", ".aiff", ".aif", ".caf",
}
KINDS = ("transcript", "speech", "clone")
# The voice a speech item was made with, for the Library's voice filter (D-73 L1).
VOICE_KINDS = ("builtin", "preset", "design", "clone")
_QUICK_VOICE_ID = re.compile(r"^[a-z]{2}_[a-z]+$")
_EDITABLE = ("title", "text", "segments", "speakers")
_PREVIEW_CHARS = 300
_LOCK = threading.Lock()


def library_dir() -> Path:
    path = voice_env.VOICE_DATA_DIR / "library"
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_valid_id(item_id: str) -> bool:
    # fullmatch: ``$`` alone also matches before a trailing newline.
    return bool(_ID_PATTERN.fullmatch(item_id))


def _new_id() -> str:
    return f"{int(time.time())}_{uuid.uuid4().hex[:8]}"


def _meta_path(item_id: str) -> Path:
    return library_dir() / f"{item_id}.json"


def _write(meta: dict[str, Any]) -> None:
    write_atomic(_meta_path(meta["id"]), json.dumps(meta))


def _title_from(text: str, fallback: str) -> str:
    line = " ".join(text.split())[:60].strip()
    return line or fallback


def _migrate_gallery() -> None:
    """Move items from the old Gallery folder into the library, once."""
    old = voice_env.VOICE_DATA_DIR / "gallery"
    if not old.is_dir():
        return
    for meta_file in old.glob("*.json"):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            item_id = str(meta.get("id", ""))
            if not is_valid_id(item_id):
                continue
            audio = old / f"{item_id}.wav"
            kind = "speech" if meta.get("kind") == "audio" else "transcript"
            text = str(meta.get("text") or "")
            item = {
                "id": item_id,
                "kind": kind,
                "title": _title_from(text, kind.title()),
                "text": text,
                "createdAt": int(meta.get("createdAt") or time.time()),
                "updatedAt": int(meta.get("createdAt") or time.time()),
                "audio": None,
                "voice": meta.get("voice"),
                "segments": [],
                "speakers": {},
            }
            if audio.is_file():
                shutil.move(str(audio), str(library_dir() / f"{item_id}.wav"))
                item["audio"] = ".wav"
            _write(item)
            meta_file.unlink()
        except (OSError, ValueError):
            continue
    try:
        old.rmdir()
    except OSError:
        pass


def create(
    kind: str,
    fields: dict[str, Any],
    audio_file: Path | None = None,
    audio_ext: str | None = None,
) -> dict[str, Any]:
    """Save a new item; ``audio_file`` is moved into the library. An ``OSError`` leaves nothing of it behind."""
    if kind not in KINDS:
        raise ValueError(f"Unknown item kind {kind!r}.")
    from backend_service.helpers.provenance import stamp

    fields = stamp(fields)
    ext = (audio_ext or "").lower()
    if audio_file is not None and ext not in AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio type {ext!r}.")
    if kind == "clone" and (audio_file is None or not fields.get("consent")):
        raise ValueError("A cloned voice needs its voice sample and permission record.")
    now = int(time.time())
    text = str(fields.get("text") or "")
    item: dict[str, Any] = {
        "id": _new_id(),
        "kind": kind,
        "title": str(fields.get("title") or _title_from(text, kind.title()))[:200],
        "text": text,
        "createdAt": now,
        "updatedAt": now,
        "audio": None,
        "segments": fields.get("segments") or [],
        "speakers": fields.get("speakers") or {},
    }
    # ``voiceName`` and ``voiceKind`` (builtin / preset / design / clone) name the voice of saved speech; items saved
    # before they existed have only ``voice`` (the id), and the Library works the name out from it.
    for key in ("language", "model", "voice", "voiceName", "voiceKind", "durationS", "source", "task", "speed",
                "clonedVoice", "cloneVoiceId", "projectId", "projectName", "shotId"):
        if fields.get(key) is not None:
            item[key] = fields[key]
    if kind == "clone":
        item["consent"] = dict(fields["consent"])
    with _LOCK:
        audio = library_dir() / f"{item['id']}{ext}" if audio_file is not None else None
        try:
            if audio is not None:
                shutil.move(str(audio_file), str(audio))
                item["audio"] = ext
            _write(item)
        except OSError:
            if audio is not None:
                with suppress(OSError):
                    audio.unlink(missing_ok=True)
            raise
    return item


def get(item_id: str) -> dict[str, Any] | None:
    try:
        return json.loads(_meta_path(item_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _summary(meta: dict[str, Any]) -> dict[str, Any]:
    summary = {k: v for k, v in meta.items() if k not in ("segments", "text")}
    text = str(meta.get("text") or "")
    summary["preview"] = text[:_PREVIEW_CHARS]
    summary["speakerCount"] = len({s.get("speaker") for s in meta.get("segments", []) if s.get("speaker") is not None})
    return summary


def voice_kind_of(meta: dict[str, Any]) -> str | None:
    """A speech item's voice kind; older items (before ``voiceKind`` was saved) from the clone flag or a quick-voice id."""
    if meta.get("kind") != "speech":
        return None
    if meta.get("voiceKind") in VOICE_KINDS:
        return str(meta["voiceKind"])
    if meta.get("clonedVoice") or str(meta.get("voice") or "").startswith("clone:"):
        return "clone"
    return "builtin" if _QUICK_VOICE_ID.match(str(meta.get("voice") or "")) else None


def list_items(query: str = "", kind: str = "", voice_kind: str = "") -> list[dict[str, Any]]:
    """Summaries, newest first; ``query`` matches title and text, case-insensitive; ``voice_kind`` keeps speech made
    with that kind of voice (transcripts drop out)."""
    _migrate_gallery()
    needle = query.strip().lower()
    items = []
    for path in library_dir().glob("*.json"):
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if kind and meta.get("kind") != kind:
            continue
        if not kind and meta.get("kind") == "clone":
            continue
        if needle and needle not in f"{meta.get('title', '')}\n{meta.get('text', '')}".lower():
            continue
        if voice_kind and voice_kind_of(meta) != voice_kind:
            continue
        items.append(_summary(meta))
    items.sort(key=lambda m: m.get("createdAt", 0), reverse=True)
    return items


def update(item_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
    with _LOCK:
        meta = get(item_id)
        if meta is None:
            return None
        for key in _EDITABLE:
            if patch.get(key) is not None:
                meta[key] = patch[key]
        meta["updatedAt"] = int(time.time())
        _write(meta)
    return meta


def audio_path(item_id: str) -> Path | None:
    meta = get(item_id)
    ext = (meta or {}).get("audio")
    if not ext or ext not in AUDIO_EXTENSIONS:
        return None
    path = library_dir() / f"{item_id}{ext}"
    return path if path.is_file() else None


def delete(item_id: str) -> bool:
    with _LOCK:
        meta_path = _meta_path(item_id)
        if not meta_path.is_file():
            return False
        meta = get(item_id) or {}
        path = audio_path(item_id)
        if path is not None:
            path.unlink(missing_ok=True)
        meta_path.unlink()
    if meta.get("kind") == "clone":
        from backend_service.voice_clone_safety import audit  # noqa: PLC0415

        audit("delete", voiceId=item_id)
    return True
