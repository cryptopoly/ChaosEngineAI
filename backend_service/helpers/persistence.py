"""Data persistence: benchmark runs and chat sessions."""
from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from backend_service.helpers.hf_cache_paths import model_directory_root
from backend_service.helpers.secret_store import when_free

# Every chat is kept (BC-10); past this many the app says that it gets slower. Each reply saves the whole file and
# each refresh sends every chat to the window: with 12 messages a chat, 8 ms and 3 MB at 200 chats, 38 ms and 15 MB
# at 1,000, 270 ms and 75 MB at 5,000.
MANY_CHATS = 1000
MAX_BENCHMARK_RUNS = 48
LEGACY_SEEDED_CHAT_IDS = {"ui-direction", "model-shortlist"}
LEGACY_SEEDED_BENCHMARK_IDS = {"baseline", "native-34", "native-36", "native-44"}

LIBRARY_CACHE_VERSION = 13  # 13: Iris-3B, Ideogram, MiniMax-H3, upscalers, Orpheus and VoxCPM2 are not "text"; 12: Stable Audio and AudioSeal repos are "other"; 11: speech-output models (Chatterbox, S3Tokenizer, Qwen3-TTS) are "other"; 10: loadSizeGb in GiB; 9: imported models are listed one by one; 8: a moved Hugging Face cache is scanned; 7: ACE-Step music packs are "other"; 6: ONNX-only folders are "other"; 5: loadSizeGb (size of the one GGUF that loads)


def write_json_atomic(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    """Write beside the file, then swap it in, so a crash part way leaves the old file whole. One writer at a time."""
    _write_text_atomic(path, json.dumps(payload, indent=indent, default=str))


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        tmp.chmod(0o600)
    except OSError:
        pass
    when_free(lambda: os.replace(tmp, path))


# The user's files another program held when they were read. They are still whole, so nothing may be written over them:
# the next save reads them again, and puts only what changed since over what they hold.
_BUSY: set[Path] = set()
_READ_WAIT_S = 0.1
_READ_AGAIN = 2  # before a save: long enough to tell a half-written file from a damaged one
_UNREADABLE = ".unreadable-"


class HeldFileError(HTTPException, OSError):
    """A save refused because the file still cannot be read: what is in it would be lost. A request answers 409; code
    that saves on its own meets the ``OSError`` it expects of a file."""

    def __init__(self, path: Path) -> None:
        super().__init__(status_code=409, detail=(
            f"{path} is in use by another program or cannot be opened, so this was not saved. Nothing was written over "
            "it. Close that program (a sync or backup tool, for example) and try again."))

    def __str__(self) -> str:
        return str(self.detail)


def read_user_json(path: Path, expected: type | tuple[type, ...], *, attempts: int = 20) -> Any:
    """What a file of the user's holds, or ``None`` when it is missing or cannot be read (BC-05).

    A file another program holds is tried again for about two seconds, then remembered in ``_BUSY``. A damaged one
    is renamed (``set_aside``) so the next save cannot write over it. ``data_notices`` tells the user about both.
    """
    bad_reads = 0
    for attempt in range(attempts):
        if attempt:
            time.sleep(_READ_WAIT_S)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            _BUSY.discard(path)
            return None
        except OSError:
            continue
        except ValueError:  # no JSON, or no UTF-8
            bad_reads += 1
            if bad_reads == 2:  # read twice: a sync tool may have been half way through writing it
                break
            continue
        if isinstance(payload, expected):
            _BUSY.discard(path)
            return payload
        bad_reads = 2
        break
    if bad_reads == 2:
        try:
            set_aside(path)
            return None
        except OSError:
            pass
    _BUSY.add(path)
    return None


def unreadable_name(path: Path) -> Path:
    """A free ``<name>.unreadable-<time>.json`` beside ``path``."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    kept = path.with_name(f"{path.stem}{_UNREADABLE}{stamp}{path.suffix}")
    count = 2
    while kept.exists():
        kept = path.with_name(f"{path.stem}{_UNREADABLE}{stamp}-{count}{path.suffix}")
        count += 1
    return kept


def is_busy(path: Path) -> bool:
    """True while the last read of this file failed because another program holds it."""
    return path in _BUSY


def take_busy(*paths: Path) -> list[Path]:
    """The ones of ``paths`` that are busy, which from here on are the caller's to remember and to tell about."""
    held = [path for path in paths if path in _BUSY]
    _BUSY.difference_update(held)
    return held


def set_aside(path: Path) -> None:
    """Rename a file that cannot be read, so nothing is written over it."""
    kept = unreadable_name(path)
    when_free(lambda: os.rename(path, kept))
    _BUSY.discard(path)


# The entries made while their file was held, by id, as they were at the first save that was refused.
_BEGAN: dict[Path, dict[Any, dict[str, Any]]] = {}


def bring_back(items: list[dict[str, Any]], path: Path, load: Callable[..., list[dict[str, Any]]],
               join: Callable[[dict[str, Any], dict[str, Any], dict[str, Any] | None], None] | None = None) -> None:
    """Before a save: add the entries of a file that was held when it was first read, so the save keeps them.

    Into the caller's own list, so the app shows them again too. An entry that has the id of a saved one is given to
    ``join`` with it, and with what it was when it was made (``None``: just now). Refuses the save while the file still
    cannot be read.
    """
    if path not in _BUSY:
        return
    earlier = load(path, attempts=_READ_AGAIN)
    if path in _BUSY:
        if join is not None:
            began = _BEGAN.setdefault(path, {})
            for item in items:
                if item["id"] not in began:
                    began[item["id"]] = _plain_copy(item)
        raise HeldFileError(path)
    began = _BEGAN.pop(path, {})
    here = {item.get("id"): item for item in items}
    for saved in earlier:
        if saved["id"] not in here:
            items.append(saved)
        elif join is not None:
            join(here[saved["id"]], saved, began.get(saved["id"]))


def data_notices(*folders: Path, chats: int = 0, held: Iterable[Path] = ()) -> list[dict[str, Any]]:
    """What the user should know about their own files in ``folders``: the ones that could not be read (``held`` are
    those the caller knows of), and a number of saved ``chats`` that slows the app (said again at each further
    thousand)."""
    kept = [
        {"id": path.name, "kind": "unreadable", "file": path.name.split(_UNREADABLE)[0] + path.suffix, "path": str(path)}
        for folder in dict.fromkeys(folders)
        for path in sorted(folder.glob(f"*{_UNREADABLE}*"))
    ]
    busy = [
        {"id": f"busy-{path.name}", "kind": "busy", "file": path.name, "path": str(path)}
        for path in sorted({*(path for path in _BUSY if path.parent in folders), *held})
    ]
    many = [{"id": f"many-chats-{chats // MANY_CHATS}", "kind": "manyChats", "count": chats}] if chats > MANY_CHATS else []
    return kept + busy + many


def _default_chat_variant() -> dict[str, Any]:
    from backend_service.catalog import CATALOG

    direct_variants = sorted(
        [entry for entry in CATALOG if entry.get("launchMode") == "direct"],
        key=lambda entry: (float(entry.get("paramsB") or 0), float(entry.get("sizeGb") or 0)),
    )
    return direct_variants[0] if direct_variants else CATALOG[0]


def _session_has_persistable_content(session: dict[str, Any]) -> bool:
    messages = session.get("messages")
    if isinstance(messages, list) and len(messages) > 0:
        return True
    documents = session.get("documents")
    if isinstance(documents, list) and len(documents) > 0:
        return True
    return bool(session.get("kept"))  # an owner's message their project lead has not read yet


def _load_benchmark_runs(path: Path, *, attempts: int = 20) -> list[dict[str, Any]]:
    valid_runs = [
        item
        for item in read_user_json(path, list, attempts=attempts) or []
        if isinstance(item, dict)
        and item.get("id")
        and item.get("label")
        and item.get("id") not in LEGACY_SEEDED_BENCHMARK_IDS
    ]
    return valid_runs[:MAX_BENCHMARK_RUNS]


def _save_benchmark_runs(runs: list[dict[str, Any]], path: Path) -> None:
    bring_back(runs, path, _load_benchmark_runs)
    write_json_atomic(path, runs[:MAX_BENCHMARK_RUNS])


def _load_chat_sessions(path: Path, *, attempts: int = 20) -> list[dict[str, Any]]:
    sessions = [
        s
        for s in read_user_json(path, list, attempts=attempts) or []
        if isinstance(s, dict)
        and s.get("id") not in LEGACY_SEEDED_CHAT_IDS
        and _session_has_persistable_content(s)
    ]
    for session in sessions:  # one left out here would be gone at the next save
        if not session.get("id"):
            session["id"] = f"session-{uuid.uuid4().hex[:8]}"
        if not str(session.get("title") or "").strip():
            session["title"] = "New chat"  # the next message names it
    return sessions


# Each saved chat as it was at its last save, and its JSON text then. A reply changes one chat, and turning all of them
# into text again was nine tenths of a save (2,000 chats: 150 ms with every request waiting, now 30).
_SAVED_CHATS: dict[Any, tuple[Any, str]] = {}


def _plain_copy(value: Any) -> Any:
    """Copies the dicts and lists only: the strings are shared, so comparing with it later is quick."""
    if isinstance(value, dict):
        return {key: _plain_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain_copy(item) for item in value]
    return value


# A chat's model and how it is loaded go together: half of one chat's and half of another's would load nothing.
_LAUNCH_FIELDS = frozenset({
    "model", "modelRef", "canonicalRepo", "modelSource", "modelPath", "modelBackend", "cacheLabel", "cacheStrategy",
    "cacheBits", "fp16Layers", "fusedAttention", "fitModelInMemory", "contextTokens", "speculativeDecoding",
    "dflashDraftModel", "treeBudget",
})
_CHAT_LISTS = ("messages", "documents", "kept")


def _join_chat(chat: dict[str, Any], saved: dict[str, Any], began: dict[str, Any] | None) -> None:
    """Put a saved chat under the one opened with its id while the file was held (a film's lead thread, or a chat a
    window still shows). In the app's own objects, since a turn may be running in them. The saved messages go first;
    a saved name or setting stays unless the chat changed it since it ``began``."""
    changed = {key for key in chat if began is not None and chat[key] != began.get(key)}
    if changed & _LAUNCH_FIELDS:
        changed |= _LAUNCH_FIELDS & chat.keys()
    if _named_by_the_app(chat):
        changed.discard("title")
    for key in _CHAT_LISTS:
        if saved.get(key):
            now = chat.setdefault(key, [])
            now[:] = _saved_first(saved[key], now)
    chat.update({key: value for key, value in saved.items() if key not in changed and key not in _CHAT_LISTS})


def _saved_first(saved: list[dict[str, Any]], now: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Both lists, an entry that is in both once and as it is now."""
    def same(one: dict[str, Any], other: dict[str, Any]) -> bool:
        if one.get("id") and other.get("id"):
            return one["id"] == other["id"]
        return all(one.get(key) == other.get(key) for key in ("role", "text", "createdAt"))

    left, joined = list(now), []
    for entry in saved:
        at = next((n for n, other in enumerate(left) if same(entry, other)), None)
        joined.append(entry if at is None else left.pop(at))
    return joined + left


def _named_by_the_app(chat: dict[str, Any]) -> bool:
    """Whether the chat has the name the app makes from its first message."""
    from backend_service.state._helpers import _title_from_prompt, _title_variant_pattern  # noqa: PLC0415

    first = next((message.get("text") for message in chat["messages"] if message.get("role") == "user"), None)
    return bool(_title_variant_pattern(_title_from_prompt(first)).match(str(chat["title"])))


def _save_chat_sessions(sessions: list[dict[str, Any]], path: Path) -> None:
    global _SAVED_CHATS
    bring_back(sessions, path, _load_chat_sessions, _join_chat)
    persistable_sessions = [
        session
        for session in sessions
        if isinstance(session, dict) and _session_has_persistable_content(session)
    ]
    saved = {}
    texts = []
    for session in persistable_sessions:
        entry = _SAVED_CHATS.get(session.get("id"))
        if entry is None or entry[0] != session:
            entry = (_plain_copy(session), json.dumps(session, default=str))
        saved[session.get("id")] = entry
        texts.append(entry[1])
    _SAVED_CHATS = saved
    _write_text_atomic(path, f"[{', '.join(texts)}]")


def _library_cache_fingerprint(model_directories: list[dict[str, Any]]) -> dict[str, float]:
    fingerprint: dict[str, float] = {}
    for directory in model_directories:
        if not directory.get("enabled", True):
            continue
        raw_path = str(directory.get("path") or "").strip()
        if not raw_path:
            continue
        root = model_directory_root(directory)
        fingerprint[raw_path] = 0.0
        if not root.exists():
            continue
        max_mtime = 0.0
        try:
            max_mtime = root.stat().st_mtime
        except OSError:
            pass
        try:
            with os.scandir(root) as entries:
                for entry in entries:
                    try:
                        mtime = entry.stat(follow_symlinks=False).st_mtime
                    except OSError:
                        continue
                    if mtime > max_mtime:
                        max_mtime = mtime
        except OSError:
            pass
        fingerprint[raw_path] = max_mtime
    return fingerprint


def _load_library_cache(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != LIBRARY_CACHE_VERSION:
        return None
    fingerprint = payload.get("fingerprint")
    items = payload.get("items")
    if not isinstance(fingerprint, dict) or not isinstance(items, list):
        return None
    return payload


def _save_library_cache(
    items: list[dict[str, Any]],
    fingerprint: dict[str, float],
    path: Path,
) -> None:
    import time as _time

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": LIBRARY_CACHE_VERSION,
        "scannedAt": _time.time(),
        "fingerprint": fingerprint,
        "items": items,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(str(tmp), str(path))
