"""One read of a GGUF file's header (metadata and tensor table), shared by every reader and kept between launches.

Only the header is read, never tensor data. The tokenizer's word lists (hundreds of thousands of strings per file)
are walked by their length prefixes and never decoded. Each file is read once per size and modification time:
the result stays in memory and, in the server process, in a JSON file (``use_disk_cache``), so a launch reads no
header it read before. The library scan at every boot used to read each header three times over, decoding every
word, which held the first workspace request about 4 s on a folder of 25 GGUF models (B1409).
"""
from __future__ import annotations

import json
import mmap
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STRING, ARRAY = 8, 9
_SCALARS = {
    code: struct.Struct(fmt)
    for code, fmt in {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }.items()
}
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_HEAD = struct.Struct("<4sIQQ")
_TENSOR_TAIL = struct.Struct("<IQ")
_MAX_KV = 65_536
_MAX_TENSORS = 1 << 20
_MAX_DIMS = 16
# Longer numeric arrays (token types and scores, one per word) are left out; per-layer arrays are kept.
_MAX_NUMERIC_ARRAY = 65_536
_DEFAULT_ALIGNMENT = 32
_CACHE_VERSION = 1
_CACHE_MAX_ENTRIES = 2048
_FLUSH_DELAY_SECONDS = 2.0


@dataclass(frozen=True)
class GgufHeader:
    # Key/value pairs: scalars, strings and numeric arrays up to 65536 items; string arrays and longer numeric
    # arrays are None. Shared between callers: do not change it.
    metadata: dict[str, Any]
    # ``(name, dims, bytes)`` per tensor in file order; bytes come from the gaps between tensor offsets.
    tensors: tuple[tuple[str, tuple[int, ...], int], ...]


# path -> ((size, mtime_ns), header or None for a file that is not a readable GGUF)
_entries: dict[str, tuple[tuple[int, int], GgufHeader | None]] = {}
_parse_lock = threading.Lock()
_disk_lock = threading.Lock()
_disk_path: Path | None = None
_disk_loaded = False
_flush_timer: threading.Timer | None = None


def read_gguf_header(path: str | Path) -> GgufHeader | None:
    """The header of the GGUF at ``path``, or None when it is not a readable GGUF. Never raises."""
    target = Path(path)
    try:
        stat = target.stat()
        key = str(target.absolute())
    except (OSError, ValueError):
        return None
    stamp = (stat.st_size, stat.st_mtime_ns)
    _load_disk_cache()
    entry = _entries.get(key)
    if entry is not None and entry[0] == stamp:
        return entry[1]
    # One parse at a time: the library scan and a workspace request often want the same file, and the parse holds
    # the interpreter either way, so the second caller waits and then finds the result.
    with _parse_lock:
        entry = _entries.get(key)
        if entry is not None and entry[0] == stamp:
            return entry[1]
        try:
            header = _parse_file(target)
        except OSError:
            return None  # locked or vanished: try again next time
        _entries[key] = (stamp, header)
    _schedule_flush()
    return header


def use_disk_cache(path: Path | None) -> None:
    """Keep headers in ``path`` between launches (None: memory only). The server calls this once at start."""
    global _disk_path, _disk_loaded
    with _disk_lock:
        _disk_path = path
        _disk_loaded = False


def clear_memory_cache() -> None:
    """Forget every header held in memory (tests)."""
    global _disk_loaded
    with _parse_lock:
        _entries.clear()
    with _disk_lock:
        _disk_loaded = False


def flush_disk_cache() -> None:
    """Write the headers read so far to the disk cache, if one is in use."""
    global _flush_timer
    with _disk_lock:
        _flush_timer = None
        path = _disk_path
        if path is None:
            return
        snapshot = list(_entries.items())
    snapshot = [(key, value) for key, value in snapshot if os.path.exists(key)][-_CACHE_MAX_ENTRIES:]
    payload = {
        "version": _CACHE_VERSION,
        "entries": {
            key: {"size": stamp[0], "mtime": stamp[1], "header": _header_to_json(header)}
            for key, (stamp, header) in snapshot
        },
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError):
        pass  # a cache that cannot be written only costs the next launch a re-read


def _schedule_flush() -> None:
    global _flush_timer
    with _disk_lock:
        if _disk_path is None or _flush_timer is not None:
            return
        _flush_timer = threading.Timer(_FLUSH_DELAY_SECONDS, flush_disk_cache)
        _flush_timer.daemon = True
        _flush_timer.start()


def _load_disk_cache() -> None:
    global _disk_loaded
    if _disk_loaded:
        return
    with _disk_lock:
        if _disk_loaded:
            return
        _disk_loaded = True
        path = _disk_path
        if path is None:
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict) or payload.get("version") != _CACHE_VERSION:
            return
        stored = payload.get("entries")
        if not isinstance(stored, dict):
            return
        for key, item in stored.items():
            try:
                stamp = (int(item["size"]), int(item["mtime"]))
                header = _header_from_json(item["header"])
            except (KeyError, TypeError, ValueError):
                continue
            _entries.setdefault(key, (stamp, header))


def _header_to_json(header: GgufHeader | None) -> dict[str, Any] | None:
    if header is None:
        return None
    return {"metadata": header.metadata, "tensors": [[name, list(dims), size] for name, dims, size in header.tensors]}


def _header_from_json(raw: Any) -> GgufHeader | None:
    if raw is None:
        return None
    metadata = raw["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("metadata")
    tensors = tuple((str(name), tuple(int(d) for d in dims), int(size)) for name, dims, size in raw["tensors"])
    return GgufHeader(metadata=metadata, tensors=tensors)


def _parse_file(path: Path) -> GgufHeader | None:
    """Parse one file's header. OSError propagates (the file could not be opened); a bad header gives None."""
    with open(path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size < _HEAD.size:
            return None
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
            try:
                return _parse_view(view, size)
            except (ValueError, struct.error, OverflowError, IndexError, MemoryError):
                return None


def _parse_view(view: Any, end: int) -> GgufHeader | None:
    magic, version, n_tensors, kv_count = _HEAD.unpack_from(view, 0)
    if magic != b"GGUF" or version < 2 or kv_count > _MAX_KV or n_tensors > _MAX_TENSORS:
        return None
    pos = _HEAD.size
    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        key, pos = _string(view, pos, end)
        (value_type,) = _U32.unpack_from(view, pos)
        metadata[key], pos = _value(view, pos + 4, value_type, end)
    raw: list[tuple[str, tuple[int, ...], int]] = []
    for _ in range(n_tensors):
        name, pos = _string(view, pos, end)
        (n_dims,) = _U32.unpack_from(view, pos)
        if n_dims > _MAX_DIMS:
            raise ValueError("too many tensor dimensions")
        dims = struct.unpack_from(f"<{n_dims}Q", view, pos + 4)
        pos += 4 + 8 * n_dims
        _type, offset = _TENSOR_TAIL.unpack_from(view, pos)
        pos += _TENSOR_TAIL.size
        raw.append((name, dims, offset))
    alignment = metadata.get("general.alignment")
    if type(alignment) is not int or alignment <= 0:
        alignment = _DEFAULT_ALIGNMENT
    data_start = (pos + alignment - 1) // alignment * alignment
    data_size = end - data_start
    order = sorted(range(len(raw)), key=lambda index: raw[index][2])
    sizes = [0] * len(raw)
    for rank, index in enumerate(order):
        stop = raw[order[rank + 1]][2] if rank + 1 < len(order) else data_size
        sizes[index] = max(0, stop - raw[index][2])
    return GgufHeader(
        metadata=metadata,
        tensors=tuple((name, dims, sizes[index]) for index, (name, dims, _offset) in enumerate(raw)),
    )


def _string(view: Any, pos: int, end: int) -> tuple[str, int]:
    (length,) = _U64.unpack_from(view, pos)
    start = pos + 8
    stop = start + length
    if stop > end:
        raise ValueError("string runs past the end of the file")
    return view[start:stop].decode("utf-8", "replace"), stop


def _value(view: Any, pos: int, value_type: int, end: int) -> tuple[Any, int]:
    scalar = _SCALARS.get(value_type)
    if scalar is not None:
        return scalar.unpack_from(view, pos)[0], pos + scalar.size
    if value_type == STRING:
        return _string(view, pos, end)
    if value_type != ARRAY:
        raise ValueError(f"unknown GGUF value type {value_type}")
    (item_type,) = _U32.unpack_from(view, pos)
    (count,) = _U64.unpack_from(view, pos + 4)
    pos += 12
    item = _SCALARS.get(item_type)
    if item is not None:
        stop = pos + item.size * count
        if stop > end:
            raise ValueError("array runs past the end of the file")
        if count > _MAX_NUMERIC_ARRAY:
            return None, stop
        return [value[0] for value in item.iter_unpack(view[pos:stop])], stop
    if item_type == STRING:
        # Skipped by length prefix, never decoded: the tokenizer's words and merges.
        unpack = _U64.unpack_from
        for _ in range(count):
            pos += 8 + unpack(view, pos)[0]
        if pos > end:
            raise ValueError("array runs past the end of the file")
        return None, pos
    if item_type == ARRAY:
        for _ in range(count):
            _nested, pos = _value(view, pos, ARRAY, end)
        return None, pos
    raise ValueError(f"unknown GGUF array type {item_type}")
