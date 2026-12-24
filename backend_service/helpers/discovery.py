"""Model discovery: scanning directories, detecting formats and quantization."""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from backend_service.helpers.hf_cache_paths import model_directory_root
from backend_service.helpers.gguf_header import read_gguf_header
from backend_service.helpers.hub_selection import revision
from backend_service.helpers.text_gguf import is_aux_gguf, model_gguf_in
from backend_service.helpers.formatting import (
    _bytes_to_gb,
    _detect_model_max_context,
    _main_gguf_file,
)
from backend_service.helpers.model_classifier import (
    _looks_like_draft_model,
    _looks_like_image_model,
    _looks_like_non_chat_model,
    _looks_like_video_model,
)
from backend_service.helpers.model_family_payload import (
    _model_family_payloads,
    _reveal_path_in_file_manager,
)
from backend_service.helpers.quantization import (
    _dtype_quantization_label,
    _mlx_quantization_bits,
    _quantization_algo_label,
    _quantization_label_from_text,
    _unsupported_mlx_quantization_reason,
)
from backend_service.helpers.settings import _normalize_slug
from backend_service.helpers.weights_format import weights_format
from backend_service.helpers.snapshot_integrity import (
    _incomplete_gguf_directory_reason,
    _incomplete_sharded_weight_reason,
    _cache_entry_problem,
    _list_weight_files,
    _weight_file_problem,
)


def _mlx_mtp_heads(path: str) -> bool | None:
    """True / False when the checkpoint's safetensors index says it has MTP tensors, None if unreadable."""
    try:
        from backend_service.inference._mtp import model_has_mtp_tensors
        return model_has_mtp_tensors(path)
    except Exception:
        return None


def _gguf_mtp_heads(path: Path) -> bool | None:
    """True / False when the GGUF llama.cpp would load from ``path`` has MTP heads, None if unreadable.

    The answer of the engine's own check (``model_has_mtp_tensors``), taken from the header the scan has read
    already: a file whose header names nothing of MTP needs no second look. The few that do get the engine's.
    """
    try:
        main = path if path.is_file() else model_gguf_in(path)
        header = read_gguf_header(main) if main else None
        if header is None:
            return None
        names = (*header.metadata, *(name for name, _dims, _size in header.tensors))
        if not any("nextn" in name or "mtp" in name for name in names):
            return False
        from backend_service.inference._mtp import model_has_mtp_tensors
        return model_has_mtp_tensors(str(main))
    except Exception:
        return None


def _path_size_bytes(path: Path, *, seen: set[tuple[int, int]] | None = None) -> int:
    visited = seen if seen is not None else set()
    zero_inode_dirs: set[str] = set()
    zero_inode_files_by_size: dict[int, list[str]] = {}

    def _mark_seen(candidate: str | Path, stat_result: os.stat_result, *, is_dir: bool) -> bool:
        identity = (stat_result.st_dev, stat_result.st_ino)
        if identity[1]:
            if identity in visited:
                return False
            visited.add(identity)
            return True

        candidate_str = str(candidate)
        if is_dir:
            dir_key = os.path.normcase(os.path.realpath(candidate_str))
            if dir_key in zero_inode_dirs:
                return False
            zero_inode_dirs.add(dir_key)
            return True

        same_size_files = zero_inode_files_by_size.setdefault(int(stat_result.st_size), [])
        for existing in same_size_files:
            try:
                if os.path.samefile(candidate_str, existing):
                    return False
            except OSError:
                continue
        same_size_files.append(candidate_str)
        return True

    try:
        root_stat = path.stat()
    except OSError:
        return 0

    try:
        root_is_dir = path.is_dir()
    except OSError:
        root_is_dir = False
    if not _mark_seen(path, root_stat, is_dir=root_is_dir):
        return 0

    if not root_is_dir:
        return int(root_stat.st_size)

    total = 0
    stack: list[str] = [str(path)]
    while stack:
        current = stack.pop()
        try:
            iterator = os.scandir(current)
        except OSError:
            continue
        with iterator as entries:
            for entry in entries:
                try:
                    entry_stat = entry.stat(follow_symlinks=True)
                    if not entry_stat.st_ino and not entry.is_symlink():
                        # Windows: scandir's cached stat has st_ino/st_dev of 0 for plain files, while a
                        # followed symlink gets the real ids. A Hugging Face blob and the snapshot link to it
                        # then never matched, and every cached model was counted twice (RTX 4090 run:
                        # 3.24 GB for 1.62 GB of Whisper). os.stat() fills the ids in.
                        entry_stat = os.stat(entry.path)
                except OSError:
                    continue
                try:
                    is_dir = entry.is_dir(follow_symlinks=True)
                except OSError:
                    is_dir = False
                if not _mark_seen(entry.path, entry_stat, is_dir=is_dir):
                    continue
                if is_dir:
                    stack.append(entry.path)
                else:
                    total += int(entry_stat.st_size)
    return total


def _du_size_gb(path: Path) -> float:
    return _bytes_to_gb(_path_size_bytes(path))


def _relative_depth(path: Path, root: Path) -> int:
    try:
        return len(path.relative_to(root).parts)
    except ValueError:
        return 0


def _candidate_model_dirs(path: Path) -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(candidate: Path) -> None:
        try:
            if not candidate.is_dir():
                return
        except OSError:
            return
        key = str(candidate)
        if key in seen:
            return
        seen.add(key)
        candidates.append(candidate)

    if path.is_dir():
        _add(path)
        snapshots = path / "snapshots"
        try:
            if snapshots.is_dir():
                for snap in sorted(snapshots.iterdir()):
                    _add(snap)
        except OSError:
            pass
    else:
        _add(path.parent)
    return candidates


def _read_model_config(path: Path) -> dict[str, Any] | None:
    for directory in _candidate_model_dirs(path):
        candidate = directory / "config.json"
        try:
            if candidate.exists():
                raw = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
        except Exception:
            continue
    return None


def _has_chat_template(path: Path) -> bool:
    """True when the model folder ships a chat template (a sign it answers chat)."""
    for directory in _candidate_model_dirs(path):
        try:
            if (directory / "chat_template.jinja").exists() or (directory / "chat_template.json").exists():
                return True
            tokenizer_config = directory / "tokenizer_config.json"
            if tokenizer_config.exists() and '"chat_template"' in tokenizer_config.read_text(encoding="utf-8"):
                return True
        except OSError:
            continue
    return False


def _model_has_files(path: Path, pattern: str) -> bool:
    try:
        return any(path.rglob(pattern))
    except OSError:
        return False




def _gguf_has_projector(path: Path) -> bool:
    """True when a GGUF model has a vision projector (``*mmproj*.gguf``) on disk: in its folder, or beside the file."""
    folder = path if path.is_dir() else path.parent
    pattern = "*mmproj*.gguf"
    try:
        return any(folder.rglob(pattern) if path.is_dir() else folder.glob(pattern))
    except OSError:
        return False


def _gguf_load_size_gb(directory: Path) -> float | None:
    """Size of the one GGUF that loads from a multi-quant repo folder, in GiB like ``sizeGb`` and every memory figure
    it is added to (it was decimal GB, 7 % above the GiB cache and card figures)."""
    from backend_service.helpers.text_gguf import gguf_load_bytes

    size = gguf_load_bytes(directory)
    return round(size / 1024 ** 3, 2) if size else None


def _detect_storage_format(path: Path, *, name_hint: str = "") -> str:
    lowered_hint = f"{name_hint} {path}".lower()
    if path.is_file() and path.suffix.lower() == ".gguf":
        return "GGUF"
    # Read from the files: a folder with config.json and safetensors is a
    # checkpoint even with a stray .gguf beside it, whatever its name says.
    if path.is_dir() and weights_format(path) == "gguf":
        return "GGUF"

    config = _read_model_config(path)
    has_safetensors = _model_has_files(path, "*.safetensors")
    has_pytorch_bin = _model_has_files(path, "pytorch_model*.bin")
    looks_like_mlx = "mlx-community" in lowered_hint or bool(re.search(r"(^|[^a-z])mlx([^a-z]|$)", lowered_hint))
    unsupported_reason = _unsupported_mlx_quantization_reason(config)

    if unsupported_reason and (config is not None or has_safetensors or has_pytorch_bin):
        return "Transformers"
    if _mlx_quantization_bits(config) is not None and (config is not None or has_safetensors or has_pytorch_bin):
        return "MLX"
    if looks_like_mlx and (config is not None or has_safetensors or has_pytorch_bin):
        return "MLX"
    if has_safetensors or has_pytorch_bin:
        return "Transformers"
    if config is not None:
        return "MLX" if looks_like_mlx else "Transformers"
    return "unknown"


def _detect_model_quantization(path: Path, fmt: str, *, name_hint: str = "") -> str | None:
    text_hint = f"{name_hint} {path}"
    fmt_upper = (fmt or "").upper()
    if fmt_upper == "GGUF":
        main_file = _main_gguf_file(path if path.is_dir() else path.parent)
        if main_file is not None:
            label = _quantization_label_from_text(main_file.name)
            if label:
                return label
        return _quantization_label_from_text(text_hint)

    config = _read_model_config(path)
    quant_algo = _quantization_algo_label(config)
    if quant_algo:
        return quant_algo
    bits = _mlx_quantization_bits(config)
    if bits is not None:
        return f"{bits}-bit"
    dtype_label = _dtype_quantization_label(config)
    if dtype_label:
        return dtype_label
    return _quantization_label_from_text(text_hint)


# ModelScope stores a repo's dots as three underscores in its cache folder
# names (``Qwen3.5-9B`` becomes ``Qwen3___5-9B``), which hides the model family
# from every name-based check downstream.
_MODELSCOPE_DOT = re.compile(r"(?<=[A-Za-z0-9])___(?=[A-Za-z0-9])")


def _directory_model_name(directory_name: str) -> str:
    return _MODELSCOPE_DOT.sub(".", directory_name)


def _detect_directory_model(path: Path) -> tuple[str, str, str] | None:
    source_kind = "HF cache" if path.name.startswith("models--") else "Directory"
    name = (
        path.name.removeprefix("models--").replace("--", "/", 1)
        if source_kind == "HF cache"
        else _directory_model_name(path.name)
    )
    if source_kind == "HF cache":
        detected_format = _detect_storage_format(path, name_hint=name)
        return (name, detected_format, source_kind) if detected_format != "unknown" else (name, "Transformers", source_kind)
    # A link whose weights were moved or deleted is not a model.
    has_gguf = any(f.exists() for f in path.glob("*.gguf")) or any(path.glob("*.gguf.part"))
    if has_gguf and weights_format(path) != "safetensors":
        return (name, "GGUF", source_kind)
    if (path / "config.json").exists() or (path / "tokenizer.json").exists():
        return (name, _detect_storage_format(path, name_hint=name), source_kind)
    return None


_GGUF_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$")


def _snapshot_has_complete_weights(repo_dir: Path) -> bool:
    """True when a snapshot of this HF cache entry holds a loadable weight set.

    Snapshot files are links created only once their blob has finished, so a
    linked weight is complete. A split GGUF counts only with every part linked (the
    last one may be an n-gram table the repo's sizes share); sharded safetensors are
    checked separately against their index.
    """
    from backend_service.helpers.text_gguf import is_ngram_table, shared_table_for

    splits: dict[tuple[Path, str, int], set[int]] = {}
    for entry in (repo_dir / "snapshots").rglob("*"):
        name = entry.name
        if not entry.is_file():  # follows the link, so a dangling one is skipped
            continue
        if name.endswith(".safetensors") or (name.startswith("pytorch_model") and name.endswith(".bin")):
            return True
        if not name.endswith(".gguf") or "mmproj" in name.lower() or is_ngram_table(name):
            continue
        match = _GGUF_SPLIT_RE.match(name)
        if not match:
            return True
        key = (entry.parent, match["stem"], int(match["total"]))
        splits.setdefault(key, set()).add(int(match["index"]))
    return any(
        len(parts) == total
        or (parts == set(range(1, total)) and shared_table_for(folder / f"{stem}-00001-of-{total:05d}.gguf") is not None)
        for (folder, stem, total), parts in splits.items()
    )


def _detect_broken_library_item(child: Path, file_format: str, source_kind: str | None = None) -> tuple[bool, str | None]:
    """Return (broken, reason) for a discovered library item.

    A single file is broken when it is empty, or no whole GGUF model although it is named so.
    """
    try:
        if not child.is_dir():
            reason = _weight_file_problem(child)
            return (reason is not None, reason)
    except OSError:
        return (False, None)

    fmt = (file_format or "").lower()
    source = (source_kind or "").lower()
    try:
        config = _read_model_config(child)
        unsupported_reason = _unsupported_mlx_quantization_reason(config)
        if unsupported_reason:
            return (True, unsupported_reason)
        # HF cache entries are polymorphic: the same layout
        # (models--owner--name/snapshots/<rev>/...) can hold GGUF-only
        # mirrors, Transformers safetensors, MLX, or any combination.
        # Only flag broken if NONE of the expected weight formats are
        # present anywhere inside. Looking at file extensions instead of
        # the format label avoids the false-positive where an HF-cache
        # Transformers repo gets mislabelled as "GGUF broken" just
        # because the format slot says "HF cache".
        if source == "hf cache":
            try:
                # A partial blob only matters when the snapshot has no complete
                # weights of its own: a cancelled pull of another quant in the
                # same repo leaves partials that never link into a snapshot.
                if any((child / "blobs").glob("*.incomplete")) and not _snapshot_has_complete_weights(child):
                    return (True, "Hugging Face download is incomplete: partial blob files are still present.")
            except OSError:
                pass
            # A version whose download was given up for a newer one stays half: the version that is opened counts.
            opened = child / "snapshots" / (revision(child) or "?")
            for candidate in [opened] if opened.is_dir() else _candidate_model_dirs(child):
                shard_reason = _incomplete_sharded_weight_reason(candidate)
                if shard_reason:
                    return (True, shard_reason)
            problem = _cache_entry_problem(child)
            if problem:
                return (True, problem)
            has_gguf = any(child.rglob("*.gguf"))
            has_safetensors = any(child.rglob("*.safetensors"))
            has_pytorch_bin = any(child.rglob("pytorch_model*.bin"))
            if not (has_gguf or has_safetensors or has_pytorch_bin):
                return (True, "No .gguf, .safetensors, or pytorch weights found in HF cache entry")
            return (False, None)
        if fmt == "gguf" or "gguf" in fmt:
            gguf_reason = _incomplete_gguf_directory_reason(child)
            if gguf_reason:
                return (True, gguf_reason)
            if not any(child.rglob("*.gguf")):
                return (True, "No .gguf weights present")
            return (False, None)
        if fmt == "mlx":
            shard_reason = _incomplete_sharded_weight_reason(child)
            if shard_reason:
                return (True, shard_reason)
            if not any(child.glob("*.safetensors")) and not (child / "model.safetensors").exists():
                return (True, "MLX directory missing model.safetensors")
            return (False, None)
        if fmt == "transformers":
            shard_reason = _incomplete_sharded_weight_reason(child)
            if shard_reason:
                return (True, shard_reason)
            has_safetensors = any(child.glob("*.safetensors"))
            has_pytorch_bin = any(child.glob("pytorch_model*.bin"))
            if not has_safetensors and not has_pytorch_bin:
                return (True, "Transformers directory has no safetensors or pytorch weights")
            return (False, None)
    except OSError:
        return (False, None)
    return (False, None)


def _iter_discovered_models(root: Path, *, max_depth: int = 8) -> list[tuple[Path, str, str, str]]:
    discovered: list[tuple[Path, str, str, str]] = []
    # `.locks` is the Hugging Face hub lockfile directory. It mirrors the
    # `models--owner--name/` naming scheme, which would otherwise cause
    # the detector to produce phantom "broken" HF cache duplicates (lock
    # dirs contain no weights).
    skip_names = {"blobs", "refs", ".locks", ".cache", ".git", "__pycache__", ".venv", "node_modules"}
    # Model folders are often symlinks into another drive. Follow them, but
    # walk each real directory once so a link back up the tree cannot loop.
    visited: set[str] = set()

    # ``imported-models/<source>/`` only groups imports: it is never a model itself, even with files directly in it
    # (how earlier builds imported them).
    imported_root = root.name == "imported-models"

    for current_root, dirnames, filenames in os.walk(root, followlinks=True):
        current = Path(current_root)
        real_current = os.path.realpath(current_root)
        if real_current in visited:
            dirnames[:] = []
            continue
        visited.add(real_current)
        depth = _relative_depth(current, root)
        if depth > max_depth:
            dirnames[:] = []
            continue

        # Prune by explicit skip list AND any dotfile/dot-directory so we
        # never wander into HF's `.locks`, `.cache`, etc.
        dirnames[:] = [
            name for name in dirnames
            if name not in skip_names and not name.startswith(".")
        ]

        if current != root and not (imported_root and current.parent == root):
            detected = _detect_directory_model(current)
            if detected is not None:
                discovered.append((current, detected[0], detected[1], detected[2]))
                dirnames[:] = []
                continue

        for filename in filenames:
            child = current / filename
            suffix = child.suffix.lower()
            if suffix not in {".gguf", ".safetensors"}:
                continue
            if suffix == ".safetensors" and (current / "config.json").exists():
                continue
            if imported_root and is_aux_gguf(filename):
                continue
            stem = child.stem.removesuffix(".gguf") if imported_root else child.stem
            discovered.append((child, stem, suffix.replace(".", "").upper(), "File"))

    return discovered


def _aux_gguf_only_kind(child: Path) -> str | None:
    """``"draft"`` or ``"other"`` when a cache folder holds only sidecar GGUF files.

    A repo downloaded for its speculative-decoding drafter (``mtp-*.gguf``, a
    DFlash 2 drafter) or only a projector / imatrix has no weights to chat
    with, so it must not appear as a runnable text model (FU-611). ``None``
    when the folder has a real model file or any other weight format.
    """
    try:
        ggufs = [f.name for f in child.rglob("*.gguf")]
        if not ggufs or any(not is_aux_gguf(n) for n in ggufs):
            return None
        if any(child.rglob("*.safetensors")) or any(child.rglob("pytorch_model*.bin")):
            return None
    except OSError:
        return None
    return "draft" if any("mmproj" not in n.lower() and "imatrix" not in n.lower() for n in ggufs) else "other"


def _discover_local_models(model_directories: list[dict[str, Any]], limit: int = 500) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for directory in model_directories:
        if not directory.get("enabled", True):
            continue
        raw_path = str(directory.get("path") or "").strip()
        if not raw_path:
            continue

        root = model_directory_root(directory)
        if not root.exists():
            continue

        directory_label = str(directory.get("label") or root.name or "Model directory")
        directory_id = str(directory.get("id") or _normalize_slug(directory_label, "directory"))
        try:
            discovered = _iter_discovered_models(root)
        except OSError:
            continue

        for child, name, file_format, source_kind in discovered:
            if len(items) >= limit:
                return items
            try:
                if not child.exists():
                    continue
                path_key = str(child.resolve())
                if path_key in seen_paths:
                    continue
                seen_paths.add(path_key)
                max_context = _detect_model_max_context(child, file_format)
                broken, broken_reason = _detect_broken_library_item(child, file_format, source_kind)
                quantization = _detect_model_quantization(child, file_format, name_hint=name)
                backend = "llama.cpp" if file_format == "GGUF" else "mlx"
                # Whether the model holds MTP weights (MTPLX and llama.cpp's draft-mtp need them): from the
                # safetensors index or the GGUF header, never from the name.
                mtp_heads = _gguf_mtp_heads(child) if file_format == "GGUF" else _mlx_mtp_heads(path_key)
                aux_only = _aux_gguf_only_kind(child) if source_kind and source_kind.lower() == "hf cache" else None
                if aux_only:
                    # A repo pulled only for its drafter / projector / imatrix file has no model to run.
                    model_type = aux_only
                elif _looks_like_video_model(name):
                    model_type = "video"
                elif _looks_like_image_model(child, name):
                    model_type = "image"
                elif _looks_like_draft_model(name):
                    model_type = "draft"
                elif _looks_like_non_chat_model(
                    child, name, file_format, source_kind, _read_model_config(child), _has_chat_template(child)
                ):
                    # 3D generators, encoders, voice models, bare weight files.
                    model_type = "other"
                else:
                    model_type = "text"
                items.append(
                    {
                        "name": name,
                        "path": path_key,
                        "format": file_format,
                        "sourceKind": source_kind,
                        "quantization": quantization,
                        "backend": backend,
                        "modelType": model_type,
                        "sizeGb": _du_size_gb(child),
                        "loadSizeGb": _gguf_load_size_gb(child) if file_format == "GGUF" and child.is_dir() else None,
                        "lastModified": time.strftime("%Y-%m-%d %H:%M", time.localtime(child.stat().st_mtime)),
                        "actions": ["Run Chat", "Run Server", "Cache Preview", "Delete"],
                        "directoryId": directory_id,
                        "directoryLabel": directory_label,
                        "directoryPath": str(root),
                        "maxContext": max_context,
                        "mtpHeads": mtp_heads,
                        # llama.cpp reads images only with a projector: null for other formats.
                        "visionProjector": _gguf_has_projector(child) if file_format == "GGUF" else None,
                        "broken": broken,
                        "brokenReason": broken_reason,
                    }
                    )
            except OSError:
                continue

    return items
