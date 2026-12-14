"""Which files of a GGUF repository make up one downloadable size.

A repo holds many quantisations, each one file or a split set, next to files that are not a model on their own:
vision projectors, speculative drafters, imatrix data, LoRA adapters, n-gram tables. ``group_quants`` returns the
sizes a person can pick, ``selection_files`` the exact files that pick downloads: every part of the quant, one
projector, one drafter of each kind and the n-gram table a split set borrows as its last part. Pure functions on the
Hub's file list; nothing here touches the network.
"""
from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any, Iterable

from backend_service.helpers.text_gguf import (
    SIDECAR_KINDS_SKIPPED,
    SPEC_SIDECAR_TYPES,
    _best_mmproj,
    _best_sidecar,
    is_aux_gguf,
    is_ngram_table,
)

_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_NOT_A_MODEL_RE = re.compile(r"(?<![a-z])(lora|ple|ngram|n-gram|imatrix|control[-_]?vector)(?![a-z])", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"(?:^|[-._ /])((?:(?:AD|UD|i1)-)?(?:IQ[1-8](?:_[A-Z0-9]{1,3})*|TQ[1-8](?:_[A-Z0-9]{1,3})*|Q[1-8](?:_[A-Z0-9]{1,3})*"
    r"|BF16|FP16|F16|F32|FP8|MXFP4|NVFP4))(?=$|[-._ /(])",
    re.IGNORECASE,
)
# The quant most people want when nobody picked one, best first (the same order ``hf_resolve`` prefers).
_DEFAULT_ORDER = ("q4_k_m", "q4_k_s", "q4_k", "q4_0", "q5_k_m", "q5_k", "q6_k", "q8_0")


def _paths(files: Iterable[dict[str, Any]]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for entry in files:
        path = str(entry.get("path") or entry.get("rfilename") or "")
        if path:
            lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
            sizes[path] = int(entry.get("sizeBytes") or entry.get("size") or lfs.get("size") or 0)
    return sizes


def is_model_file(path: str) -> bool:
    """A ``.gguf`` that is (part of) a model, not a projector, drafter, adapter or table."""
    if not path.lower().endswith(".gguf") or is_aux_gguf(path):
        return False
    return _NOT_A_MODEL_RE.search(PurePosixPath(path).name) is None and not any(
        part.lower() in {"mtp", "ngram", "lora", "imatrix"} for part in PurePosixPath(path).parts[:-1]
    )


def _stem(path: str) -> str:
    name = PurePosixPath(path).name
    match = _SPLIT_RE.search(name)
    return name[: match.start()] if match else name[: -len(".gguf")]


def quant_label(path: str) -> str:
    """The quant tag in the file name, else the folder's name, else the file stem."""
    found = _QUANT_RE.findall(_stem(path))
    if found:
        return found[-1].upper().replace("I1-", "i1-")
    parent = PurePosixPath(path).parent
    if str(parent) != ".":
        return parent.name
    return _stem(path)


def group_quants(files: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """``[{file, label, bytes, parts, table, complete}]``, smallest first. ``file`` is the first part: the quant's id.

    ``table`` is the n-gram table all sizes share as their last part, when the repo stores it once in a file of its
    own; the smallest precision is taken (the table is read from disk and its precision hardly matters).
    """
    sizes = _paths(files)
    tables = sorted((path for path in sizes if is_ngram_table(path)), key=lambda path: (sizes[path], path))
    groups: dict[tuple[str, str, int], list[str]] = {}
    for path in sizes:
        if not is_model_file(path):
            continue
        match = _SPLIT_RE.search(PurePosixPath(path).name)
        total = int(match.group(2)) if match else 1
        groups.setdefault((str(PurePosixPath(path).parent), _stem(path), total), []).append(path)

    quants: list[dict[str, Any]] = []
    for (_folder, _name, total), parts in groups.items():
        parts.sort()
        indexes = {int(_SPLIT_RE.search(PurePosixPath(part).name).group(1)) for part in parts} if total > 1 else set()
        table = tables[0] if tables and total > 1 and indexes == set(range(1, total)) else None
        quants.append({
            "file": parts[0],
            "label": quant_label(parts[0]),
            "bytes": sum(sizes[part] for part in parts) + (sizes[table] if table else 0),
            "parts": parts,
            "table": {"file": table, "bytes": sizes[table]} if table else None,
            "complete": len(parts) == total or table is not None,
        })

    # Two builds may carry one tag (a re-run in its own folder): tell them apart by what differs.
    counts: dict[str, int] = {}
    for quant in quants:
        counts[quant["label"]] = counts.get(quant["label"], 0) + 1
    for quant in quants:
        if counts[quant["label"]] > 1:
            folder = PurePosixPath(quant["file"]).parent
            # A build at the root keeps the plain tag; one in a folder of its own is named after the folder.
            extra = folder.parts[0] if folder.parts else ""
            if extra and extra.upper() != quant["label"]:
                quant["label"] = f"{quant['label']} ({extra})"
    quants.sort(key=lambda quant: (quant["bytes"], quant["file"]))
    return quants


def default_quant(quants: list[dict[str, Any]]) -> dict[str, Any] | None:
    complete = [quant for quant in quants if quant["complete"]]
    for tag in _DEFAULT_ORDER:
        for quant in complete:
            if quant["label"].lower().split(" ")[0].removeprefix("ud-").removeprefix("ad-").removeprefix("i1-") == tag:
                return quant
    return complete[len(complete) // 2] if complete else None


def companions(repo: str, files: Iterable[dict[str, Any]], quant: dict[str, Any]) -> dict[str, Any]:
    """The projector and drafters that go with ``quant``: from the quant's own folder, the root or ``MTP/``."""
    sizes = _paths(files)
    folder = str(PurePosixPath(quant["file"]).parent)
    nearby = [
        path for path in sizes
        if path.lower().endswith(".gguf")
        and (str(PurePosixPath(path).parent).lower() in {".", "mtp", folder.lower()})
    ]
    projector = _best_mmproj(nearby)
    drafters: list[str] = []
    skipped = SIDECAR_KINDS_SKIPPED.get(repo, frozenset())
    for prefix, _spec_type in SPEC_SIDECAR_TYPES:
        if prefix in skipped:
            continue
        best = _best_sidecar(nearby, prefix, quant["file"])
        if best is not None and best not in drafters and best not in quant["parts"]:
            drafters.append(best)
    return {
        "projector": {"file": projector, "bytes": sizes[projector]} if projector else None,
        "drafters": [{"file": path, "bytes": sizes[path]} for path in drafters],
    }


def selection_files(repo: str, files: list[dict[str, Any]], quant_file: str) -> dict[str, Any] | None:
    """``{file, label, files, bytes}`` for the quant whose first part is ``quant_file``, or None when the repo's
    file list has no such complete quant. Every name returned comes from ``files``, never from the request."""
    quant = next((item for item in group_quants(files) if item["file"] == quant_file), None)
    if quant is None or not quant["complete"]:
        return None
    extra = companions(repo, files, quant)
    added = [quant["table"]] if quant["table"] else []
    added += ([extra["projector"]] if extra["projector"] else []) + extra["drafters"]
    sizes = _paths(files)
    chosen = [*quant["parts"], *[item["file"] for item in added]]
    notes = [path for path in sizes if path in {"README.md", "LICENSE", "LICENSE.md", "LICENSE.txt"}]
    chosen += notes
    return {
        "file": quant["file"],
        "label": quant["label"],
        "files": chosen,
        "bytes": sum(sizes[path] for path in chosen),
    }
