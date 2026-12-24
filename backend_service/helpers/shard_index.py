"""Leave out weight files that nothing reads when downloading a repo: one rule for the download, the check of the free
space, the progress bar and the sizes shown (``scripts/measure-download-sizes.py``).

* **Unused shards**, in any repo. Some keep an old set next to the current one: LTX-2.3 distilled ships
  ``model-*-of-00008`` (38 GB, unused) beside the ``model-*-of-00018`` set its ``model.safetensors.index.json`` lists.
  Only files with shard-style names (``-00001-of-00018.safetensors``) in a folder that has an index are candidates, and
  a set goes as a whole or not at all: the library and the loaders count its parts by their names.
* **Other copies of the same weights**, in the app's own catalogue only (``unread_copies``). SDXL ships every part six
  times over: 62 GB, of which the pipeline opens 14.

When anything is unclear (no whole safetensors copy, a list or an index that cannot be read, a repo that is not in the
catalogue) every file is fetched. Files that are here already are never touched.
"""
from __future__ import annotations

import fnmatch
import posixpath
import re
import sys
from collections import defaultdict
from typing import Any, Iterable

_SHARD_NAME = re.compile(r"-\d{5}(-of-\d{5}\.safetensors)$")
_INDEX_SUFFIX = ".safetensors.index.json"


def _parts(data: Any) -> set[str]:
    """The files an index names, relative to its folder."""
    weight_map = data.get("weight_map") if isinstance(data, dict) else None
    return {name for name in (weight_map or {}).values() if isinstance(name, str)}


def _set_of(path: str) -> str:
    """The set a shard file is a part of: its name without the number of the part."""
    return _SHARD_NAME.sub(r"\1", path)


def unused_shard_files(paths: Iterable[str], indexes: dict[str, dict[str, Any]]) -> set[str]:
    """Shard files in an indexed folder of whose set none of that folder's indexes names a part."""
    paths = set(paths)
    referenced: dict[str, set[str]] = defaultdict(set)
    stale: set[str] = set()
    for index_path, data in indexes.items():
        folder = posixpath.dirname(index_path)
        parts = {posixpath.join(folder, name) for name in _parts(data)}
        if not parts:
            continue
        referenced[folder] |= {_set_of(part) for part in parts}
        # A converted repo can keep the index of its source, which names parts that are not here: the parts that are
        # here are then the weights (MLX reads them without the index).
        if not parts <= paths:
            stale.add(folder)
    return {
        path for path in paths
        if _SHARD_NAME.search(path)
        and (folder := posixpath.dirname(path)) in referenced
        and folder not in stale
        and _set_of(path) not in referenced[folder]
    }


# The names diffusers and transformers open when no ``variant`` is asked for, and the app asks for none.
_SINGLE = ("model.safetensors", "diffusion_pytorch_model.safetensors")
# The same weights in another precision (``model.fp16.safetensors``, ``model.fp16-00001-of-00002.safetensors``) or for
# another library. A pipeline takes the plain safetensors files before all of them.
_OTHER_COPY = re.compile(
    r"(model|diffusion_pytorch_model)\.\w+(-\d{5}-of-\d{5})?\.safetensors(\.index\.json)?"
    r"|(model|diffusion_pytorch_model)\.safetensors\.index\.\w+\.json"
    r"|(pytorch_model|diffusion_pytorch_model)[^/]*\.bin(\.index\.json)?"
    r"|openvino_model\.(bin|xml)"
    r"|[^/]+\.(msgpack|onnx|onnx_data)(\.index\.json)?"
)


def _catalogue_kind(repo: str) -> str | None:
    """``media`` for the repo of a picture or clip row, ``chat`` for a chat row's, None for any other."""
    from backend_service.catalog import IMAGE_MODEL_FAMILIES, MODEL_FAMILIES, VIDEO_MODEL_FAMILIES

    for kind, families in (("media", (*IMAGE_MODEL_FAMILIES, *VIDEO_MODEL_FAMILIES)), ("chat", MODEL_FAMILIES)):
        if any(str(variant.get("repo") or "") == repo for family in families for variant in family["variants"]):
            return kind
    return None


def unread_copies(kind: str | None, paths: Iterable[str], indexes: dict[str, dict[str, Any]]) -> set[str]:
    """Copies of the weights that no engine of the app opens, beside a whole plain safetensors copy in ``paths``."""
    if kind is None:
        return set()
    by_folder: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        by_folder[posixpath.dirname(path)].add(posixpath.basename(path))
    split: dict[str, set[str]] = defaultdict(set)  # folder -> the plain copies in parts that are all there
    for index_path, data in indexes.items():
        folder, name = posixpath.split(index_path)
        parts = _parts(data)
        if name.removesuffix(".index.json") in _SINGLE and parts and parts <= by_folder[folder]:
            split[folder].add(name.removesuffix(".index.json"))
    if kind == "chat":
        if not split[""]:
            return set()
        # The author's own format. MLX reads ``model*.safetensors``; vLLM may choose ``consolidated`` when it is there.
        return {
            path for path in paths
            if re.fullmatch(r"original/[^/]+\.pth", path)
            or sys.platform == "darwin" and re.fullmatch(r"consolidated[^/]*\.safetensors", path)
        }
    unread: set[str] = set()
    for folder, names in by_folder.items():
        if folder and (split[folder] or names.intersection(_SINGLE)):
            unread |= {posixpath.join(folder, name) for name in names if _OTHER_COPY.fullmatch(name)}
        # diffusers looks for the index first, so a single file beside a split copy is not opened.
        if folder and _SINGLE[1] in split[folder] & names:
            unread.add(posixpath.join(folder, _SINGLE[1]))
    return unread


def _list_hub_files(repo: str) -> dict[str, int]:
    """Every file in the repo with its size, from the list the download was sized with."""
    from backend_service.helpers.huggingface import _hub_repo_files

    return {entry["path"]: int(entry["sizeBytes"] or 0) for entry in _hub_repo_files(repo).get("allFiles") or []}


def _literal_pattern(path: str) -> str:
    """An fnmatch pattern that matches exactly ``path``."""
    return re.sub(r"([\[\]*?])", r"[\1]", path)


def _wanted(sizes: dict[str, int], allow_patterns: list[str] | None) -> list[str]:
    return [
        path for path in sizes
        if allow_patterns is None or any(fnmatch.fnmatch(path, pattern) for pattern in allow_patterns)
    ]


def listed_bytes(repo: str, allow_patterns: list[str] | None) -> int:
    """Bytes of the files a download with ``allow_patterns`` fetches; 0 when the list cannot be read."""
    try:
        sizes = _list_hub_files(repo)
    except Exception:
        return 0
    return sum(sizes[path] for path in _wanted(sizes, allow_patterns))


def pruned_allow_patterns(
    repo: str,
    allow_patterns: list[str] | None,
    *,
    list_files=None,
    fetch_json=None,
) -> tuple[list[str], int, int] | None:
    """``(allow_patterns, kept_bytes, skipped_bytes)`` without the weight files nothing reads.

    None when nothing would be skipped or anything could not be read, so the
    caller keeps its original patterns. ``list_files`` / ``fetch_json`` are
    injectable for tests.
    """
    if list_files is None:
        list_files = _list_hub_files
    if fetch_json is None:
        from backend_service.helpers.hub_http import fetch_hub_json as fetch_json

    sizes = list_files(repo)
    wanted = _wanted(sizes, allow_patterns)
    index_paths = [path for path in wanted if path.endswith(_INDEX_SUFFIX)]
    indexes: dict[str, dict[str, Any]] = {}
    for path in index_paths:
        data = fetch_json(repo, path)
        if not isinstance(data, dict):
            return None  # can't tell what is used; download everything as before
        indexes[path] = data
    unused = unused_shard_files(wanted, indexes) | unread_copies(_catalogue_kind(repo), wanted, indexes)
    if not unused:
        return None
    kept = [path for path in wanted if path not in unused]
    return (
        [_literal_pattern(path) for path in kept],
        sum(sizes[path] for path in kept),
        sum(sizes[path] for path in unused),
    )
