#!/usr/bin/env python3
"""Measure what a first download of each picture and clip model fetches, and compare it with the catalogue.

``backend_service/catalog/download_sizes.py`` holds the figure every page shows beside a download. This reads the file
lists of the repositories on Hugging Face and sums the files the app itself would fetch: the same allow patterns, the
same copies left out (``helpers/shard_index.py``), and everything that comes from other repositories: a GGUF file, the
text encoder and VAE of a stable-diffusion.cpp row, a separate text encoder, a LoRA. A file that several rows share is
counted for each of them, because a first download needs it.

No token is sent and no weights are fetched: one request per repository and one per index file.

    .venv/bin/python scripts/measure-download-sizes.py            # list the rows that differ, exit 1 if any does
    .venv/bin/python scripts/measure-download-sizes.py --write    # write the measured figures into the table
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import posixpath
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

TABLE = REPO_ROOT / "backend_service" / "catalog" / "download_sizes.py"
Parts = list[tuple[str, "list[str] | None"]]


def download_parts(variant: dict[str, Any], kind: str) -> Parts:
    """``(repository, allow patterns)`` of everything the row needs from Hugging Face before its first run."""
    from backend_service.helpers.companions import companion_downloads
    from backend_service.helpers.images import _image_repo_allow_patterns
    from backend_service.helpers.video import (
        _VIDEO_MLX_TEXT_ENCODER_ALLOW_PATTERNS,
        _video_gguf_base_allow_patterns,
        _video_repo_allow_patterns,
    )

    repo, gguf = str(variant["repo"]), variant.get("ggufFile")
    if variant.get("nunchakuRepo"):
        parts: Parts = [(variant["nunchakuRepo"], None), *companion_downloads(variant["nunchakuRepo"])]
    elif gguf:
        # A clip model's GGUF is the transformer alone: the rest comes from the base repository.
        parts = [(repo, _video_gguf_base_allow_patterns())] if kind == "video" else []
        parts.append((variant["ggufRepo"], [gguf, "*.md", "LICENSE*"]))
    else:
        patterns = _image_repo_allow_patterns(repo) if kind == "image" else _video_repo_allow_patterns(repo)
        parts = [(repo, patterns), *companion_downloads(repo)]
    if variant.get("textEncoderRepo"):
        parts.append((variant["textEncoderRepo"], _VIDEO_MLX_TEXT_ENCODER_ALLOW_PATTERNS))
    # These two come at the first run, not with the button; the model needs them all the same.
    parts += [(source["repo"], [source["file"]]) for source in (variant.get("sdcppAux") or {}).values()]
    if variant.get("loraRepo"):
        parts.append((variant["loraRepo"], [variant["loraFile"]]))
    return parts


def measure(parts: Parts, list_files: Callable[[str], dict[str, int]], fetch_json: Callable[[str, str], Any]) -> float:
    """Decimal GB of the files the parts pick, each file once."""
    from backend_service.helpers.shard_index import pruned_allow_patterns

    picked: dict[tuple[str, str], int] = {}
    for repo, patterns in parts:
        sizes = list_files(repo)
        pruned = pruned_allow_patterns(repo, patterns, list_files=list_files, fetch_json=fetch_json)
        wanted = pruned[0] if pruned else patterns
        found = {
            (repo, path): size for path, size in sizes.items()
            if wanted is None or any(fnmatch.fnmatch(path, pattern) for pattern in wanted)
        }
        if not found:
            raise SystemExit(f"{repo} has none of the files {wanted}")
        picked |= found
    return round(sum(picked.values()) / 1e9, 1)


def index_from_names(paths: Iterable[str], index_path: str) -> dict[str, Any]:
    """The parts an index names, told from the file names. A gated repository shows its list to everybody, its index
    only to an account that accepted the licence."""
    stem = re.escape(index_path.removesuffix(".safetensors.index.json"))
    parts = [path for path in paths if re.fullmatch(stem + r"-\d{5}-of-\d{5}\.safetensors", path)]
    return {"weight_map": {path: posixpath.basename(path) for path in parts}}


def catalogue_rows() -> list[tuple[str, dict[str, Any]]]:
    from backend_service.catalog import IMAGE_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES

    return [
        (kind, variant)
        for kind, families in (("image", IMAGE_MODEL_FAMILIES), ("video", VIDEO_MODEL_FAMILIES))
        for family in families for variant in family["variants"]
    ]


def write_table(measured: dict[str, float]) -> None:
    lines = "".join(f"    {json.dumps(row)}: {gb},\n" for row, gb in measured.items())
    text = TABLE.read_text(encoding="utf-8")
    TABLE.write_text(re.sub(r"(?s)(DOWNLOAD_GB: dict\[str, float\] = \{\n).*?(\n?\})", lambda m: f"{m[1]}{lines}}}", text, count=1),
                     encoding="utf-8")


def _hub_readers() -> tuple[Callable[[str], dict[str, int]], Callable[[str, str], Any]]:
    import urllib.error
    import urllib.request
    from functools import cache

    from huggingface_hub import HfApi

    from backend_service.helpers.hub_http import ssl_context

    api = HfApi(token=False)

    @cache
    def list_files(repo: str) -> dict[str, int]:
        info = api.model_info(repo, files_metadata=True, timeout=40)
        return {sibling.rfilename: int(sibling.size or 0) for sibling in info.siblings or []}

    @cache
    def fetch_json(repo: str, path: str) -> Any:
        try:
            with urllib.request.urlopen(
                f"https://huggingface.co/{repo}/resolve/main/{path}", timeout=40, context=ssl_context(),
            ) as answer:
                return json.load(answer)
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403):
                raise
            return index_from_names(list_files(repo), path)

    return list_files, fetch_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the measured figures into the table")
    args = parser.parse_args()
    from backend_service.catalog.download_sizes import DOWNLOAD_GB

    list_files, fetch_json = _hub_readers()
    measured = {str(row["id"]): measure(download_parts(row, kind), list_files, fetch_json) for kind, row in catalogue_rows()}
    differing = {row: gb for row, gb in measured.items() if DOWNLOAD_GB.get(row) != gb}
    for row, gb in differing.items():
        print(f"{row}: the table says {DOWNLOAD_GB.get(row)}, the repositories {gb} GB")
    print(f"{len(measured)} models measured, {len(differing)} differ.")
    if args.write:
        write_table(measured)
        return 0
    return 1 if differing else 0


if __name__ == "__main__":
    raise SystemExit(main())
