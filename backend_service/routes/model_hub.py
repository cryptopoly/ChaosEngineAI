"""Hugging Face reads for the Chat Models search: results, one repo's sizes and files, and its model card.

A Hub that cannot be reached or is rate limiting is an answer, not an error status: the body carries ``error``
(``kind`` and ``message``) so the page can keep showing the catalogue and installed rows and say what happened.
"""
from __future__ import annotations

import urllib.parse
from typing import Any

from fastapi import APIRouter, Query

from backend_service.helpers import download_space, hub_search, hub_selection
from backend_service.helpers.hub_api import HUB_URL, HubError, hub_get

router = APIRouter()

_README_MAX_BYTES = 200_000
_SMALL_REPO_BYTES = 20 * 10 ** 9
_README_TTL_SECONDS = 1800.0


def _error(exc: HubError) -> dict[str, Any]:
    return {"kind": exc.kind, "message": str(exc), "retryAfter": exc.retry_after}


def _on_disk(repo: str) -> bool:
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir
    from backend_service.helpers.hub_quants import is_model_file

    try:
        present = hub_selection.present_files(_hf_repo_cache_dir(repo))
    except OSError:
        return False
    return any(is_model_file(name) or name.endswith(".safetensors") for name in present)


@router.get("/api/models/hub-search")
def search_hub(
    query: str = Query("", alias="q", min_length=2, max_length=200),
    sort: str = Query("best", max_length=20),
    cursor: str | None = Query(None, max_length=2000),
) -> dict[str, Any]:
    try:
        found = hub_search.search(query.strip(), sort, cursor)
    except HubError as exc:
        return {"query": query, "results": [], "nextCursor": None, "exact": False, "leftOut": 0, "error": _error(exc)}
    for row in found["results"]:
        row["availableLocally"] = _on_disk(row["repo"])
    return {"query": query, **found, "error": None}


def _repo_files(data: dict[str, Any]) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for sibling in data.get("siblings") or []:
        path = str(sibling.get("rfilename") or "")
        if path:
            lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
            files.append({"path": path, "sizeBytes": int(sibling.get("size") or lfs.get("size") or 0)})
    return files


@router.get("/api/models/hub-repo")
def hub_repo(repo: str = Query(min_length=3, max_length=200)) -> dict[str, Any]:
    """One repo's row, its sizes with how each fits this machine, and its files."""
    from backend_service.helpers.hardware_class import host_hardware_class
    from backend_service.helpers.hf_cache_paths import _hf_repo_cache_dir
    from backend_service.helpers.hub_fit import best_quant, quant_fits, whole_repo_fit
    from backend_service.helpers.hub_quants import companions, group_quants, selection_files
    from backend_service.helpers.text_gguf import is_ngram_table

    try:
        data = hub_search.repo_info(repo)
    except HubError as exc:
        return {"repo": repo, "info": None, "quants": [], "files": [], "best": None, "error": _error(exc)}
    info = hub_search.shape_result({**data, "id": repo})
    files = _repo_files(data)
    repo_dir = _hf_repo_cache_dir(repo)
    present = hub_selection.present_files(repo_dir)
    note = hub_selection.read(repo)
    hardware = host_hardware_class()
    quants = group_quants(files)
    fits = quant_fits(repo, quants, info, hardware)
    rows: list[dict[str, Any]] = []
    for quant, fit in zip(quants, fits):
        if not quant["complete"]:
            continue
        chosen = selection_files(repo, files, quant["file"]) or {"bytes": quant["bytes"]}
        extra = companions(repo, files, quant)
        rows.append({
            "file": quant["file"],
            "label": quant["label"],
            "bytes": quant["bytes"],
            "downloadBytes": chosen["bytes"],
            "parts": len(quant["parts"]),
            "projector": extra["projector"],
            "drafters": extra["drafters"],
            "downloaded": all(part in present for part in quant["parts"])
            and (quant["table"] is None or any(is_ngram_table(name) for name in present)),
            "fit": fit,
        })
    whole = None
    total = sum(entry["sizeBytes"] for entry in files)
    # A GGUF repo with sizes is never fetched whole; one with none (a drafter repo) is, when it is small.
    if not quants and info is not None and (info["format"] != "GGUF" or total < _SMALL_REPO_BYTES):
        whole = {
            "bytes": total,
            "downloaded": info["format"] != "GGUF" and any(name.endswith(".safetensors") for name in present),
            "fit": whole_repo_fit(repo, info["format"], total, info, hardware, [entry["path"] for entry in files]),
        }
    return {
        "repo": repo,
        "info": info,
        "quants": rows,
        "whole": whole,
        "best": best_quant(quants, fits),
        "picked": note["file"] if note else None,
        "freeBytes": download_space.free_space(repo)[0],
        "files": files,
        "error": None,
    }


@router.get("/api/models/hub-readme")
def hub_readme(repo: str = Query(min_length=3, max_length=200)) -> dict[str, Any]:
    """The model card as plain markdown: no front matter and no HTML (``hub_readme``)."""
    from backend_service.helpers.hub_readme import readme_markdown
    from backend_service.helpers.huggingface import _HF_REPO_PATTERN

    if not _HF_REPO_PATTERN.match(repo):
        return {"repo": repo, "markdown": "", "truncated": False,
                "error": {"kind": "not_found", "message": "A repository is written as owner/name.", "retryAfter": None}}
    url = f"{HUB_URL}/{urllib.parse.quote(repo, safe='/')}/raw/main/README.md"
    try:
        body, _link = hub_get(url, ttl=_README_TTL_SECONDS, max_bytes=_README_MAX_BYTES + 1)
    except HubError as exc:
        if exc.kind == "not_found":
            return {"repo": repo, "markdown": "", "truncated": False, "error": None}
        return {"repo": repo, "markdown": "", "truncated": False, "error": _error(exc)}
    text = body[:_README_MAX_BYTES].decode("utf-8", errors="replace")
    return {
        "repo": repo,
        "markdown": readme_markdown(text),
        "truncated": len(body) > _README_MAX_BYTES,
        "error": None,
    }


@router.get("/api/hf-stats")
def hf_stats_for_rows() -> dict[str, Any]:
    """Release date, likes and downloads of every catalogue repo, from the daily cache; never waits on the Hub.

    A stale or missing cache starts a background refresh (which stops at the Hub's rate limit) and the next
    call carries the new numbers. ``repos`` maps ``owner/name`` to ``likes``, ``downloads`` (last 30 days),
    ``downloadsAllTime`` and ``createdAt`` (ISO date).
    """
    from backend_service.helpers import hf_stats

    hf_stats.refresh_in_background(hf_stats.catalog_repos())
    stats = hf_stats.load_stats()
    return {"fetchedAt": stats["fetchedAt"], "repos": stats["repos"]}
