"""E2E check for the Hugging Face half of the Chat Models search: a pasted repository opens by itself, its sizes
carry a fit verdict, one size's download is a fraction of the repository, the model card arrives as plain markdown,
and a file name the repository does not list is refused.

The function takes the suite module ``h`` and returns ``(status, reason, detail)``. Nothing is downloaded. It needs
the Hub: offline or rate limited it skips with the Hub's own message.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from e2e_phases.rtx4090_pass import _call

REPO = "unsloth/SmolLM2-135M-Instruct-GGUF"
# Every size of this repository ends in one n-gram table, stored once in a file of its own.
TABLE_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
_HUB_DOWN = {"offline", "rate_limited"}


def _hub_down(body: dict[str, Any]) -> str | None:
    error = body.get("error") or {}
    return str(error.get("message")) if error.get("kind") in _HUB_DOWN else None


def search_and_sizes(h: Any) -> tuple[str, str, dict[str, Any]]:
    link = quote(f"https://huggingface.co/{REPO}", safe="")
    code, found = _call(h, "GET", f"/api/models/hub-search?q={link}&sort=downloads", timeout=40.0)
    if code != 200 or not isinstance(found, dict):
        return "fail", f"/api/models/hub-search HTTP {code}", {}
    if down := _hub_down(found):
        return "skip", down, {}
    results = found.get("results") or []
    if found.get("exact") is not True or [row.get("repo") for row in results] != [REPO] or results[0].get("format") != "GGUF":
        return "fail", f"a pasted link did not open that repository: {[row.get('repo') for row in results][:5]}", {}

    code, detail = _call(h, "GET", f"/api/models/hub-repo?repo={quote(REPO)}", timeout=40.0)
    if code != 200 or not isinstance(detail, dict):
        return "fail", f"/api/models/hub-repo HTTP {code}", {}
    if down := _hub_down(detail):
        return "skip", down, {}
    quants = detail.get("quants") or []
    total = sum(item.get("sizeBytes") or 0 for item in detail.get("files") or [])
    if len(quants) < 2 or not total:
        return "fail", f"{len(quants)} sizes, {total} bytes listed", {}
    wrong = [q.get("label") for q in quants if not (q.get("fit") or {}).get("status") or not 0 < q["downloadBytes"] < total / 2]
    if wrong:
        return "fail", f"sizes without a fit verdict, or fetching half the repository or more: {wrong[:5]}", {}

    code, readme = _call(h, "GET", f"/api/models/hub-readme?repo={quote(REPO)}", timeout=40.0)
    if code != 200 or not isinstance(readme, dict):
        return "fail", f"/api/models/hub-readme HTTP {code}", {}
    markdown = str(readme.get("markdown") or "")
    if not readme.get("error") and (not markdown or "<img" in markdown or "<script" in markdown):
        return "fail", "model card is empty or still holds HTML", {}

    out = {"sizes": len(quants), "best": detail.get("best"), "repoBytes": total}
    if any(q.get("downloaded") for q in quants):
        return "pass", "refusal not tried: this repository is on disk here", out
    code, refused = _call(h, "POST", "/api/models/download", {"repo": REPO, "file": "../../not-in-the-repo.gguf"}, timeout=40.0)
    state = (refused or {}).get("download", {}).get("state") if isinstance(refused, dict) else None
    # The refusal leaves a failed entry in the download list; nothing is on disk, so deleting it only clears it.
    _call(h, "POST", "/api/models/download/delete", {"repo": REPO}, timeout=40.0)
    if code != 200 or state != "failed":
        return "fail", f"a file the repository does not list was not refused (HTTP {code}, state {state})", out
    return "pass", "", out


def shared_table(h: Any) -> tuple[str, str, dict[str, Any]]:
    """Every size of a repository with one shared n-gram table downloads that table too, and can be picked."""
    code, detail = _call(h, "GET", f"/api/models/hub-repo?repo={quote(TABLE_REPO)}", timeout=40.0)
    if code != 200 or not isinstance(detail, dict):
        return "fail", f"/api/models/hub-repo HTTP {code}", {}
    if down := _hub_down(detail):
        return "skip", down, {}
    quants = detail.get("quants") or []
    tables = [f["sizeBytes"] for f in detail.get("files") or [] if "ngram" in str(f.get("path") or f.get("name")).lower()]
    if not quants or not tables:
        return "fail", f"{len(quants)} sizes, {len(tables)} n-gram tables listed", {}
    short = [q.get("label") for q in quants if q["downloadBytes"] <= min(tables)]
    if short:
        return "fail", f"sizes that would download without the table: {short[:5]}", {}
    return "pass", "", {"sizes": len(quants), "tableBytes": min(tables)}


def shared_table_loads(h: Any, cap: Any) -> tuple[str, str, dict[str, Any]]:
    """A model of that repository on disk loads with its table and answers."""
    for ref, path in cap.local_gguf_files:
        if "gsq-rco" in f"{ref}/{path}".lower().replace("--", "/"):
            return h._load_unload_prompt(
                ref, path=path, backend="llama.cpp", spec=False, context=8192, max_tokens=24, load_timeout=900.0,
            )
    return "skip", "no GGUF with a shared n-gram table on disk", {}


def row_stats(h: Any) -> tuple[str, str, dict[str, Any]]:
    """``GET /api/hf-stats`` answers from its cache without waiting on the Hub, with the fields the model rows show
    (release date, likes, downloads). A fresh machine has no numbers yet: that is an empty answer, not a failure."""
    code, body = _call(h, "GET", "/api/hf-stats", timeout=20.0)
    if code != 200 or not isinstance(body, dict) or not isinstance(body.get("repos"), dict):
        return "fail", f"/api/hf-stats HTTP {code}", {}
    repos = body["repos"]
    if not repos:
        return "skip", "no cached Hugging Face numbers yet (the first call starts the daily refresh)", {}
    bad = [repo for repo, row in repos.items() if not isinstance(row, dict) or not isinstance(row.get("likes"), int)]
    if bad:
        return "fail", f"rows without a likes count: {bad[:3]}", {}
    dated = sum(1 for row in repos.values() if row.get("createdAt"))
    return "pass", f"{len(repos)} repositories, {dated} with a release date", {}
