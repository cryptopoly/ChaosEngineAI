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
