"""Language-model search on the Hugging Face Hub for the Chat Models page.

The Hub does the sorting (``sort=`` on its list endpoint), so the most downloaded repo is on the first page
whatever else matches; this module only drops what is not a language model, keeps the repos whose name holds what
was typed, and reads each repo's kind (quantized, uncensored, fine-tune, adapter, original) from its tags.
"""
from __future__ import annotations

import json
import re
import urllib.parse
from typing import Any

from backend_service.helpers.hub_api import HUB_URL, HubError, hub_get
from backend_service.helpers.huggingface import (
    _HF_REPO_PATTERN,
    _extract_hf_repo_id_from_query,
    _normalize_hub_search_text,
)

SEARCH_SORTS: dict[str, str] = {
    "best": "downloads",
    "downloads": "downloads",
    "likes": "likes",
    "trending": "trendingScore",
    "updated": "lastModified",
    "newest": "createdAt",
}
PAGE_SIZE = 40
_TTL_SECONDS = 300.0
_EXPAND = (
    "downloads", "likes", "trendingScore", "lastModified", "createdAt", "pipeline_tag", "tags", "library_name",
    "gated", "gguf", "cardData",
)
# Tasks whose repos are not chat models. A repo with no task at all is kept (lmstudio-community's GGUF repos).
_OTHER_TASKS = frozenset({
    "audio-classification", "audio-to-audio", "automatic-speech-recognition", "depth-estimation",
    "feature-extraction", "fill-mask", "image-classification", "image-segmentation", "image-to-3d",
    "image-to-image", "image-to-video", "object-detection", "sentence-similarity", "text-ranking",
    "text-to-3d", "text-to-audio", "text-to-image", "text-to-speech", "text-to-video", "token-classification",
    "video-classification", "zero-shot-classification", "zero-shot-image-classification", "robotics",
})
_TEXT_MARKERS = frozenset({"conversational", "gguf", "mlx", "text-generation", "image-text-to-text"})
_UNCENSORED_RE = re.compile(r"uncensor|abliterat|heretic|decensor", re.IGNORECASE)
_ADAPTER_RE = re.compile(r"(?<![a-z])(lora|adapter|dflash|dspark|eagle3|mtp|draft(er)?)(?![a-z])|-it-assistant(?![a-z])", re.IGNORECASE)


def repo_id_from_query(query: str) -> str | None:
    """``owner/name`` when the query is a pasted repo id or huggingface.co link, else None."""
    text = str(query or "").strip()
    extracted = _extract_hf_repo_id_from_query(text)
    if extracted is None and re.match(r"^(www\.)?(huggingface\.co|hf\.co)/", text, re.IGNORECASE):
        extracted = _extract_hf_repo_id_from_query(f"https://{text}")
    candidate = extracted or text
    return candidate if _HF_REPO_PATTERN.match(candidate) else None


def phrases(query: str) -> list[str]:
    """One phrase per typed word ("qwen4" needs "qwen 4" side by side); a lone number joins the word before it."""
    found: list[str] = []
    for word in str(query or "").split():
        normalized = _normalize_hub_search_text(word)
        if not normalized:
            continue
        if found and re.fullmatch(r"[\d ]+", normalized):
            found[-1] += f" {normalized}"
        else:
            found.append(normalized)
    return found


def matches(text: str, query: str) -> bool:
    """Whether the text holds every typed word. The last one may be the beginning of a word: it is still being typed."""
    padded = f" {_normalize_hub_search_text(text)} "
    *whole, last = phrases(query) or [""]
    return all(f" {phrase} " in padded for phrase in whole) and f" {last}" in padded


def _as_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value if item] if isinstance(value, list) else []


def _format(tags: set[str], library_name: str) -> str:
    if "gguf" in tags:
        return "GGUF"
    if "mlx" in tags or library_name == "mlx":
        return "MLX"
    if tags & {"safetensors", "pytorch", "transformers"}:
        return "Transformers"
    return "Other"


def _kind(repo: str, tags: set[str], base: str | None) -> str:
    name = repo.split("/", 1)[-1]
    if _UNCENSORED_RE.search(name) or "uncensored" in tags or "abliterated" in tags:
        return "uncensored"
    if any(tag.startswith("base_model:adapter:") for tag in tags) or tags & {"lora", "peft"} or _ADAPTER_RE.search(name):
        return "adapter"
    if any(tag.startswith(("base_model:finetune:", "base_model:merge:")) for tag in tags):
        return "finetune"
    if any(tag.startswith("base_model:quantized:") for tag in tags) or "gguf" in tags:
        return "quantized"
    if base is None:
        return "original"
    return "quantized" if re.search(r"\d-?bit|fp8|awq|gptq", name, re.IGNORECASE) else "finetune"


def shape_result(model: dict[str, Any]) -> dict[str, Any] | None:
    """One Hub list or info record as the page's row, or None when it is not a language model."""
    repo = str(model.get("id") or "")
    if "/" not in repo:
        return None
    tag_list = _as_list(model.get("tags"))
    tags = {tag.lower() for tag in tag_list}
    card = model.get("cardData") if isinstance(model.get("cardData"), dict) else {}
    pipeline = str(model.get("pipeline_tag") or card.get("pipeline_tag") or "").lower() or None
    if pipeline in _OTHER_TASKS or "diffusers" in tags:
        return None
    gguf = model.get("gguf") if isinstance(model.get("gguf"), dict) else {}
    library_name = str(model.get("library_name") or "").lower()
    file_format = _format(tags, library_name)
    if pipeline is None and not tags & _TEXT_MARKERS and file_format == "Other":
        return None
    base = next(iter(_as_list(card.get("base_model"))), None)
    if base is None:
        base = next((tag.split(":")[-1] for tag in tag_list if tag.lower().startswith("base_model:")), None)
    license_value = card.get("license") or next(
        (tag.split(":", 1)[1] for tag in tags if tag.startswith("license:")), None,
    )
    owner, name = repo.split("/", 1)
    config = model.get("config") if isinstance(model.get("config"), dict) else {}
    quantized = config.get("quantization_config") if isinstance(config.get("quantization_config"), dict) else {}
    total = gguf.get("total")
    context = gguf.get("context_length")
    return {
        "repo": repo,
        "name": name,
        "provider": owner,
        "link": f"{HUB_URL}/{repo}",
        "format": file_format,
        "kind": _kind(repo, tags, base),
        "downloads": int(model.get("downloads") or 0),
        "likes": int(model.get("likes") or 0),
        "trendingScore": float(model.get("trendingScore") or 0),
        "lastModified": model.get("lastModified") or None,
        "createdAt": model.get("createdAt") or None,
        "pipelineTag": pipeline,
        "tags": tag_list[:30],
        "baseModel": base,
        "license": str(license_value) if license_value else None,
        "architecture": gguf.get("architecture") or None,
        # Only in the record of one repo: what its config.json says of the model and of how its weights are stored.
        "modelType": str(config.get("model_type") or "") or None,
        "quantMethod": str(quantized.get("quant_method") or quantized.get("quant_algo") or "") or None,
        "contextLength": int(context) if isinstance(context, int) and context > 0 else None,
        # The Hub reads one file of a repo, which may be a drafter or adapter: a tiny count says nothing.
        "paramsB": round(total / 1e9, 1) if isinstance(total, (int, float)) and total >= 1e8 else None,
        "gated": bool(model.get("gated")),
    }


def _next_cursor(link: str) -> str | None:
    match = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
    if not match:
        return None
    values = urllib.parse.parse_qs(urllib.parse.urlparse(match.group(1)).query).get("cursor")
    return values[0] if values else None


def _list_page(search: str, sort: str, cursor: str | None) -> tuple[list[dict[str, Any]], str | None]:
    params: list[tuple[str, str]] = [
        ("search", search), ("limit", str(PAGE_SIZE)), ("sort", SEARCH_SORTS[sort]), ("direction", "-1"),
        *[("expand[]", field) for field in _EXPAND],
    ]
    if cursor:
        params.append(("cursor", cursor))
    body, link = hub_get(f"{HUB_URL}/api/models?{urllib.parse.urlencode(params)}", ttl=_TTL_SECONDS)
    try:
        data = json.loads(body.decode("utf-8"))
    except ValueError as exc:
        raise HubError("error", "Hugging Face sent an answer that could not be read.") from exc
    return [item for item in data if isinstance(item, dict)], _next_cursor(link)


def repo_info(repo: str) -> dict[str, Any]:
    """The Hub's record of one repo with its files and sizes (one request, kept 30 minutes)."""
    if not _HF_REPO_PATTERN.match(repo):
        raise HubError("not_found", "A repository is written as owner/name.")
    quoted = urllib.parse.quote(repo, safe="/")
    body, _link = hub_get(f"{HUB_URL}/api/models/{quoted}?blobs=true", ttl=1800.0)
    try:
        data = json.loads(body.decode("utf-8"))
    except ValueError as exc:
        raise HubError("error", "Hugging Face sent an answer that could not be read.") from exc
    return data if isinstance(data, dict) else {}


def _name_tier(row: dict[str, Any], query: str) -> int:
    """0: the name begins with what was typed; 1: the name or owner holds it; 2: only a tag or the base model does."""
    wanted = " ".join(phrases(query))
    name = _normalize_hub_search_text(row["name"])
    return 0 if f"{name} ".startswith(f"{wanted} ") else 1 if matches(row["repo"], query) else 2


def search(query: str, sort: str = "best", cursor: str | None = None) -> dict[str, Any]:
    """``{results, nextCursor, exact, leftOut}``. A pasted repo id or link returns just that repo (``exact``).
    ``leftOut`` counts what the Hub answered and ``results`` leaves out: no language model, or a word is missing."""
    sort = sort if sort in SEARCH_SORTS else "best"
    text = str(query or "").strip()
    repo = repo_id_from_query(text)
    if repo:
        try:
            row = shape_result({**repo_info(repo), "id": repo})
        except HubError as exc:
            if exc.kind != "not_found":
                raise
        else:
            return {"results": [row] if row else [], "nextCursor": None, "exact": True, "leftOut": 0}
        text = repo.replace("/", " ")
    records, next_cursor = _list_page(text, sort, cursor)
    kept = _filtered(records, text)
    words = text.split()
    if not kept and not cursor and len(words) > 1:
        # The Hub matches repo names as written, so "qwen4 coder" may find nothing though both words occur.
        records, next_cursor = _list_page(words[0], sort, None)
        kept = _filtered(records, text)
    if sort == "best":
        kept.sort(key=lambda row: _name_tier(row, text))
    return {"results": kept, "nextCursor": next_cursor, "exact": False, "leftOut": len(records) - len(kept)}


def _filtered(records: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        row = shape_result(record)
        if row is None:
            continue
        haystack = " ".join([row["repo"], row["baseModel"] or "", *row["tags"]])
        if matches(haystack, query):
            rows.append(row)
    return rows
