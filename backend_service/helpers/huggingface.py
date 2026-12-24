"""HuggingFace Hub integration: search, file listing, repo metadata."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from hashlib import sha256
from datetime import datetime, timezone
from typing import Any

from backend_service.catalog import MODEL_FAMILIES, IMAGE_MODEL_FAMILIES, MUSIC_MODEL_FAMILIES, VIDEO_MODEL_FAMILIES
from backend_service.catalog.image_upscale_models import IMAGE_UPSCALE_FAMILIES
from backend_service.helpers.formatting import _bytes_to_gb
from backend_service.helpers.hf_cache_paths import (
    _hf_hub_cache_root,
    _hf_repo_cache_dir,
    _hf_repo_downloaded_bytes,
    _hf_repo_snapshot_dir,
)
from backend_service.helpers.hf_errors import (
    _friendly_hf_download_error,
)
from backend_service.helpers.hf_format import (
    _format_hf_updated_label,
    _format_release_label,
    _hf_number_label,
    _parse_iso_datetime,
)


_HF_REPO_PATTERN = re.compile(r"^[a-zA-Z0-9_.\-]+/[a-zA-Z0-9_.\-]+$")
_HUB_FILE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_DISCOVER_SEARCH_PUNCT_RE = re.compile(r"[^a-z0-9]+")
_DISCOVER_SEARCH_ALPHA_NUM_RE = re.compile(r"([a-z])(\d)|(\d)([a-z])")
_TEXT_DISCOVER_PIPELINES = {
    "text-generation",
    "image-text-to-text",
    "text2text-generation",
    "conversational",
    "visual-question-answering",
}
_HF_QUERY_URL_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"}



def _hub_ssl_context():
    from backend_service.helpers.hub_http import ssl_context

    return ssl_context()

def _hf_token_value() -> str:
    return str(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()


def _hf_token_cache_key() -> str:
    token = _hf_token_value()
    if not token:
        return "anonymous"
    return f"token:{sha256(token.encode('utf-8')).hexdigest()[:16]}"


def _clear_huggingface_caches() -> None:
    _HUB_FILE_CACHE.clear()


def _extract_hf_repo_id_from_query(value: str) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = urllib.parse.urlparse(text)
    except Exception:
        return None
    if parsed.scheme not in {"http", "https"}:
        return None
    host = (parsed.netloc or "").strip().lower()
    if host not in _HF_QUERY_URL_HOSTS:
        return None
    segments = [segment for segment in parsed.path.split("/") if segment]
    if len(segments) < 2:
        return None
    if segments[0].lower() in {"models", "spaces", "datasets"} and len(segments) >= 3:
        return f"{segments[1]}/{segments[2]}"
    return f"{segments[0]}/{segments[1]}"


def _canonical_hub_search_query(value: str) -> str:
    extracted = _extract_hf_repo_id_from_query(value)
    return extracted or str(value or "").strip()


def _model_is_text_discover_candidate(model: dict[str, Any]) -> bool:
    pipeline_tag = str(model.get("pipeline_tag") or "").strip().lower()
    tags = [str(tag).strip().lower() for tag in (model.get("tags") or []) if str(tag).strip()]
    if pipeline_tag in _TEXT_DISCOVER_PIPELINES:
        return True
    if any(tag in _TEXT_DISCOVER_PIPELINES for tag in tags):
        return True
    capability_markers = {
        "conversational",
        "text-generation",
        "image-text-to-text",
        "tool-use",
        "vision-language",
        "vqa",
        "gguf",
        "mlx",
    }
    return any(tag in capability_markers for tag in tags)


def _normalize_hub_search_text(value: str) -> str:
    lowered = _canonical_hub_search_query(value).lower()
    if not lowered:
        return ""
    normalized = _DISCOVER_SEARCH_ALPHA_NUM_RE.sub(
        lambda match: f"{match.group(1) or match.group(3)} {match.group(2) or match.group(4)}",
        lowered,
    )
    normalized = _DISCOVER_SEARCH_PUNCT_RE.sub(" ", normalized)
    return " ".join(normalized.split())


def _hub_search_tokens(query: str) -> list[str]:
    normalized = _normalize_hub_search_text(query)
    return normalized.split() if normalized else []


def _hub_model_matches_query(model: dict[str, Any], query: str) -> bool:
    tokens = _hub_search_tokens(query)
    if not tokens:
        return True
    model_id = str(model.get("id") or "")
    provider = model_id.split("/", 1)[0] if "/" in model_id else model_id
    fragments = [
        model_id,
        provider,
        str(model.get("pipeline_tag") or ""),
        *(str(tag or "") for tag in (model.get("tags") or [])),
    ]
    haystack_tokens = set(_hub_search_tokens(" ".join(fragment for fragment in fragments if fragment)))
    return all(token in haystack_tokens for token in tokens)


def _search_huggingface_hub(query: str, library: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    """Search HuggingFace Hub for models matching the query."""
    effective_query = _canonical_hub_search_query(query)
    if not effective_query:
        return []
    try:
        params = urllib.parse.urlencode({
            "search": effective_query,
            "limit": str(max(limit * 5, 60)),
            "full": "true",
        })
        url = f"https://huggingface.co/api/models?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "ChaosEngineAI/0.2.0"})
        token = _hf_token_value()
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=8, context=_hub_ssl_context()) as resp:
            data = json.loads(resp.read().decode())
    except Exception:
        return []

    results: list[dict[str, Any]] = []
    for model in data:
        if not _model_is_text_discover_candidate(model):
            continue
        if not _hub_model_matches_query(model, effective_query):
            continue
        model_id = str(model.get("id") or "")
        if not model_id:
            continue
        tags = model.get("tags") or []
        tag_set = {t.lower() for t in tags}

        # Determine format
        is_gguf = "gguf" in tag_set
        is_mlx = any("mlx" in t for t in tag_set)
        fmt = "GGUF" if is_gguf else "MLX" if is_mlx else "Transformers"
        launch_mode = "direct" if is_gguf else "convert"
        backend = "llama.cpp" if is_gguf else "mlx"

        # Check local availability
        name_lower = model_id.lower()
        available_locally = any(
            name_lower in str(item.get("name", "")).lower()
            or name_lower in str(item.get("path", "")).lower()
            for item in library
        )

        # Extract author/org
        parts = model_id.split("/", 1)
        provider = parts[0] if len(parts) > 1 else "Community"

        downloads = model.get("downloads") or 0
        likes = model.get("likes") or 0
        last_modified = str(model.get("lastModified") or "").strip() or None
        created_at = str(model.get("createdAt") or "").strip() or None

        results.append({
            "id": model_id,
            "repo": model_id,
            "name": parts[-1] if parts else model_id,
            "provider": provider,
            "link": f"https://huggingface.co/{model_id}",
            "format": fmt,
            "tags": tags,
            "downloads": downloads,
            "likes": likes,
            "downloadsLabel": f"{downloads:,} downloads",
            "likesLabel": f"{likes:,} likes",
            "lastModified": last_modified,
            "updatedLabel": _format_hf_updated_label(last_modified),
            "createdAt": created_at,
            "releaseLabel": _format_release_label(created_at),
            "availableLocally": available_locally,
            "launchMode": launch_mode,
            "backend": backend,
        })

    results.sort(
        key=lambda entry: (
            _parse_iso_datetime(str(entry.get("lastModified") or "") or None) or datetime.min.replace(tzinfo=timezone.utc),
            int(entry.get("downloads") or 0),
            int(entry.get("likes") or 0),
        ),
        reverse=True,
    )
    return results[:limit]


def _classify_hub_file(name: str) -> str:
    lowered = name.lower()
    if lowered.endswith((".gguf", ".safetensors", ".bin", ".pt", ".pth")):
        if "mmproj" in lowered:
            return "vision_projector"
        return "weight"
    if lowered in {"config.json", "generation_config.json"}:
        return "config"
    if "tokenizer" in lowered or lowered in {"vocab.json", "merges.txt", "special_tokens_map.json"}:
        return "tokenizer"
    if lowered.startswith("readme") or lowered.endswith(".md"):
        return "readme"
    if lowered.endswith((".jinja", ".chat_template")):
        return "template"
    return "other"


def _hub_repo_file_payload(
    repo_id: str,
    files: list[dict[str, Any]],
    *,
    total_bytes: int | None = None,
    license_value: str | None = None,
    tags: list[str] | None = None,
    pipeline_tag: str | None = None,
    last_modified: str | None = None,
    warning: str | None = None,
) -> dict[str, Any]:
    files.sort(key=lambda entry: (-int(entry.get("sizeBytes") or 0), str(entry.get("path") or "")))
    effective_total = total_bytes if total_bytes is not None else sum(int(entry.get("sizeBytes") or 0) for entry in files)
    return {
        "repo": repo_id,
        "files": files,
        "totalSizeBytes": int(effective_total),
        "totalSizeGb": _bytes_to_gb(effective_total),
        "license": license_value,
        "tags": tags or [],
        "pipelineTag": pipeline_tag,
        "lastModified": last_modified,
        "warning": warning,
    }


def _hub_repo_files(repo_id: str) -> dict[str, Any]:
    """Return file list + metadata for a Hugging Face repo.

    Uses the public REST API so transient failures on the heavier tree
    endpoint do not make Discover look broken. Honours HF_TOKEN /
    HUGGING_FACE_HUB_TOKEN for gated repos and degrades to a non-fatal
    warning on transient upstream 5xx errors.
    """
    cache_key = (repo_id, _hf_token_cache_key())
    cached = _HUB_FILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    token = _hf_token_value()
    try:
        encoded_repo = urllib.parse.quote(repo_id, safe="/")
        url = f"https://huggingface.co/api/models/{encoded_repo}?blobs=true"
        req = urllib.request.Request(url, headers={"User-Agent": "ChaosEngineAI/0.2.0"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=10, context=_hub_ssl_context()) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        status = getattr(exc, "code", None)
        if status in (401, 403):
            raise RuntimeError(
                f"Hugging Face refused access to {repo_id} (HTTP {status}). "
                f"Set HF_TOKEN in Settings."
            ) from exc
        if status == 404:
            raise RuntimeError(f"Hugging Face repository not found: {repo_id}") from exc
        if status is not None and status >= 500:
            return _hub_repo_file_payload(
                repo_id,
                [],
                warning=(
                    f"Hugging Face file preview is temporarily unavailable (HTTP {status}). "
                    "You can still download this repo."
                ),
            )
        raise RuntimeError(f"Hugging Face request failed: {exc}") from exc
    except (OSError, json.JSONDecodeError):
        return _hub_repo_file_payload(
            repo_id,
            [],
            warning=(
                "Hugging Face file preview is temporarily unavailable right now. "
                "You can still download this repo."
            ),
        )

    all_files: list[dict[str, Any]] = []
    display_files: list[dict[str, Any]] = []
    total_bytes = 0
    for sibling in data.get("siblings") or []:
        path = str(sibling.get("rfilename") or "")
        if not path:
            continue
        lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
        size_bytes = sibling.get("size") or lfs.get("size") or 0
        try:
            size_int = int(size_bytes)
        except (TypeError, ValueError):
            size_int = 0
        record = {
            "path": path,
            "sizeBytes": size_int,
            "sizeGb": _bytes_to_gb(size_int),
            "kind": _classify_hub_file(path),
            # Its name in the cache, where a part of it is all there is of an unfinished file.
            "blob": str(lfs.get("sha256") or sibling.get("blobId") or ""),
        }
        total_bytes += size_int
        all_files.append(record)
        if "/" not in path:
            display_files.append(record)

    if not display_files:
        display_files = all_files[:40]

    card = data.get("cardData") or {}
    license_value = card.get("license") if isinstance(card, dict) else None
    payload = _hub_repo_file_payload(
        repo_id,
        display_files,
        total_bytes=total_bytes,
        license_value=license_value,
        tags=list(data.get("tags") or []),
        pipeline_tag=data.get("pipeline_tag"),
        last_modified=data.get("lastModified"),
    )
    # Every file with its folder: a download that picks one quant names its files from this list.
    payload["allFiles"] = all_files
    _HUB_FILE_CACHE[cache_key] = payload
    return payload






def _known_repo_size_gb(repo_id: str, catalog_only: bool = False) -> float | None:
    """Size of a repo in GB: the cached Hub total (the whole repo), else the download the catalog row names: ``downloadGb``
    of a picture or clip row (its ``sizeGb`` is mostly the weights in memory), else ``sizeGb``.

    ``catalog_only`` skips the Hub total, for rows whose download fetches only some of the repo's files.
    """
    cached = None if catalog_only else _HUB_FILE_CACHE.get((repo_id, _hf_token_cache_key()))
    if cached is not None:
        cached_total = cached.get("totalSizeGb")
        if isinstance(cached_total, (int, float)) and cached_total > 0:
            return float(cached_total)

    for family in MODEL_FAMILIES:
        for variant in family["variants"]:
            if str(variant.get("repo") or "") != repo_id:
                continue
            try:
                size_gb = float(variant.get("sizeGb") or 0)
            except (TypeError, ValueError):
                size_gb = 0.0
            if size_gb > 0:
                return size_gb

    for family in (*IMAGE_MODEL_FAMILIES, *IMAGE_UPSCALE_FAMILIES):
        for variant in family["variants"]:
            if str(variant.get("repo") or "") != repo_id:
                continue
            try:
                size_gb = float(variant.get("downloadGb") or variant.get("sizeGb") or 0)
            except (TypeError, ValueError):
                size_gb = 0.0
            if size_gb > 0:
                return size_gb

    for family in (*VIDEO_MODEL_FAMILIES, *MUSIC_MODEL_FAMILIES):
        for variant in family["variants"]:
            if str(variant.get("repo") or "") != repo_id:
                continue
            try:
                size_gb = float(variant.get("downloadGb") or variant.get("sizeGb") or 0)
            except (TypeError, ValueError):
                size_gb = 0.0
            if size_gb > 0:
                return size_gb

    return None


def _kept_hub_files(repo_id: str) -> list[dict[str, Any]]:
    """The file list of a repo as it was read last, without a request; empty when it was not."""
    return (_HUB_FILE_CACHE.get((repo_id, _hf_token_cache_key())) or {}).get("allFiles") or []


def _hf_repo_preflight_size_gb(repo_id: str) -> float | None:
    """The size of the whole repo, for a download that starts now: its file list is read anew.

    The download asks for files by the names in the list. With a list from before the author changed the repo, it and
    every retry would fail until the app is restarted. A list that was read stays when the Hub does not give a new one.
    """
    cache_key = (repo_id, _hf_token_cache_key())
    kept = _HUB_FILE_CACHE.pop(cache_key, None)
    try:
        payload = _hub_repo_files(repo_id)
    except RuntimeError:
        if kept is None:
            raise
        payload = {}
    if kept is not None and not payload.get("allFiles"):
        _HUB_FILE_CACHE[cache_key] = payload = kept
    total_gb = payload.get("totalSizeGb")
    if isinstance(total_gb, (int, float)) and total_gb > 0:
        return float(total_gb)
    return None


# Well-known HF authors that re-host quantized mirrors of popular
# image/video base models. The search strategy is "ask the Hub for
# repos whose id contains the base model name + a quantization tag"
# rather than hard-coding the full list, so newly-added city96/QuantStack
# mirrors light up automatically once they're indexed.
_QUANT_MIRROR_AUTHORS: tuple[str, ...] = (
    "city96",
    "QuantStack",
    "calcuis",
    "lllyasviel",
)

_QUANT_FORMAT_TAGS: dict[str, str] = {
    "gguf": "GGUF",
    "bitsandbytes": "NF4",
    "nf4": "NF4",
    "4bit": "4bit",
    "8bit": "8bit",
    "int8": "int8",
}


def _classify_quant_format(tags: list[Any]) -> str | None:
    lowered = {str(tag or "").lower() for tag in tags}
    for token, label in _QUANT_FORMAT_TAGS.items():
        if token in lowered:
            return label
    return None


def _find_quantized_variants(repo_id: str, limit: int = 12) -> list[dict[str, Any]]:
    """Search HF for community-quantized mirrors of a base image/video model.

    city96 ships GGUF quants of FLUX, LTX-Video, Wan, HunyuanVideo; the
    ``bitsandbytes`` community re-hosts NF4 mirrors for consumer GPUs.
    Instead of pre-baking every quant into the catalog, this helper
    queries the Hub on-demand so newly published mirrors surface
    automatically. Quiet-failure path: any network or Hub error
    returns ``[]`` so the caller shows the catalog-only variants.
    """
    if not repo_id or "/" not in repo_id:
        return []
    base_name = repo_id.split("/", 1)[-1].strip()
    if not base_name:
        return []

    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for author in _QUANT_MIRROR_AUTHORS:
        try:
            params = urllib.parse.urlencode({
                "author": author,
                "search": base_name,
                "limit": "25",
                "full": "true",
            })
            url = f"https://huggingface.co/api/models?{params}"
            req = urllib.request.Request(
                url, headers={"User-Agent": "ChaosEngineAI/0.2.0"},
            )
            with urllib.request.urlopen(req, timeout=8, context=_hub_ssl_context()) as resp:
                data = json.loads(resp.read().decode())
        except Exception:
            continue
        for model in data:
            model_id = str(model.get("id") or "")
            if not model_id or model_id in seen_ids:
                continue
            lowered_id = model_id.lower()
            if base_name.lower() not in lowered_id:
                continue
            tags = model.get("tags") or []
            fmt = _classify_quant_format(tags)
            # Fall back to name-pattern detection when tags are missing.
            if fmt is None:
                if "gguf" in lowered_id:
                    fmt = "GGUF"
                elif "nf4" in lowered_id or "bnb" in lowered_id:
                    fmt = "NF4"
            if fmt is None:
                continue
            seen_ids.add(model_id)
            results.append({
                "id": model_id,
                "repo": model_id,
                "baseRepo": repo_id,
                "name": model_id.split("/", 1)[-1],
                "provider": author,
                "format": fmt,
                "link": f"https://huggingface.co/{model_id}",
                "downloads": int(model.get("downloads") or 0),
                "likes": int(model.get("likes") or 0),
                "lastModified": str(model.get("lastModified") or "") or None,
            })

    results.sort(
        key=lambda entry: (
            int(entry.get("downloads") or 0),
            int(entry.get("likes") or 0),
        ),
        reverse=True,
    )
    return results[:limit]
