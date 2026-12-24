"""Image model helpers: variant lookup, metadata, generation artifacts, output CRUD."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend_service.catalog import IMAGE_MODEL_FAMILIES, LATEST_IMAGE_TRACKED_SEEDS
from backend_service.catalog.image_models import current_image_id
from backend_service.catalog.image_upscale_models import upscale_variants
from backend_service.helpers.fit import annotate_fit
from backend_service.helpers.formatting import _bytes_to_gb
from backend_service.helpers.generation_limits import size_limit_fields
from backend_service.helpers.recommendations import annotate_recommendations
from backend_service.helpers.step_presets import step_presets
from backend_service.helpers.huggingface import (
    _classify_hub_file,
    _format_hf_updated_label,
    _format_release_label,
    _hf_number_label,
    _hf_repo_snapshot_dir,
    _hf_token_cache_key,
    _hf_token_value,
    _parse_iso_datetime,
)
from backend_service.helpers.discovery import _path_size_bytes
from backend_service.helpers.image_artifacts import (
    _delete_image_output,
    _find_image_output,
    _load_image_outputs,
    _save_image_artifact,
)
from backend_service.helpers.image_validation import (
    _friendly_image_download_error,
    _image_download_validation_error,
    _image_repo_runtime_ready,
    _image_variant_available_locally,
)
from backend_service.helpers.platform_filter import (
    filter_mlx_only_families,
    is_apple_silicon,
)

if TYPE_CHECKING:
    from backend_service.helpers.hardware_class import HardwareClass


_IMAGE_DISCOVER_METADATA_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_IMAGE_DISCOVER_METADATA_TTL_SECONDS = 6 * 60 * 60
_LATEST_IMAGE_MODELS_CACHE: tuple[float, str, list[dict[str, Any]]] | None = None
_LATEST_IMAGE_MODELS_TTL_SECONDS = 3 * 60 * 60

# Cache keyed by (path, mtime_ns) — we recompute only when the snapshot dir
# actually changes. A fresh os.stat() is cheap enough to do per payload call.
_SNAPSHOT_SIZE_CACHE: dict[tuple[str, int], int] = {}


def _positive_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed > 0:
        return parsed
    return None


def _positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    if parsed > 0:
        return parsed
    return None


def _image_seed_size_metadata(seed: dict[str, Any]) -> tuple[float, float | None, float | None]:
    catalog_size_gb = _positive_float(seed.get("sizeGb"))
    core_weights_gb = _positive_float(seed.get("coreWeightsGb")) or catalog_size_gb
    repo_size_gb = _positive_float(seed.get("repoSizeGb"))
    size_gb = core_weights_gb or repo_size_gb or catalog_size_gb or 0.0
    return float(size_gb), core_weights_gb, repo_size_gb


def _tracked_seed_for_repo(repo_id: str) -> dict[str, Any] | None:
    for seed in LATEST_IMAGE_TRACKED_SEEDS:
        if str(seed.get("repo") or "") == repo_id:
            return seed
    return None


def _clear_image_discover_caches() -> None:
    global _LATEST_IMAGE_MODELS_CACHE
    _IMAGE_DISCOVER_METADATA_CACHE.clear()
    _LATEST_IMAGE_MODELS_CACHE = None


def _snapshot_on_disk_bytes(snapshot_dir: Path | None) -> int | None:
    """Walk the HF snapshot dir and return its true on-disk byte size.

    Delegates to ``_path_size_bytes`` which dedupes by inode, so HF's
    ``snapshots/<commit>/ -> blobs/<hash>`` symlink farm counts each blob
    exactly once. Returns ``None`` when the path is missing or empty so
    callers can distinguish "not on disk" from "zero bytes".
    """
    if snapshot_dir is None:
        return None
    try:
        stat_result = snapshot_dir.stat()
    except OSError:
        return None
    cache_key = (str(snapshot_dir), stat_result.st_mtime_ns)
    cached = _SNAPSHOT_SIZE_CACHE.get(cache_key)
    if cached is not None:
        return cached or None
    total = _path_size_bytes(snapshot_dir)
    _SNAPSHOT_SIZE_CACHE[cache_key] = total
    return total or None


def _own_file(variant: dict[str, Any]) -> str | None:
    """The file that is this row's alone in a repo with the files of several rows (the 8-bit and the 4-bit FLUX 3
    Klein): it is downloaded, shown and deleted by itself. None for any other row, whose repo is one download."""
    from backend_service.helpers.image_validation import _sdcpp_gguf_files

    own = str(variant.get("ggufFile") or "")
    files = _sdcpp_gguf_files(str(variant.get("repo") or "")) if variant.get("engine") == "sdcpp" else []
    return own if len(files) > 1 and own in files else None


def _own_file_on_disk(variant: dict[str, Any], snapshot_dir: Path | None) -> tuple[bool, int | None] | None:
    """Whether this row has data on disk, and how much, judged by its own file (``_own_file``). None for a row that
    is judged by its whole repo."""
    from backend_service.helpers import hub_selection
    from backend_service.helpers.image_validation import _sdcpp_gguf_files

    repo, own = str(variant.get("repo") or ""), _own_file(variant)
    if own is None:
        return None
    if snapshot_dir is None:
        return False, None
    try:
        return True, (snapshot_dir / own).stat().st_size
    except OSError:
        pass
    # Not there: unfinished when it is the file last asked for, or when nothing says whose the unfinished data is.
    note = hub_selection.read(repo)
    if note is not None:
        return note["file"] == own, None
    return not any((snapshot_dir / name).is_file() for name in _sdcpp_gguf_files(repo)), None


def _image_variant_inputs(variant: dict[str, Any]) -> dict[str, Any]:
    """Which Studio inputs the variant's engine reads; the Studio hides the others.

    An mflux checkpoint takes the arguments its family table lists (the distilled
    ones have no guidance, most have no negative prompt); every other engine reads both.
    """
    from backend_service.helpers.media_input import picture_input

    pictures = picture_input(variant, "image")  # the one answer on what pictures the row takes
    takes = {"maxReferenceImages": pictures["count"], "pictureInput": pictures}
    repo = str(variant.get("repo") or "").lower()
    if variant.get("fixedSteps") or "flux.1-schnell" in repo or "flux.2-klein-4b" in repo:
        # Distilled without guidance: a value sent with the request does nothing.
        return {"acceptsGuidance": False, "acceptsNegativePrompt": False, **takes}
    if variant.get("engine") == "mflux":
        from backend_service.image_runtime.mflux_engine import mflux_family_for_repo

        family = mflux_family_for_repo(str(variant.get("repo") or ""))
        if family is not None:
            return {
                "acceptsGuidance": family.takes_guidance,
                "acceptsNegativePrompt": family.takes_negative_prompt,
                **takes,
            }
    if variant.get("engine") == "sdcpp":
        from backend_service.sdcpp_image_runtime import takes_guidance

        guided = takes_guidance(str(variant.get("repo") or ""))
        return {"acceptsGuidance": guided, "acceptsNegativePrompt": guided, **takes}
    from backend_service.image_runtime.flux3_modular import FLUX3_MODULAR_REPOS

    repo = str(variant.get("repo") or "")
    if not variant.get("engine") and repo in FLUX3_MODULAR_REPOS:
        # FLUX.3 on diffusers: the distilled checkpoint takes no guidance and no negative prompt. Editing from
        # reference pictures is not offered: without BFL's prompt upsampler the 4090 test returned the reference
        # nearly unchanged (FU-273).
        return {
            "acceptsGuidance": not FLUX3_MODULAR_REPOS[repo],
            "acceptsNegativePrompt": False,
            **takes,
        }
    return {"acceptsGuidance": True, "acceptsNegativePrompt": True, **takes}


# FU-476: the catalogue's runtime string for the plain diffusers rows reads "Stub diffusion pipeline", which the
# Studio printed in its header ("this is fake"). The string stays as it is (the platform gate and tests read
# ``runtime``); the pages show ``runtimeLabel``.
_RUNTIME_DISPLAY_LABELS = {"Stub diffusion pipeline": "diffusers"}


def image_runtime_label(variant: dict[str, Any]) -> str | None:
    """The runtime name to show for a catalog row; ``runtime`` itself is left unchanged."""
    runtime = variant.get("runtime")
    if not isinstance(runtime, str) or not runtime:
        return None
    return _RUNTIME_DISPLAY_LABELS.get(runtime, runtime)


def _image_model_payloads(
    library: list[dict[str, Any]],
    hardware: HardwareClass | None = None,
    *,
    live: bool = True,
) -> list[dict[str, Any]]:
    """The image catalog with per-variant availability and fit, plus live Hugging Face metadata unless ``live`` is
    False (what is installed, runnable and fits needs no Hub request)."""
    from backend_service import licence_gate

    # Territory-limited rows (D-76) are left out of every list until the user confirms.
    source_families, _ = licence_gate.filter_families(IMAGE_MODEL_FAMILIES)
    repo_metadata: dict[str, dict[str, Any]] = {}
    repos = sorted({
        str(variant.get("repo") or "")
        for family in source_families
        for variant in family["variants"]
        if str(variant.get("repo") or "")
    }) if live else []
    if repos:
        with ThreadPoolExecutor(max_workers=min(4, len(repos))) as executor:
            future_map = {
                executor.submit(_image_repo_live_metadata, repo): repo
                for repo in repos
            }
            try:
                for future in as_completed(future_map, timeout=8):
                    repo = future_map[future]
                    try:
                        repo_metadata[repo] = future.result(timeout=2)
                    except Exception:
                        repo_metadata[repo] = {
                            "metadataWarning": "Live Hugging Face metadata is temporarily unavailable. Showing curated defaults.",
                        }
            except TimeoutError:
                pass  # Return whatever we have so far; missing repos get curated defaults

    families: list[dict[str, Any]] = []
    for family in source_families:
        variants = []
        for variant in family["variants"]:
            repo_id = str(variant.get("repo") or "")
            snapshot_dir = _hf_repo_snapshot_dir(repo_id) if repo_id else None
            live_metadata = repo_metadata.get(repo_id, {})
            curated_release_date = str(variant.get("releaseDate") or "").strip() or None
            curated_release_label = _format_release_label(curated_release_date)
            release_label = curated_release_label or live_metadata.get("releaseLabel")
            own_file = _own_file_on_disk(variant, snapshot_dir)
            has_data, on_disk_bytes = own_file or (snapshot_dir is not None, _snapshot_on_disk_bytes(snapshot_dir))
            variants.append(
                {
                    **variant,
                    **live_metadata,
                    "source": "curated",
                    "runtimeLabel": image_runtime_label(variant),
                    "familyName": family.get("name"),
                    "availableLocally": _image_variant_available_locally(variant, library),
                    **_image_variant_inputs(variant),
                    "stepPresets": step_presets(variant),
                    **size_limit_fields(variant),
                    "ownFile": _own_file(variant),
                    "hasLocalData": has_data,
                    "localPath": str(snapshot_dir) if snapshot_dir and has_data else None,
                    "releaseDate": curated_release_date,
                    "releaseLabel": release_label,
                    "onDiskBytes": on_disk_bytes,
                    "onDiskGb": _bytes_to_gb(on_disk_bytes) if on_disk_bytes else None,
                }
            )
        # Variants that use the same download (FLUX.2 Klein 4B for diffusers
        # and mflux, the FLUX.1 Dev LoRA rows) are flagged, as in Video, so the
        # Models tab says deleting one removes files the others use. A row with a file of its own shares nothing.
        from backend_service.helpers.video import _annotate_shared_repo_siblings

        _annotate_shared_repo_siblings([variant for variant in variants if variant["ownFile"] is None])
        for variant in variants:
            if variant["ownFile"] is not None:
                _annotate_shared_repo_siblings([variant])
        families.append(
            {
                **family,
                "updatedLabel": _best_image_family_updated_label(family, variants),
                "variants": variants,
            }
        )
    families = filter_mlx_only_families(families, on_apple_silicon=is_apple_silicon())
    # A row whose plain time is a Mac figure carries its NVIDIA time too: take the one for this machine, if any. Done
    # before the fit pass, which ranks the builds of a family by it, wherever it was taken.
    from backend_service.helpers.hardware_class import host_hardware_class
    from backend_service.helpers.time_estimate import catalog_seconds_for_host

    hardware_kind = (hardware or host_hardware_class()).kind
    for family in families:
        for variant in family.get("variants") or []:
            if "estimatedGenerationSecondsCuda" in variant or hardware_kind == "cpu":
                variant["estimatedGenerationSeconds"] = catalog_seconds_for_host(variant, hardware_kind)
    # ``engineMissing`` on every variant first (M1): the best fit and the advice read it.
    from backend_service.helpers.engine_presence import mark_engine_device, mark_missing_engines

    mark_missing_engines(families)
    mark_engine_device(families)
    # Hardware fit: ``fit`` on every variant, ``bestFitVariantId`` on every family.
    families = annotate_fit(families, "image", hardware)
    from backend_service.helpers.model_advice import annotate_advice

    annotate_advice(families, "image", hardware.kind if hardware else None)
    # Studio "Recommended for this machine" panel: ``recommendedSettings`` per variant.
    families = annotate_recommendations(families, "image", hardware)
    # What is shown is only a time taken on this kind of computer (IMG-07).
    for family in families:
        for variant in family.get("variants") or []:
            variant["estimatedGenerationSeconds"] = catalog_seconds_for_host(variant, hardware_kind, "image")
    return families


def _find_image_variant(model_id: str) -> dict[str, Any] | None:
    model_id = current_image_id(model_id)
    # Search curated families first
    for family in IMAGE_MODEL_FAMILIES:
        for variant in family["variants"]:
            if variant["id"] == model_id:
                return variant
    # Search tracked latest seeds (their id == repo)
    for seed in LATEST_IMAGE_TRACKED_SEEDS:
        repo = str(seed.get("repo") or "")
        if repo == model_id:
            size_gb, core_weights_gb, repo_size_gb = _image_seed_size_metadata(seed)
            return {
                "id": repo,
                "repo": repo,
                "name": seed.get("name") or repo.split("/", 1)[-1],
                "provider": seed.get("provider") or "Community",
                "sizeGb": size_gb,
                "runtimeFootprintGb": seed.get("runtimeFootprintGb"),
                "runtimeFootprintMpsGb": seed.get("runtimeFootprintMpsGb"),
                "runtimeFootprintCudaGb": seed.get("runtimeFootprintCudaGb"),
                "runtimeFootprintCpuGb": seed.get("runtimeFootprintCpuGb"),
                "coreWeightsGb": core_weights_gb,
                "repoSizeGb": repo_size_gb,
                "styleTags": list(seed.get("styleTags") or []),
                "taskSupport": list(seed.get("taskSupport") or ["txt2img"]),
                "recommendedResolution": seed.get("recommendedResolution") or "1024x1024",
                **size_limit_fields(seed),
            }
    return None


def _find_image_variant_by_repo(repo: str) -> dict[str, Any] | None:
    for family in IMAGE_MODEL_FAMILIES:
        for variant in family["variants"]:
            if variant["repo"] == repo:
                return variant
    # Search tracked latest seeds
    for seed in LATEST_IMAGE_TRACKED_SEEDS:
        seed_repo = str(seed.get("repo") or "")
        if seed_repo == repo:
            size_gb, core_weights_gb, repo_size_gb = _image_seed_size_metadata(seed)
            return {
                "id": seed_repo,
                "repo": seed_repo,
                "name": seed.get("name") or seed_repo.split("/", 1)[-1],
                "provider": seed.get("provider") or "Community",
                "sizeGb": size_gb,
                "runtimeFootprintGb": seed.get("runtimeFootprintGb"),
                "runtimeFootprintMpsGb": seed.get("runtimeFootprintMpsGb"),
                "runtimeFootprintCudaGb": seed.get("runtimeFootprintCudaGb"),
                "runtimeFootprintCpuGb": seed.get("runtimeFootprintCpuGb"),
                "coreWeightsGb": core_weights_gb,
                "repoSizeGb": repo_size_gb,
                "styleTags": list(seed.get("styleTags") or []),
                "taskSupport": list(seed.get("taskSupport") or ["txt2img"]),
                "recommendedResolution": seed.get("recommendedResolution") or "1024x1024",
                **size_limit_fields(seed),
            }
    return None


def _image_repo_live_metadata(repo_id: str) -> dict[str, Any]:
    now = time.time()
    cache_key = (repo_id, _hf_token_cache_key())
    cached = _IMAGE_DISCOVER_METADATA_CACHE.get(cache_key)
    if cached is not None:
        cached_at, payload = cached
        if (now - cached_at) < _IMAGE_DISCOVER_METADATA_TTL_SECONDS:
            return payload

    token = _hf_token_value()
    payload: dict[str, Any]
    try:
        encoded_repo = urllib.parse.quote(repo_id, safe="/")
        url = f"https://huggingface.co/api/models/{encoded_repo}?blobs=true"
        req = urllib.request.Request(url, headers={"User-Agent": "ChaosEngineAI/0.2.0"})
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode())

        total_bytes = 0
        weight_bytes = 0
        used_storage_bytes = _positive_int(data.get("usedStorage"))
        for sibling in data.get("siblings") or []:
            if not isinstance(sibling, dict):
                continue
            path = str(sibling.get("rfilename") or "")
            if not path:
                continue
            lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
            size_int = _positive_int(sibling.get("size")) or _positive_int(lfs.get("size")) or 0
            total_bytes += size_int
            if _classify_hub_file(path) == "weight":
                weight_bytes += size_int
        if total_bytes <= 0 and used_storage_bytes is not None:
            total_bytes = used_storage_bytes

        card = data.get("cardData") or {}
        license_value = str(card.get("license") or "").strip() or None if isinstance(card, dict) else None
        downloads = int(data.get("downloads") or 0)
        likes = int(data.get("likes") or 0)
        last_modified = str(data.get("lastModified") or "").strip() or None
        created_at = str(data.get("createdAt") or "").strip() or None
        payload = {
            "downloads": downloads,
            "likes": likes,
            "downloadsLabel": _hf_number_label(downloads, "downloads") if downloads > 0 else None,
            "likesLabel": _hf_number_label(likes, "likes") if likes > 0 else None,
            "lastModified": last_modified,
            "updatedLabel": _format_hf_updated_label(last_modified),
            "createdAt": created_at,
            "releaseLabel": _format_release_label(created_at),
            "license": license_value,
            "gated": bool(data.get("gated")),
            "pipelineTag": str(data.get("pipeline_tag") or "").strip() or None,
            "repoSizeBytes": total_bytes or None,
            "repoSizeGb": _bytes_to_gb(total_bytes) if total_bytes > 0 else None,
            "coreWeightsBytes": weight_bytes or None,
            "coreWeightsGb": _bytes_to_gb(weight_bytes) if weight_bytes > 0 else None,
            "metadataWarning": None,
        }
    except urllib.error.HTTPError as exc:
        status = getattr(exc, "code", None)
        payload = {
            "metadataWarning": (
                f"Live Hugging Face metadata is temporarily unavailable (HTTP {status}). Showing curated defaults."
                if status is not None
                else "Live Hugging Face metadata is temporarily unavailable. Showing curated defaults."
            ),
        }
    except (OSError, json.JSONDecodeError):
        payload = {
            "metadataWarning": "Live Hugging Face metadata is temporarily unavailable. Showing curated defaults.",
        }

    _IMAGE_DISCOVER_METADATA_CACHE[cache_key] = (now, payload)
    return payload


def _best_image_family_updated_label(family: dict[str, Any], variants: list[dict[str, Any]]) -> str:
    best_dt: datetime | None = None
    best_label: str | None = None
    for variant in variants:
        last_modified = _parse_iso_datetime(str(variant.get("lastModified") or "") or None)
        if last_modified is None:
            continue
        if best_dt is None or last_modified > best_dt:
            best_dt = last_modified
            best_label = str(variant.get("updatedLabel") or "") or None
    return best_label or str(family.get("updatedLabel") or "Curated")


def _image_task_support_from_metadata(pipeline_tag: str | None, tags: list[str]) -> list[str]:
    pipeline = str(pipeline_tag or "").lower()
    lowered_tags = {str(tag).lower() for tag in tags}
    tasks: list[str] = []
    if (
        pipeline == "text-to-image"
        or "text-to-image" in lowered_tags
        or "image-generation" in lowered_tags
    ):
        tasks.append("txt2img")
    if (
        pipeline == "image-to-image"
        or "image-to-image" in lowered_tags
        or "image-edit" in lowered_tags
        or "editing" in lowered_tags
    ):
        tasks.append("img2img")
    if pipeline == "inpainting" or "inpainting" in lowered_tags or "inpaint" in lowered_tags:
        tasks.append("inpaint")
    return tasks or ["txt2img"]


def _image_recommended_resolution(repo_id: str, pipeline_tag: str | None, tags: list[str]) -> str:
    lowered = repo_id.lower()
    lowered_tags = {str(tag).lower() for tag in tags}
    if "2048" in lowered or "2k" in lowered_tags or "hunyuanimage-2.1" in lowered:
        return "2048x2048"
    if "768" in lowered:
        return "768x768"
    if "512" in lowered:
        return "512x512"
    if "1024" in lowered or "sdxl" in lowered or "flux" in lowered or "sana" in lowered:
        return "1024x1024"
    if str(pipeline_tag or "").lower() == "text-to-image":
        return "1024x1024"
    return "Unknown"


def _image_discover_style_tags(tags: list[str]) -> list[str]:
    preferred = {
        "photoreal",
        "illustration",
        "anime",
        "general",
        "fast",
        "detailed",
        "turbo",
        "distilled",
        "edit",
        "inpaint",
        "flux",
        "sana",
        "qwenimage",
        "hidream",
    }
    seen: list[str] = []
    for tag in tags:
        lowered = str(tag).lower()
        if lowered in preferred and lowered not in seen:
            seen.append(lowered)
    return seen[:4]


def _is_launchable_image_repo(repo_id: str) -> bool:
    """True when ``repo_id`` resolves to a Studio-launchable variant.

    Curated families in ``IMAGE_MODEL_FAMILIES`` have explicit runtime
    routing (flow-match flags, sampler registry, scheduler defaults).
    Repos seen only via ``LATEST_IMAGE_TRACKED_SEEDS`` or live HF
    discovery do not — Studio's dropdown is fed by the families list,
    so those repos would download but never appear there. The frontend
    uses this flag to surface a "Watching upstream" badge + disable
    the download CTA with a tooltip explaining why.
    """
    if not repo_id:
        return False
    for family in IMAGE_MODEL_FAMILIES:
        for variant in family["variants"]:
            if str(variant.get("repo") or "") == repo_id:
                return True
    return False


def _tracked_latest_seed_payloads(library: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for seed in LATEST_IMAGE_TRACKED_SEEDS:
        repo_id = str(seed.get("repo") or "")
        if not repo_id:
            continue
        release_date = str(seed.get("releaseDate") or "").strip() or None
        snapshot_dir = _hf_repo_snapshot_dir(repo_id)
        on_disk_bytes = _snapshot_on_disk_bytes(snapshot_dir)
        size_gb, core_weights_gb, repo_size_gb = _image_seed_size_metadata(seed)
        payloads.append(
            {
                "id": repo_id,
                "familyId": "latest",
                "familyName": "Latest Releases",
                "name": seed.get("name") or repo_id.split("/", 1)[-1],
                "provider": seed.get("provider") or (repo_id.split("/", 1)[0] if "/" in repo_id else "Community"),
                "repo": repo_id,
                "link": f"https://huggingface.co/{repo_id}",
                "runtime": "Tracked diffusers candidate",
                "styleTags": list(seed.get("styleTags") or []),
                "taskSupport": list(seed.get("taskSupport") or ["txt2img"]),
                "sizeGb": size_gb,
                "runtimeFootprintGb": seed.get("runtimeFootprintGb"),
                "runtimeFootprintMpsGb": seed.get("runtimeFootprintMpsGb"),
                "runtimeFootprintCudaGb": seed.get("runtimeFootprintCudaGb"),
                "runtimeFootprintCpuGb": seed.get("runtimeFootprintCpuGb"),
                "recommendedResolution": str(seed.get("recommendedResolution") or "Unknown"),
                "note": str(
                    seed.get("note")
                    or "Tracked latest image repo surfaced by ChaosEngineAI when the live latest lane is sparse."
                ),
                "availableLocally": _image_repo_runtime_ready(repo_id),
                "hasLocalData": snapshot_dir is not None,
                "localPath": str(snapshot_dir) if snapshot_dir else None,
                "onDiskBytes": on_disk_bytes,
                "onDiskGb": _bytes_to_gb(on_disk_bytes) if on_disk_bytes else None,
                "estimatedGenerationSeconds": None,
                "downloads": None,
                "likes": None,
                "downloadsLabel": None,
                "likesLabel": None,
                "lastModified": None,
                "updatedLabel": str(seed.get("updatedLabel") or "Tracked latest"),
                "createdAt": None,
                "releaseDate": release_date,
                "releaseLabel": _format_release_label(release_date),
                "license": seed.get("license"),
                "licence": seed.get("licence"),
                "gated": seed.get("gated"),
                "pipelineTag": seed.get("pipelineTag"),
                "repoSizeBytes": None,
                "repoSizeGb": repo_size_gb,
                "coreWeightsBytes": None,
                "coreWeightsGb": core_weights_gb,
                "metadataWarning": "Showing ChaosEngineAI tracked latest defaults until live Hugging Face metadata is available.",
                "source": "latest",
                "trackedOnly": not _is_launchable_image_repo(repo_id),
                **size_limit_fields(seed),
            }
        )
    return payloads


def _is_latest_image_candidate(model: dict[str, Any], curated_repos: set[str]) -> bool:
    model_id = str(model.get("id") or "")
    if not model_id or model_id in curated_repos:
        return False
    lowered = model_id.lower()
    excluded_fragments = (
        "-lora",
        "_lora",
        "lora-",
        "controlnet",
        "ip-adapter",
        "adapter",
        "tensorrt",
        "_amdgpu",
        "onnx",
        "embedding",
        "instruct-pix2pix",
    )
    if any(fragment in lowered for fragment in excluded_fragments):
        return False

    tags = {str(tag).lower() for tag in (model.get("tags") or [])}
    pipeline_tag = str(model.get("pipeline_tag") or "").lower()
    excluded_tags = {
        "lora",
        "controlnet",
        "adapter",
        "adapters",
        "textual-inversion",
        "embedding",
        "embeddings",
        "onnx",
    }
    if tags & excluded_tags:
        return False

    trusted_providers = {
        "black-forest-labs",
        "baidu",
        "stabilityai",
        "qwen",
        "hidream-ai",
        "zai-org",
        "tongyi-mai",
        "nucleusai",
        "efficient-large-model",
        "hunyuanvideo-community",
        "tencent-hunyuan",
        "thudm",
        "diffusers",
    }
    provider = model_id.split("/", 1)[0].lower() if "/" in model_id else ""
    try:
        downloads = int(model.get("downloads") or 0)
    except (TypeError, ValueError):
        downloads = 0
    try:
        likes = int(model.get("likes") or 0)
    except (TypeError, ValueError):
        likes = 0
    if provider and provider not in trusted_providers and downloads < 1000 and likes < 25:
        return False

    if "diffusers" not in tags:
        return False
    image_pipelines = {"text-to-image", "image-to-image", "inpainting"}
    if pipeline_tag in image_pipelines:
        return True
    if {"text-to-image", "image-generation", "image-to-image", "inpainting", "inpaint"} & tags:
        return True
    return False


def _latest_image_model_payloads(library: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
    global _LATEST_IMAGE_MODELS_CACHE

    curated_repos = {
        str(variant.get("repo") or "")
        for family in IMAGE_MODEL_FAMILIES
        for variant in family["variants"]
        if str(variant.get("repo") or "")
    }

    now = time.time()
    token_cache_key = _hf_token_cache_key()
    cached_entries = _LATEST_IMAGE_MODELS_CACHE
    if (
        cached_entries is not None
        and cached_entries[1] == token_cache_key
        and (now - cached_entries[0]) < _LATEST_IMAGE_MODELS_TTL_SECONDS
    ):
        latest = cached_entries[2]
        return [
            {
                **entry,
                "availableLocally": _image_repo_runtime_ready(str(entry.get("repo") or "")),
            }
            for entry in latest
        ]

    try:
        params = urllib.parse.urlencode({
            "filter": "diffusers",
            "sort": "createdAt",
            "direction": "-1",
            "limit": "96",
            "full": "true",
        })
        url = f"https://huggingface.co/api/models?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "ChaosEngineAI/0.2.0"})
        token = _hf_token_value()
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode())
    except Exception:
        if cached_entries is not None and cached_entries[1] == token_cache_key:
            latest = cached_entries[2]
            return [
                {
                    **entry,
                    "availableLocally": _image_repo_runtime_ready(str(entry.get("repo") or "")),
                }
                for entry in latest
            ]
        return _tracked_latest_seed_payloads(library)[:limit]

    accepted_models: list[dict[str, Any]] = []
    for model in data:
        if not isinstance(model, dict) or not _is_latest_image_candidate(model, curated_repos):
            continue
        accepted_models.append(model)
        if len(accepted_models) >= max(limit * 2, limit):
            break

    candidates: list[dict[str, Any]] = []
    for model in accepted_models:
        model_id = str(model.get("id") or "")
        provider = model_id.split("/", 1)[0] if "/" in model_id else "Community"
        tags = [str(tag) for tag in (model.get("tags") or [])]
        pipeline_tag = str(model.get("pipeline_tag") or "").strip() or None
        metadata = _image_repo_live_metadata(model_id)
        snapshot_dir = _hf_repo_snapshot_dir(model_id)
        on_disk_bytes = _snapshot_on_disk_bytes(snapshot_dir)
        on_disk_gb = _bytes_to_gb(on_disk_bytes) if on_disk_bytes else None
        tracked_seed = _tracked_seed_for_repo(model_id)
        fallback_size_gb, fallback_core_weights_gb, fallback_repo_size_gb = (
            _image_seed_size_metadata(tracked_seed)
            if tracked_seed is not None
            else (0.0, None, None)
        )
        core_weights_gb = _positive_float(metadata.get("coreWeightsGb")) or fallback_core_weights_gb
        repo_size_gb = _positive_float(metadata.get("repoSizeGb")) or fallback_repo_size_gb
        size_gb = (
            _positive_float(metadata.get("coreWeightsGb"))
            or _positive_float(metadata.get("repoSizeGb"))
            or _positive_float(on_disk_gb)
            or _positive_float(fallback_size_gb)
            or 0.0
        )
        candidates.append({
            "id": model_id,
            "familyId": "latest",
            "familyName": "Latest Releases",
            "name": model_id.split("/", 1)[-1],
            "provider": provider,
            "repo": model_id,
            "link": f"https://huggingface.co/{model_id}",
            "runtime": "Diffusers candidate",
            "styleTags": _image_discover_style_tags(tags),
            "taskSupport": _image_task_support_from_metadata(pipeline_tag, tags),
            "sizeGb": size_gb,
            "recommendedResolution": _image_recommended_resolution(model_id, pipeline_tag, tags),
            "note": (
                "Latest official diffusers-compatible image model tracked by ChaosEngineAI. "
                "Review details on Hugging Face before treating it as a fully curated Studio default."
            ),
            "availableLocally": _image_repo_runtime_ready(model_id),
            "hasLocalData": snapshot_dir is not None,
            "localPath": str(snapshot_dir) if snapshot_dir else None,
            "onDiskBytes": on_disk_bytes,
            "onDiskGb": on_disk_gb,
            "estimatedGenerationSeconds": None,
            "downloads": metadata.get("downloads"),
            "likes": metadata.get("likes"),
            "downloadsLabel": metadata.get("downloadsLabel"),
            "likesLabel": metadata.get("likesLabel"),
            "lastModified": metadata.get("lastModified"),
            "updatedLabel": metadata.get("updatedLabel"),
            "createdAt": metadata.get("createdAt"),
            "releaseLabel": metadata.get("releaseLabel"),
            "license": metadata.get("license"),
            "gated": bool(metadata.get("gated")) if metadata.get("gated") is not None else None,
            "pipelineTag": metadata.get("pipelineTag") or pipeline_tag,
            "repoSizeBytes": metadata.get("repoSizeBytes"),
            "repoSizeGb": repo_size_gb,
            "coreWeightsBytes": metadata.get("coreWeightsBytes"),
            "coreWeightsGb": core_weights_gb,
            "metadataWarning": metadata.get("metadataWarning"),
            "source": "latest",
            "trackedOnly": not _is_launchable_image_repo(model_id),
            **size_limit_fields({"recommendedResolution": _image_recommended_resolution(model_id, pipeline_tag, tags)}),
        })

    candidates.sort(
        key=lambda entry: (
            _parse_iso_datetime(str(entry.get("lastModified") or "") or None) or datetime.min.replace(tzinfo=timezone.utc),
            int(entry.get("downloads") or 0),
            int(entry.get("likes") or 0),
        ),
        reverse=True,
    )
    seen_repos = {str(entry.get("repo") or "") for entry in candidates}
    for fallback in _tracked_latest_seed_payloads(library):
        repo_id = str(fallback.get("repo") or "")
        if repo_id in seen_repos:
            continue
        candidates.append(fallback)
        seen_repos.add(repo_id)

    latest = candidates[:limit]
    _LATEST_IMAGE_MODELS_CACHE = (now, token_cache_key, latest)
    return latest


def _image_download_repo_ids() -> set[str]:
    repos = {
        str(variant.get("repo") or "")
        for family in IMAGE_MODEL_FAMILIES
        for variant in family["variants"]
        if str(variant.get("repo") or "")
    }
    repos.update(str(variant["repo"]) for variant in upscale_variants())
    repos.update(
        str(seed.get("repo") or "")
        for seed in LATEST_IMAGE_TRACKED_SEEDS
        if str(seed.get("repo") or "")
    )
    cached_entries = _LATEST_IMAGE_MODELS_CACHE
    if cached_entries is not None:
        repos.update(
            str(entry.get("repo") or "")
            for entry in cached_entries[2]
            if str(entry.get("repo") or "")
        )
    return repos


# Diffusers image pipelines (FLUX, SD3.5, SDXL, Sana, HiDream, Qwen-Image, ...)
# always load from the per-component folder layout at the snapshot root. Many
# repos also ship a legacy single-file checkpoint (e.g. ``flux1-schnell.safetensors``
# in ``black-forest-labs/FLUX.1-schnell``) for single-file loaders — ~24 GB of
# duplicate weights the diffusers pipeline never touches. Without an allowlist
# ``snapshot_download`` pulls both copies, so a 23 GB model lands on disk as
# 57+ GB. Mirrors ``_VIDEO_DIFFUSERS_ALLOW_PATTERNS`` in ``helpers/video.py``.
_IMAGE_DIFFUSERS_ALLOW_PATTERNS: list[str] = [
    "model_index.json",
    "modular_model_index.json",  # FLUX.3 ships a modular pipeline index instead
    "scheduler/**",
    "text_encoder/**",
    "text_encoder_2/**",
    "text_encoder_3/**",
    "tokenizer/**",
    "tokenizer_2/**",
    "tokenizer_3/**",
    "processor/**",
    "transformer/**",
    "transformer_2/**",
    "unet/**",
    "vae/**",
    "feature_extractor/**",
    "image_encoder/**",
    "safety_checker/**",
    "*.md",
    "LICENSE*",
]


def _image_repo_allow_patterns(repo_id: str) -> list[str] | None:
    """Patterns to pass to ``snapshot_download`` for an image repo.

    Returns ``None`` for repos that aren't known curated or tracked image
    models so arbitrary Discover hub results still download in full. Returning
    ``None`` (not an empty list) signals the caller to omit ``allow_patterns``
    entirely — an empty list would match nothing and download zero files.
    """
    if not repo_id:
        return None
    known = _image_download_repo_ids()
    if repo_id not in known:
        return None
    from backend_service.helpers.image_validation import _pinned_download_files, _sdcpp_gguf_files

    gguf_files = _sdcpp_gguf_files(repo_id)
    if gguf_files:
        # One file, never each row's: a repo with the file of several rows is asked for by file (``routes.images``).
        return [gguf_files[0], "*.md", "LICENSE*"]
    pinned = _pinned_download_files(repo_id)
    if pinned:
        return [*pinned, "*.md", "LICENSE*"]
    return list(_IMAGE_DIFFUSERS_ALLOW_PATTERNS)


# ---- Image output CRUD ----
