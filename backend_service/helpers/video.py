"""Video model helpers: variant lookup, install detection, payload shaping,
output CRUD.

Mirrors ``helpers/images.py`` so the routes for ``/api/video/*`` can drop in
alongside the image routes without a new mental model.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend_service.catalog import VIDEO_MODEL_FAMILIES
from backend_service.helpers.fit import annotate_fit
from backend_service.helpers.formatting import _bytes_to_gb
from backend_service.helpers.generation_limits import size_limit_fields
from backend_service.helpers.recommendations import annotate_recommendations
from backend_service.helpers.step_presets import step_presets
from backend_service.helpers.hf_cache_paths import hub_cache_kwargs
from backend_service.helpers.huggingface import _format_release_label, _hf_repo_snapshot_dir
from backend_service.helpers.images import _image_repo_live_metadata, _snapshot_on_disk_bytes
from backend_service.helpers.mlx_video_validation import (
    _is_mlx_video_routed_repo,
    _missing_mlx_text_components,
    _mlx_video_required_components,
    _validate_mlx_video_snapshot,
)
from backend_service.helpers.platform_filter import (
    filter_mlx_only_families,
    is_apple_silicon,
)
from backend_service.helpers.video_artifacts import (
    _delete_video_output,
    _find_video_output,
    _hydrate_video_artifact,
    _load_video_outputs,
    _save_video_artifact,
    _video_output_directory,
)
from backend_service.image_runtime import validate_local_diffusers_snapshot

if TYPE_CHECKING:
    from backend_service.helpers.hardware_class import HardwareClass


def _video_model_payloads(
    library: list[dict[str, Any]],
    hardware: HardwareClass | None = None,
    *,
    live: bool = True,
) -> list[dict[str, Any]]:
    """Return the catalog families enriched with per-variant availability
    plus live Hugging Face metadata (downloads, likes, lastModified).

    Live fetches run through ``_image_repo_live_metadata`` — despite the
    name it's a generic HF-repo fetcher, same one the image catalog uses,
    with a 6-hour in-process cache. Called in parallel across repos with
    an 8-second wall-clock budget; repos whose fetch times out fall back
    to the curated defaults on the variant dict.

    ``hardware`` (default: this machine) decides each variant's ``fit``. ``live`` False skips the Hub requests
    (what is installed, runnable and fits needs none of them).
    """
    from backend_service import licence_gate

    # Territory-limited rows (D-76) are left out of every list until the user confirms, for the UI and agents alike.
    source_families, _ = licence_gate.filter_families(VIDEO_MODEL_FAMILIES)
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
                        # Individual fetch failures fall back to curated
                        # defaults — the catalog row still renders, just
                        # without live downloads/likes.
                        repo_metadata[repo] = {}
            except FuturesTimeout:
                pass

    families: list[dict[str, Any]] = []
    for family in source_families:
        variants: list[dict[str, Any]] = []
        for variant in family["variants"]:
            enriched = dict(variant)
            repo = str(enriched.get("repo") or "")
            live_metadata = repo_metadata.get(repo, {}) if repo else {}
            # Merge live metadata first so curated fields (releaseDate,
            # familyName) still win when both exist.
            enriched = {**enriched, **live_metadata, **size_limit_fields(enriched)}
            # Studio shows the start / end image pickers only for these (ltx-2-mlx, Wan 2.2 TI2V-5B on diffusers).
            from backend_service.helpers.media_input import picture_input

            enriched["pictureInput"] = picture_input(enriched, "video")
            enriched["acceptsImageInput"] = enriched["pictureInput"]["use"] == "start"
            enriched["acceptsEndImage"] = enriched["pictureInput"]["endFrame"]
            # A distilled LTX-2 on diffusers runs its own 8-step schedule at guidance 1 (the MLX rows are told apart by
            # their runtime string): the Studio hides steps, guidance and the negative prompt for it.
            from backend_service.video_runtime.repos import is_ltx2_distilled_repo

            enriched["stepPresets"] = step_presets(enriched)
            enriched["fixedSampler"] = is_ltx2_distilled_repo(str(enriched.get("repo") or ""))
            validation_error = _video_variant_validation_error(enriched)
            local_data_repos = _video_variant_local_data_repos(enriched)
            enriched["availableLocally"] = validation_error is None
            # Gated rows (LTX-2.5): blocked with a reason until the weights are here or a token is saved.
            from backend_service.helpers.huggingface import _hf_token_value
            from backend_service.helpers.video_gating import gated_access_reason

            enriched["accessBlockedReason"] = gated_access_reason(
                enriched, available_locally=enriched["availableLocally"], token=_hf_token_value()
            )
            enriched["hasLocalData"] = (
                enriched["availableLocally"]
                or bool(local_data_repos)
            )
            primary_local_repo = (
                repo
                if repo and repo in local_data_repos
                else local_data_repos[0]
                if local_data_repos
                else None
            )
            enriched["localDataRepos"] = local_data_repos
            enriched["primaryLocalRepo"] = primary_local_repo
            enriched["localStatusReason"] = (
                _video_variant_local_status_reason(enriched, validation_error)
                if enriched["hasLocalData"] and validation_error
                else None
            )
            enriched["familyName"] = family["name"]
            release_date = str(variant.get("releaseDate") or "").strip() or None
            enriched["releaseDate"] = release_date
            # Prefer the curated releaseLabel when the catalog specifies a
            # releaseDate; fall back to HF's createdAt-derived label.
            enriched["releaseLabel"] = (
                _format_release_label(release_date)
                or live_metadata.get("releaseLabel")
            )
            # Absolute path to the HF snapshot, used by the Reveal File button.
            # Only populated when there is actually something on disk so the
            # UI can reliably hide the button otherwise.
            snapshot_dir = (
                _hf_repo_snapshot_dir(primary_local_repo)
                if (enriched["hasLocalData"] and primary_local_repo)
                else None
            )
            enriched["localPath"] = str(snapshot_dir) if snapshot_dir else None
            on_disk_bytes = _snapshot_on_disk_bytes(snapshot_dir)
            enriched["onDiskBytes"] = on_disk_bytes
            enriched["onDiskGb"] = _bytes_to_gb(on_disk_bytes) if on_disk_bytes else None
            # FU-054: per-file size for GGUF-pinned variants. Three rows
            # like Wan2.2-TI2V-5B-GGUF Q4_K_M / Q6_K / Q8_0 each report the
            # same ``onDiskBytes`` for the shared repo dir (~12 GB), which
            # masks per-quant footprint (3.2 / 3.9 / 5.0 GB). The frontend
            # prefers ``ggufFileBytes`` over ``onDiskBytes`` when present.
            gguf_file = str(enriched.get("ggufFile") or "").strip()
            gguf_repo_id = str(enriched.get("ggufRepo") or "").strip() or repo
            gguf_file_bytes: int | None = None
            if gguf_file and gguf_repo_id:
                gguf_snapshot = _hf_repo_snapshot_dir(gguf_repo_id)
                if gguf_snapshot is not None:
                    candidate = Path(gguf_snapshot) / gguf_file
                    try:
                        gguf_file_bytes = candidate.stat().st_size if candidate.exists() else None
                    except OSError:
                        gguf_file_bytes = None
            enriched["ggufFileBytes"] = gguf_file_bytes
            enriched["ggufFileGb"] = _bytes_to_gb(gguf_file_bytes) if gguf_file_bytes else None
            variants.append(enriched)
        # FU-054: annotate same-repo siblings. Variants that resolve to the
        # same on-disk repo dir (e.g. three GGUF quants of the same upstream
        # repo) get ``sharedRepoSiblings`` so the UI can render the
        # "shares storage with N other variants" badge + power the delete
        # confirmation scope.
        _annotate_shared_repo_siblings(variants)
        payload = dict(family)
        payload["variants"] = variants
        families.append(payload)
    families = filter_mlx_only_families(families, on_apple_silicon=is_apple_silicon())
    from backend_service.helpers.hardware_class import host_hardware_class
    from backend_service.helpers.time_estimate import catalog_seconds_for_host

    hardware_kind = (hardware or host_hardware_class()).kind
    for family in families:
        for variant in family["variants"]:
            variant["estimatedGenerationSeconds"] = catalog_seconds_for_host(variant, hardware_kind)
    # ``engineMissing`` on every variant first (M1): the best fit and the advice read it.
    from backend_service.helpers.engine_presence import mark_engine_device, mark_missing_engines

    mark_missing_engines(families)
    mark_engine_device(families)
    # Hardware fit: ``fit`` on every variant, ``bestFitVariantId`` on every family.
    families = annotate_fit(families, "video", hardware)
    from backend_service.helpers.model_advice import annotate_advice

    annotate_advice(families, "video", hardware.kind if hardware else None)
    # Studio "Recommended for this machine" panel: ``recommendedSettings`` per variant.
    return annotate_recommendations(families, "video", hardware)


def _annotate_shared_repo_siblings(variants: list[dict[str, Any]]) -> None:
    by_group: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        group_key = (
            str(variant.get("ggufRepo") or "").strip()
            or str(variant.get("primaryLocalRepo") or "").strip()
            or str(variant.get("repo") or "").strip()
        )
        if not group_key:
            continue
        by_group.setdefault(group_key, []).append(variant)
    for group_key, group in by_group.items():
        if len(group) < 2:
            for variant in group:
                variant["sharedRepoSiblings"] = 0
                variant["sharedRepoSiblingIds"] = []
            continue
        for variant in group:
            siblings = [
                str(other.get("id") or "")
                for other in group
                if other is not variant and other.get("id")
            ]
            variant["sharedRepoSiblings"] = len(siblings)
            variant["sharedRepoSiblingIds"] = siblings
            variant["sharedRepoKey"] = group_key


def _find_video_variant(model_id: str) -> dict[str, Any] | None:
    for family in VIDEO_MODEL_FAMILIES:
        for variant in family["variants"]:
            if variant["id"] == model_id:
                return variant
    return None


def _find_video_variant_by_repo(repo: str) -> dict[str, Any] | None:
    for family in VIDEO_MODEL_FAMILIES:
        for variant in family["variants"]:
            if repo in _video_variant_download_repos(variant):
                return variant
    return None


def _video_variant_download_repos(variant: dict[str, Any]) -> list[str]:
    repos: list[str] = []
    for key in ("repo", "ggufRepo", "textEncoderRepo"):
        repo = str(variant.get(key) or "").strip()
        if repo and repo not in repos:
            repos.append(repo)
    for companion in variant.get("downloadCompanions") or []:
        repo = str(companion.get("repo") or "").strip()
        if repo and repo not in repos:
            repos.append(repo)
    return repos


def _is_ltx2_mlx_repo_id(repo_id: str) -> bool:
    from backend_service.ltx2_mlx_runtime import _is_ltx2_mlx_repo

    return _is_ltx2_mlx_repo(repo_id)


def _ltx2_mlx_pack_error(snapshot_dir: Path | str, repo_id: str) -> str | None:
    """ltx-2-mlx packs are bare safetensors files: check the ones the distilled pipeline reads."""
    from backend_service.ltx2_mlx_runtime import missing_pack_files

    missing = missing_pack_files(Path(snapshot_dir), repo_id)
    if not missing:
        return None
    return f"The snapshot of {repo_id} is missing {', '.join(missing)}. Retry the download."


def _ltx2_mlx_variant_error(variant: dict[str, Any]) -> str | None:
    """Pack files plus the Gemma text encoder the engine loads beside them (2.3 packs only)."""
    repo = str(variant.get("repo") or "")
    snapshot_dir = _hf_repo_snapshot_dir(repo)
    if snapshot_dir is None:
        return f"Download did not produce a local snapshot for {repo}."
    pack_error = _ltx2_mlx_pack_error(snapshot_dir, repo)
    if pack_error:
        return pack_error
    from backend_service.ltx2_mlx_runtime import gemma_repo

    text_encoder_repo = gemma_repo(repo)
    if text_encoder_repo is None:
        return None
    gemma = _hf_repo_snapshot_dir(text_encoder_repo)
    if gemma is None or not (Path(gemma) / "model.safetensors.index.json").exists():
        return f"The text encoder {text_encoder_repo} is not downloaded. Retry the download."
    return None


def _is_video_repo(repo_id: str) -> bool:
    return any(
        str(variant.get("repo") or "") == repo_id
        for family in VIDEO_MODEL_FAMILIES
        for variant in family["variants"]
    )


def _is_video_download_repo(repo_id: str) -> bool:
    return repo_id in _video_download_repo_ids()


def _video_repo_runtime_ready(repo_id: str) -> bool:
    """True if the local snapshot is complete enough to load.

    Routes the validator by engine: mlx-video repos ship component folders
    without ``model_index.json``, so the diffusers-shape check would always
    falsely fail for them. Diffusers repos still go through
    ``validate_local_diffusers_snapshot``.
    """
    snapshot_dir = _hf_repo_snapshot_dir(repo_id)
    if snapshot_dir is None:
        return False
    if _is_ltx2_mlx_repo_id(repo_id):
        return _ltx2_mlx_pack_error(snapshot_dir, repo_id) is None
    if _is_mlx_video_routed_repo(repo_id):
        return _validate_mlx_video_snapshot(snapshot_dir, repo_id) is None
    return validate_local_diffusers_snapshot(snapshot_dir, repo_id) is None


def _video_repo_has_any_local_data(repo_id: str) -> bool:
    """True if we have a partial or complete snapshot on disk.

    Distinct from ``_video_repo_runtime_ready`` — this is the softer signal used
    to tell the UI "something downloaded for this repo" even if it's incomplete.
    """
    snapshot_dir = _hf_repo_snapshot_dir(repo_id)
    if snapshot_dir is None:
        return False
    root = Path(snapshot_dir)
    if not root.exists():
        return False
    try:
        return any(
            candidate.is_file() or candidate.is_symlink()
            for candidate in root.iterdir()
            if not candidate.name.startswith(".")
        )
    except OSError:
        return False


def _video_variant_local_data_repos(variant: dict[str, Any]) -> list[str]:
    return [
        repo
        for repo in _video_variant_download_repos(variant)
        if _video_repo_has_any_local_data(repo)
    ]


def _video_variant_available_locally(variant: dict[str, Any]) -> bool:
    return _video_variant_validation_error(variant) is None


def _sdcpp_files_validation_error(variant: dict[str, Any]) -> str | None:
    """Rows that name every sd.cpp input file (``sdcppFiles``, MiniMax H3): each file must be on disk."""
    for source in (variant.get("sdcppFiles") or {}).values():
        repo, name = str(source.get("repo") or ""), str(source.get("file") or "")
        snapshot_dir = _hf_repo_snapshot_dir(repo)
        if snapshot_dir is None or not (Path(snapshot_dir) / name).is_file():
            return f"{variant.get('name') or repo} is missing {name} from {repo}. Retry the download."
    return None


def _video_variant_validation_error(variant: dict[str, Any]) -> str | None:
    repo = str(variant.get("repo") or "")
    if not repo:
        return "Video model variant is missing its base repo id."
    if variant.get("sdcppFiles"):
        return _sdcpp_files_validation_error(variant)
    if _is_ltx2_mlx_repo_id(repo):
        return _ltx2_mlx_variant_error(variant)
    is_gguf_variant = bool(str(variant.get("ggufFile") or "").strip())
    repo_error = (
        _video_gguf_base_validation_error(repo)
        if is_gguf_variant
        else _video_download_validation_error(repo)
    )
    if repo_error:
        return repo_error
    if not is_gguf_variant:
        weight_error = _video_full_precision_weights_validation_error(variant)
        if weight_error:
            return weight_error
    text_error = _video_variant_mlx_text_components_validation_error(variant)
    if text_error:
        return text_error
    distill_error = _distill_transformer_validation_error(variant)
    if distill_error:
        return distill_error
    return _video_variant_gguf_validation_error(variant)


def _distill_transformer_validation_error(variant: dict[str, Any]) -> str | None:
    """FU-053: distill variants pin their distinguishing weights via a
    separate ``distillTransformerRepo`` + high/low-noise filenames (the
    FU-019 swap mechanism). The base ``repo`` validator is satisfied by
    the un-distilled base download, so without this check both distill
    BF16 and distill FP8 catalog variants light up "installed" the
    moment the base repo lands on disk — even when the distill weights
    were never fetched. Returns an error string when the variant
    declares a distill repo but the required safetensors aren't there.
    """
    distill_repo = str(variant.get("distillTransformerRepo") or "").strip()
    if not distill_repo:
        return None
    high_file = str(variant.get("distillTransformerHighNoiseFile") or "").strip()
    low_file = str(variant.get("distillTransformerLowNoiseFile") or "").strip()
    if not high_file and not low_file:
        return None
    snapshot_dir = _hf_repo_snapshot_dir(distill_repo)
    if snapshot_dir is None:
        return (
            f"Distill weights repo {distill_repo} is not downloaded. "
            f"Download it (both the high-noise and low-noise expert files) "
            "to mark this variant installed."
        )
    snapshot_path = Path(snapshot_dir)
    missing: list[str] = []
    for expected in (high_file, low_file):
        if not expected:
            continue
        candidate = snapshot_path / expected
        try:
            present = candidate.exists() or candidate.is_symlink()
        except OSError:
            present = False
        if not present:
            missing.append(expected)
    if missing:
        return (
            f"Distill weights repo {distill_repo} is partially downloaded — "
            f"missing: {', '.join(missing)}. Re-download the distill expert files."
        )
    return None


def _video_variant_mlx_text_components_validation_error(variant: dict[str, Any]) -> str | None:
    repo = str(variant.get("repo") or "")
    if not _is_mlx_video_routed_repo(repo):
        return None
    snapshot_dir = _hf_repo_snapshot_dir(repo)
    if snapshot_dir is None:
        return None
    missing = _missing_mlx_text_components(Path(snapshot_dir))
    if not missing:
        return None

    text_encoder_repo = str(variant.get("textEncoderRepo") or "").strip()
    if text_encoder_repo and text_encoder_repo != repo:
        text_snapshot = _hf_repo_snapshot_dir(text_encoder_repo)
        if text_snapshot is not None and not _missing_mlx_text_components(Path(text_snapshot)):
            return None
        return (
            "The local snapshot is missing shared mlx-video text components: "
            f"{', '.join(missing)}. Download the shared text encoder "
            f"({text_encoder_repo}) and retry."
        )

    return (
        "The local snapshot is incomplete. Missing mlx-video components: "
        f"{', '.join(missing)}. Re-download the model and keep ChaosEngineAI "
        "open until the download completes."
    )


def _video_variant_missing_text_encoder_repo(variant: dict[str, Any]) -> str | None:
    error = _video_variant_mlx_text_components_validation_error(variant)
    text_encoder_repo = str(variant.get("textEncoderRepo") or "").strip()
    if error and text_encoder_repo:
        return text_encoder_repo
    return None


def _video_variant_local_status_reason(
    variant: dict[str, Any],
    validation_error: str | None,
) -> str | None:
    if not validation_error:
        return None
    gguf_file = str(variant.get("ggufFile") or "").strip()
    gguf_repo = str(variant.get("ggufRepo") or "").strip()
    if gguf_file and gguf_repo and "GGUF transformer file is missing" in validation_error:
        return f"Base model installed; missing GGUF transformer: {gguf_repo}/{gguf_file}."

    prefix = "The local snapshot is incomplete. Missing mlx-video components: "
    if validation_error.startswith(prefix):
        missing = validation_error[len(prefix):].split(". Re-download", 1)[0]
        return f"Missing MLX components: {missing}."

    shared_prefix = "The local snapshot is missing shared mlx-video text components: "
    if validation_error.startswith(shared_prefix):
        missing = validation_error[len(shared_prefix):].split(". Download", 1)[0]
        text_encoder_repo = str(variant.get("textEncoderRepo") or "").strip()
        source = f" from {text_encoder_repo}" if text_encoder_repo else ""
        return f"Missing shared MLX text components{source}: {missing}."

    if validation_error.startswith("The selected GGUF transformer resolved to a cache path"):
        return f"GGUF transformer cache path is invalid: {gguf_repo}/{gguf_file}."

    return validation_error


def _video_variant_gguf_validation_error(variant: dict[str, Any]) -> str | None:
    gguf_file = str(variant.get("ggufFile") or "").strip()
    if not gguf_file:
        return None
    gguf_repo = str(variant.get("ggufRepo") or "").strip()
    if not gguf_repo:
        return (
            f"{variant.get('name') or 'This GGUF video variant'} is missing "
            "its GGUF repository metadata."
        )
    try:
        from huggingface_hub import hf_hub_download  # type: ignore

        local_path = hf_hub_download(
            repo_id=gguf_repo,
            filename=gguf_file,
            local_files_only=True,
            **hub_cache_kwargs(gguf_repo, gguf_file),
        )
    except Exception:
        return (
            "The base diffusers snapshot is installed, but the selected GGUF "
            f"transformer file is missing: {gguf_repo}/{gguf_file}. Download "
            "the GGUF variant before generating so the app does not fall back "
            "to the full BF16 transformer."
        )
    if not Path(local_path).exists():
        return (
            "The selected GGUF transformer resolved to a cache path that does "
            f"not exist: {gguf_repo}/{gguf_file}. Retry the GGUF download."
        )
    return None


def _video_download_repo_ids() -> set[str]:
    repos = {
        str(variant.get("repo") or "")
        for family in VIDEO_MODEL_FAMILIES
        for variant in family["variants"]
        if str(variant.get("repo") or "")
    }
    repos.update(
        str(variant.get("ggufRepo") or "")
        for family in VIDEO_MODEL_FAMILIES
        for variant in family["variants"]
        if str(variant.get("ggufRepo") or "")
    )
    repos.update(
        str(variant.get("textEncoderRepo") or "")
        for family in VIDEO_MODEL_FAMILIES
        for variant in family["variants"]
        if str(variant.get("textEncoderRepo") or "")
    )
    return repos


# Diffusers pipelines only need the standard per-component folders
# (scheduler/, text_encoder/, tokenizer/, transformer/ or unet/, vae/)
# plus ``model_index.json`` at the root. Video repos frequently ship
# historical checkpoints (``ltx-video-0.9.safetensors`` and friends) as
# siblings — without an allowlist ``snapshot_download`` pulls every one
# of them, which can inflate a 2 GB diffusers pipeline into a 200 GB
# download. Keep this list conservative so future component folders still
# come through, but block the legacy standalone safetensors.
_VIDEO_DIFFUSERS_ALLOW_PATTERNS: list[str] = [
    "model_index.json",
    "scheduler/**",
    "text_encoder/**",
    "text_encoder_2/**",
    "text_encoder_3/**",
    "tokenizer/**",
    "tokenizer_2/**",
    "tokenizer_3/**",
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

# GGUF video variants load a quantized transformer from a separate repo, but
# still need the base pipeline metadata, schedulers, tokenizers, text encoders,
# and VAE from the diffusers repo. Keep transformer downloads to configs only
# so picking a Q4/Q6/Q8 row does not also pull the full BF16 transformer.
_VIDEO_GGUF_BASE_ALLOW_PATTERNS: list[str] = [
    "model_index.json",
    "scheduler/**",
    "text_encoder/**",
    "text_encoder_2/**",
    "text_encoder_3/**",
    "tokenizer/**",
    "tokenizer_2/**",
    "tokenizer_3/**",
    "transformer/config.json",
    "transformer_2/config.json",
    "unet/config.json",
    "vae/**",
    "feature_extractor/**",
    "image_encoder/**",
    "safety_checker/**",
    "*.md",
    "LICENSE*",
]

_VIDEO_MLX_ALLOW_PATTERNS: list[str] = [
    "text_encoder/**",
    "tokenizer/**",
    "text_projections/**",
    "audio_vae/**",
    "transformer/**",
    "vae/**",
    "vocoder/**",
    "*spatial-upscaler*.safetensors",
    "*.md",
    "LICENSE*",
]

_VIDEO_MLX_TEXT_ENCODER_ALLOW_PATTERNS: list[str] = [
    "text_encoder/**",
    "tokenizer/**",
    "*.md",
    "LICENSE*",
]


def _video_repo_allow_patterns(repo_id: str) -> list[str] | None:
    """Patterns to pass to ``snapshot_download`` for a video repo.

    Returns ``None`` for non-video repos so the caller can pass the value
    through unconditionally without special-casing. For video repos the
    allowlist keeps the download scoped to the diffusers pipeline layout
    — see the comment on ``_VIDEO_DIFFUSERS_ALLOW_PATTERNS`` for why this
    matters.
    """
    if not _is_video_repo(repo_id):
        return None
    pinned = _pinned_video_download_files(repo_id)
    if pinned:
        return pinned
    if _is_mlx_video_routed_repo(repo_id):
        return list(_VIDEO_MLX_ALLOW_PATTERNS)
    return list(_VIDEO_DIFFUSERS_ALLOW_PATTERNS)


def _pinned_video_download_files(repo_id: str) -> list[str]:
    """Files a variant pins with ``downloadFiles`` when its repo holds more than it runs."""
    files: list[str] = []
    for family in VIDEO_MODEL_FAMILIES:
        for variant in family["variants"]:
            if str(variant.get("repo") or "") == repo_id:
                files.extend(str(name) for name in variant.get("downloadFiles") or [])
    return list(dict.fromkeys(files))


def _video_gguf_base_allow_patterns() -> list[str]:
    return list(_VIDEO_GGUF_BASE_ALLOW_PATTERNS)


def _video_download_validation_error(repo_id: str) -> str | None:
    if not _is_video_repo(repo_id):
        return None
    snapshot_dir = _hf_repo_snapshot_dir(repo_id)
    if snapshot_dir is None:
        return (
            f"Download did not produce a local snapshot for {repo_id}. "
            "Retry the download and make sure the backend can access Hugging Face."
        )
    # mlx-video routed repos (e.g. ``prince-canuma/LTX-2-*``) ship MLX
    # layouts without ``model_index.json``. Don't apply the diffusers-shape
    # validator to them; check for the expected MLX component folders instead.
    if _is_ltx2_mlx_repo_id(repo_id):
        return _ltx2_mlx_pack_error(snapshot_dir, repo_id)
    if _is_mlx_video_routed_repo(repo_id):
        return _validate_mlx_video_snapshot(snapshot_dir, repo_id)
    if _is_sdcpp_files_repo(repo_id):
        # A bare GGUF repo for sd.cpp (MiniMax H3): no diffusers layout, only the pinned files.
        missing = [name for name in _pinned_video_download_files(repo_id)
                   if not any(ch in name for ch in "*?[") and not (Path(snapshot_dir) / name).is_file()]
        return f"The snapshot of {repo_id} is missing {', '.join(missing)}. Retry the download." if missing else None
    return validate_local_diffusers_snapshot(snapshot_dir, repo_id)


def _is_sdcpp_files_repo(repo_id: str) -> bool:
    return any(
        str(variant.get("repo") or "") == repo_id and variant.get("sdcppFiles")
        for family in VIDEO_MODEL_FAMILIES
        for variant in family["variants"]
    )


_VIDEO_GGUF_BASE_IGNORED_WEIGHT_INDEX_DIRS: set[str] = {"transformer", "transformer_2"}
_VIDEO_FULL_WEIGHT_COMPONENTS: tuple[str, ...] = ("transformer", "transformer_2", "unet")
_VIDEO_WEIGHT_FILE_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".bin",
    ".ckpt",
    ".pt",
    ".pth",
    ".gguf",
)


def _video_gguf_base_validation_error(repo_id: str) -> str | None:
    if not _is_video_repo(repo_id):
        return None
    snapshot_dir = _hf_repo_snapshot_dir(repo_id)
    if snapshot_dir is None:
        return (
            f"Download did not produce a local snapshot for {repo_id}. "
            "Retry the download and make sure the backend can access Hugging Face."
        )
    if _is_mlx_video_routed_repo(repo_id):
        return _validate_mlx_video_snapshot(snapshot_dir, repo_id)
    return validate_local_diffusers_snapshot(
        snapshot_dir,
        repo_id,
        ignored_weight_index_dirs=_VIDEO_GGUF_BASE_IGNORED_WEIGHT_INDEX_DIRS,
    )


def _video_full_precision_weights_validation_error(variant: dict[str, Any]) -> str | None:
    repo_id = str(variant.get("repo") or "")
    if not repo_id or _is_mlx_video_routed_repo(repo_id):
        return None
    snapshot_dir = _hf_repo_snapshot_dir(repo_id)
    if snapshot_dir is None:
        return None
    root = Path(snapshot_dir)
    try:
        pipeline_index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(pipeline_index, dict):
        return None

    missing: list[str] = []
    for component_name in _VIDEO_FULL_WEIGHT_COMPONENTS:
        descriptor = pipeline_index.get(component_name)
        if not isinstance(descriptor, (list, tuple)) or len(descriptor) < 2:
            continue
        if descriptor[0] is None or descriptor[1] is None:
            continue
        component_dir = root / component_name
        if not component_dir.is_dir() or not _video_component_has_weight_reference(component_dir):
            missing.append(component_name)
    if not missing:
        return None
    return (
        "The local snapshot is incomplete for the full-precision video model "
        f"(missing weights for: {', '.join(missing)}). Download the full model "
        "or choose a GGUF variant."
    )


def _video_component_has_weight_reference(component_dir: Path) -> bool:
    try:
        for candidate in component_dir.rglob("*"):
            if not candidate.is_file() and not candidate.is_symlink():
                continue
            name = candidate.name.lower()
            if name.endswith(".index.json"):
                return True
            if candidate.suffix.lower() in _VIDEO_WEIGHT_FILE_SUFFIXES:
                return True
    except OSError:
        return False
    return False




# ---- Video output CRUD ----
#
# Video artifacts differ from image artifacts in one important way: an mp4 is
# the real deliverable and there's no cheap "preview" we can embed inline. The
# frontend loads the file directly via a dedicated ``/file`` endpoint rather
# than getting a base64 data URL in the list payload.
