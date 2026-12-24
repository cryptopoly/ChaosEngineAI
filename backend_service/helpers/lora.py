"""Fuse a catalog LoRA into a diffusers pipeline."""

from __future__ import annotations

from typing import Any


def lora_unavailable(filename: str) -> str | None:
    """The note of a picture made without the LoRA of its row, else None. diffusers adds one only with the peft package,
    which the app does not install yet. Ask before the file is fetched and the model loads."""
    from diffusers.utils import USE_PEFT_BACKEND  # the switch its own ``load_lora_weights`` goes by

    if USE_PEFT_BACKEND:
        return None
    return (f"Made without the LoRA {filename}: the peft package, which adds it, is not installed. Expect less detail at "
            "these few steps, or choose the model without the LoRA.")


def fuse_catalog_lora(pipeline: Any, repo_id: str, filename: str, scale: float | None) -> str:
    """Fetch ``filename`` from ``repo_id``, fuse it into ``pipeline`` and return a load note.

    The load is cache-only and nothing downloads a catalog LoRA ahead of time, so
    the first run fetches it here (a cache hit costs no network). Raises when the
    file cannot be fetched or fused: the image runtime then refuses the run (it asks
    ``lora_unavailable`` first), the video runtime generates without the LoRA and
    reports the error as a note.
    """
    from backend_service.helpers.hf_cache_paths import hub_cache_kwargs
    from backend_service.helpers.hf_local import fetch_file

    fetch_file(repo_id, filename)
    pipeline.load_lora_weights(
        repo_id, weight_name=filename, local_files_only=True, **hub_cache_kwargs(repo_id, filename),
    )
    effective_scale = float(scale) if scale is not None else 1.0
    pipeline.fuse_lora(lora_scale=effective_scale)
    try:
        pipeline.unload_lora_weights()
    except Exception:
        # Older diffusers do not always manage this after a fuse; the fused
        # weights are correct either way.
        pass
    return f"LoRA: {repo_id}/{filename} @ scale {effective_scale:.3f}"
