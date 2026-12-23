"""Worker lifecycle (load / unload / update_profile + cache profile) for the MLX worker.

Five helpers lifted out of ``WorkerState`` covering the full
load / cache-profile lifecycle:

* ``load_model`` — resolve target, snapshot-download via
  ``resolve_local_snapshot``, run mlx_lm.load (or mlx_vlm.load for
  multimodal repos) under a heartbeat thread, optionally bootstrap
  DFLASH + DDTree speculative decoding, and apply the cache profile.
* ``unload_model`` — drop the model + tokenizer + processor + DFlash /
  DDTree state and free MLX Metal cache.
* ``update_profile`` — apply a cache profile change in-place against
  an already-loaded model.
* ``apply_cache_profile`` — set cache_strategy/bits/fp16_layers/fused
  on the worker; instantiate the prompt cache or fall back to native
  on failure. TriAttention is not an MLX strategy (B0094): it falls back to native.

All four take ``state: WorkerState`` as the first argument so the
class methods become 1-3 line wrappers.

Extracted from ``backend_service/mlx_worker.py`` as part of the
v0.8.0 Phase 1f-10 refactor.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend_service import own_code
from backend_service.mlx_models import needs_vlm_runtime, vendored_load_kwargs
from backend_service.mlx_worker_diagnostics import _reject_unsupported_quant
from backend_service.mlx_worker_imports import import_transformers, needs_torch
from backend_service.mlx_worker_io import emit_progress
from backend_service.mlx_worker_loader import resolve_local_snapshot
from backend_service.mlx_worker_prompt import _merge_runtime_notes


if TYPE_CHECKING:
    from backend_service.mlx_worker import WorkerState


class _DflashSelfCheckFailed(Exception):
    """Raised inside the DFlash init block when the draft runtime disagrees with the model."""



def _load_through_mlx_vlm(load: Any, path: str) -> tuple[Any, Any]:
    """``mlx_vlm.load`` without code from the model's folder.

    transformers' ``AutoProcessor`` tries the tokenizer among others and keeps its error to itself: it then names no
    reason, or gives the picture half alone. The tokenizer is asked for again, which says what is wrong with it.
    """
    try:
        model, processor = load(path, trust_remote_code=False)
    except ValueError as exc:
        if "Unrecognized processing class" in str(exc):
            own_code.load_tokenizer(path)
        raise
    if getattr(processor, "tokenizer", None) is None and not hasattr(processor, "decode"):
        own_code.load_tokenizer(path)
    return model, processor


def load_model(state: WorkerState, request: dict[str, Any]) -> dict[str, Any]:
    target = str(request["target"])
    requested_cache_strategy = str(request.get("cacheStrategy", "native"))
    requested_cache_bits = int(request.get("cacheBits", 0))
    requested_fp16_layers = int(request.get("fp16Layers", 0))
    requested_fused_attention = bool(request.get("fusedAttention", False))
    state.context_tokens = int(request.get("contextTokens", 8192))
    state.speculative_decoding = bool(request.get("speculativeDecoding", False))
    dflash_draft_model = request.get("dflashDraftModel")
    state._dflash_generator = None
    state._dflash_target = None
    state._dflash_target_ops = None
    state._dflash_draft_backend = None
    state._ddtree_draft = None
    state._ddtree_target = None
    state.tree_budget = 0

    emit_progress("resolving", 5.0, f"Resolving model target: {target}")

    # A repo id becomes its folder in the Hugging Face cache. A model that is
    # not on disk is refused here, never downloaded.
    local_path = resolve_local_snapshot(target)

    # Start a heartbeat that ticks the UI every 2s while mlx_lm.load
    # blocks. mlx_lm doesn't expose a progress callback, so large models
    # (20B+) would otherwise sit at a frozen 60% for 1-2 minutes.
    import threading
    load_done = threading.Event()
    load_start = time.monotonic()
    emit_progress("loading", 60.0, "Loading weights into MLX")

    def _heartbeat() -> None:
        tick = 0
        while not load_done.wait(2.0):
            tick += 1
            elapsed = int(time.monotonic() - load_start)
            # Creep the percent very slowly from 60 → 90 so the bar feels
            # alive without overstating progress we can't measure.
            pct = min(90.0, 60.0 + tick * 1.2)
            emit_progress(
                "loading",
                pct,
                f"Loading weights into MLX... ({elapsed}s)",
            )

    heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
    heartbeat_thread.start()

    # Multimodal branch: vision-capable repos (Gemma 4, Qwen2.5-VL,
    # LLaVA family) load via mlx_vlm.load → ``(model, processor)``.
    # The processor wraps the HF tokenizer so downstream code that
    # reads ``state.tokenizer`` keeps working. When the multimodal
    # extra isn't installed, fall back to mlx_lm.load with a
    # runtimeNote so the user gets a clear "install mlx-vlm" hint.
    from backend_service.helpers.chat_template import is_multimodal_family
    multimodal_note: str | None = None
    try:
        use_multimodal = is_multimodal_family(target)
        import_transformers(torch=use_multimodal or needs_torch(local_path))
        from mlx_lm import load

        use_multimodal = use_multimodal or needs_vlm_runtime(local_path)
        # Reject quantisation formats that MLX cannot dequantize.
        _reject_unsupported_quant(local_path)
        if use_multimodal:
            try:
                from mlx_vlm import load as mlx_vlm_load  # type: ignore[import-untyped]
            except ImportError as exc:
                multimodal_note = (
                    f"This model can read pictures, but mlx-vlm could not be loaded ({exc}): it was loaded for text "
                    "only, and pictures are ignored."
                )
                use_multimodal = False
        own_code.refuse()

        if use_multimodal:
            state.model, state.processor = _load_through_mlx_vlm(mlx_vlm_load, local_path)
            # A model that reads no pictures (MiniCPM5 MoE, Flint) gets its tokenizer as the processor.
            state.tokenizer = getattr(state.processor, "tokenizer", state.processor)
            # mlx_vlm.load doesn't return a config dict — read it from
            # the snapshot directly so prompt-formatter + chat-template
            # paths can still introspect (e.g. ``num_attention_heads``
            # for cache estimation).
            config_path = Path(local_path) / "config.json"
            if config_path.exists():
                try:
                    state.config = json.loads(config_path.read_text())
                except Exception:
                    state.config = {}
            else:
                state.config = {}
            state.is_multimodal = True
            state.has_vision = bool((state.config or {}).get("vision_config"))
        else:
            load_kwargs: dict[str, Any] = {"return_config": True}
            # Architectures mlx-lm does not ship yet (Kolibri 1) load from a
            # vendored file; everything else keeps the plain call.
            load_kwargs.update(vendored_load_kwargs(local_path, load))
            own_code.check_tokenizer(local_path)
            state.model, state.tokenizer, state.config = load(local_path, **load_kwargs)
            state.processor = None
            state.is_multimodal = False
            state.has_vision = False
        state._loaded_model_ref = target
    except Exception as exc:
        if own_code.was_wanted(exc):
            raise own_code.OwnCodeRefused from exc
        raise
    finally:
        load_done.set()
        heartbeat_thread.join(timeout=0.5)
    emit_progress("ready", 95.0, "Finalising")

    # Initialise DFLASH speculative decoding if requested
    dflash_note = None
    state.tree_budget = int(request.get("treeBudget") or 0)
    if state.speculative_decoding and dflash_draft_model:
        target_ops = None
        try:
            # dflash-mlx 0.1.10 (FU-057): ``runtime`` is a package whose top level only exports
            # ``stream_dflash_generate``; the adapter, draft loader and draft backend live in
            # their own modules, and the full-attention split switch is gone (routing is
            # target-owned now).
            from dflash_mlx.draft_backend import EagerDraftBackend
            from dflash_mlx.engine.target_ops import bind_draft_to_target, resolve_target_ops
            from dflash_mlx.runtime.loading import load_draft_bundle

            from backend_service.dflash_compat import (
                default_draft_quant,
                install_draft_config_lift,
                prepare_target,
                self_check,
            )

            install_draft_config_lift()

            emit_progress("dflash", 96.0, f"Loading DFLASH draft model: {dflash_draft_model}")
            # Reuse the already loaded MLX target model. Loading a second
            # target bundle can duplicate the full model footprint and
            # trigger SIGKILL on large models during DFLASH startup.
            state._dflash_target = state.model
            target_ops = resolve_target_ops(state._dflash_target)
            prepare_target(state._dflash_target, target_ops)
            mismatch = self_check(state._dflash_target, target_ops)
            if mismatch:
                # FU-135: a library pair that disagrees with the model produced garbage text before;
                # refuse it here and say why.
                state._dflash_target = None
                state.speculative_decoding = False
                state.tree_budget = 0
                raise _DflashSelfCheckFailed(mismatch)
            state._dflash_generator, _ = load_draft_bundle(
                dflash_draft_model, lazy=True, draft_quant=default_draft_quant(dflash_draft_model)
            )
            bind_draft_to_target(state._dflash_generator, state._dflash_target, target_ops=target_ops)
            state._dflash_target_ops = target_ops
            state._dflash_draft_backend = EagerDraftBackend()
            dflash_note = f"DFLASH speculative decoding active (draft: {dflash_draft_model})."
        except _DflashSelfCheckFailed as exc:
            dflash_note = f"DFLASH is off for this model: {exc}. Standard generation is used."
        except ImportError as exc:
            dflash_note = f"dflash-mlx could not be imported ({exc}). Falling back to standard generation."
            state.speculative_decoding = False
        except Exception as exc:
            reason = "the draft model needs program code from its own folder, which the app does not run" \
                if own_code.was_wanted(exc) else exc
            dflash_note = f"DFLASH initialisation failed: {reason}. Falling back to standard generation."
            state.speculative_decoding = False

        # DDTree verifies a whole draft tree in one pass, which only works on
        # targets made of plain attention layers over a KV cache. Hybrid
        # recurrent models (Qwen3.5 / 3.6, Qwen3-Next) keep linear DFlash.
        if state.speculative_decoding and state.tree_budget > 0:
            from backend_service.ddtree import ddtree_unsupported_reason

            reason = ddtree_unsupported_reason(state._dflash_target, target_ops)
            if reason is None:
                state._ddtree_target = state._dflash_target
                state._ddtree_draft = state._dflash_generator
                dflash_note = (
                    f"DDTree speculative decoding active (budget={state.tree_budget}, "
                    f"draft: {dflash_draft_model})."
                )
            else:
                dflash_note = (
                    f"DFLASH speculative decoding active (draft: {dflash_draft_model}). "
                    f"DDTree is not available for this model ({reason}), so the tree budget is ignored."
                )
                state.tree_budget = 0
                state._ddtree_draft = None
                state._ddtree_target = None

    profile_note = state._apply_cache_profile(
        cache_strategy=requested_cache_strategy,
        cache_bits=requested_cache_bits,
        fp16_layers=requested_fp16_layers,
        fused_attention=requested_fused_attention,
    )

    return {
        "resolvedTarget": target,
        "layerCount": len(getattr(state.model, "layers", [])),
        "config": {
            "numHiddenLayers": (state.config or {}).get("num_hidden_layers"),
            "numAttentionHeads": (state.config or {}).get("num_attention_heads"),
            "hiddenSize": (state.config or {}).get("hidden_size"),
        },
        "cacheStrategy": state.cache_strategy,
        "cacheBits": state.cache_bits,
        "fp16Layers": state.fp16_layers,
        "fusedAttention": state.fused_attention,
        "speculativeDecoding": bool(state.speculative_decoding and state._dflash_generator is not None),
        "dflashDraftModel": (
            str(dflash_draft_model)
            if state.speculative_decoding and state._dflash_generator is not None and dflash_draft_model
            else None
        ),
        "treeBudget": state.tree_budget if state.speculative_decoding and state._dflash_generator is not None else 0,
        # Loaded through mlx-vlm, so the generate paths accept images.
        "multimodal": bool(state.has_vision),
        "note": _merge_runtime_notes(multimodal_note, profile_note, dflash_note),
    }


def unload_model(state: WorkerState) -> dict[str, Any]:
    state.model = None
    state.tokenizer = None
    state.processor = None
    state.is_multimodal = False
    state.has_vision = False
    state._loaded_model_ref = None
    state._dflash_generator = None
    state._dflash_target = None
    state._dflash_target_ops = None
    state._dflash_draft_backend = None
    state._ddtree_draft = None
    state._ddtree_target = None
    state.speculative_decoding = False
    state.tree_budget = 0
    state.config = None
    import gc
    gc.collect()
    try:
        import mlx.core as mx
        mx.metal.clear_cache()
    except Exception:
        pass
    return {"unloaded": True}


def update_profile(state: WorkerState, request: dict[str, Any]) -> dict[str, Any]:
    if state.model is None or state.tokenizer is None:
        raise RuntimeError("No MLX model is loaded.")
    note = state._apply_cache_profile(
        cache_strategy=str(request.get("cacheStrategy", state.cache_strategy)),
        cache_bits=int(request.get("cacheBits", state.cache_bits)),
        fp16_layers=int(request.get("fp16Layers", state.fp16_layers)),
        fused_attention=bool(request.get("fusedAttention", state.fused_attention)),
    )
    return {
        "cacheStrategy": state.cache_strategy,
        "cacheBits": state.cache_bits,
        "fp16Layers": state.fp16_layers,
        "fusedAttention": state.fused_attention,
        "note": note,
    }


def apply_cache_profile(
    state: WorkerState,
    *,
    cache_strategy: str,
    cache_bits: int,
    fp16_layers: int,
    fused_attention: bool,
) -> str | None:
    state.cache_strategy = cache_strategy
    state.cache_bits = cache_bits
    state.fp16_layers = fp16_layers
    state.fused_attention = fused_attention

    if state.cache_strategy == "native":
        state.cache_bits = 0
        state.fp16_layers = 0
        return None

    # B0094: TriAttention has no MLX path (mlx-lm's generation never called the
    # upstream compressor), so a request for it runs on the native cache.
    if state.cache_strategy == "triattention":
        state.cache_strategy = "native"
        state.cache_bits = 0
        state.fp16_layers = 0
        return "TriAttention does not run on MLX; using native cache."

    preview_cache, note = state._make_cache()
    if preview_cache is not None:
        preview_cache = None
        import gc
        gc.collect()

    if note:
        state.cache_strategy = "native"
        state.cache_bits = 0
        state.fp16_layers = 0

    return note
