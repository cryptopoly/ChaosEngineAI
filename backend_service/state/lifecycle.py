"""Model lifecycle (load / unload / convert / reveal / delete) for ``ChaosEngineState``.

Five helpers lifted out of ``state/__init__.py``:

* ``load_model`` (~228 LOC) — resolve catalog + library entry, validate
  the model is downloadable / not broken, decide whether to apply a
  cache profile change in-place or trigger a full reload, evict warm
  pool when speculative decoding is requested, and dispatch through
  ``runtime.load_model`` (or ``runtime.update_profile``) with the
  progress callback that mirrors phase / percent / message into the
  loading state for the UI.
* ``unload_model`` — drop the active model or evict a warm entry by
  ``ref``.
* ``convert_model`` — drive a HF → MLX conversion through the runtime
  controller and refresh the library cache afterwards.
* ``reveal_model_path`` — open the model's containing directory in the
  OS file manager.
* ``delete_model_path`` — unload the active model when the path is in
  scope, then ``rmtree`` (or ``unlink``) the file/directory inside one
  of the configured model directories. Refuses to touch directory
  roots themselves.

All take the ``ChaosEngineState`` instance as the first argument so
the class methods stay 1-line wrappers.

Extracted as part of the v0.8.0 Phase 1a-12 refactor.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from backend_service.helpers.formatting import _parse_context_label
from backend_service.inference._ended_engine import forget_ended_engine
from backend_service.model_resolution import infer_hf_repo_from_local_path, looks_like_repo_id, names_a_location
from backend_service.models import ConvertModelRequest, LoadModelRequest


if TYPE_CHECKING:
    from backend_service.state import ChaosEngineState

_log = logging.getLogger(__name__)


def align_model_ref_with_path(state: ChaosEngineState, request: LoadModelRequest) -> LoadModelRequest:
    """The request with a ``modelRef`` that names what its ``path`` is (L-16).

    A ``modelRef`` naming a catalogue row, or a repo id, that the path does
    not name (another client's stale or wrong pick) is replaced by the path's
    own library name, Hugging Face repo or folder name, so the catalogue row,
    engine and drafters are chosen for the model actually loaded. A plain
    name, or a ``modelRef`` the path agrees with, is kept as sent.
    """
    path = (request.path or "").strip()
    ref = (request.modelRef or "").strip()
    if not ref or not names_a_location(path):
        return request
    row = state._find_catalog_entry(ref)
    if row is None and not looks_like_repo_id(ref):
        return request
    if state._repo_hint_for_path(ref, path) is not None:
        return request
    entry = state._find_library_entry(path, None)
    replacement = (
        (str(entry.get("name") or "").strip() if entry is not None else "")
        or infer_hf_repo_from_local_path(path)
        or Path(path).expanduser().name
        or ref
    )
    _log.debug("Ignoring modelRef %r: the model at %s is %s.", ref, path, replacement)
    model_name = request.modelName
    if model_name is not None and (model_name == ref or (row is not None and model_name == row.get("name"))):
        model_name = None
    return request.model_copy(update={"modelRef": replacement, "modelName": model_name})


def library_dir_for_vllm(library_entry: dict[str, Any] | None) -> str | None:
    """Folder of a downloaded safetensors model, for vLLM to load instead of fetching the repo again.

    vLLM given a repo id downloads it into its own cache (inside WSL on Windows, about 10x slower
    to fill than reading the files already on the Windows drive). A Hugging Face cache folder is
    resolved to its newest snapshot, which is where ``config.json`` lives. ``None`` when the entry
    is missing, a GGUF, or not a folder with a ``config.json``.
    """
    if library_entry is None or library_entry.get("broken") or library_entry.get("format") == "GGUF":
        return None
    raw = str(library_entry.get("path") or "").strip()
    if not raw:
        return None
    try:
        from backend_service.inference.conversion import _resolve_local_model_dir

        folder = _resolve_local_model_dir(raw)
        if (Path(folder).expanduser() / "config.json").is_file():
            return folder
    except OSError:
        pass
    return None


class ModelNotDownloaded(RuntimeError):
    """The model a load names is not on this machine. The routes answer 409 with this message, not a 500."""


def load_model(
    state: ChaosEngineState,
    request: LoadModelRequest,
    *,
    keep_warm_previous: bool = True,
) -> dict[str, Any]:
    with state._lock:
        request = align_model_ref_with_path(state, request)
        catalog_entry = state._find_catalog_entry(request.modelRef)
        library_entry = state._find_library_entry(request.path, request.modelRef)
        effective_canonical_repo = state._resolve_canonical_repo(
            model_ref=request.modelRef,
            path=request.path,
            canonical_repo=request.canonicalRepo,
        )
        # Reject load requests for models we can't locate. Without this,
        # llama-server's built-in HuggingFace fallback kicks in and tries to
        # fetch the weights at load time, which on Windows fails with an
        # opaque SSL error (the bundled llama-server.exe ships without a
        # CA bundle) and in any case isn't a UX we want to encourage — a
        # pull-through download hides from the Library scan, bypasses the
        # download-progress UI, and surprises users with invisible disk use.
        #
        # Allowed shapes:
        #   - library_entry set → scanner found the model in the library
        #   - request.path is provided → operator pointed us at a custom
        #     location. We trust the caller and let llama.cpp / MLX fail
        #     fast with a clear "path not found" error if it's wrong,
        #     rather than second-guessing non-existent mount points here.
        model_ref_str = (request.modelRef or "").strip()
        has_path = bool((request.path or "").strip())
        if model_ref_str and library_entry is None and not has_path:
            raise ModelNotDownloaded(
                f"Model '{model_ref_str}' isn't downloaded on this machine. "
                "Open the Discover tab and download it first, then try loading again."
            )
        if library_entry is not None and library_entry.get("broken") and library_entry.get("path"):
            # The verdict comes from the last library scan, which may have run
            # mid-download; check the disk again before refusing the load.
            from backend_service.helpers.discovery import _detect_broken_library_item

            still_broken, _reason = _detect_broken_library_item(
                Path(library_entry["path"]), library_entry.get("format") or "", library_entry.get("sourceKind"),
            )
            if not still_broken:
                library_entry = {**library_entry, "broken": False, "brokenReason": None}
        if library_entry is not None and library_entry.get("broken"):
            # When the caller passed an explicit ``request.path`` that
            # exists on disk, trust them — the broken library entry
            # likely refers to a stale or incomplete snapshot elsewhere
            # (e.g. an empty HF cache stub) while the user is pointing
            # at the real weights. Drop the broken match and let
            # resolution fall through to the path-based code below.
            trust_path = False
            if has_path:
                try:
                    trust_path = Path(os.path.expanduser(request.path.strip())).exists()
                except OSError:
                    trust_path = False
            if trust_path:
                library_entry = None
            else:
                reason = library_entry.get("brokenReason") or "incomplete or corrupt"
                raise RuntimeError(
                    f"Cannot load '{library_entry.get('name') or request.modelRef}': {reason}."
                )
        detected_max: int | None = None
        if library_entry is not None:
            detected_max = library_entry.get("maxContext")
        if detected_max is None and catalog_entry is not None:
            detected_max = _parse_context_label(catalog_entry.get("contextWindow"))
        requested_context_tokens = request.contextTokens
        if detected_max is not None and request.contextTokens > detected_max:
            state.add_log(
                "runtime",
                "warning",
                f"Requested context {request.contextTokens} exceeds model max {detected_max}; clamping.",
            )
            try:
                request.contextTokens = int(detected_max)
            except Exception:
                pass
        # A model whose chat template renders the Studio tool list larger than the default context
        # (Nemotron 3.5 Lightning: about 9,200 tokens, FU-265) loads with the larger context the row names.
        context_raise_note: str | None = None
        min_context = int(catalog_entry.get("minContextTokens") or 0) if catalog_entry is not None else 0
        if min_context and request.contextTokens < min_context and (detected_max is None or detected_max >= min_context):
            context_raise_note = (
                f"Context raised from {request.contextTokens:,} to {min_context:,} tokens: this model's template "
                "turns the Studio tool list into about 9,200 tokens, which does not fit the smaller context."
            )
            state.add_log("runtime", "info", context_raise_note)
            request.contextTokens = min_context
        model_name = request.modelName
        if model_name is None and catalog_entry is not None:
            model_name = catalog_entry["name"]
        if model_name is None and library_entry is not None:
            model_name = library_entry["name"]
        runtime_target, resolved_backend = state._resolve_model_target(
            model_ref=request.modelRef,
            path=request.path,
            backend=request.backend,
        )
        display_name = model_name or request.modelRef
        # A repo-id load on vLLM re-downloads the model into vLLM's own cache even when the library
        # already holds it on disk: hand the engine the library folder instead.
        load_path = request.path
        if resolved_backend == "vllm" and not has_path:
            load_path = library_dir_for_vllm(library_entry) or request.path
            if load_path != request.path:
                state.add_log("runtime", "info", f"vLLM loads {display_name} from the library folder {load_path}.")
        speculative_decoding = bool(getattr(request, "speculativeDecoding", False))
        tree_budget = int(getattr(request, "treeBudget", 0) or 0)

        # When speculative decoding is active, force native cache strategy
        # because DFLASH manages its own KV caches with rollback, which
        # conflicts with compression strategies.
        # FU-030: the dropped ChaosEngine and RotorQuant ids mean TurboQuant everywhere below, including the
        # same-model profile check that never reaches the controller's own coercion.
        from cache_compression import registry as _strategy_registry

        effective_cache_strategy = _strategy_registry.resolve_legacy_id(request.cacheStrategy)
        effective_cache_bits = request.cacheBits
        effective_fp16_layers = request.fp16Layers
        if resolved_backend == "tensorfold":
            # TensorFold manages its own KV caches too (exact drafts roll
            # them back), so compression strategies never apply to it.
            effective_cache_strategy = "native"
            effective_cache_bits = 0
            effective_fp16_layers = 0
        elif speculative_decoding:
            # llama.cpp keeps a native q8_0 / q4_0 KV with its drafter or MTP head; DFlash does not.
            from backend_service.state.metrics import speculative_profile

            effective_cache_strategy, effective_cache_bits, effective_fp16_layers = speculative_profile(
                speculative=True, cache_strategy=effective_cache_strategy, cache_bits=effective_cache_bits,
                fp16_layers=effective_fp16_layers, backend=resolved_backend,
            )
        exclusive_memory_load = bool(speculative_decoding and resolved_backend == "mlx")

        # A model whose engine died since the last status poll is not loaded: "the same model again" loads it.
        forget_ended_engine(state.runtime)
        same_loaded_model = (
            state.runtime.loaded_model is not None
            and (
                request.modelRef in {
                    state.runtime.loaded_model.ref,
                    state.runtime.loaded_model.runtimeTarget,
                }
                or (request.path is not None and request.path == state.runtime.loaded_model.path)
            )
        )
        cache_profile_changes = (
            state._cache_profile_change_reasons(
                cache_bits=effective_cache_bits,
                fp16_layers=effective_fp16_layers,
                fused_attention=request.fusedAttention,
                cache_strategy=effective_cache_strategy,
            )
            if same_loaded_model
            else []
        )
        profile_changes = (
            state._runtime_profile_change_reasons(
                cache_bits=effective_cache_bits,
                fp16_layers=effective_fp16_layers,
                fused_attention=request.fusedAttention,
                cache_strategy=effective_cache_strategy,
                fit_model_in_memory=request.fitModelInMemory,
                context_tokens=request.contextTokens,
                speculative_decoding=speculative_decoding,
                tree_budget=tree_budget,
            )
            if same_loaded_model
            else []
        )
        if same_loaded_model and state.runtime.loaded_model is not None:
            loaded_moe = getattr(state.runtime.loaded_model, "requestedMoeCpuLayers", None)
            if loaded_moe != request.moeCpuLayers:
                def _moe_label(value: int | None) -> str:
                    return "auto" if value is None else str(value)

                profile_changes = [
                    *profile_changes,
                    f"expert offload {_moe_label(loaded_moe)} -> {_moe_label(request.moeCpuLayers)}",
                ]
            # Vision reloads only a model with a projector to load or drop; for any other it changes nothing.
            loaded_info = state.runtime.loaded_model
            if getattr(loaded_info, "visionAvailable", False) is True and (getattr(loaded_info, "vision", False) is True) != request.vision:
                profile_changes = [
                    *profile_changes,
                    f"vision {'on' if loaded_info.vision else 'off'} -> {'on' if request.vision else 'off'}",
                ]
        reload_required_changes =[change for change in profile_changes if change not in cache_profile_changes]
        can_apply_profile_without_reload = bool(
            same_loaded_model
            and cache_profile_changes
            and not reload_required_changes
            and resolved_backend == "mlx"
            and state.runtime.loaded_model is not None
            and state.runtime.loaded_model.engine == "mlx"
        )
        if same_loaded_model and not profile_changes:
            if state.runtime.loaded_model is not None:
                state.runtime.loaded_model.requestedContextTokens = requested_context_tokens
                state.runtime.loaded_model.requestedTreeBudget = tree_budget
                state.runtime.loaded_model.vision = request.vision
            if effective_canonical_repo is not None and state.runtime.loaded_model is not None:
                state.runtime.loaded_model.canonicalRepo = effective_canonical_repo
            return state.runtime.status(active_requests=state.active_requests, requests_served=state.requests_served)
        loading = state._loading_state = {
            "modelName": display_name,
            "stage": "applying" if can_apply_profile_without_reload else "loading",
            "startedAt": time.time(),
            "progress": None,
            "progressPercent": None,
            "progressPhase": None,
            "progressMessage": None,
            "recentLogLines": [],
            # A chat created during this load belongs to this model (``default_session_model``).
            "sessionModel": {
                "model": display_name,
                "modelRef": request.modelRef,
                "canonicalRepo": effective_canonical_repo,
                "modelSource": request.source,
                "modelPath": request.path,
                "modelBackend": request.backend,
                "cacheLabel": state._cache_label(
                    cache_strategy=str(effective_cache_strategy),
                    bits=int(effective_cache_bits),
                    fp16_layers=int(effective_fp16_layers),
                ),
                "cacheStrategy": effective_cache_strategy,
                "cacheBits": effective_cache_bits,
                "fp16Layers": effective_fp16_layers,
                "fusedAttention": request.fusedAttention,
                "fitModelInMemory": request.fitModelInMemory,
                "contextTokens": request.contextTokens,
                "speculativeDecoding": speculative_decoding,
                "dflashDraftModel": None,
                "treeBudget": tree_budget,
            },
        }
        if can_apply_profile_without_reload:
            state.add_log(
                "runtime",
                "info",
                f"Applying MLX runtime profile for {display_name} ({', '.join(cache_profile_changes)}).",
            )
        elif profile_changes:
            state.add_log(
                "runtime",
                "info",
                f"Reloading {display_name} because launch settings changed ({', '.join(profile_changes)}).",
            )
        else:
            state.add_log("runtime", "info", f"Loading {display_name}...")

    def _on_load_progress(prog: dict[str, Any]) -> None:
        # Never waits long: a render that unloads the model holds this lock while it waits for this very load to end.
        if not state._lock.acquire(timeout=0.2):
            return
        try:
            if state._loading_state is not loading:  # over, or a newer load's
                return
            percent = prog.get("percent")
            phase = prog.get("phase")
            message = prog.get("message")
            loading["progressPercent"] = percent
            loading["progressPhase"] = phase
            loading["progressMessage"] = message
            loading["progress"] = percent
            if message or phase:
                line = f"[{phase}] {message}" if phase and message else str(message or phase)
                tail = list(loading.get("recentLogLines") or [])
                tail.append(line)
                if len(tail) > 5:
                    tail = tail[-5:]
                loading["recentLogLines"] = tail
        except Exception:
            pass
        finally:
            state._lock.release()

    try:
        if can_apply_profile_without_reload:
            loaded = state.runtime.update_profile(
                canonical_repo=effective_canonical_repo,
                cache_strategy=effective_cache_strategy,
                cache_bits=effective_cache_bits,
                fp16_layers=effective_fp16_layers,
                fused_attention=request.fusedAttention,
            )
        else:
            warm_model_count = len(state.runtime.warm_models())
            if exclusive_memory_load and warm_model_count > 0:
                cleared = state.runtime.clear_warm_pool()
                if cleared > 0:
                    state.add_log(
                        "runtime",
                        "info",
                        f"Cleared {cleared} warm model{'s' if cleared != 1 else ''} before speculative MLX load.",
                    )
            loaded = state.runtime.load_model(
                model_ref=request.modelRef,
                model_name=model_name,
                canonical_repo=effective_canonical_repo,
                source=request.source,
                backend=resolved_backend,
                path=load_path,
                runtime_target=runtime_target,
                cache_strategy=effective_cache_strategy,
                cache_bits=effective_cache_bits,
                fp16_layers=effective_fp16_layers,
                fused_attention=request.fusedAttention,
                fit_model_in_memory=request.fitModelInMemory,
                context_tokens=request.contextTokens,
                speculative_decoding=speculative_decoding,
                tree_budget=tree_budget,
                keep_warm_previous=keep_warm_previous and not exclusive_memory_load,
                progress_callback=_on_load_progress,
                # Only when set: automatic is the runtime's default (FU-550).
                **({"moe_cpu_layers": request.moeCpuLayers} if request.moeCpuLayers is not None else {}),
                # Only when on: off is the runtime's default.
                **({"vision": True} if request.vision else {}),
            )
    except Exception:
        with state._lock:
            if state._loading_state is loading:
                state._loading_state = None
        raise

    with state._lock:
        if state._loading_state is loading:
            state._loading_state = None
        loaded.requestedContextTokens = requested_context_tokens
        loaded.requestedTreeBudget = tree_budget
        if context_raise_note:
            loaded.runtimeNote = f"{loaded.runtimeNote} {context_raise_note}" if loaded.runtimeNote else context_raise_note
        loaded_cache_label = state._cache_label(
            cache_strategy=str(loaded.cacheStrategy),
            bits=int(loaded.cacheBits),
            fp16_layers=int(loaded.fp16Layers),
        )
        state.add_log("runtime", "info", f"Model loaded: {loaded.name} via {loaded.engine}.")
        state.add_activity("Model loaded", f"{loaded.name} / {loaded_cache_label}")
        return state.runtime.status(active_requests=state.active_requests, requests_served=state.requests_served)


def unload_model(state: ChaosEngineState, ref: str | None = None, reason: str = "user") -> dict[str, Any]:
    # Without the state lock: an unload waits for the load in progress to end, and for the engine's process.
    loaded = state.runtime.loaded_model
    if ref:
        if loaded and ref in {loaded.ref, loaded.runtimeTarget, loaded.path, loaded.name}:
            state.runtime.unload_model()
            state.add_log("runtime", "info", f"Model unloaded: {loaded.name}.")
            state.add_activity("Model unloaded", loaded.name)
        elif state.runtime.unload_warm_model_by_ref(ref):
            state.add_log("runtime", "info", f"Warm model unloaded: {ref}.")
            state.add_activity("Warm model unloaded", ref)
        else:
            state.add_log("runtime", "info", f"Unload no-op: {ref} not found.")
    else:
        name = loaded.name if loaded else "No model"
        if reason == "user":
            state.runtime.unload_model()
        else:
            state.runtime.unload_model(reason)
        state.add_log("runtime", "info", f"Model unloaded: {name}.")
        state.add_activity("Model unloaded", name)
    return state.runtime.status(active_requests=state.active_requests, requests_served=state.requests_served)


# One conversion at a time: they share the runtime's progress and its Cancel, and each holds a whole model in memory.
_CONVERTING = threading.Lock()


def convert_model(state: ChaosEngineState, request: ConvertModelRequest) -> dict[str, Any]:
    with _CONVERTING:
        runtime_target, _ = state._resolve_model_target(
            model_ref=request.modelRef,
            path=request.path,
            backend="auto",
        )
        conversion = state.runtime.convert_model(
            source_ref=runtime_target if request.path is None else request.modelRef,
            source_path=request.path,
            output_path=request.outputPath,
            hf_repo=request.hfRepo,
            quantize=request.quantize,
            q_bits=request.qBits,
            q_group_size=request.qGroupSize,
            dtype=request.dtype,
            measure_quality=request.measureQuality,
        )
        conversion = state._conversion_details(request=request, conversion=conversion)
        state.add_log(
            "conversion",
            "info",
            f"Converted {conversion['sourceLabel']} to MLX at {conversion['outputPath']}.",
        )
        state.add_activity("Model converted", f"{conversion['sourceLabel']} -> {Path(conversion['outputPath']).name}")
    return {
        "conversion": conversion,
        "library": state._library(force=True),
        "runtime": state.runtime.status(active_requests=state.active_requests, requests_served=state.requests_served),
    }


def reveal_model_path(state: ChaosEngineState, path: str) -> dict[str, Any]:
    from backend_service.helpers.discovery import _reveal_path_in_file_manager

    target = Path(path).expanduser()
    _reveal_path_in_file_manager(target)
    resolved = str(target.resolve())
    state.add_log("library", "info", f"Revealed model path: {resolved}.")
    return {"revealed": resolved}


def delete_model_path(state: ChaosEngineState, path: str) -> dict[str, Any]:
    """Delete a local model file or directory on disk. The state lock is not held meanwhile: a large model on a slow
    disk takes a while, and the unload waits for its engine to end."""
    target = Path(path).expanduser()
    try:
        resolved = target.resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(status_code=404, detail=f"Path not found: {path}")

    allowed = False
    for directory in state.settings.get("modelDirectories", []):
        if not directory.get("enabled", True):
            continue
        root_raw = str(directory.get("path") or "").strip()
        if not root_raw:
            continue
        try:
            root = Path(os.path.expanduser(root_raw)).resolve()
        except (OSError, RuntimeError):
            continue
        if resolved == root:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Refusing to delete a configured model directory. "
                    "Only files/subdirectories inside it may be removed."
                ),
            )
        try:
            resolved.relative_to(root)
            allowed = True
            break
        except ValueError:
            continue
    if not allowed:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Refusing to delete {resolved}: not inside any "
                f"configured model directory."
            ),
        )

    try:
        loaded = getattr(state.runtime, "loaded_model", None)
        if loaded and getattr(loaded, "path", None):
            loaded_resolved = Path(str(loaded.path)).expanduser().resolve()
            if loaded_resolved == resolved or loaded_resolved.is_relative_to(resolved):
                state.runtime.unload_model()
    except (OSError, RuntimeError, AttributeError):
        pass

    try:
        if resolved.is_dir() and not resolved.is_symlink():
            import shutil as _shutil
            _shutil.rmtree(resolved)
        else:
            resolved.unlink()
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete {resolved}: {exc}",
        )

    # A finished download record would keep the model "installed" in the app after its
    # files are gone, so forget the ones whose Hugging Face cache folder was removed.
    removed = str(resolved)
    with state._lock:
        for repo in list(state._downloads):
            record = state._downloads.get(repo) or {}
            if record.get("state") != "completed":
                continue
            cache_folder = "models--" + repo.replace("/", "--")
            if cache_folder in removed or removed.rstrip("/").endswith(repo):
                state._downloads.pop(repo, None)

    state.add_log("library", "info", f"Deleted model at {resolved}.")
    return {
        "deleted": str(resolved),
        "library": state._library(force=True),
    }
