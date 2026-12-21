from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query, Request

from backend_service.app import compute_cache_preview

router = APIRouter()

_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")


def _allowed_model_path(request: Request, model_path: str | None) -> bool:
    """True when ``model_path`` sits inside an enabled model directory or the Hugging Face cache."""
    from backend_service.helpers.hf_cache_paths import _hf_hub_cache_root

    if not model_path:
        return False
    try:
        target = Path(os.path.expanduser(model_path)).resolve()
    except (OSError, RuntimeError):
        return False
    roots: list[Path] = [_hf_hub_cache_root()]
    for directory in request.app.state.chaosengine.settings.get("modelDirectories") or []:
        raw = str(directory.get("path") or "")
        if directory.get("enabled", True) and raw:
            roots.append(Path(os.path.expanduser(raw)))
    for root in roots:
        try:
            resolved_root = root.resolve()
        except (OSError, RuntimeError):
            continue
        if target == resolved_root or resolved_root in target.parents:
            return True
    return False


def _chat_host(
    request: Request, model_path: str | None, model_repo: str | None, arch: Any, *, speculative: bool = False,
    vision: bool = False,
) -> dict[str, Any]:
    """Which lane and host the chat estimate is for: ``lane``, ``cuda`` (a discrete NVIDIA card) and the GGUF
    ``layout`` when the file can be read, with the drafter sidecar the loader adds when ``speculative`` is on.
    Never raises."""
    from backend_service.helpers.chat_memory import gguf_file_for
    from backend_service.helpers.gguf_layout import gguf_layout
    from backend_service.helpers.hardware_class import host_hardware_class

    try:
        hardware = host_hardware_class()
    except Exception:  # noqa: BLE001
        hardware = None
    gguf = gguf_file_for(model_path) if _allowed_model_path(request, model_path) else None
    if gguf is None and model_repo and _REPO_ID.fullmatch(model_repo):
        from backend_service.helpers.hf_cache_paths import _hf_repo_snapshot_dir

        snapshot = _hf_repo_snapshot_dir(model_repo)
        gguf = gguf_file_for(snapshot) if snapshot is not None else None
    off_mac = hardware is not None and hardware.kind != "apple"
    gguf_model = gguf is not None or getattr(arch, "source", None) == "gguf"
    layout = gguf_layout(gguf, vision=vision) if gguf is not None else None
    if gguf is not None:
        from backend_service.helpers.text_gguf import mmproj_for

        has_projector = mmproj_for(str(gguf)) is not None
    else:
        has_projector = False
    if layout is not None and speculative:
        from dataclasses import replace

        from backend_service.helpers.gguf_layout import spec_draft_bytes

        layout = replace(layout, draft_bytes=spec_draft_bytes(gguf, model_repo))
    return {
        "lane": "llama.cpp" if gguf_model or off_mac else None,
        "cuda": hardware is not None and hardware.kind == "cuda" and not hardware.unified,
        "layout": layout,
        "has_projector": has_projector,
    }


def _model_arch(request: Request, model_path: str | None, model_repo: str | None):
    """Real attention layout of a local model, or None to fall back to the estimate.

    ``model_path`` must sit inside an enabled model directory or the Hugging
    Face cache, so the endpoint never reads files elsewhere on disk.
    ``model_repo`` is resolved to its downloaded snapshot, if there is one.
    """
    from backend_service.helpers.hf_cache_paths import _hf_repo_snapshot_dir
    from backend_service.helpers.model_arch import hub_kv_architecture, read_kv_architecture

    if _allowed_model_path(request, model_path):
        found = read_kv_architecture(model_path)
        if found is not None:
            return found
    if model_repo and _REPO_ID.fullmatch(model_repo):
        snapshot = _hf_repo_snapshot_dir(model_repo)
        found = read_kv_architecture(snapshot) if snapshot is not None else None
        # Not downloaded yet: read its config from the Hub, so the estimate is
        # exact while the user is still deciding whether to download.
        return found or hub_kv_architecture(model_repo)
    return None


@router.get("/api/cache/preview")
def cache_preview(
    request: Request,
    bits: int = Query(3, ge=0, le=8),
    fp16_layers: int = Query(4, ge=0, le=16),
    num_layers: int = Query(32, ge=1, le=160),
    num_heads: int = Query(32, ge=1, le=256),
    num_kv_heads: int = Query(0, ge=0, le=256),
    hidden_size: int = Query(4096, ge=256, le=32768),
    context_tokens: int = Query(32768, ge=256, le=4_194_304),
    # Down to 0.05: a 0.5B model reports 0.48 and was refused (422), so the launch dialog had no preview.
    params_b: float = Query(7.0, ge=0.05, le=1000.0),
    strategy: str = Query("native"),
    model_path: str | None = Query(None, max_length=4096),
    model_repo: str | None = Query(None, max_length=256),
    weights_gb: float | None = Query(None, gt=0, le=4000),
    speculative: bool = Query(False),
    # The Vision launch setting: the GGUF's projector loads on the card only with it on.
    vision: bool = Query(False),
) -> dict[str, Any]:
    from backend_service.helpers.speed_history import measured_decode

    state = request.app.state.chaosengine
    arch = _model_arch(request, model_path, model_repo)
    host = _chat_host(request, model_path, model_repo, arch, speculative=speculative, vision=vision)
    has_projector = bool(host.pop("has_projector", False))
    # The measured speed is one set of settings' median, labelled with them: the set that matches these settings
    # when this machine has run it, else the latest it has run.
    measurement = measured_decode(
        state.chat_sessions,
        state.benchmark_runs,
        model_path=model_path,
        model_repo=model_repo,
        strategy="native" if bits <= 0 else strategy,
        current={
            "contextTokens": context_tokens,
            "cacheBits": bits,
            "speculativeDecoding": speculative,
            "vision": vision and has_projector,
        },
        has_projector=has_projector,
    )
    measured = measurement["tokS"] if measurement else None
    preview = compute_cache_preview(
        bits=bits,
        fp16_layers=fp16_layers,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads or None,
        hidden_size=hidden_size,
        context_tokens=context_tokens,
        params_b=params_b,
        strategy=strategy,
        arch=arch,
        weights_gb=weights_gb,
        measured_tok_s=measured,
        **host,
    )
    cache_gb = float(preview.get("optimizedCacheGb") or 0.0)
    turbo = strategy == "turboquant" and bits > 0
    reclaimable_gb = _reclaimable_card_gb(state)
    preview["moeOffload"] = _moe_offload_preview(host, cache_gb, turbo=turbo, reclaimable_gb=reclaimable_gb)
    preview["cardNeed"] = _card_need(host, cache_gb, turbo=turbo)
    preview["memory"] = _memory_budget(reclaimable_gb, reclaimable_ram_gb=_reclaimable_ram_gb(state))
    preview["tensorfoldFit"] = _tensorfold_native_fit(model_repo, context_tokens)
    if measurement is not None:
        preview["measuredSettings"] = measurement["settings"]
        preview["measuredSettingsMatch"] = measurement["matches"]
    return preview


def _reclaimable_ram_gb(state: Any) -> float:
    """System memory the loaded and warm chat models hold, which a new load takes back (0 when unknown)."""
    try:
        return state.runtime.reclaimable_ram_bytes() / 1024 ** 3
    except Exception:  # noqa: BLE001
        return 0.0


def _reclaimable_card_gb(state: Any) -> float:
    """Card memory the loaded and warm chat models hold, which a new load takes back (0 when unknown)."""
    try:
        return state.runtime.reclaimable_card_bytes() / 1024 ** 3
    except Exception:  # noqa: BLE001
        return 0.0


def _memory_budget(reclaimable_gb: float = 0.0, *, reclaimable_ram_gb: float = 0.0) -> dict[str, Any] | None:
    """The ceiling a launch has to fit under on this machine, for the launch dialog's memory bar and its
    TensorFold window cap: the Metal working-set limit on a Mac (51.8 GB of 64 GB, what MLX and TensorFold stay
    under), the card's VRAM on an NVIDIA host, else 80 % of system RAM. ``freeGb`` is the card's free VRAM on
    NVIDIA only; ``reclaimableGb`` is the part of the used memory a loaded chat model holds, which loading
    replaces (Bonsai 27B's 5.7 GB read as in use, so Qwen4 looked short of room): ``reclaimable_gb`` on the card,
    ``reclaimable_ram_gb`` for the Metal and system-RAM budgets. Never raises."""
    from backend_service.helpers.hardware_class import _metal_info, host_hardware_class
    from backend_service.helpers.memory_gate import cuda_free_vram_gb

    try:
        kind = host_hardware_class().kind
        if kind == "apple":
            info = _metal_info()
            if info is not None:
                return {"kind": "metal", "limitGb": round(info[1], 1), "totalGb": round(info[0], 1), "freeGb": None,
                        "reclaimableGb": round(reclaimable_ram_gb, 1)}
        if kind == "cuda":
            from backend_service.helpers.gpu import get_device_vram_total_gb

            total = get_device_vram_total_gb()
            free = cuda_free_vram_gb()
            if total:
                return {"kind": "vram", "limitGb": round(float(total), 1), "totalGb": round(float(total), 1),
                        "freeGb": round(free, 1) if free is not None else None,
                        "reclaimableGb": round(reclaimable_gb, 1)}
        import psutil

        ram = psutil.virtual_memory().total / 1024 ** 3
        return {"kind": "ram", "limitGb": round(ram * 0.8, 1), "totalGb": round(ram, 1), "freeGb": None,
                "reclaimableGb": round(reclaimable_ram_gb, 1)}
    except Exception:  # noqa: BLE001
        return None


def _tensorfold_native_fit(model_repo: str | None, context_tokens: int) -> dict[str, Any] | None:
    """What the TensorFold 1.x binary needs on this NVIDIA card at ``context_tokens``, from its measured VRAM
    figures, and the largest window that fits the free memory now. None off a CUDA host, for a checkpoint the
    registry does not list, or when the free memory cannot be read. The Mac's Metal lane is sized in the
    launch dialog instead."""
    from backend_service.helpers.memory_gate import cuda_free_vram_gb
    from backend_service.inference import _tensorfold_native as native

    if not model_repo or not _REPO_ID.fullmatch(model_repo):
        return None
    model = native.match_native_model(model_repo)
    free = cuda_free_vram_gb()
    if model is None or free is None:
        return None
    drafts = bool(model.drafter)
    need = native.estimate_vram_gb(model, context_tokens, drafts=drafts)
    return {
        "needGb": need,
        "freeGb": round(free, 1),
        "fits": need <= free,
        "maxContext": native.max_context_for_vram(model, free, drafts=drafts, ceiling=context_tokens),
    }


def _card_need(host: dict[str, Any], cache_gb: float, *, turbo: bool = False) -> dict[str, Any] | None:
    """What one llama-server holds on a discrete NVIDIA card with every layer there (``helpers.chat_memory``): the
    weights llama.cpp puts on the card, the cache, its compute buffer and the CUDA context, and the input embeddings
    it keeps in system RAM. The launch dialog's memory bar and fit label judge this against the card, not the whole
    file (which counts embeddings that never reach the card and leaves out the compute buffer). None off CUDA or
    when the file cannot be read."""
    from backend_service.helpers.chat_memory import llama_gpu_need

    layout = host.get("layout")
    if not host.get("cuda") or layout is None:
        return None
    parts = llama_gpu_need(layout, cache_gb * 1024 ** 3, turbo=turbo)
    return {"gpuGb": round(parts["needGb"], 2), "hostGb": round(parts["hostGb"], 2)}


def _moe_offload_preview(
    host: dict[str, Any], cache_gb: float, *, turbo: bool = False, reclaimable_gb: float = 0.0,
) -> dict[str, Any] | None:
    """What the launch settings' expert offload control shows for a mixture-of-experts GGUF on a discrete NVIDIA
    card (FU-550): the layer count and how many layers' experts would stay in system RAM to fit the card's free
    memory now, counting what a loaded chat model gives back. None for a dense model, a Mac, or a file that cannot
    be read."""
    from backend_service.helpers.memory_gate import cuda_free_vram_gb
    from backend_service.helpers.moe_offload import GPU_MARGIN_GB, auto_cpu_layers, is_moe, split

    layout = host.get("layout")
    if not host.get("cuda") or not is_moe(layout):
        return None
    free_gpu = cuda_free_vram_gb()
    if free_gpu is not None:
        free_gpu = round(free_gpu + reclaimable_gb, 1)
    cache_bytes = cache_gb * 1024 ** 3
    auto = auto_cpu_layers(layout, cache_bytes, free_gpu - GPU_MARGIN_GB, turbo=turbo) if free_gpu is not None else None
    parts = split(layout, cache_bytes, auto or 0, turbo=turbo)
    none_moved = split(layout, cache_bytes, 0, turbo=turbo)
    return {
        "blocks": parts["blocks"],
        "moeLayers": parts["moeLayers"],
        "expertGb": round(parts["expertGb"], 1),
        "autoCpuLayers": auto,
        "gpuGb": round(parts["gpuGb"], 1),
        "ramGb": round(parts["ramGb"], 1),
        "freeGpuGb": free_gpu,
        # The split for any other layer count, so the memory bar follows the slider without a new request: the
        # card part with every expert on the GPU, what stays in RAM then, and the experts each block moves.
        "allGpuGb": round(none_moved["gpuGb"], 2),
        "hostGb": round(none_moved["ramGb"], 2),
        "expertGbByLayer": [round(size / 1024 ** 3, 3) for size in layout.expert_bytes_by_layer],
    }


# A loaded model holds a little more than its files (runtime buffers, the
# compute graph); this share is added to the weights.
_LOAD_OVERHEAD = 0.1
_LOAD_HEADROOM_GB = 2.0


@router.get("/api/models/memory-check")
def model_memory_check(
    request: Request,
    weights_gb: float = Query(..., gt=0, le=4000),
    context_tokens: int = Query(32768, ge=256, le=4_194_304),
    bits: int = Query(0, ge=0, le=8),
    fp16_layers: int = Query(0, ge=0, le=16),
    strategy: str = Query("native"),
    params_b: float = Query(7.0, ge=0.5, le=1000.0),
    num_layers: int = Query(32, ge=1, le=160),
    num_heads: int = Query(32, ge=1, le=256),
    num_kv_heads: int = Query(0, ge=0, le=256),
    hidden_size: int = Query(4096, ge=256, le=32768),
    model_path: str | None = Query(None, max_length=4096),
    model_repo: str | None = Query(None, max_length=256),
    speculative: bool = Query(False),
    moe_cpu_layers: int | None = Query(None, ge=0, le=512),
    vision: bool = Query(False),
    # The Fit in memory launch setting: with it on, llama.cpp's --fit moves experts a picked count leaves over.
    fit: bool = Query(True),
) -> dict[str, Any]:
    """Will this chat model fit right now? Advisory: the app asks, never refuses.

    Needed: the weights plus a runtime share, plus the KV cache at the chosen
    context (from the model's real layout when it can be read). Available:
    free memory now (the macOS-corrected figure the memory gates use) plus
    what the loaded chat models hold, since loading parks or unloads them.
    """
    import psutil

    from backend_service.helpers.memory_gate import available_memory_gb, cuda_free_vram_gb

    arch = _model_arch(request, model_path, model_repo)
    host = _chat_host(request, model_path, model_repo, arch, speculative=speculative, vision=vision)
    host.pop("has_projector", None)  # for the measured-speed lookup only, not a compute_cache_preview argument
    preview = compute_cache_preview(
        bits=bits,
        fp16_layers=fp16_layers,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads or None,
        hidden_size=hidden_size,
        context_tokens=context_tokens,
        params_b=params_b,
        strategy=strategy,
        arch=arch,
        weights_gb=weights_gb,
        **host,
    )
    state = request.app.state.chaosengine
    try:
        reclaimable_gb = state.runtime.reclaimable_model_bytes() / 1024 ** 3
    except Exception:
        reclaimable_gb = 0.0
    memory = psutil.virtual_memory()
    free_gb = available_memory_gb(memory.total, memory.available)
    cache_gb = float(preview["optimizedCacheGb"])
    free_gpu_gb = cuda_free_vram_gb() if host["cuda"] else None
    return _memory_verdict(
        weights_gb=weights_gb,
        cache_gb=cache_gb,
        context_tokens=context_tokens,
        free_gb=free_gb,
        reclaimable_gb=reclaimable_gb,
        free_gpu_gb=free_gpu_gb,
        reclaimable_gpu_gb=_reclaimable_card_gb(state),
        layout=host["layout"],
        arch_source=preview["archSource"],
        turbo=strategy == "turboquant" and bits > 0,
        moe_cpu_layers=moe_cpu_layers,
        fit_enabled=fit,
        prompt_cache=host.get("lane") == "llama.cpp",
    )


def _memory_verdict(
    *,
    weights_gb: float,
    cache_gb: float,
    context_tokens: int,
    free_gb: float,
    reclaimable_gb: float,
    free_gpu_gb: float | None,
    layout: Any,
    arch_source: str,
    turbo: bool = False,
    moe_cpu_layers: int | None = None,
    reclaimable_gpu_gb: float = 0.0,
    fit_enabled: bool = True,
    prompt_cache: bool = False,
) -> dict[str, Any]:
    """The memory-check answer. ``free_gpu_gb`` is set on a discrete NVIDIA card: llama.cpp puts the model on the
    card, so the card's free memory (plus ``reclaimable_gpu_gb``, what loaded chat models hold there as measured at
    their start) is what decides speed; system RAM then only has to hold the embeddings llama.cpp keeps on the CPU.
    ``reclaimable_gb`` (the loaded models' file sizes) credited the card with a whole 36 GB Qwen4 file before.
    Elsewhere one pool is judged, as before.
    ``moe_cpu_layers`` is the expert count the person picked (None: automatic), which the load then applies.
    ``fit_enabled`` is the Fit in memory setting: with it on, llama.cpp's own ``--fit`` still moves experts (or,
    for a dense model, whole layers) to system RAM when a picked count leaves too much on the card, so the message
    says what that load will do instead of promising the picked count. ``prompt_cache`` (a llama.cpp load) adds the
    prompt cache llama-server keeps in system RAM, capped by the same rule the load passes as ``--cache-ram``
    (``helpers.prompt_cache``, D0274); it is reported as ``promptCacheGb``. Figures are given to one decimal: 22.4
    needed against 22.0 usable read "22 vs 23" with whole numbers, which looked like it fits."""
    from backend_service.helpers.chat_memory import llama_gpu_need
    from backend_service.helpers.moe_offload import auto_cpu_layers, is_moe, split
    from backend_service.helpers.prompt_cache import prompt_cache_mib

    def prompt_cache_gb(ram_free_gb: float, ram_need_gb: float) -> float:
        if not prompt_cache:
            return 0.0
        return prompt_cache_mib(ram_free_gb * 1024 ** 3, ram_need_gb * 1024 ** 3) / 1024

    def verdict_for(need: float, available: float) -> str:
        budget = max(0.0, available - _LOAD_HEADROOM_GB)
        if need <= budget * 0.85:
            return "fits"
        return "tight" if need <= budget else "may_not_fit"

    result: dict[str, Any] = {
        "freeGb": round(free_gb, 1),
        "reclaimableGb": round(reclaimable_gb, 1),
        "cacheGb": cache_gb,
        "archSource": arch_source,
        "memoryKind": "system",
        "message": None,
    }
    if free_gpu_gb is not None:
        chosen = None
        if moe_cpu_layers and is_moe(layout):
            chosen = split(layout, cache_gb * 1024 ** 3, moe_cpu_layers, turbo=turbo)
            needed_gb, host_gb = chosen["gpuGb"], chosen["ramGb"]
            result["moeOffload"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in chosen.items()}
        elif layout is not None:
            parts = llama_gpu_need(layout, cache_gb * 1024 ** 3, turbo=turbo)
            needed_gb, host_gb = parts["needGb"], parts["hostGb"]
        else:
            needed_gb, host_gb = weights_gb * (1 + _LOAD_OVERHEAD) + cache_gb, 0.0
        available_gb = free_gpu_gb + reclaimable_gpu_gb
        # The card keeps the engine's own margin (``GPU_MARGIN_GB``), so the check moves experts to system RAM at the
        # same point the load does; with the 2 GB system-RAM headroom it moved them where the load moved none.
        from backend_service.helpers.moe_offload import GPU_MARGIN_GB

        gpu_budget_gb = max(0.0, available_gb - GPU_MARGIN_GB)
        verdict = "fits" if needed_gb <= gpu_budget_gb * 0.85 else "tight" if needed_gb <= gpu_budget_gb else "may_not_fit"
        offload = None
        # Only Automatic moves experts on its own; a count the person picked loads as picked.
        if verdict == "may_not_fit" and moe_cpu_layers is None:
            offload = _moe_offload_verdict(
                layout, cache_gb, turbo, gpu_budget_gb=gpu_budget_gb,
                ram_budget_gb=free_gb + reclaimable_gb - _LOAD_HEADROOM_GB,
            )
        if offload is not None:
            # A mixture of experts loads with some experts in system RAM (FU-550): slower, but it fits.
            needed_gb, host_gb, verdict = offload["gpuGb"], offload["ramGb"], "tight"
            result["moeOffload"] = offload
        # The prompt cache is judged with the RAM, beside the embeddings (``hostGb`` stays what the model keeps there).
        prompt_gb = prompt_cache_gb(free_gb + reclaimable_gb, host_gb)
        result.update(
            memoryKind="gpu", freeGpuGb=round(free_gpu_gb, 1), reclaimableGpuGb=round(reclaimable_gpu_gb, 1),
            hostGb=round(host_gb, 1), promptCacheGb=round(prompt_gb, 1),
        )
        if verdict == "may_not_fit":
            usable = _usable_card_text(available_gb, reclaimable_gpu_gb, gpu_budget_gb)
            fit_moves = (
                auto_cpu_layers(layout, cache_gb * 1024 ** 3, gpu_budget_gb, turbo=turbo)
                if moe_cpu_layers is not None and is_moe(layout) and fit_enabled else None
            )
            if fit_moves and fit_moves > (moe_cpu_layers or 0):
                # A picked expert count the card cannot hold: llama.cpp's --fit moves more experts at load.
                parts = split(layout, cache_gb * 1024 ** 3, fit_moves, turbo=turbo)
                result["moeOffload"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in parts.items()}
                result["fitMovesExperts"] = fit_moves
                result["message"] = _expert_spill_message(
                    needed_gb=needed_gb, usable=usable, context_tokens=context_tokens, picked=moe_cpu_layers or 0,
                    moved=fit_moves, blocks=parts["blocks"], draft_gb=layout.draft_bytes / 1024 ** 3,
                )
            elif moe_cpu_layers is not None and is_moe(layout) and not fit_enabled:
                result["message"] = (
                    f"This model needs about {needed_gb:.1f} GB of GPU memory (weights, the cache at "
                    f"{context_tokens:,} tokens and compute buffers). {usable} Fit in memory is off and the expert "
                    "layers are set by hand, so llama.cpp tries to put all of that on the card and the load may "
                    "fail. Turn Fit in memory on, set Experts in system RAM to Automatic, or lower the context."
                )
            else:
                result["message"] = (
                    f"This model needs about {needed_gb:.1f} GB of GPU memory (weights plus the cache at "
                    f"{context_tokens:,} tokens). {usable} It still loads, with some layers kept in system memory "
                    "and run on the CPU, but replies come several times slower. Lower the context, pick a smaller "
                    "quantisation, or close other programs that use the GPU."
                )
        elif host_gb + prompt_gb > max(0.0, free_gb + reclaimable_gb - _LOAD_HEADROOM_GB):
            verdict = "may_not_fit"
            result["message"] = (
                f"This model keeps about {host_gb:.1f} GB of {'embeddings and experts' if chosen else 'embeddings'} in system memory, but only about "
                f"{free_gb:.1f} GB is free. Close other apps, then try again."
            )
    else:
        needed_gb = weights_gb * (1 + _LOAD_OVERHEAD) + cache_gb
        available_gb = free_gb + reclaimable_gb
        prompt_gb = prompt_cache_gb(available_gb, needed_gb)
        needed_gb += prompt_gb
        result["promptCacheGb"] = round(prompt_gb, 1)
        verdict = verdict_for(needed_gb, available_gb)
        if verdict == "may_not_fit":
            result["message"] = (
                f"This model needs about {needed_gb:.1f} GB (weights plus the cache at "
                f"{context_tokens:,} tokens{' and the prompt cache' if prompt_gb else ''}), but about {available_gb:.1f} GB can be made free "
                "right now. It may load into swap and run very slowly, or fail. Lower the "
                "context, pick a smaller quantisation, or close other apps."
            )
    result.update(verdict=verdict, neededGb=round(needed_gb, 1), availableGb=round(available_gb, 1))
    return result


def _usable_card_text(available_gb: float, reclaimable_gpu_gb: float, budget_gb: float) -> str:
    """The card memory a load can use, said plainly: free now (with what a loaded chat model gives back), less the
    margin llama.cpp's --fit keeps spare."""
    from backend_service.helpers.moe_offload import GPU_MARGIN_GB

    held = (
        f", counting {reclaimable_gpu_gb:.1f} GB a loaded chat model gives back" if reclaimable_gpu_gb >= 0.05 else ""
    )
    return (
        f"The card has {available_gb:.1f} GB free now{held}; llama.cpp keeps {GPU_MARGIN_GB:.1f} GB of that spare, "
        f"so {budget_gb:.1f} GB is usable."
    )


# Expert layers in system RAM from which the message (and the launch dialog's speed note) calls replies somewhat
# and then noticeably slower: a tenth and a quarter of the layers (src/components/performancePreviewNotes.ts).
_EXPERT_NOTE_SHARE = 0.1
_EXPERT_WARN_SHARE = 0.25


def _expert_spill_message(
    *, needed_gb: float, usable: str, context_tokens: int, picked: int, moved: int, blocks: int, draft_gb: float,
) -> str:
    """What happens when the picked expert count leaves more on the card than it can hold and Fit in memory is on:
    llama.cpp moves about ``moved`` of ``blocks`` layers' experts to system RAM, at a cost measured on Qwen4-35B-A3B
    on an RTX 4090 (2 of 40 layers: 175 tok/s against 176 to 181 with none; 20 of 40: about half the speed)."""
    setting = '"None, all on the GPU"' if picked == 0 else f"{picked} layers"
    share = moved / blocks if blocks else 1.0
    if share < _EXPERT_NOTE_SHARE:
        cost = "At that count replies are only a few percent slower (2 of 40 layers measured 175 tok/s against 176 to 181 with none)."
    elif share < _EXPERT_WARN_SHARE:
        cost = "Replies will be somewhat slower."
    else:
        cost = "Replies will be noticeably slower (with half the layers moved, about half the speed)."
    remedies = ["lower the context", "pick a smaller cache type"]
    if draft_gb >= 0.05:
        remedies.insert(0, f"turn off speculative decoding (its drafter takes about {draft_gb:.1f} GB)")
    drafter = ", the speculative drafter" if draft_gb >= 0.05 else ""
    return (
        f"With every expert on the GPU this model needs about {needed_gb:.1f} GB of card memory (weights, the cache "
        f"at {context_tokens:,} tokens{drafter} and compute buffers). {usable} Experts in system RAM is set to "
        f"{setting}, but with Fit in memory on llama.cpp will move the experts of about {moved} of {blocks} layers "
        f"to system RAM when it loads. {cost} To keep them all on the GPU, {', '.join(remedies[:-1])} or {remedies[-1]}."
    )


def _moe_offload_verdict(
    layout: Any, cache_gb: float, turbo: bool, *, gpu_budget_gb: float, ram_budget_gb: float,
) -> dict[str, Any] | None:
    """The expert offload a mixture-of-experts GGUF needs to fit ``gpu_budget_gb``, when system RAM can hold the
    moved experts; None otherwise (a dense model, or too little RAM)."""
    from backend_service.helpers.moe_offload import auto_cpu_layers, split

    layers = auto_cpu_layers(layout, cache_gb * 1024 ** 3, gpu_budget_gb, turbo=turbo) if layout is not None else None
    if not layers:
        return None
    parts = split(layout, cache_gb * 1024 ** 3, layers, turbo=turbo)
    if parts["ramGb"] > ram_budget_gb:
        return None
    return {key: (round(value, 1) if isinstance(value, float) else value) for key, value in parts.items()}
