"""How much memory chat models take: what a load will need, what is free, and what unloading a loaded one gives back.

Two pools: system memory, and a graphics card's own. ``RuntimeController`` has a method for each function that takes it;
it holds the engines and the warm pool, and decides what to unload.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend_service.inference.base import BaseInferenceEngine, LoadedModelInfo
from backend_service.inference.conversion import _path_size_bytes

if TYPE_CHECKING:
    from backend_service.inference.controller import RuntimeController


def _model_weights_bytes(path: str) -> int:
    """Bytes a model occupies when loaded, as opposed to bytes in its folder.

    A GGUF repo folder usually holds several quants (a 24B model's BF16, F16 and
    Q8_0 are 148 GB together) but one file loads, so count that file. Folders
    that also carry safetensors are sized whole: their loader reads those.
    """
    try:
        folder = Path(path)
        if folder.is_dir() and not any(folder.rglob("*.safetensors")):
            from backend_service.helpers.text_gguf import gguf_load_bytes  # noqa: PLC0415

            loaded = gguf_load_bytes(folder)
            if loaded:
                return loaded
    except OSError:
        pass
    return _path_size_bytes(path)


@lru_cache(maxsize=32)
def _cached_path_size_bytes(path: str) -> int:
    """Size of a loaded model's files. Cached: the runtime status (polled every
    few seconds) reports it, and a loaded model's files do not change."""
    return _model_weights_bytes(path)


def model_resident_bytes(info: LoadedModelInfo) -> int:
    """Best-effort estimate of RAM held by a loaded model.

    For local weights we use on-disk size as a proxy — mlx-lm mmaps the
    weights so RSS tracks file size closely; for llama.cpp / GGUF the
    whole file ends up resident once warm. For catalog/no-path entries
    we fall back to 0 (no useful estimate, treat as memory-free).
    """
    path = info.path or info.runtimeTarget
    return _cached_path_size_bytes(path) if path else 0


def target_resident_bytes(*, path: str | None, runtime_target: str | None) -> int:
    for candidate in (path, runtime_target):
        if not candidate:
            continue
        size = _model_weights_bytes(candidate)
        if size > 0:
            return size
    return 0


def engine_resident_bytes(engine: BaseInferenceEngine | None) -> int:
    """Memory the engine's server and its child processes hold, which unloading gives back (0 when no process
    can be read): per process the larger of the resident set and the macOS physical footprint.

    A GGUF mapped by llama.cpp on a Mac is resident (21.8 GB of a 33.6 GB file) and its footprint small; Splash's
    engine (a child of its server) keeps its weights in Metal buffers (24 GB footprint, 1.6 GB resident). Each
    matched what unloading freed; the file size credited 33.6 GB on top of the mapped pages the free figure
    already counts, so a 64 GB Mac showed 70 GB available (B-1).
    """
    if engine is None:
        return 0
    pid_getter = getattr(engine, "process_pid", None)
    pid = pid_getter() if callable(pid_getter) else None
    if not isinstance(pid, int):
        return 0
    try:
        import psutil

        from backend_service.helpers.memory_gate import child_pids, process_footprint_bytes

        processes = [pid, *child_pids(pid)]
    except Exception:
        return 0
    total = 0
    for each in processes:
        try:
            total += max(int(psutil.Process(each).memory_info().rss), process_footprint_bytes(each))
        except Exception:
            continue
    return total


def held_bytes(controller: RuntimeController, engine: BaseInferenceEngine | None, info: LoadedModelInfo) -> int:
    """What unloading this model gives back: its processes' measured memory, or its weights' size on disk for an
    engine with no process to read."""
    measured = controller._engine_resident_bytes(engine)
    return measured if measured > 0 else controller._model_resident_bytes(info)


def in_use_bytes() -> int | None:
    """Memory in use now (total less the macOS-corrected available figure); None when it can't be read. Loaded
    models are part of it, so no model can give back more than this."""
    try:
        import psutil

        from backend_service.helpers.memory_gate import available_memory_gb

        memory = psutil.virtual_memory()
        return max(0, int(memory.total - available_memory_gb(memory.total, memory.available) * 1024 ** 3))
    except Exception:
        return None


def at_most_in_use(controller: RuntimeController, total: int) -> int:
    in_use = controller._in_use_bytes()
    return total if in_use is None else min(total, in_use)


def memory_budget_bytes(controller: RuntimeController) -> int | None:
    """Free memory after OS headroom, in bytes; ``None`` when it can't be read.

    Models already loaded (active or warm) are part of used memory, so
    this is what a new load can still take without unloading anything.
    Uses the same macOS-corrected available figure as the memory gates.
    """
    try:
        import psutil

        from backend_service.helpers.memory_gate import available_memory_gb

        memory = psutil.virtual_memory()
        available = int(available_memory_gb(memory.total, memory.available) * 1024 ** 3)
    except Exception:
        return None
    return max(0, available - controller.WARM_POOL_MEMORY_HEADROOM_BYTES)


def reclaimable_model_bytes(controller: RuntimeController) -> int:
    """Memory held by the active and warm chat models that a new load can take back.

    Loading another model parks or unloads the active one and evicts warm
    ones as needed (see ``_make_room_keeping_active``), so for a load-time
    memory check their memory counts as available.
    """
    return controller._at_most_in_use(sum(controller._held_bytes(engine, info) for engine, info in controller._resident_pairs()))


def resident_pairs(controller: RuntimeController) -> list[tuple[Any, LoadedModelInfo]]:
    """The active model and the warm ones, each engine once (B0229: an engine is never counted twice)."""
    pairs = [(controller.engine, controller.loaded_model)] if controller.loaded_model is not None else []
    pairs += list(controller._warm_pool.values())
    seen: set[int] = set()
    unique = []
    for engine, info in pairs:
        if id(engine) not in seen:
            seen.add(id(engine))
            unique.append((engine, info))
    return unique


def reclaimable_ram_bytes(controller: RuntimeController) -> int:
    """System memory the active and warm chat models hold that a new chat load takes back. A llama.cpp server
    that measured its card memory (``card_bytes``) keeps its weights on the card, so only its resident set
    counts; the file size would credit the RAM with a model that lives in VRAM. Others count as in
    ``reclaimable_model_bytes``."""
    total = 0
    for engine, info in controller._resident_pairs():
        on_card = isinstance(getattr(engine, "card_bytes", 0), int) and getattr(engine, "card_bytes", 0) > 0
        total += controller._engine_resident_bytes(engine) if on_card else controller._held_bytes(engine, info)
    return controller._at_most_in_use(total)


def reclaimable_card_bytes(controller: RuntimeController) -> int:
    """Card memory held by the active and warm chat models that a new load can take back, as each llama.cpp
    server measured it at start (``card_bytes``); 0 for engines that do not record it."""
    engines = [controller.engine] if controller.loaded_model is not None else []
    engines += [engine for engine, _info in controller._warm_pool.values()]
    values = (getattr(engine, "card_bytes", 0) for engine in engines)
    return sum(value for value in values if isinstance(value, int) and value > 0)
