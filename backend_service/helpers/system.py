"""System monitoring: hardware snapshots, GPU, battery, memory, processes."""
from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from typing import Any

import psutil

from backend_service.helpers.addon_python import python_gone_reason
from backend_service.helpers.formatting import _bytes_to_gb
from backend_service.helpers.hardware_class import vulkan_graphics
from backend_service.helpers.system_hardware import (
    _apple_hardware_summary,
    _detect_gpu_utilization,
    _generic_hardware_summary,
    _get_battery_info,
    _get_compressed_memory_gb,
    _resolve_app_version,
    _runtime_label,
    _safe_run,
)
from backend_service.helpers.system_processes import (
    _describe_process,
    _get_top_memory_for_pid,
    _get_top_memory_map,
    _list_llm_processes,
    _parse_top_mem_value,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]




def _get_disk_usage_for_models(settings: dict[str, Any]) -> dict[str, float] | None:
    """Return disk usage of the first enabled model directory."""
    dirs = settings.get("modelDirectories") or []
    for entry in dirs:
        if not entry.get("enabled", True):
            continue
        raw_path = str(entry.get("path") or "").strip()
        if not raw_path:
            continue
        try:
            expanded = Path(os.path.expanduser(raw_path))
            if not expanded.exists():
                continue
            usage = psutil.disk_usage(str(expanded))
            return {
                "totalGb": _bytes_to_gb(usage.total),
                "usedGb": _bytes_to_gb(usage.used),
                "freeGb": _bytes_to_gb(usage.free),
                "path": str(expanded),
            }
        except (OSError, PermissionError):
            continue
    # Fall back to home directory
    try:
        usage = psutil.disk_usage(str(Path.home()))
        return {
            "totalGb": _bytes_to_gb(usage.total),
            "usedGb": _bytes_to_gb(usage.used),
            "freeGb": _bytes_to_gb(usage.free),
            "path": str(Path.home()),
        }
    except OSError:
        return None




def _gpu_unified_memory(gpu_vram_total_gb: Any) -> bool:
    """True when the NVIDIA GPU shares system memory (DGX Spark); never raises."""
    if not gpu_vram_total_gb:
        return False
    try:
        from backend_service.helpers.gpu import nvidia_shared_memory

        return nvidia_shared_memory()
    except Exception:  # noqa: BLE001
        return False


def _capabilities_payload(capabilities: Any | None = None) -> dict[str, Any]:
    if capabilities is None:
        from backend_service.inference import get_backend_capabilities
        return get_backend_capabilities().to_dict()
    to_dict = getattr(capabilities, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    return dict(capabilities)


def _build_system_snapshot(
    app_version: str,
    app_started_at: float,
    *,
    capabilities: Any | None = None,
) -> dict[str, Any]:
    native = _capabilities_payload(capabilities)
    memory = psutil.virtual_memory()
    try:
        swap = psutil.swap_memory()
        swap_used = swap.used
        swap_total = swap.total
    except OSError:
        swap_used = 0
        swap_total = 0
    from backend_service.helpers.memory_gate import (
        available_memory_gb as _available_memory_gb,
        pressure_percent_from_available,
    )

    total_memory_gb = _bytes_to_gb(memory.total)
    available_memory_gb = round(_available_memory_gb(memory.total, memory.available), 1)
    used_memory_gb = _bytes_to_gb(memory.used)
    swap_used_gb = _bytes_to_gb(swap_used)
    swap_total_gb = _bytes_to_gb(swap_total)
    spare_headroom_gb = round(max(0.0, available_memory_gb - 6.0), 1)
    hardware_summary = _apple_hardware_summary(total_memory_gb) or _generic_hardware_summary(total_memory_gb)

    compressed_memory_gb = _get_compressed_memory_gb()
    battery = _get_battery_info()

    # Discrete GPU VRAM (CUDA cards on Windows/Linux). Apple Silicon shares
    # unified memory with the CPU so this stays None there -- the chat /
    # video safety estimators already treat unified memory as a single pool.
    # The chat-side cache-fit warning needs this number because llama.cpp
    # places the KV cache on the GPU when ngl=999, so a 60 GB cache on a
    # 24 GB 4090 fails far worse than the system-RAM check would suggest.
    try:
        from backend_service.helpers.gpu import get_device_vram_total_gb
        gpu_vram_total_gb_raw = get_device_vram_total_gb()
    except Exception:
        gpu_vram_total_gb_raw = None
    if (
        platform.system() == "Darwin"
        and platform.machine() in ("arm64", "aarch64")
    ):
        # On Apple Silicon get_device_vram_total_gb returns the unified
        # memory total (== totalMemoryGb). Reporting it as a separate
        # "GPU VRAM" field would double-count and confuse the cache-fit
        # message ("60 GB > 24 GB VRAM" on a 64 GB Mac). Leave it None
        # so the consumer falls back to the unified totalMemoryGb.
        gpu_vram_total_gb: float | None = None
    else:
        gpu_vram_total_gb = gpu_vram_total_gb_raw


    # Memory pressure: the share of memory that is not available. Swap is not
    # counted; see ``helpers/memory_gate.py``. The memory gates use the same
    # figure, so the dashboard and a refusal never disagree.
    memory_pressure_percent = round(
        pressure_percent_from_available(total_memory_gb, available_memory_gb), 1,
    )

    def _get_cache_strategies():
        from cache_compression import registry
        strategies = registry.available()
        # The card says "CPU-only build" instead of Ready when the turbo binary cannot see the NVIDIA GPU.
        if _turbo_cpu_only(native.get("llamaServerTurboPath")):
            strategies = [
                {**entry, "turboCpuOnly": True} if entry.get("requiredLlamaBinary") == "turbo" else entry
                for entry in strategies
            ]
        return strategies

    def _get_mtplx_info():
        from backend_service.inference._mtp import MTP_MODEL_MAP, _MTP_ALIASES
        from backend_service.inference.capabilities import _MTPLX_VENV, _detect_mtplx, mtplx_outdated
        available, _ = _detect_mtplx()
        supported_models = list(MTP_MODEL_MAP.keys()) + list(_MTP_ALIASES.keys())
        # ``outdated``: a venv from before MTPLX 3.0.1 exists; the install button rebuilds it.
        return {"available": available, "outdated": mtplx_outdated(), "supportedModels": supported_models,
                "reason": python_gone_reason("MTPLX", _MTPLX_VENV)}

    def _get_splash_info() -> dict[str, Any]:
        """Splash (Mac only, D0219): installed or not, and the families it serves. File checks only."""
        try:
            from backend_service.routes.setup.splash import splash_status

            status = splash_status()
        except Exception:  # noqa: BLE001 - stats must never fail on an optional engine
            return {"available": False, "platformSupported": False, "version": None, "pinnedVersion": None, "families": []}
        return {
            "available": status["installed"],
            "platformSupported": status["platformSupported"],
            "version": status["version"],
            "pinnedVersion": status["pinnedVersion"],
            "families": status["families"],
        }

    def _get_tensorfold_info():
        from backend_service.inference._tensorfold import (
            exclusive_repos,
            min_memory_gb_by_repo,
            supported_repos,
            vision_repos,
        )
        from backend_service.inference.capabilities import (
            _TENSORFOLD_VENV,
            _detect_tensorfold,
            _detect_tensorfold_extras,
        )
        available, _python, version = _detect_tensorfold()
        from backend_service.inference import _tensorfold_native as native

        if native.uses_native_engine():
            # CUDA hosts: the TensorFold 1.x native binary and its own registry.
            from backend_service.inference.capabilities import _detect_tensorfold_native

            native_ok, _binary, native_version = _detect_tensorfold_native()
            return {
                "available": native_ok,
                "version": native_version,
                "extras": [],
                "supportedModels": [repo for model in native.NATIVE_MODELS for repo in model.repos[:1]],
                "exclusiveModels": [],
                "visionModels": [repo for model in native.NATIVE_MODELS if model.vision for repo in model.repos[:1]],
                "minMemoryGb": {},
                "engine": "native",
            }
        from backend_service.inference.capabilities import _detect_tensorfold_native
        from backend_service.inference._tensorfold import TENSORFOLD_FAMILIES

        native_ok, _binary, native_version = _detect_tensorfold_native()
        extras = list(_detect_tensorfold_extras()) if available else []
        if native_ok:
            # Mac: the 1.x binary serves the families marked native; the older
            # Python install (when still present) serves the rest. Image input
            # and grammar are inside the binary.
            extras = ["vision", "grammar"]
            # A row the binary does not serve is listed only while the older
            # Python install is there to serve it (D-77, FU-168).
            served_by = native.cached_capabilities(_binary) if not available else None
            skipped = {
                repo
                for family in TENSORFOLD_FAMILIES
                if not available and native.prefers_python(family, served_by)
                for repo in family.tested_repos
            }
        else:
            skipped = set()
        return {
            "available": available or native_ok,
            "version": native_version if native_ok else version,
            "extras": extras,
            "supportedModels": [repo for repo in supported_repos() if repo not in skipped],
            "exclusiveModels": [repo for repo in exclusive_repos() if repo not in skipped],
            "visionModels": vision_repos(),
            "minMemoryGb": min_memory_gb_by_repo(),
            "reason": None if native_ok else python_gone_reason("TensorFold", _TENSORFOLD_VENV),
        }

    def _get_dflash_info():
        try:
            from dflash import availability_info
            return availability_info()
        except (ImportError, AttributeError):
            local_integration = WORKSPACE_ROOT / "dflash" / "__init__.py"
            if local_integration.exists():
                try:
                    import importlib.util

                    spec = importlib.util.spec_from_file_location(
                        "_chaosengine_dflash_integration",
                        local_integration,
                    )
                    if spec and spec.loader:
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                        return module.availability_info()
                except Exception:
                    pass
            return {"available": False, "mlxAvailable": False, "vllmAvailable": False, "ddtreeAvailable": False, "supportedModels": []}

    return {
        "platform": platform.system(),
        "arch": platform.machine(),
        "hardwareSummary": hardware_summary,
        "backendLabel": _runtime_label(native),
        "appVersion": app_version,
        "availableCacheStrategies": _get_cache_strategies(),
        "dflash": _get_dflash_info(),
        "mtplx": _get_mtplx_info(),
        "tensorfold": _get_tensorfold_info(),
        "splash": _get_splash_info(),
        "vllmAvailable": native.get("vllmAvailable", False),
        "vllmVersion": native.get("vllmVersion"),
        "mlxAvailable": native["mlxAvailable"],
        "mlxLmAvailable": native["mlxLmAvailable"],
        "mlxUsable": native["mlxUsable"],
        "ggufAvailable": native["ggufAvailable"],
        "converterAvailable": native["converterAvailable"],
        "nativePython": native["pythonExecutable"],
        "llamaServerPath": native["llamaServerPath"],
        "llamaServerTurboPath": native.get("llamaServerTurboPath"),
        "llamaServerTurboCpuOnly": _turbo_cpu_only(native.get("llamaServerTurboPath")),
        "llamaCliPath": native["llamaCliPath"],
        "nativeRuntimeMessage": native["mlxMessage"],
        "totalMemoryGb": total_memory_gb,
        "gpuVramTotalGb": gpu_vram_total_gb,
        "gpuUnifiedMemory": _gpu_unified_memory(gpu_vram_total_gb),
        "vulkanGraphics": vulkan_graphics(gpu_vram_total_gb),
        "availableMemoryGb": available_memory_gb,
        "usedMemoryGb": used_memory_gb,
        "swapUsedGb": swap_used_gb,
        "swapTotalGb": swap_total_gb,
        "compressedMemoryGb": compressed_memory_gb,
        "memoryPressurePercent": memory_pressure_percent,
        "cpuUtilizationPercent": round(psutil.cpu_percent(interval=None), 1),
        "gpuUtilizationPercent": _detect_gpu_utilization(),
        "spareHeadroomGb": spare_headroom_gb,
        "battery": battery,
        "runningLlmProcesses": _list_llm_processes(),
        "uptimeMinutes": round((time.time() - app_started_at) / 60, 1),
    }


def _turbo_cpu_only(binary: str | None) -> bool:
    """llama-server-turbo was built without CUDA on a machine with an NVIDIA GPU (probed once per build)."""
    if not binary:
        return False
    from backend_service.helpers.gpu import nvidia_gpu_present
    from backend_service.helpers.turbo_devices import turbo_cpu_only

    return turbo_cpu_only(binary, nvidia_gpu=nvidia_gpu_present())


def _best_fit_recommendation(system_stats: dict[str, Any]) -> dict[str, Any]:
    memory_gb = system_stats["totalMemoryGb"]
    gpu_gb = system_stats.get("gpuVramTotalGb")
    if gpu_gb and not system_stats.get("gpuUnifiedMemory"):
        # A PC with its own graphics card runs the model in GPU memory, and the Models page judges fit by the
        # card. System RAM said "70B" on a 64 GB PC whose 24 GB card holds a 27B at 4-bit at most (FU-452).
        memory_gb = round(float(gpu_gb))
    is_macos_mlx = (
        system_stats["platform"] == "Darwin"
        and system_stats["arch"] == "arm64"
        and bool(system_stats.get("mlxUsable", False))
    )

    # The size class is only the fallback wording (and the activity feed's line); the Dashboard shows the
    # catalogue's best-fit row and that row's own headroom when one fits (helpers.chat_picks, FU-456). The
    # constant headroom per class (43 to 68 %) was not a measurement and is gone: ``None`` until a row is picked.
    cache_label = "Native f16"
    if memory_gb >= 48:
        model_size = "70B"
    elif memory_gb >= 36:
        model_size = "32B"
    elif memory_gb >= 24:
        model_size = "14B"
    else:
        model_size = "7B"
    headroom_percent = None

    if is_macos_mlx:
        # The weights fit at 4-bit; the cache label is the KV cache, not the weights, so it stays out of the title.
        title = f"Recommended target: {model_size} class at 4-bit"
        detail = (
            f"This forecast is relative to a recommended {model_size} class local target on "
            f"{system_stats['hardwareSummary']}, not a currently selected chat model."
        )
        # FU-042: structured i18n keys + payload for frontend translation.
        title_key = "recommendation.mlxTitle"
        detail_key = "recommendation.mlxDetail"
        payload = {
            "modelSize": model_size,
            "cacheLabel": cache_label,
            "hardware": system_stats["hardwareSummary"],
        }
    else:
        title = f"Recommended target: {model_size} GGUF"
        detail = (
            "Cross-platform mode will prefer llama.cpp GGUF for broad hardware support."
        )
        title_key = "recommendation.ggufTitle"
        detail_key = "recommendation.ggufDetail"
        payload = {"modelSize": model_size}

    return {
        "title": title,
        "detail": detail,
        "targetModel": model_size,
        "cacheLabel": cache_label,
        "headroomPercent": headroom_percent,
        "bestFit": None,
        "chatPicks": [],
        "titleKey": title_key,
        "detailKey": detail_key,
        "payload": payload,
    }
