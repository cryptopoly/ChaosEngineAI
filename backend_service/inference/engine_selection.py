"""Chooses the engine that loads a model, from what was asked for, the model and what this computer can run, or says why
none can; and the engine that steps in when the chosen one does not start.

``RuntimeController`` has a method for each of these. It holds what the last check of the engines found.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from backend_service.helpers.addon_python import python_gone_reason
from backend_service.helpers.text_gguf import shared_table_for
from backend_service.inference._mtp import has_mtp_heads_strict, is_mtplx_only
from backend_service.inference._tensorfold import TensorFoldMatch, match_model
from backend_service.inference._utils import _looks_like_gguf
from backend_service.inference.base import BaseInferenceEngine
from backend_service.inference.binaries import llama_install_hint
from backend_service.inference.capabilities import _MTPLX_VENV, _TENSORFOLD_VENV
from backend_service.inference.llama_cpp_engine import LlamaCppEngine
from backend_service.inference.mlx_engine import MLXWorkerEngine
from backend_service.inference.mtplx_engine import MtplxEngine
from backend_service.inference.simple_engines import RemoteOpenAIEngine
from backend_service.inference.splash_engine import SplashEngine
from backend_service.inference.tensorfold_engine import TensorFoldEngine
from backend_service.inference.tensorfold_native_engine import TensorFoldNativeEngine

if TYPE_CHECKING:
    from backend_service.inference.controller import RuntimeController


def _mlx_expected_on_this_host() -> bool:
    """True where the bundled runtime ships MLX (Apple Silicon)."""
    import platform
    import sys

    return sys.platform == "darwin" and platform.machine() == "arm64"


def _triattention_runs_in_process() -> bool:
    """Whether this Python holds TriAttention beside a vLLM its patches work on (0.18 or older)."""
    from cache_compression import registry

    strategy = registry.get("triattention")
    return bool(strategy is not None and strategy.has_vllm_backend())


def _raise_if_folder_has_no_weights(target: str | None) -> None:
    """Name what a local model folder holds when it has no weights any engine reads."""
    if not target:
        return
    from backend_service.helpers.weights_format import describe_contents, weights_format

    folder = Path(os.path.expanduser(target))
    try:
        if not folder.is_dir():
            return
    except OSError:
        return
    if weights_format(folder) is None:
        raise RuntimeError(
            f"No model weights found in {target} (found: {describe_contents(folder)}). "
            "A chat model needs .safetensors (MLX or Transformers) or .gguf weights. "
            "The download may be incomplete: re-download the model or pick another folder."
        )


def tensorfold_match(
    *,
    model_ref: str,
    canonical_repo: str | None,
    runtime_target: str | None,
    path: str | None,
) -> TensorFoldMatch | None:
    return match_model(
        canonical_repo=canonical_repo,
        model_ref=model_ref,
        runtime_target=runtime_target,
        path=path,
    )


def tensorfold_engine(controller: RuntimeController, match: TensorFoldMatch | None) -> BaseInferenceEngine | None:
    """The TensorFold engine that can serve ``match``, or ``None`` when none is installed.

    The 1.x native binary is preferred. The older Python install (0.6.6,
    Mac only) serves just the families the native binary does not
    (``family.native`` is False) while the installed binary does not list
    them, and only while it is still installed (D-77).
    """
    caps = controller.capabilities
    needs_python = match is not None and controller._tensorfold_prefers_python(match.family)
    if caps.tensorfoldNativeAvailable and not needs_python:
        return TensorFoldNativeEngine(caps)
    if caps.tensorfoldAvailable and (needs_python or not caps.tensorfoldNativeAvailable):
        return TensorFoldEngine(caps)
    return None


def tensorfold_prefers_python(controller: RuntimeController, family) -> bool:
    """The binary's own family list decides, once probed; ``native`` without a binary (FU-168)."""
    if family.native:
        return False
    from backend_service.inference import _tensorfold_native as native

    caps = controller.capabilities
    report = native.cached_capabilities(caps.tensorfoldNativePath) if caps.tensorfoldNativeAvailable else None
    return native.prefers_python(family, report)


def tensorfold_unavailable_message(
    controller: RuntimeController,
    model_ref: str,
    canonical_repo: str | None,
    runtime_target: str | None,
    path: str | None,
) -> str:
    match = controller._tensorfold_match(
        model_ref=model_ref, canonical_repo=canonical_repo, runtime_target=runtime_target, path=path
    )
    if match is not None and controller.capabilities.tensorfoldNativeAvailable and controller._tensorfold_prefers_python(match.family):
        return (
            f"{match.family.title} is not served by TensorFold 1.x. It needs the older Python "
            "TensorFold install (0.6.6), which is not installed."
        )
    return python_gone_reason("TensorFold", _TENSORFOLD_VENV) or (
        "TensorFold backend requested but not installed. "
        "Install it from the launch settings or the Setup tab."
    )


def select_tensorfold(
    controller: RuntimeController,
    *,
    hint: str,
    target: str | None,
    model_ref: str,
    canonical_repo: str | None,
    runtime_target: str | None,
    path: str | None,
    speculative_decoding: bool = False,
) -> BaseInferenceEngine | None:
    """The TensorFold engine when the request asks for it, or when the model needs it.

    An explicit ``tensorfold`` backend always gets the engine. Families
    no other engine we ship can load ("exclusive") always get it, and an
    uninstalled TensorFold becomes an install prompt instead of a stack
    trace. Checkpoints TensorFold is merely tested with ("tested", see
    ``TensorFoldMatch.tier``) get it when speculative decoding is asked
    for and it is installed — the same rule that picks MTPLX — and load
    on standard MLX otherwise, so the launch toggle is the A/B switch.
    """
    if hint == "tensorfold":
        if _looks_like_gguf(target):
            raise RuntimeError(
                "TensorFold serves MLX (safetensors) checkpoints, not GGUF files. "
                "Use the llama.cpp backend for this model."
            )
        engine = controller._tensorfold_engine(
            controller._tensorfold_match(
                model_ref=model_ref,
                canonical_repo=canonical_repo,
                runtime_target=runtime_target,
                path=path,
            )
        )
        if engine is None:
            raise RuntimeError(controller._tensorfold_unavailable_message(model_ref, canonical_repo, runtime_target, path))
        return engine
    if hint not in {"mlx", "auto"} or _looks_like_gguf(target):
        return None
    if (
        sys.platform != "darwin"
        and controller.capabilities.tensorfoldNativeAvailable
        and not controller.capabilities.tensorfoldAvailable
    ):
        # CUDA host: an MLX-format checkpoint in the native registry has no
        # other engine here (MLX is Apple-only), so it goes to TensorFold 1.x.
        from backend_service.inference._tensorfold_native import match_native_model

        if match_native_model(canonical_repo, model_ref, runtime_target):
            return TensorFoldNativeEngine(controller.capabilities)
    match = controller._tensorfold_match(
        model_ref=model_ref,
        canonical_repo=canonical_repo,
        runtime_target=runtime_target,
        path=path,
    )
    if match is None:
        return None
    if match.tier == "exclusive" or speculative_decoding:
        if sys.platform == "darwin":
            engine = controller._tensorfold_engine(match)
        else:
            engine = TensorFoldEngine(controller.capabilities) if controller.capabilities.tensorfoldAvailable else None
        if engine is not None:
            return engine
    if match.tier == "exclusive":
        if controller.capabilities.tensorfoldNativeAvailable and controller._tensorfold_prefers_python(match.family):
            # The binary is installed; what is missing is the older Python install.
            raise RuntimeError(controller._tensorfold_unavailable_message(model_ref, canonical_repo, runtime_target, path))
        needs = (
            f" It needs a Mac with at least {match.family.min_memory_gb} GB of memory."
            if match.family.min_memory_gb
            else ""
        )
        gone = python_gone_reason("TensorFold", _TENSORFOLD_VENV)
        if gone:
            raise RuntimeError(f"{match.family.title} runs only on TensorFold. {gone}{needs}")
        raise RuntimeError(
            f"{match.family.title} runs only on TensorFold, which is not installed. "
            f"Install it from the launch settings or the Setup tab, then load the model again.{needs}"
        )
    return None


def select_splash(
    controller: RuntimeController,
    *,
    hint: str,
    target: str | None,
    model_ref: str,
    canonical_repo: str | None,
    speculative_decoding: bool,
) -> BaseInferenceEngine | None:
    """Splash for a GGUF of a family it serves (D0219).

    An explicit ``splash`` backend always gets it (or a readable refusal).
    Otherwise it is opt-in by installing it: a GGUF load on the llama.cpp or
    auto backend with speculative decoding on goes to Splash when it is
    installed and serves the family, the rule that picks TensorFold for MLX.
    Unticking Splash in the launch settings keeps those loads on llama.cpp
    (D0223); the app sends ``llama.cpp`` for every GGUF, so the hint alone
    cannot say that.
    """
    from backend_service.inference import _splash

    family = _splash.match_family(canonical_repo, model_ref, target)
    if hint == "splash":
        if not controller.capabilities.splashAvailable:
            raise RuntimeError("Splash backend requested but not installed. Install it from the launch settings or the Setup tab.")
        if not _looks_like_gguf(target):
            raise RuntimeError("Splash in ChaosEngineAI serves GGUF files. Pick the GGUF download of this model.")
        if family is None:
            raise RuntimeError("Splash does not serve this model; it runs Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B, "
                               "Qwen3.5-122B (Ornith), Qwen3.8-Flash-Next, Flint and Inkling-2-Mini.")
        return SplashEngine(controller.capabilities)
    if (
        hint in {"auto", "gguf", "llama.cpp", "llama-cpp"}
        and speculative_decoding
        and controller.capabilities.splashAvailable
        and _splash.enabled()
        and family is not None
        and _looks_like_gguf(target)
        # Splash has no option for an n-gram table kept in a file of its own.
        and shared_table_for(_splash.gguf_file(target)) is None
    ):
        return SplashEngine(controller.capabilities)
    return None


def startup_fallback_label(
    controller: RuntimeController,
    engine: BaseInferenceEngine,
    *,
    model_ref: str,
    canonical_repo: str | None,
    runtime_target: str | None,
    path: str | None,
) -> str | None:
    """Which engine's startup failure should fall back to standard MLX, if any.

    MTPLX can (it is an accelerator over a model MLX also loads), except
    for the packs only MTPLX reads.
    TensorFold can except for exclusive families, which standard MLX
    cannot load at all — there the error must reach the user.
    """
    if isinstance(engine, MtplxEngine):
        if is_mtplx_only(canonical_repo, model_ref, runtime_target, path):
            return None
        return "MTPLX"
    if isinstance(engine, SplashEngine) and controller.capabilities.ggufAvailable:
        return "Splash"
    if isinstance(engine, TensorFoldEngine) and not isinstance(engine, SplashEngine):
        match = controller._tensorfold_match(
            model_ref=model_ref,
            canonical_repo=canonical_repo,
            runtime_target=runtime_target,
            path=path,
        )
        if match is not None and match.tier == "exclusive":
            return None
        if controller.capabilities.mlxUsable or (_mlx_expected_on_this_host() and controller._mlx_works_after_all()):
            return "TensorFold"
    return None


def select_engine(
    controller: RuntimeController,
    *,
    backend: str,
    runtime_target: str | None,
    path: str | None,
    model_ref: str = "",
    canonical_repo: str | None = None,
    speculative_decoding: bool = False,
    cache_strategy: str = "native",
) -> BaseInferenceEngine:
    hint = (backend or "auto").lower()
    target = runtime_target or path

    if hint in {"remote", "openai", "cloud"}:
        return RemoteOpenAIEngine(controller.capabilities)
    _raise_if_folder_has_no_weights(target)
    # Before TensorFold, whose family match also reads the model type: these packs are MTPLX's own format.
    if hint in {"mlx", "auto", "mtplx"} and is_mtplx_only(canonical_repo, model_ref, target):
        if not controller.capabilities.mtplxAvailable:
            raise RuntimeError(python_gone_reason("MTPLX", _MTPLX_VENV) or (
                "This model is packed for MTPLX 3 and no other engine loads it. It needs an Apple silicon Mac "
                "with MTPLX installed or updated from the launch settings."
            ))
        return MtplxEngine(controller.capabilities)
    tensorfold = controller._select_tensorfold(
        hint=hint,
        target=target,
        model_ref=model_ref,
        canonical_repo=canonical_repo,
        runtime_target=runtime_target,
        path=path,
        speculative_decoding=speculative_decoding,
    )
    if tensorfold is not None:
        return tensorfold
    splash = controller._select_splash(
        hint=hint, target=target, model_ref=model_ref, canonical_repo=canonical_repo,
        speculative_decoding=speculative_decoding,
    )
    if splash is not None:
        return splash
    if hint == "mlx":
        if controller.capabilities.mlxUsable or controller._mlx_works_after_all():
            # ``has_mtp_heads_strict`` peeks the on-disk safetensors
            # index for ``mtp_*`` tensor keys when a local path is
            # known (more reliable than the name-alias map; catches
            # new MTP repos we haven't enumerated AND rejects
            # name-collisions like FU-041 where a non-MTP variant
            # shared a canonical name with an MTP one).
            if (
                speculative_decoding
                and controller.capabilities.mtplxAvailable
                and has_mtp_heads_strict(canonical_repo or model_ref, path)
            ):
                return MtplxEngine(controller.capabilities)
            return MLXWorkerEngine(controller.capabilities)
        reason = controller.capabilities.mlxMessage or "MLX is not available in this environment"
        raise RuntimeError(
            f"MLX backend requested but unavailable: {reason}. "
            f"Use a GGUF model with llama.cpp instead, or check your Python environment."
        )
    if hint in {"gguf", "llama.cpp", "llama-cpp"}:
        if controller.capabilities.ggufAvailable:
            return LlamaCppEngine(controller.capabilities)
        raise RuntimeError(
            "This model requires llama-server (llama.cpp) which is not installed. "
            f"Install it: {llama_install_hint()}"
        )
    if hint == "vllm":
        # FU-056 Phase 8: prefer the WSL bridge on Windows hosts.
        # vLLM ships no native Windows wheels, so the in-process
        # ``VLLMEngine`` can't import vllm on Windows — the WSL
        # bridge engine spawns vLLM's OpenAI server inside the
        # managed venv at ``~/.chaosengine/vllm-venv`` and proxies
        # the HTTP surface.
        import sys
        if sys.platform == "win32" and controller.capabilities.wslVllmAvailable:
            from backend_service.inference.vllm_wsl_engine import VllmWslEngine
            return VllmWslEngine(controller.capabilities)
        # On Linux vLLM runs from its own environment, as a separate server. Two cases stay in this process: a
        # vLLM found in the backend's own Python when that environment is not installed, and TriAttention, whose
        # patches have to be applied to the vLLM they run beside.
        if controller.capabilities.vllmVenvAvailable and not (
            cache_strategy == "triattention" and _triattention_runs_in_process()
        ):
            from backend_service.inference.vllm_venv_engine import VllmVenvEngine
            return VllmVenvEngine(controller.capabilities)
        if controller.capabilities.vllmAvailable:
            from backend_service.vllm_engine import VLLMEngine
            return VLLMEngine(controller.capabilities)
        # Neither route works. Tailor the error to the platform —
        # Windows users get the WSL bridge hint, Linux users the
        # installer for vLLM's own environment.
        if sys.platform == "win32":
            raise RuntimeError(
                "vLLM backend requested but not installed. On Windows, "
                "install vLLM into WSL via Diagnostics → WSL2 vLLM bridge."
            )
        raise RuntimeError(
            "vLLM backend requested but not installed. "
            "Install it under Settings > Accelerators (Linux with an NVIDIA GPU)."
        )

    # Auto-detect: try to find a real backend
    if _looks_like_gguf(target):
        if controller.capabilities.ggufAvailable:
            return LlamaCppEngine(controller.capabilities)
        raise RuntimeError(
            "This is a GGUF model which requires llama-server. "
            f"Install it: {llama_install_hint()}"
        )
    if controller.capabilities.mlxUsable or (_mlx_expected_on_this_host() and controller._mlx_works_after_all()):
        return MLXWorkerEngine(controller.capabilities)
    if controller.capabilities.ggufAvailable:
        return LlamaCppEngine(controller.capabilities)
    raise RuntimeError(
        "No inference backend is available. "
        f"Install llama.cpp ({llama_install_hint()}) for GGUF models, "
        "or ensure MLX is working for safetensors models on Apple Silicon."
    )
