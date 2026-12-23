from __future__ import annotations

import subprocess

from backend_service.inference.base import (
    BackendCapabilities,
    BaseInferenceEngine,
    GenerationResult,
    LoadedModelInfo,
    RepeatedLineGuard,
    StreamChunk,
)
from backend_service.inference._utils import (
    _find_open_port,
    _is_local_target,
    _looks_like_gguf,
    _resolve_gguf_path,
)
from backend_service.inference.capabilities import (
    get_backend_capabilities,
)
from backend_service.inference.llama_cpp_engine import (
    LlamaCppEngine,
    _CACHE_TYPE_CACHE,
    _STANDARD_CACHE_TYPES,
    _apply_llama_chat_template_fixes,
    _apply_sampler_kwargs,
    _friendly_llama_error,
    _gguf_startup_fallback_note,
    _llama_server_cache_types,
    _resolve_mmproj_path,
)
from backend_service.inference.mlx_engine import MLXWorkerEngine


# Phase 1b-8: RuntimeController moved to backend_service.inference.controller.
# Re-exported here so existing call sites (state, routes, tests) keep working.
from backend_service.inference.controller import RuntimeController  # noqa: E402,F401
