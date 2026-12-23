"""Optional adapter for TurboQuant (manjunathshiva/turboquant-mlx).

TurboQuant provides PolarQuant KV cache compression with fused Metal
kernels for MLX on Apple Silicon, and cache-type flags for llama.cpp.

Role: a memory saver, not a speed option. It stores the KV cache in 1-4
bits so long contexts fit in less RAM, and decode is slower than the
native cache (see FU-066 in CLAUDE.md for measurements). On MLX it also
bypasses prompt-cache reuse and is locked out while speculative decoding
is active, so pick it for a context that will not otherwise fit.

Install: ``./.venv/bin/python3 -m pip install turboquant-mlx-full``
(the package ships on PyPI as ``turboquant-mlx-full`` but imports as
``turboquant_mlx``; upstream is ``manjunathshiva/turboquant-mlx``).
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

from cache_compression import CacheStrategy


_REQUIRED_HOOKS = ("make_adaptive_cache", "apply_patch")


def _turboquant_mlx_source_blobs() -> list[str]:
    spec = importlib.util.find_spec("turboquant_mlx")
    if spec is None or spec.origin is None:
        return []

    origin = Path(spec.origin)
    package_dir = origin.parent
    candidates: list[Path] = []
    if origin.exists():
        candidates.append(origin)
    if package_dir.exists():
        candidates.extend(sorted(path for path in package_dir.rglob("*.py") if path != origin))

    sources: list[str] = []
    for path in candidates:
        try:
            sources.append(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    return sources


def _has_required_turboquant_mlx_hooks() -> bool:
    sources = _turboquant_mlx_source_blobs()
    if not sources:
        return False
    return all(any(hook in source for source in sources) for hook in _REQUIRED_HOOKS)


def _has_full_turboquant_mlx_package() -> bool:
    if not _has_required_turboquant_mlx_hooks():
        return False
    try:
        module = importlib.import_module("turboquant_mlx")
    except ImportError:
        return False
    checker = getattr(module, "_has_full_turboquant", None)
    if not callable(checker):
        return False
    try:
        return bool(checker())
    except Exception:
        return False


def _has_turbo_llama_binary() -> bool:
    """True when the TurboQuant fork of llama-server is installed (the GGUF lane needs nothing from MLX)."""
    try:
        from backend_service.inference.binaries import _resolve_llama_server_turbo

        return bool(_resolve_llama_server_turbo())
    except Exception:  # noqa: BLE001 - an unreadable install is "not available", never a crash of the listing
        return False


def _load_turboquant_mlx_hooks() -> tuple[Any | None, Any | None]:
    if not _has_required_turboquant_mlx_hooks():
        return None, None
    try:
        module = importlib.import_module("turboquant_mlx")
    except ImportError:
        return None, None
    return getattr(module, "make_adaptive_cache", None), getattr(module, "apply_patch", None)


# Below this many parameters TurboQuant keeps the K cache at q8_0 (D0286).
SMALL_MODEL_PARAMS = 2_000_000_000
# The file-size stand-in when the parameter count cannot be read: 2B weights at about 4.8 bits (Q4_K_M).
SMALL_MODEL_FILE_BYTES = 1_200_000_000


def is_small_model(param_count: int | None, file_bytes: int | None) -> bool:
    """A model under about 2B parameters: by its parameter count, else by its file size, else not."""
    if param_count:
        return param_count < SMALL_MODEL_PARAMS
    if file_bytes:
        return file_bytes < SMALL_MODEL_FILE_BYTES
    return False


class TurboQuantStrategy(CacheStrategy):

    @property
    def strategy_id(self) -> str:
        return "turboquant"

    @property
    def name(self) -> str:
        return "TurboQuant"

    def is_available(self) -> bool:
        # Two lanes. On a Mac the in-tree adapter provides ChaosEngineAI's stable hooks and turboquant-mlx-full the
        # actual TurboQuantKVCache: "Ready" needs both visible to the backend runtime. A GGUF model on any computer
        # only needs the llama-server-turbo fork, so on Windows and Linux (no MLX at all) the strategy was
        # "unavailable" everywhere although its binary was installed (RTX 4090 run).
        return _has_full_turboquant_mlx_package() or _has_turbo_llama_binary()

    def availability_badge(self) -> str:
        return "Ready" if self.is_available() else "Experimental"

    def availability_tone(self) -> str:
        return "ready" if self.is_available() else "warning"

    def availability_reason(self) -> str | None:
        if self.is_available():
            return None
        if sys.platform != "darwin":
            return (
                "TurboQuant needs the llama-server-turbo build, which is not installed. "
                "Install it on the TurboQuant card in a GGUF model's launch settings (or place it in ~/.chaosengine/bin), then retry."
            )
        if not _has_required_turboquant_mlx_hooks():
            return (
                "ChaosEngineAI's TurboQuant MLX adapter is not available in "
                "this runtime. Rebuild or update the app, then retry."
            )
        return (
            "TurboQuant's MLX package (turboquant-mlx-full) is not installed. "
            "Install it with Install now on the TurboQuant card under Cache "
            "strategy, then restart the app."
        )

    def supported_bit_range(self) -> tuple[int, int] | None:
        return (1, 4)

    def default_bits(self) -> int | None:
        return 3

    def supports_fp16_layers(self) -> bool:
        return True

    def required_llama_binary(self) -> str:
        return "turbo"

    # ------------------------------------------------------------------
    # Engine integration
    # ------------------------------------------------------------------

    def make_mlx_cache(self, num_layers, bits, fp16_layers, fused, model) -> Any | None:
        """Create adaptive TurboQuant cache for mlx-lm."""
        make_adaptive_cache, apply_patch = _load_turboquant_mlx_hooks()
        if make_adaptive_cache is None or apply_patch is None:
            raise NotImplementedError(
                "turboquant-mlx is not installed, or the installed package does not "
                "expose ChaosEngineAI's required MLX adapter hooks yet."
            )
        apply_patch()
        return make_adaptive_cache(
            num_layers,
            bits=bits,
            fp16_layers=fp16_layers,
            fused=fused,
            model=model,
        )

    def llama_cpp_cache_flags(self, bits: int) -> list[str]:
        """Cache-type flags for the TurboQuant llama.cpp fork."""
        clamped = max(2, min(4, bits))
        return ["--cache-type-k", f"turbo{clamped}", "--cache-type-v", f"turbo{clamped}"]

    def llama_cpp_cache_flags_for_model(
        self, bits: int, *, param_count: int | None = None, file_bytes: int | None = None,
    ) -> list[str]:
        """TurboQuant flags, with the K cache kept at q8_0 on a model under about 2B parameters (D0286).

        Quantising the keys broke Qwen3-0.6B on both turbo builds (turbo3 K gave garbage, turbo4 K rambled; K q8_0
        with V turbo3 answered at 163 to 184 tok/s), while the values compress fine; a tiny model's cache is small
        anyway. The parameter count comes from the GGUF's tensor table; when it cannot be read the file size stands
        in, at the size a 2B model has at about 4.8 bits a weight (Q4_K_M), ``SMALL_MODEL_FILE_BYTES``."""
        flags = self.llama_cpp_cache_flags(bits)
        if is_small_model(param_count, file_bytes):
            flags[flags.index("--cache-type-k") + 1] = "q8_0"
        return flags

    def estimate_cache_bytes(self, num_layers, num_heads, hidden_size, context_tokens, bits, fp16_layers, num_kv_heads=None):
        kv_heads = num_kv_heads if num_kv_heads and num_kv_heads > 0 else num_heads
        kv_elements = 2 * num_layers * kv_heads * (hidden_size // max(num_heads, 1)) * context_tokens
        baseline = kv_elements * 2
        compressed_layers = max(0, num_layers - 2 * fp16_layers)
        fp16_layer_count = num_layers - compressed_layers
        elements_per_layer = kv_elements // max(num_layers, 1)
        optimised = (fp16_layer_count * elements_per_layer * 2) + (compressed_layers * elements_per_layer * bits / 8)
        return baseline, int(optimised)

    def label(self, bits: int, fp16_layers: int) -> str:
        return f"TurboQ {bits}-bit {fp16_layers}+{fp16_layers}"
