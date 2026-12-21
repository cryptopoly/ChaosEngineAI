"""Pluggable cache/compression strategy system for ChaosEngineAI.

Each strategy adapts a third-party KV-cache compression library (or the
built-in native path) behind a common interface so that both the MLX and
llama.cpp engines can use it without knowing the details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import importlib
from threading import RLock
from typing import Any


class CacheStrategy(ABC):
    """Base class every cache/compression backend must implement."""

    @property
    @abstractmethod
    def strategy_id(self) -> str:
        """Machine key, e.g. ``"native"``, ``"triattention"``."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable display name."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` when the backing library is importable."""

    def availability_badge(self) -> str:
        return "Ready" if self.is_available() else "Install"

    def availability_tone(self) -> str:
        return "ready" if self.is_available() else "install"

    def availability_reason(self) -> str | None:
        return None

    def supported_bit_range(self) -> tuple[int, int] | None:
        """Min/max quantisation bits, or ``None`` if the concept does not apply."""
        return None

    def default_bits(self) -> int | None:
        return None

    def supports_fp16_layers(self) -> bool:
        return False

    # ------------------------------------------------------------------
    # Engine integration
    # ------------------------------------------------------------------

    def make_mlx_cache(
        self,
        num_layers: int,
        bits: int,
        fp16_layers: int,
        fused: bool,
        model: Any,
    ) -> Any | None:
        """Return an mlx-lm compatible *prompt_cache* list, or ``None`` to use
        the model's default cache."""
        return None

    def llama_cpp_cache_flags(self, bits: int) -> list[str]:
        """Return CLI flags for llama-server's ``--cache-type-k``/``-v``."""
        return ["--cache-type-k", "f16", "--cache-type-v", "f16"]

    def llama_cpp_cache_flags_for_model(
        self, bits: int, *, param_count: int | None = None, file_bytes: int | None = None,
    ) -> list[str]:
        """``llama_cpp_cache_flags`` for one model, known by its parameter count or, when that cannot be read, its
        file size. Strategies that do not depend on the model's size give the same flags."""
        return self.llama_cpp_cache_flags(bits)

    # ------------------------------------------------------------------
    # Preview / estimation helpers
    # ------------------------------------------------------------------

    def estimate_cache_bytes(
        self,
        num_layers: int,
        num_heads: int,
        hidden_size: int,
        context_tokens: int,
        bits: int,
        fp16_layers: int,
        num_kv_heads: int | None = None,
    ) -> tuple[int, int]:
        """Return ``(baseline_bytes, optimised_bytes)``.

        *baseline_bytes* is the uncompressed FP16 cache size.
        *optimised_bytes* is the estimated size under this strategy.
        The default implementation returns equal values (no compression).

        ``num_kv_heads`` distinguishes Grouped Query Attention models
        where the KV cache uses fewer heads than Q projection. Defaults
        to ``num_heads`` (multi-head attention) for backward compat.
        """
        kv_heads = num_kv_heads if num_kv_heads and num_kv_heads > 0 else num_heads
        kv_elements = 2 * num_layers * kv_heads * (hidden_size // max(num_heads, 1)) * context_tokens
        baseline = kv_elements * 2  # FP16 = 2 bytes
        return baseline, baseline

    def required_llama_binary(self) -> str:
        """Return which llama-server binary variant this strategy needs.

        ``"standard"`` — upstream / Homebrew llama-server.
        ``"turbo"``    — johndpope/llama-cpp-turboquant fork (supports
                         iso/planar/turbo cache types in addition to all
                         standard types).

        The runtime uses this to pick the correct binary path.
        """
        return "standard"

    def applies_to(self) -> frozenset[str]:
        """Inference domains this strategy applies to.

        ``"text"``  — text LLM inference (MLX, llama.cpp, vLLM).
        ``"image"`` — diffusion image pipelines.
        ``"video"`` — diffusion video pipelines.

        Default is text, matching every existing KV-cache strategy. Diffusion
        strategies (e.g. TeaCache) override this so the UI surfaces them in
        the correct Studio.
        """
        return frozenset({"text"})

    def apply_vllm_patches(self) -> None:
        """Hook for strategies that monkeypatch vLLM (e.g. TriAttention).

        Called by ``VLLMEngine.load_model()`` before creating the LLM instance.
        Default is a no-op.
        """

    def label(self, bits: int, fp16_layers: int) -> str:
        """Short UI label, e.g. ``"Native f16"`` or ``"TriAttn 3-bit 4+4"``."""
        return self.name


# ======================================================================
# Legacy aliases
# ======================================================================

# FU-030 (2026-05-10): ``chaosengine`` and ``rotorquant`` strategy slots were
# dropped after upstream landscape review. ChaosEngine (1-commit upstream,
# eclipsed by NVIDIA's KVTC at ICLR 2026) and RotorQuant (shipped as a
# misleading alias for TurboQuant — same ``--cache-type-k turbo{N}`` flags +
# same Python module marker) added zero value over TurboQuant.
#
# Persisted user configs that still reference these ids are silently coerced
# to ``turboquant`` (their effective behaviour anyway). Old values flow
# through the public ``registry.get()`` and ``registry.resolve_legacy_id()``
# entry points so callers do not need to special-case them.
_LEGACY_STRATEGY_ALIASES: dict[str, str] = {
    "chaosengine": "turboquant",
    "rotorquant": "turboquant",
}


# ======================================================================
# Registry
# ======================================================================

class CacheStrategyRegistry:
    """Discovers and exposes all known cache strategies."""

    def __init__(self) -> None:
        self._strategies: dict[str, CacheStrategy] = {}
        self._discovered = False
        self._lock = RLock()

    def register(self, strategy: CacheStrategy) -> None:
        self._strategies[strategy.strategy_id] = strategy

    def resolve_legacy_id(self, strategy_id: str) -> str:
        """Return canonical id for a possibly-legacy strategy id.

        Pure string mapping — does not touch the registry, safe to call
        before discovery. Unknown ids pass through unchanged.
        """
        return _LEGACY_STRATEGY_ALIASES.get(strategy_id, strategy_id)

    def get(self, strategy_id: str) -> CacheStrategy | None:
        self._ensure_discovered()
        canonical = self.resolve_legacy_id(strategy_id)
        return self._strategies.get(canonical)

    def default(self) -> CacheStrategy:
        self._ensure_discovered()
        return self._strategies["native"]

    def strategies(self) -> list[CacheStrategy]:
        self._ensure_discovered()
        return list(self._strategies.values())

    def available(self) -> list[dict[str, Any]]:
        """Return a JSON-friendly list for the frontend."""
        self._ensure_discovered()
        out: list[dict[str, Any]] = []
        for s in self._strategies.values():
            out.append({
                "id": s.strategy_id,
                "name": s.name,
                "available": s.is_available(),
                "bitRange": list(s.supported_bit_range()) if s.supported_bit_range() else None,
                "defaultBits": s.default_bits(),
                "supportsFp16Layers": s.supports_fp16_layers(),
                "availabilityBadge": s.availability_badge(),
                "availabilityTone": s.availability_tone(),
                "availabilityReason": s.availability_reason(),
                "requiredLlamaBinary": s.required_llama_binary(),
                "appliesTo": sorted(s.applies_to()),
            })
        return out

    def _ensure_discovered(self) -> None:
        if self._discovered:
            return
        with self._lock:
            if not self._discovered:
                self.discover()

    def discover(self) -> list[CacheStrategy]:
        """Import all known adapter modules and return available strategies."""
        with self._lock:
            self._strategies = {}

            strategy_specs = [
            {
                "id": "native",
                "name": "Native f16",
                "module": "cache_compression.native",
                "class_name": "NativeStrategy",
                "bit_range": None,
                "default_bits": None,
                "supports_fp16_layers": False,
                "required_llama_binary": "standard",
            },
            {
                "id": "triattention",
                "name": "TriAttention",
                "module": "cache_compression.triattention",
                "class_name": "TriAttentionStrategy",
                "bit_range": (1, 4),
                "default_bits": 3,
                "supports_fp16_layers": True,
                "required_llama_binary": "standard",
            },
            {
                "id": "turboquant",
                "name": "TurboQuant",
                "module": "cache_compression.turboquant",
                "class_name": "TurboQuantStrategy",
                "bit_range": (1, 4),
                "default_bits": 3,
                "supports_fp16_layers": True,
                "required_llama_binary": "turbo",
            },
            {
                # Diffusion-pipeline cache — applies to image/video DiTs,
                # not text LLMs. The `bit_range`/`default_bits` fields are
                # N/A (TeaCache's knob is a rel-L1 threshold, not bits).
                # `required_llama_binary="standard"` is the neutral fallback;
                # TeaCache's llama.cpp hook raises NotImplementedError so
                # this metadata is only shape-filling for the _BrokenStrategy
                # path.
                "id": "teacache",
                "name": "TeaCache",
                "module": "cache_compression.teacache",
                "class_name": "TeaCacheStrategy",
                "bit_range": None,
                "default_bits": None,
                "supports_fp16_layers": False,
                "required_llama_binary": "standard",
            },
            {
                # FU-015: First Block Cache via diffusers 0.36+ generic
                # ``apply_first_block_cache`` hook. Same diffusion-cache
                # contract as TeaCache (image+video only, threshold-based)
                # but model-agnostic — covers Wan2.1/2.2 without a vendored
                # forward, which closes FU-007. Same metadata shape as
                # TeaCache; llama.cpp hook is N/A.
                "id": "fbcache",
                "name": "First Block Cache",
                "module": "cache_compression.firstblockcache",
                "class_name": "FirstBlockCacheStrategy",
                "bit_range": None,
                "default_bits": None,
                "supports_fp16_layers": False,
                "required_llama_binary": "standard",
            },
            {
                # Post-FU-026: TaylorSeer / MagCache / PAB / FasterCache
                # all ship in diffusers 0.38 core via
                # ``pipeline.transformer.enable_cache(<Config>)``. Same
                # diffusion-cache contract as TeaCache / FBCache — image
                # + video DiTs only, threshold-shaped slider repurposed as
                # the per-strategy primary knob (cache_interval for
                # TaylorSeer, skip_range for PAB / FasterCache). UNet
                # pipelines (SD1.5/SDXL) raise NotImplementedError into
                # a runtimeNote.
                "id": "taylorseer",
                "name": "TaylorSeer Cache",
                "module": "cache_compression.taylorseer",
                "class_name": "TaylorSeerCacheStrategy",
                "bit_range": None,
                "default_bits": None,
                "supports_fp16_layers": False,
                "required_llama_binary": "standard",
            },
            {
                "id": "magcache",
                "name": "MagCache",
                "module": "cache_compression.magcache",
                "class_name": "MagCacheStrategy",
                "bit_range": None,
                "default_bits": None,
                "supports_fp16_layers": False,
                "required_llama_binary": "standard",
            },
            {
                "id": "pab",
                "name": "Pyramid Attention Broadcast",
                "module": "cache_compression.pab",
                "class_name": "PyramidAttentionBroadcastStrategy",
                "bit_range": None,
                "default_bits": None,
                "supports_fp16_layers": False,
                "required_llama_binary": "standard",
            },
            {
                "id": "fastercache",
                "name": "FasterCache",
                "module": "cache_compression.fastercache",
                "class_name": "FasterCacheStrategy",
                "bit_range": None,
                "default_bits": None,
                "supports_fp16_layers": False,
                "required_llama_binary": "standard",
            },
            ]

            for spec in strategy_specs:
                try:
                    module = importlib.import_module(spec["module"])
                    cls = getattr(module, spec["class_name"])
                    instance = cls()
                except Exception as exc:
                    if spec["id"] == "native":
                        raise
                    instance = _BrokenStrategy(
                        strategy_id=str(spec["id"]),
                        name=str(spec["name"]),
                        bit_range=spec["bit_range"],
                        default_bits=spec["default_bits"],
                        supports_fp16_layers=bool(spec["supports_fp16_layers"]),
                        required_llama_binary=str(spec.get("required_llama_binary", "standard")),
                        reason=(
                            f"{spec['name']} could not be loaded in this runtime. "
                            f"ChaosEngineAI kept the card visible so the UI does not silently collapse to Native f16 only. "
                            f"Import error: {exc}"
                        ),
                    )
                self.register(instance)
            self._discovered = True
            return list(self._strategies.values())


class _BrokenStrategy(CacheStrategy):
    def __init__(
        self,
        *,
        strategy_id: str,
        name: str,
        bit_range: tuple[int, int] | None,
        default_bits: int | None,
        supports_fp16_layers: bool,
        reason: str,
        required_llama_binary: str = "standard",
    ) -> None:
        self._strategy_id = strategy_id
        self._name = name
        self._bit_range = bit_range
        self._default_bits = default_bits
        self._supports_fp16_layers = supports_fp16_layers
        self._reason = reason
        self._required_llama_binary = required_llama_binary

    @property
    def strategy_id(self) -> str:
        return self._strategy_id

    @property
    def name(self) -> str:
        return self._name

    def is_available(self) -> bool:
        return False

    def availability_badge(self) -> str:
        return "Unavailable"

    def availability_tone(self) -> str:
        return "warning"

    def availability_reason(self) -> str | None:
        return self._reason

    def supported_bit_range(self) -> tuple[int, int] | None:
        return self._bit_range

    def default_bits(self) -> int | None:
        return self._default_bits

    def supports_fp16_layers(self) -> bool:
        return self._supports_fp16_layers

    def required_llama_binary(self) -> str:
        return self._required_llama_binary


# Module-level singleton — import and use ``registry`` directly.
registry = CacheStrategyRegistry()


def reset_diffusion_cache(pipeline: Any) -> None:
    """Remove whatever diffusion cache an earlier run left on the loaded pipeline.

    A loaded pipeline is reused across requests (the variant key ignores the
    cache choice), so without this a cached run leaves its hooks behind for
    the next "off" run and a second ``enable_cache`` raises "already enabled".
    TeaCache patches the transformer class, so its flag is switched off too.
    """
    transformer = getattr(pipeline, "transformer", None)
    if transformer is None:
        return
    if getattr(transformer, "is_cache_enabled", False) and hasattr(transformer, "disable_cache"):
        try:
            transformer.disable_cache()
        except Exception:  # noqa: BLE001 - a stale hook must never block a generation
            pass
    if getattr(type(transformer), "enable_teacache", False):
        type(transformer).enable_teacache = False


# Caches that keep per-block tensors between steps (the First Block Cache keeps one residual).
_PER_BLOCK_STATE_STRATEGIES = frozenset({"taylorseer", "pab", "fastercache", "magcache"})


def _is_cpu_offloaded(pipeline: Any) -> bool:
    """True when diffusers moves this pipeline's weights between system memory and the card."""
    if getattr(pipeline, "_all_hooks", None):  # enable_model_cpu_offload
        return True
    return bool(getattr(pipeline, "_offload_gpu_id", None) is not None and getattr(pipeline, "_offload_device", None))


_MIN_HEADROOM_GB = 6.0


def _vram_headroom_gb() -> float | None:
    """Card memory this process has not needed so far (total minus its peak); None when unknown.

    Per-block caches add several GB on top of a run's peak (Wan 2.2 TI2V: +3.7 GB). Once that
    pushes past the card, Windows spills to system memory and a 60 s clip takes over eight
    minutes (LTX-2.3 4-bit, 24 GB: peak 22.3 GB). Reads the card, so it scales to any size.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        peak = torch.cuda.max_memory_reserved()
        if peak <= 0:
            return None
        return (torch.cuda.get_device_properties(0).total_memory - peak) / (1024 ** 3)
    except Exception:  # noqa: BLE001 - no torch / no card: nothing to measure
        return None


def apply_diffusion_cache_strategy(
    pipeline: Any,
    *,
    strategy_id: str | None,
    num_inference_steps: int,
    rel_l1_thresh: float | None,
    domain: str,
) -> str | None:
    """Apply a diffusion cache strategy (e.g. TeaCache) to a diffusers pipeline.

    Called by image_runtime / video_runtime after pipeline load, before the
    first denoise. Shared so both entry points agree on error handling.

    ``strategy_id`` — registry id (e.g. ``"teacache"``). ``None`` or empty
        skips silently.
    ``num_inference_steps`` — final step count (after any FLUX / Turbo clamp).
    ``rel_l1_thresh`` — optional threshold override; ``None`` uses strategy
        default.
    ``domain`` — ``"image"`` or ``"video"``; the strategy's ``applies_to()``
        must include this.

    Returns a short note describing what happened (for the runtime note on
    generated assets), or ``None`` when no strategy was applied. Never raises
    for expected failure modes (unsupported pipeline, strategy not available)
    — those produce a note and the caller falls back to the stock pipeline.
    Programming errors (wrong types) still surface.
    """
    reset_diffusion_cache(pipeline)
    if not strategy_id or strategy_id == "none":
        return None
    strategy = registry.get(strategy_id)
    if strategy is None:
        return f"Cache strategy '{strategy_id}' not found; using stock pipeline."
    if domain not in strategy.applies_to():
        return (
            f"{strategy.name} does not apply to {domain} pipelines "
            f"(domains: {sorted(strategy.applies_to())}); using stock pipeline."
        )
    if strategy.strategy_id in _PER_BLOCK_STATE_STRATEGIES and _is_cpu_offloaded(pipeline):
        headroom = _vram_headroom_gb()
        if headroom is not None and headroom < _MIN_HEADROOM_GB:
            return (
                f"{strategy.name} not applied: it keeps tensors for every block, and this pipeline "
                f"already swaps weights to system memory with only {headroom:.1f} GB of the card spare; "
                "past the card the run stalls (LTX-2.3 4-bit on 24 GB: over 8 minutes for a 60 s clip)."
            )
    hook = getattr(strategy, "apply_diffusers_hook", None)
    if hook is None:
        return (
            f"{strategy.name} has no diffusers hook; using stock pipeline."
        )
    try:
        hook(
            pipeline,
            num_inference_steps=num_inference_steps,
            rel_l1_thresh=rel_l1_thresh,
        )
    except NotImplementedError as exc:
        # Expected path when a pipeline's patch hasn't landed yet. Return
        # the message so the UI can show "TeaCache not applied: <reason>".
        return f"{strategy.name} not applied: {exc}"
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError) as exc:
        # The hook refused this transformer (diffusers: "Model class ... not
        # registered"). A cache is an extra: leave the pipeline stock and say so.
        reset_diffusion_cache(pipeline)
        return f"{strategy.name} not applied: {type(exc).__name__}: {exc}"
    return f"{strategy.name} applied (thresh={rel_l1_thresh or 'default'})."


def cache_is_active(note: str | None) -> bool:
    """True when ``apply_diffusion_cache_strategy`` reported that it attached a cache."""
    return bool(note) and " applied" in str(note) and "not applied" not in str(note)


def run_without_cache_on_failure(
    pipeline: Any, cache_note: str | None, run: Any, before_retry: Any = None,
) -> tuple[Any, str | None]:
    """Call ``run()``; when it fails with a cache attached, drop the cache and call it once more.

    Some cache hooks attach cleanly and then break inside the first forward pass
    (FasterCache on FLUX.2: ``tuple index out of range``). The user asked for a
    picture, not a cache, so the retry runs stock and the note says what happened.
    ``before_retry`` runs first (re-seed the generator the failed attempt used up, so
    the same seed still gives the same picture). Cancels pass straight through.
    """
    try:
        return run(), cache_note
    except Exception as exc:  # noqa: BLE001 - re-raised below when no cache was involved
        if type(exc).__name__ == "GenerationCancelled" or not cache_is_active(cache_note):
            raise
        reset_diffusion_cache(pipeline)
        if before_retry is not None:
            before_retry()
        note = f"Cache failed during the run ({type(exc).__name__}: {exc}); ran without it."
        return run(), note
