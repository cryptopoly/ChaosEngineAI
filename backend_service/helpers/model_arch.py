"""Real attention layout of a local model, for sizing its KV cache.

The chat memory estimate used to guess layers and heads from the parameter
count alone, which was 3-15x off for current models: grouped-query heads,
sliding-window layers, hybrid linear-attention layers and compressed (MLA)
caches all shrink the cache, and a mixture-of-experts model's total
parameter count says nothing about its attention. This module reads the
numbers that decide the cache from ``config.json`` (Hugging Face / MLX
folders) or the GGUF header (llama.cpp files).

Only what grows with context is counted: full-attention layers keep every
token, sliding-window layers keep at most the window, and recurrent /
linear-attention / Mamba layers keep a fixed-size state that is ignored.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class KvArchitecture:
    num_layers: int
    full_layers: int
    sliding_layers: int
    sliding_window: int
    kv_heads: int
    key_dim: int
    value_dim: int
    # Compressed-attention (MLA) models cache one latent vector per token and
    # layer instead of per-head keys and values; this is its width.
    latent_dim: int = 0
    source: str = "config"
    # Share of the weights read for each generated token: 1.0 for a dense
    # model, the active-parameter share for a mixture of experts.
    active_fraction: float = 1.0
    # Sliding-window layers with narrower heads than the global ones (Gemma 4 / Nemotron 3.5 Bolt: 512 global,
    # 256 sliding); 0 means the same as ``key_dim`` / ``value_dim``.
    sliding_key_dim: int = 0
    sliding_value_dim: int = 0
    # Sliding-window layers with a different KV head count from the global ones (Gemma 4: 8 sliding and 1 global
    # on the 12B, 16 and 4 on the 31B); 0 means the same as ``kv_heads``. Counting the sliding layers' heads on the
    # global layers made the 12B's 32K cache 4.3 GB where llama.cpp held 1.0 GB on an RTX 4090.
    sliding_kv_heads: int = 0
    # Elements per token a full-attention layer's sparse-attention indexer caches beside its keys and values
    # (Qwen4's ``attention.indexer``); 0 without one.
    indexer_dim: int = 0

    def bytes_per_token_per_layer(self, bytes_per_element: int = 2) -> int:
        if self.latent_dim:
            return self.latent_dim * bytes_per_element
        return self.kv_heads * (self.key_dim + self.value_dim) * bytes_per_element

    def _sliding_bytes_per_token_per_layer(self, bytes_per_element: int) -> int:
        if self.latent_dim or not (self.sliding_key_dim or self.sliding_value_dim or self.sliding_kv_heads):
            return self.bytes_per_token_per_layer(bytes_per_element)
        key = self.sliding_key_dim or self.key_dim
        value = self.sliding_value_dim or self.value_dim
        return (self.sliding_kv_heads or self.kv_heads) * (key + value) * bytes_per_element

    def cache_bytes(self, context_tokens: int, bytes_per_element: int = 2) -> int:
        per_layer = self.bytes_per_token_per_layer(bytes_per_element)
        sliding_per_layer = self._sliding_bytes_per_token_per_layer(bytes_per_element)
        sliding_tokens = min(context_tokens, _sliding_cells(self.sliding_window)) if self.sliding_window else context_tokens
        indexer = self.indexer_dim * bytes_per_element * self.full_layers * context_tokens
        return per_layer * self.full_layers * context_tokens + sliding_per_layer * self.sliding_layers * sliding_tokens + indexer


# llama.cpp sizes a sliding layer's cache to the window plus one micro-batch (512 tokens by default; the app passes no
# ``--ubatch-size``), padded to 256 tokens. Measured on b12969, Gemma 4 12B at 8K: 0.59 GiB of cache against 0.44
# for the window alone, and 1.80 against 1.41 on the 31B.
_SLIDING_UBATCH = 512


def _sliding_cells(window: int) -> int:
    return -(-(window + _SLIDING_UBATCH) // 256) * 256


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


# ---------------------------------------------------------------------------
# config.json
# ---------------------------------------------------------------------------

_FULL_TYPES = {"full_attention", "attention", "global_attention", "full"}
_SLIDING_TYPES = {"sliding_attention", "local_attention", "sliding_window_attention", "chunked_attention"}


def _layer_counts_from_config(cfg: dict[str, Any], num_layers: int) -> tuple[int, int] | None:
    """(full, sliding) attention layer counts, or None if the config is silent."""
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        full = sum(1 for t in layer_types if t in _FULL_TYPES)
        sliding = sum(1 for t in layer_types if t in _SLIDING_TYPES)
        return full, sliding
    pattern = cfg.get("hybrid_override_pattern")  # Nemotron-H: "*" marks attention
    if isinstance(pattern, str) and len(pattern) == num_layers:
        return pattern.count("*"), 0
    interval = _int(cfg.get("full_attention_interval"))  # Qwen3.5 / 3.6 / 3.8, Qwen3-Next
    if interval and interval > 0:
        return num_layers // interval, 0
    swa_pattern = _int(cfg.get("sliding_window_pattern"))  # Gemma 3: every Nth layer is global
    if swa_pattern and swa_pattern > 1 and _int(cfg.get("sliding_window")):
        full = num_layers // swa_pattern
        return full, num_layers - full
    return None


def _moe_active_fraction(
    *,
    hidden: int | None,
    layers: int,
    attn_params_per_layer: int,
    experts: int | None,
    experts_used: int | None,
    expert_ffn: int | None,
    shared_ffn: int,
    dense_ffn: int,
    dense_ffn_layers: int,
    vocab: int | None,
    tied: bool,
) -> float:
    """Active / total parameters of a mixture-of-experts stack (1.0 if dense).

    Counts the matmul weights that decide memory traffic: attention, routed
    and shared experts, any dense MLP, and the output head. Embedding lookups
    read one row per token, so the input embedding counts towards the total
    only.
    """
    if not hidden or not experts or not experts_used or not expert_ffn or experts_used >= experts:
        return 1.0
    per_expert = 3 * hidden * expert_ffn
    shared = 3 * hidden * shared_ffn
    dense = 3 * hidden * dense_ffn
    head = hidden * (vocab or 0)
    common = layers * attn_params_per_layer + layers * shared + dense_ffn_layers * dense + head
    total = common + layers * experts * per_expert + (0 if tied else head)
    active = common + layers * experts_used * per_expert
    return max(0.01, min(1.0, active / total)) if total else 1.0


def architecture_from_config(config: dict[str, Any]) -> KvArchitecture | None:
    cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    model_type = str(cfg.get("model_type") or config.get("model_type") or "")
    num_layers = _int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers"))
    if not num_layers or num_layers <= 0:
        return None
    if model_type in {"mamba", "mamba2", "falcon_mamba", "rwkv"}:
        return KvArchitecture(num_layers, 0, 0, 0, 0, 0, 0, source="config")

    heads = _int(cfg.get("num_attention_heads") or cfg.get("n_head"))
    hidden = _int(cfg.get("hidden_size") or cfg.get("n_embd"))
    kv_heads = _int(cfg.get("num_key_value_heads")) or heads
    head_dim = _int(cfg.get("head_dim")) or (hidden // heads if hidden and heads else None)
    kv_lora_rank = _int(cfg.get("kv_lora_rank"))
    rope_dim = _int(cfg.get("qk_rope_head_dim"))

    counts = _layer_counts_from_config(cfg, num_layers)
    full, sliding = counts if counts else (num_layers, 0)
    # Gemma 3n / Gemma 4: the last N layers share an earlier layer's cache (see the GGUF reader below).
    shared_kv = min(_int(cfg.get("num_kv_shared_layers")) or 0, num_layers - 1)
    layer_types = cfg.get("layer_types")
    if shared_kv and isinstance(layer_types, list) and len(layer_types) == num_layers:
        own = layer_types[: num_layers - shared_kv]
        full = sum(1 for t in own if t in _FULL_TYPES)
        sliding = sum(1 for t in own if t in _SLIDING_TYPES)
    window = (_int(cfg.get("sliding_window")) or 0) if sliding else 0
    if sliding and not window:
        full, sliding = full + sliding, 0

    experts = _int(cfg.get("num_experts") or cfg.get("num_local_experts") or cfg.get("n_routed_experts"))
    experts_used = _int(cfg.get("num_experts_per_tok") or cfg.get("top_k_experts") or cfg.get("moe_topk"))
    expert_ffn = _int(cfg.get("moe_intermediate_size") or cfg.get("expert_intermediate_size"))
    shared_ffn = _int(cfg.get("shared_expert_intermediate_size")) or (
        (_int(cfg.get("n_shared_experts")) or 0) * (expert_ffn or 0)
    )
    dense_layers = _int(cfg.get("first_k_dense_replace")) or 0
    if cfg.get("enable_moe_block") and _int(cfg.get("intermediate_size")):
        dense_layers = num_layers  # Gemma 4: a dense MLP beside the experts in every layer
    q_dim = (heads or 0) * (head_dim or 0)
    kv_dim = (kv_heads or 0) * (head_dim or 0)
    active_fraction = _moe_active_fraction(
        hidden=hidden,
        layers=num_layers,
        attn_params_per_layer=(hidden or 0) * (2 * q_dim + 2 * kv_dim),
        experts=experts,
        experts_used=experts_used,
        expert_ffn=expert_ffn,
        shared_ffn=shared_ffn or 0,
        dense_ffn=_int(cfg.get("intermediate_size")) or 0,
        dense_ffn_layers=dense_layers,
        vocab=_int(cfg.get("vocab_size")),
        tied=bool(cfg.get("tie_word_embeddings")),
    )

    if kv_lora_rank:
        return KvArchitecture(
            num_layers, full, sliding, window, 1, 0, 0,
            latent_dim=kv_lora_rank + (rope_dim or 0), source="config", active_fraction=active_fraction,
        )
    if not kv_heads or not head_dim:
        return None
    value_dim = _int(cfg.get("v_head_dim")) or head_dim
    if model_type.startswith("gemma4") and sliding:
        # Gemma 4's global layers use wider heads (``global_head_dim``, 512 by default) and, when the config gates
        # it with ``attention_k_eq_v``, their own KV head count; ``head_dim`` / ``num_key_value_heads`` describe the
        # sliding layers only (transformers' Gemma4TextConfig ``per_layer_config``).
        global_dim = _int(cfg.get("global_head_dim")) or 512
        global_kv = _int(cfg.get("num_global_key_value_heads")) if cfg.get("attention_k_eq_v", True) else None
        return KvArchitecture(
            num_layers, full, sliding, window, global_kv or kv_heads, global_dim, global_dim,
            source="config", active_fraction=active_fraction,
            sliding_key_dim=head_dim, sliding_value_dim=value_dim,
            sliding_kv_heads=kv_heads if (global_kv or kv_heads) != kv_heads else 0,
        )
    return KvArchitecture(
        num_layers, full, sliding, window, kv_heads, head_dim, value_dim,
        source="config", active_fraction=active_fraction,
    )


# ---------------------------------------------------------------------------
# GGUF header
# ---------------------------------------------------------------------------

# llama.cpp hard-codes the sliding-window layout of these architectures
# instead of writing it to the header: every Nth layer is global.
_GGUF_SWA_EVERY_NTH_GLOBAL = {"gemma2": 2, "gemma3": 6, "cohere2": 4}


def _read_gguf_metadata(path: Path) -> dict[str, Any] | None:
    """Every key/value pair of a GGUF header, from the shared header cache. String arrays (the
    tokenizer vocabulary) are None, numeric arrays are kept (per-layer head counts)."""
    from backend_service.helpers.gguf_header import read_gguf_header

    header = read_gguf_header(path)
    return dict(header.metadata) if header is not None else None


def architecture_from_gguf_metadata(meta: dict[str, Any]) -> KvArchitecture | None:
    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        return None

    def key(name: str) -> Any:
        return meta.get(f"{arch}.{name}")

    num_layers = _int(key("block_count"))
    if not num_layers:
        return None
    heads_raw = key("attention.head_count")
    kv_raw = key("attention.head_count_kv")
    heads = max(heads_raw) if isinstance(heads_raw, list) and heads_raw else _int(heads_raw)
    hidden = _int(key("embedding_length"))

    # Per-layer KV head counts mark recurrent layers with 0 (hybrid models).
    if isinstance(kv_raw, list) and len(kv_raw) == num_layers:
        attention_layers = [n for n in kv_raw if n]
        kv_heads = max(attention_layers) if attention_layers else 0
        attn_count = len(attention_layers)
    else:
        kv_heads = _int(kv_raw) or heads or 0
        attn_count = num_layers
    interval = _int(key("full_attention_interval"))
    if interval and interval > 0 and attn_count == num_layers:
        attn_count = num_layers // interval
    if not kv_heads or not attn_count:
        return KvArchitecture(num_layers, 0, 0, 0, 0, 0, 0, source="gguf")

    key_dim = _int(key("attention.key_length")) or (hidden // heads if hidden and heads else 0)
    value_dim = _int(key("attention.value_length")) or key_dim

    window = _int(key("attention.sliding_window")) or 0
    swa_pattern = key("attention.sliding_window_pattern")
    # Gemma 3n / Gemma 4 (Nemotron 3.5 Bolt): the last N layers reuse an earlier layer's keys and values and keep
    # no cache of their own. llama.cpp measured 4 global + 20 sliding cached layers of 42 for Bolt E4B (18 shared).
    shared_kv = min(_int(key("attention.shared_kv_layers")) or 0, num_layers - 1)
    cached_layers = num_layers - shared_kv
    if shared_kv and attn_count == num_layers:
        attn_count = cached_layers
    full, sliding = attn_count, 0
    if window and isinstance(swa_pattern, list) and len(swa_pattern) == num_layers:
        # llama.cpp writes one flag per layer: true = sliding.
        sliding = sum(1 for flag in swa_pattern[:cached_layers] if flag)
        full = attn_count - sliding
    else:
        every = _int(swa_pattern) or _GGUF_SWA_EVERY_NTH_GLOBAL.get(arch)
        if window and every and every > 1:
            full = attn_count // every
            sliding = attn_count - full

    # Looped models (Inkling 2 Mini, ``inkling2_loop``) run layers [loop.start, loop.end) ``loop.count`` times
    # with shared weights, and each pass keeps its own keys and values (FU-542): Mini caches 48 logical layers
    # of 24 physical. Every extra pass adds the loop's own full and sliding layers again.
    loop_count = _int(key("loop.count")) or 1
    loop_start, loop_end = _int(key("loop.start")), _int(key("loop.end"))
    if (
        loop_count > 1
        and loop_start is not None
        and loop_end is not None
        and 0 <= loop_start < loop_end <= cached_layers
        and attn_count == cached_layers
    ):
        span = loop_end - loop_start
        if window and isinstance(swa_pattern, list) and len(swa_pattern) == num_layers:
            loop_sliding = sum(1 for flag in swa_pattern[loop_start:loop_end] if flag)
        else:
            loop_sliding = round(span * sliding / attn_count) if attn_count else 0
        full += (span - loop_sliding) * (loop_count - 1)
        sliding += loop_sliding * (loop_count - 1)

    shared_count = _int(key("expert_shared_count")) or 0
    expert_ffn = _int(key("expert_feed_forward_length"))
    active_fraction = _moe_active_fraction(
        hidden=hidden,
        layers=num_layers,
        attn_params_per_layer=(hidden or 0) * ((heads or 0) * key_dim * 2 + kv_heads * (key_dim + value_dim)),
        experts=_int(key("expert_count")),
        experts_used=_int(key("expert_used_count")),
        expert_ffn=expert_ffn,
        shared_ffn=_int(key("expert_shared_feed_forward_length")) or shared_count * (expert_ffn or 0),
        dense_ffn=_int(key("feed_forward_length")) or 0,
        dense_ffn_layers=_int(key("leading_dense_block_count")) or 0,
        vocab=_int(key("vocab_size")),
        tied=False,
    )

    # llama.cpp b12969 keeps twice the indexer key length per token and full layer: Qwen4-35B-A3B's indexer cache
    # (key length 128) was 40 MiB at 8,192 tokens over its 10 full layers, a quarter more than its keys and values.
    indexer_dim = 2 * (_int(key("attention.indexer.key_length")) or 0)
    kv_lora_rank = _int(key("attention.kv_lora_rank"))
    if kv_lora_rank:
        rope_dim = _int(key("rope.dimension_count")) or 0
        return KvArchitecture(
            num_layers, full, sliding, window, 1, 0, 0,
            latent_dim=kv_lora_rank + rope_dim, source="gguf", active_fraction=active_fraction, indexer_dim=indexer_dim,
        )
    if not key_dim:
        return None
    # Per-layer KV head counts that differ between global and sliding layers (Gemma 4: 1 global, 8 sliding).
    sliding_kv = 0
    if sliding and isinstance(kv_raw, list) and isinstance(swa_pattern, list) and len(swa_pattern) == num_layers:
        cached = range(min(cached_layers, len(kv_raw)))
        full_heads = [_int(kv_raw[i]) or 0 for i in cached if not swa_pattern[i]]
        sliding_heads = [_int(kv_raw[i]) or 0 for i in cached if swa_pattern[i]]
        full_kv = max(full_heads, default=0)
        sliding_kv = max(sliding_heads, default=0)
        if full_kv and sliding_kv and full_kv != sliding_kv:
            kv_heads = full_kv
        else:
            sliding_kv = 0
    return KvArchitecture(
        num_layers, full, sliding, window, kv_heads, key_dim, value_dim,
        source="gguf", active_fraction=active_fraction,
        sliding_key_dim=(_int(key("attention.key_length_swa")) or 0) if sliding else 0,
        sliding_value_dim=(_int(key("attention.value_length_swa")) or 0) if sliding else 0,
        sliding_kv_heads=sliding_kv, indexer_dim=indexer_dim,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _first_gguf(directory: Path) -> Path | None:
    """The GGUF that loads from ``directory`` (``text_gguf.model_gguf_in``), so the estimate reads the same file."""
    from backend_service.helpers.text_gguf import model_gguf_in

    return model_gguf_in(directory)


@lru_cache(maxsize=256)
def _read_cached(path_str: str, _mtime: float) -> KvArchitecture | None:
    path = Path(path_str)
    if path.is_file():
        if path.suffix.lower() != ".gguf":
            return None
        meta = _read_gguf_metadata(path)
        return architecture_from_gguf_metadata(meta) if meta else None
    config_path = path / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = None
        if isinstance(config, dict):
            found = architecture_from_config(config)
            if found is not None:
                return found
    gguf = _first_gguf(path)
    if gguf is not None:
        meta = _read_gguf_metadata(gguf)
        return architecture_from_gguf_metadata(meta) if meta else None
    return None


def read_kv_architecture(path: str | Path) -> KvArchitecture | None:
    """Attention layout of the model at ``path`` (a folder or a ``.gguf``)."""
    # Not resolved: Hugging Face snapshot files are symlinks to extension-less
    # blobs, and the ``.gguf`` suffix is how a GGUF file is recognised.
    target = Path(path).expanduser().absolute()
    try:
        mtime = target.stat().st_mtime
    except OSError:
        return None
    return _read_cached(str(target), mtime)


# ---------------------------------------------------------------------------
# Hugging Face Hub (models that are not downloaded yet)
# ---------------------------------------------------------------------------

_HUB_CACHE: dict[str, tuple[float, KvArchitecture | None]] = {}
_HUB_TTL_SECONDS = 6 * 3600
_HUB_FAILURE_TTL_SECONDS = 15 * 60
_HUB_TIMEOUT_SECONDS = 5.0


def _fetch_hub_config(repo: str) -> dict[str, Any] | None:
    """``config.json`` of a Hub repo, read over HTTP (not into the HF cache)."""
    from backend_service.helpers.hub_http import fetch_hub_json

    data = fetch_hub_json(repo, "config.json", timeout=_HUB_TIMEOUT_SECONDS, max_bytes=2_000_000)
    return data if isinstance(data, dict) else None


def _hub_base_models(repo: str) -> list[str]:
    """``base_model`` from a repo's model card (GGUF repos ship no config.json)."""
    try:
        from huggingface_hub import HfApi

        card = HfApi().model_info(repo, timeout=_HUB_TIMEOUT_SECONDS).card_data
    except Exception:
        return []
    base = card.get("base_model") if card else None
    if isinstance(base, str):
        return [base]
    return [b for b in base if isinstance(b, str)] if isinstance(base, list) else []


def hub_kv_architecture(repo: str) -> KvArchitecture | None:
    """Attention layout of a Hub repo that is not on disk, from its config.

    A GGUF repo has no ``config.json``; its model card's ``base_model`` is
    tried instead. Results (including failures, for a shorter time) are kept
    in memory so the launch preview does not hit the network on every change.
    """
    import time

    now = time.time()
    cached = _HUB_CACHE.get(repo)
    if cached is not None:
        stored_at, value = cached
        if now - stored_at < (_HUB_TTL_SECONDS if value is not None else _HUB_FAILURE_TTL_SECONDS):
            return value

    found: KvArchitecture | None = None
    import itertools

    for candidate in itertools.chain([repo], _hub_base_models_if_needed(repo)):
        config = _fetch_hub_config(candidate)
        if config is not None:
            found = architecture_from_config(config)
            if found is not None:
                found = KvArchitecture(**{**found.__dict__, "source": "hub"})
                break
    _HUB_CACHE[repo] = (now, found)
    return found


def _hub_base_models_if_needed(repo: str):
    """Lazily yields base models, so the card is only fetched when the repo has no config."""
    yield from _hub_base_models(repo)
