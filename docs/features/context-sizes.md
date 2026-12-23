# Context sizes

The context length you launch a model with directly controls how much memory
the KV cache will occupy at peak. The cache strategy you pick — native f16,
TurboQuant, TriAttention — scales the same baseline by a compression ratio.

This page is a quick reference for picking a context length without running
out of memory.

## Baseline math

The KV cache size for a single sequence is roughly:

```
baseline_bytes = 2 * num_layers * num_kv_heads * head_dim * context_tokens * 2
```

`* 2` at the front accounts for the K and V projections; the trailing `* 2`
is f16 bytes-per-element. For Grouped Query Attention (GQA) models, the
`num_kv_heads` is smaller than `num_heads` — `cache_compression.CacheStrategy.estimate_cache_bytes`
defaults to `num_heads` for plain multi-head attention but accepts a
`num_kv_heads` override.

A representative table for common context sizes (f16, GQA model with
`num_layers=64`, `num_kv_heads=8`, `head_dim=128`):

| Context | Baseline KV (f16) | TurboQuant 3-bit | TriAttention 3-bit |
|---|---|---|---|
| 8 k | ~2.0 GB | ~0.5 GB | ~0.5 GB |
| 16 k | ~4.0 GB | ~1.0 GB | ~1.0 GB |
| 32 k | ~8.0 GB | ~2.0 GB | ~2.0 GB |
| 64 k | ~16.0 GB | ~4.0 GB | ~4.0 GB |
| 128 k | ~32.0 GB | ~8.0 GB | ~8.0 GB |

The exact numbers depend on the model. **Performance preview** in **Select
model** shows them for the model you're about to load.

## Practical ceilings

For total memory pressure (model weights + KV cache + framework overhead +
diffusion pipeline residency):

| Hardware | Comfortable context |
|---|---|
| 16 GB Mac or PC | 4 - 8 k for 4 - 9B 4-bit. |
| 32 GB Mac | 16 - 32 k for 4 - 14B 4-bit. |
| 64 GB Mac | 32 - 64 k for 14 - 27B 4-bit; 128 k with TurboQuant. |
| 128 GB Mac / NVIDIA card with 24 GB | 128 k for 14B; 64 - 128 k for 27 - 35B with TurboQuant. |
| Multi-GPU CUDA | model-dependent; vLLM splits cleanly across GPUs. |

These are guidelines — actual ceilings vary based on prompt length, the
specific model's architecture, and whether you're running other workloads.

## Setting the default

Set **Context** in the launch settings of **Select model**. The app remembers the
value; **Reset launch settings to the app's defaults** brings back the start
value. On the command line use `--context <N>`:

```bash
./scripts/chaosengine-cli load "Qwen/Qwen3.5-9B" --context 32768
```

## Fit in memory

With **Fit in memory** on, the app picks settings that keep the model and its KV
cache within the memory that is free: a shorter context, or part of the model in
system memory next to a graphics card. The expected peak shows before you load.

Turn it off only to force a larger setting. The computer may then swap to disk,
or the load may fail.

## See also

- [Cache strategies](cache-strategies.md) — the compression ratios behind
  the table above.
- [Benchmarks](../usage/benchmarks.md) — measure the real peak.
- `GET /api/cache/preview` — the same calculation over the API.
