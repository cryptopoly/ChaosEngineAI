# Cache strategies

ChaosEngineAI uses a pluggable cache strategy system. Each strategy implements
a common interface
([`cache_compression.CacheStrategy`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/cache_compression/__init__.py))
so the MLX worker, the `llama.cpp` engine, and the diffusion runtimes can use
it without knowing the details.

## Strategy registry

The current registry (after FU-030 cleanup):

| ID | Display | Domain | Backing | Platforms |
|---|---|---|---|---|
| `native` | Native f16 | text | Built-in | All |
| `triattention` | TriAttention | text | `triattention` + `vllm` | Linux + CUDA (via vLLM) |
| `turboquant` | TurboQuant | text | `turboquant-mlx-full` (MLX) or `llama-server-turbo` (GGUF fork) | Apple Silicon (MLX) + Linux/Windows + CUDA / Metal (llama.cpp fork) |
| `teacache` | TeaCache | image / video | Vendored forward patches | DiT: FLUX, HunyuanVideo, LTX-Video, CogVideoX, Mochi |
| `fbcache` | First Block Cache | image / video | `diffusers ≥0.36` | DiT: FLUX, SD3.5, Wan, HunyuanVideo, LTX-Video, CogVideoX, Mochi |
| `taylorseer` | TaylorSeer Cache | image / video | `diffusers ≥0.38` | DiT (per-pipeline) |
| `magcache` | MagCache | image / video | `diffusers ≥0.38` | FLUX only without calibration |
| `pab` | Pyramid Attention Broadcast | image / video | `diffusers ≥0.38` | DiT (per-pipeline) |
| `fastercache` | FasterCache | image / video | `diffusers ≥0.38` | DiT (per-pipeline) |

UNet pipelines (SD 1.5, SDXL) don't accept the diffusion caches — the
strategy raises `NotImplementedError` and the backend surfaces that as a
`runtimeNote` so the UI can grey out the unsupported choice.

## Which one should I pick?

For text models, the cache strategy decides **how much memory the conversation
uses**, not how fast it generates. Start from Native and only move off it when
memory forces you to.

| You want… | Pick | Why |
|---|---|---|
| The fastest generation, chat-history cache reuse, speculative decoding | **Native** | No compression work on the hot path, and it is the only strategy the MLX speculative-decoding engines (DFlash, DDTree, MTPLX) and TensorFold work with. |
| A long context that will not fit in memory | **TurboQuant** (*memory saver*) | Stores the KV cache in 1–4 bits, about 4–5× smaller at 3-bit. You pay for it in generation speed. |
| A vLLM server on Linux + CUDA with a fixed KV budget | **TriAttention** | Hooks into vLLM's scheduler. Not useful on Apple Silicon today (see below). |

The launch modal and the chat composer label TurboQuant a **memory saver** for
this reason, and the filters on the **Models** page tag it the same way.

## Legacy aliases

FU-030 removed the `chaosengine` and `rotorquant` strategy slots. Persisted
configs that still reference them coerce silently to `turboquant`:

```python
# cache_compression/__init__.py
_LEGACY_STRATEGY_ALIASES = {
    "chaosengine": "turboquant",
    "rotorquant": "turboquant",
}
```

The coercion happens at `registry.resolve_legacy_id()` and at the public
`registry.get()` entry point so callers don't need to special-case it. The
frontend mirrors the alias map in
[`src/components/runtimeSupport.ts`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/src/components/runtimeSupport.ts).

## Native f16

The built-in path. No compression — `--cache-type-k f16 --cache-type-v f16`
for `llama-server`, default MLX cache for the MLX worker. Maximum quality,
no install needed, supports every model. This is the only cache strategy
that's compatible with DFlash / DDTree speculative decoding today.

## TurboQuant

Hadamard / Walsh-Hadamard rotation-based KV cache compression. Two
backends share the strategy id:

- **MLX path** — `turboquant-mlx-full ≥0.3.0` (pinned in `pyproject.toml`).
  Native MLX cache replacement; auto-falls back to `QuantizedKVCache` when
  the full TurboQuant path is unavailable. v0.3.0 (2026-05-03) brought
  asymmetric K/V bits, layer-adaptive precision, the `--no-quant` eval
  flag, NumPy 2.0 + transformers 5.x compatibility.
- **llama.cpp path** — the `llama-server-turbo` fork at
  [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
  (`feature/turboquant-kv-cache` branch). Adds `--cache-type-k turbo{2,3,4}`
  cache types alongside the standard ones. Build it locally with
  `scripts/build-llama-turbo.sh`; the binary lands at
  `~/.chaosengine/bin/llama-server-turbo`. The `LlamaCppEngine._select_llama_binary`
  method routes to the turbo binary when the strategy reports
  `required_llama_binary() == "turbo"`.

Bit range: 1 - 4. Default: 3. Layer-adaptive fp16-layer count is
configurable from the launch modal.

### A memory saver, not a speed option

TurboQuant trades speed for memory. Treat it as the answer to "this context
does not fit", not as a way to go faster:

- **Slower decode, and slower as the conversation grows.** Measured on an M4
  Max with `Qwen3-4B-4bit` (`turboquant-mlx-full` 0.28, 128-token decode, 2026-10-29):
  Native ran at 163 / 128 / 75 tok/s after prompts of 512 / 4096 / 16384 tokens;
  TurboQuant at 2 to 4 bits ran at 29-34 / 14-15 / 3.0. That is 0.18-0.21 of
  Native at 512 tokens, 0.10-0.12 at 4K and 0.04 at 16K, the same at every bit
  width. A longer context is exactly where the memory saving matters, and where
  decode is slowest. Output stayed coherent. The launch-modal estimate uses the
  figure for a typical 2048-token conversation (0.13 at 1 to 3 bits, 0.15 at 4)
  and adds the long-context figure to its summary past 4K tokens. To replace
  these with numbers for your Mac and model, run
  `scripts/calibrate-cache-speed.py`: it loads Native and then TurboQuant at each
  bit width, times a fixed-length reply after prompts of several sizes, and
  prints a line to paste into `_strategy_speed_map`.
- **No chat-history cache reuse on MLX.** Native keeps a persistent prompt
  cache between turns, so a follow-up only prefills the new message. The
  compressed caches do not, so every turn re-processes the whole conversation.
- **Not combinable with MLX speculative decoding.** DFlash, DDTree, MTPLX and
  TensorFold all need the native cache; the launch modal locks the strategy to
  Native while one of them is on. (GGUF MTP is the exception: llama.cpp's KV
  cache type is independent of the draft path.)
- **GGUF needs the fork.** The llama.cpp path uses `llama-server-turbo`; without
  it the strategy is hidden for GGUF models rather than shown disabled.

## TriAttention

KV cache compression integrated into vLLM's scheduler. **Linux + CUDA
only** — the upstream package wires into vLLM's request batching, which
isn't packaged for macOS.

The strategy's `apply_vllm_patches()` hook is called by `VLLMEngine.load_model()`
before constructing the `LLM` instance.

**It does not run with the vLLM that Setup installs.** That vLLM is newer than
0.18, the last version the patches work on, and runs as a separate server in its
own environment, where the backend cannot patch it. TriAttention needs a backend
started from a Python environment that holds both packages:
`pip install -e '.[desktop,triattention]'`. With the Setup vLLM the model loads
with the native cache and the runtime note says so.

**On Apple Silicon it does nothing yet.** The MLX worker can attach
TriAttention's MLX compressor to the model (`apply_triattention_mlx`, with a
`kvBudget` defaulting to 2048 tokens), but the upstream port expects the
caller's decode loop to invoke it, and mlx-lm's generation loop never does.
A smoke test against a tiny model at both the old and the current pin produced
identical tokens and an uncompressed KV cache. The worker's runtime note says
so ("compressor attached … but MLX generation does not invoke it yet"), and the
launch modal hides the strategy on MLX. Wiring a TriAttention-aware generation
step into the worker is the open work.

The `triattention` extras are pinned to an exact commit in `pyproject.toml`
(mirrored in `backend_service/routes/setup/__init__.py`); the pre-build check
fails if the two drift apart.

Bit range: 1 - 4. Default: 3.

## Diffusion caches

All five diffusion-side strategies share the same contract:

- `applies_to() == {"image", "video"}` — they don't surface in the LLM
  cache picker.
- They patch `pipeline.transformer.enable_cache(<Config>)` or apply a
  forward-level hook before the denoise loop.
- They expose a single primary knob — TeaCache's `rel_l1_thresh` (default
  0.4), FBCache's threshold (default 0.12), TaylorSeer / PAB / FasterCache's
  cache interval or skip range.

FBCache + SageAttention stack multiplicatively on CUDA — community Wan 2.1
720P reports cumulative 54% wall-time reduction.

## Cache preview

The launch modal previews how much memory each strategy will use for the
current context length. The `GET /api/cache/preview` endpoint takes the
model architecture parameters (layer count, head count, hidden size, KV
heads) and returns baseline + optimised bytes per strategy. The MLX worker
+ llama.cpp engine consult the same helper at load time.

```bash
./scripts/chaosengine-cli cache-preview \
    --layers 64 --heads 64 --hidden 8192 --context 32768 --kv-heads 8 \
    --strategy turboquant --bits 3
```

## See also

- [DFlash](dflash.md) — speculative decoding currently requires native
  cache.
- [MTPLX](mtplx.md) — same restriction.
- [TensorFold](tensorfold.md) — same restriction; it manages its own KV cache.
- [Fused attention](fused-attention.md) — orthogonal performance knob.
