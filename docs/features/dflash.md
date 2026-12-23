# DFlash + DDTree speculative decoding

**DFlash** is a draft-model based speculative decoder: a small fast model
proposes a block of tokens, the target model verifies the block in a single
forward pass, accepted tokens are committed instantly, and rejected tokens
fall back to standard autoregressive generation.

**DDTree** (Diffusion Draft Tree) extends DFlash with tree-structured
candidate exploration. Instead of verifying a single linear draft path,
DDTree builds a tree of top-k candidates using a max-probability heap and
verifies the whole tree in one forward pass with a tree-structured
attention mask. The longest verified path is accepted — higher acceptance
rates than linear DFlash at the cost of additional memory for the
attention mask.

Both speed up code, reasoning and replies that repeat their input. On stories and other free prose they can be
slower than plain generation. At **temperature 0** the output is identical to
standard generation, because the target model checks every token.

Above temperature 0 that no longer holds. On Apple Silicon, DFlash and DDTree
always take the target's most likely token and ignore the temperature, so a
reply is the one temperature 0 gives. For replies that vary, load the model
with speculative decoding off.

## Backends

- **`dflash-mlx`** — Apple Silicon native, MLX-based draft + target. Pinned
  to release `v0.1.10` (commit `9ca0028`). The worker reuses the model it
  already loaded and prepares it the way upstream's own loader does
  (speculative hooks, verify-length quantized linears, the drafter's default
  quantization, `w4` for the larger Qwen3.5 / 3.6 drafters), then runs
  upstream's adaptive verify.
- **vLLM ≥ 0.28** — Linux + CUDA. DFlash (and DFlash 2) are built into
  vLLM's `speculative_config`, so there is no separate package. The PyPI
  `dflash` package is *not* used: its module name collides with the app's
  own `dflash` draft registry.

Both report through the same capability probe (`dflashAvailable`).

GGUF models do not use this. `llama.cpp` has its own speculative decoding for
GGUF files with MTP heads or a draft file beside them, and Splash runs some GGUF
models on newer Macs (M3 or later, macOS 26.4 or later).

## Supported model registry

The canonical list lives in
[`dflash/__init__.py`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/dflash/__init__.py)
(`DRAFT_MODEL_MAP` + `_ALIASES`).

| Family | Canonical repo | Draft checkpoint |
|---|---|---|
| Qwen3 | `Qwen/Qwen3-{4B,8B}` | `z-lab/Qwen3-{4B,8B}-DFlash-b16` |
| Qwen3-Coder | `Qwen/Qwen3-Coder-{30B-A3B,Next}` | `z-lab/Qwen3-Coder-{*}-DFlash` |
| Qwen3.5 | `Qwen/Qwen3.5-{4B,9B,27B,35B-A3B,122B-A10B}` | `z-lab/Qwen3.5-{*}-DFlash` |
| Qwen3.6 | `Qwen/Qwen3.6-{27B,35B-A3B}` | `z-lab/Qwen3.6-{*}-DFlash` |
| Gemma 4 | `google/gemma-4-{31B-it,26B-A4B-it,12B-it}` | `z-lab/gemma-4-{*}-DFlash`, `z-lab/gemma4-12B-it-DFlash` |
| Llama | `meta-llama/Llama-3.1-8B-Instruct` | `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` |
| gpt-oss | `openai/gpt-oss-{20b,120b}` | `z-lab/gpt-oss-{*}-DFlash` |
| MiniMax | `MiniMaxAI/MiniMax-M{2.5,2.7}` | `z-lab/MiniMax-M{*}-DFlash` |
| Kimi | `moonshotai/Kimi-K{2.5,2.6}` | `z-lab/Kimi-K{*}-DFlash` |

The lookup helpers apply fuzzy matching to handle quantised / community
variants — `mlx-community/Qwen3.5-9B-{4bit,8bit,bf16}` and
`lmstudio-community/Qwen3-Coder-Next-MLX-4bit` resolve to the draft of their
base model.

If your model isn't in the registry, the launch settings do not offer DFlash.

## Configuring DDTree

When DFlash is on for an MLX model, the launch settings show a **Tree budget
(DDTree)** slider (0 - 64). The budget is the number of tokens the target
verifies per step, the root included:

- **0** — linear DFlash: the draft's single best path, 8 tokens per verify.
- **4 - 8** — a small draft tree. Each node is verified at its depth in the
  tree and sees only its own ancestors, so the output is still exactly what
  plain greedy decoding produces. A good place to start.
- **12 - 64** — wider trees accept more tokens per step, but each extra
  verify row costs time, so these are often slower than 8.

DDTree runs on targets built only from attention layers over a plain KV
cache (Qwen3, Qwen3-Coder). Hybrid models with recurrent layers (Qwen3.5 /
3.6, Qwen3-Next) keep one sequential state and cannot score sibling
branches in one pass, and Gemma 4's sliding-window layers use a rotating
cache; on those the budget is ignored at load with a note, and linear
DFlash runs. DDTree falls back to linear DFlash on any failure, and DFlash
falls back to standard generation.

## How routing works

The engine choice doesn't pick DFlash directly — DFlash
runs inside the MLX worker (`backend_service/mlx_worker_speculative.py`)
or the vLLM engine, gated on:

1. `speculative_decoding=true` on the load request.
2. DFlash backend probe succeeded (`dflashAvailable`).
3. Target model resolves to a draft in `DRAFT_MODEL_MAP` (via
   `model_resolution.resolve_dflash_target_ref` for fuzzy matching).
4. No engine of its own took the model: [TensorFold](tensorfold.md) and
   [MTPLX](mtplx.md) come first when they are installed and serve it.

Failed conditions show up in `runtimeNote` so the UI can tell the user
exactly why DFlash didn't kick in.

## CLI

```bash
# Load with speculative decoding
./scripts/chaosengine-cli load Qwen/Qwen3.5-9B --spec

# Probe whether DFlash is available + which draft was resolved
./scripts/chaosengine-cli runtime
```

## Install

- **Mac:** **Settings > Accelerators**, row **DFlash (MLX)**, press **Install** (about 80 MB). **Install DFlash** in the
  launch settings does the same.
- **Linux with an NVIDIA card:** install vLLM under **Settings > Accelerators**. It goes into its own environment
  (`~/.chaosengine/vllm-venv/`) because it pins its own PyTorch.
- **Windows with an NVIDIA card:** the same page installs vLLM in WSL.

For developers: the pin is enforced in
[`pyproject.toml`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/pyproject.toml) and
[`scripts/stage-runtime.mjs`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/scripts/stage-runtime.mjs); the
pre-build check fails if the two drift.

## See also

- [MTPLX](mtplx.md) — native MTP heads, takes priority over DFlash for
  Qwen3.5 / 3.6 / DeepSeek / Coder-Next.
- [Cache strategies](cache-strategies.md) — DFlash currently only works
  with native f16 cache.
