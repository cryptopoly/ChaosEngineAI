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

Both produce 1.8 - 5× speedup. At **temperature 0** the output is identical to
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
  upstream's adaptive verify. On an M4 Max with Qwen3.6-27B 4-bit this is
  about a third faster than the old `v0.1.5.1` pin, and prose no longer
  loses to plain decoding (FU-057).
- **vLLM ≥ 0.28** — Linux + CUDA. DFlash (and DFlash 2) are built into
  vLLM's `speculative_config`, so there is no separate package. The PyPI
  `dflash` package is *not* used: its module name collides with the app's
  own `dflash` draft registry.

Both report through the same capability probe (`dflashAvailable`); install
the right one for your platform.

## Supported model registry

The canonical list lives in
[`dflash/__init__.py`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/dflash/__init__.py)
(`DRAFT_MODEL_MAP` + `_ALIASES`).

| Family | Canonical repo | Draft checkpoint |
|---|---|---|
| Qwen3 | `Qwen/Qwen3-{4B,8B}` | `z-lab/Qwen3-{4B,8B}-DFlash-b16` |
| Qwen3-Coder | `Qwen/Qwen3-Coder-{4B,8B,30B-A3B,Next}` | `z-lab/Qwen3-Coder-{*}-DFlash` |
| Qwen3.5 | `Qwen/Qwen3.5-{4B,7B,9B,14B,27B,35B-A3B,122B-A10B}` | `z-lab/Qwen3.5-{*}-DFlash` |
| Qwen3.6 | `Qwen/Qwen3.6-35B-A3B` | `z-lab/Qwen3.6-35B-A3B-DFlash` |
| Gemma 4 | `google/gemma-4-{31B-it,26B-A4B-it}` | `z-lab/gemma-4-{*}-DFlash` |
| LLaMA | `meta-llama/Llama-3.1-8B-Instruct` | `z-lab/Llama-3.1-8B-Instruct-DFlash` |
| gpt-oss | `gpt-oss/gpt-oss-{20B,120B}` | `z-lab/gpt-oss-{*}-DFlash` |
| MiniMax | `MiniMaxAI/MiniMax-M{2.5,2.7}` | `z-lab/MiniMax-M{*}-DFlash` |
| Kimi | `moonshotai/Kimi-K{2.5,2.6}` | `z-lab/Kimi-K{*}-DFlash` |

The lookup helpers apply fuzzy matching to handle quantised / community
variants — `mlx-community/Qwen3.5-14B-{4bit,8bit,bf16}` and
`lmstudio-community/Qwen3-Coder-Next-MLX-4bit` all resolve to the same
underlying draft.

If your model isn't in the registry, the launch modal hides the DFlash
toggle entirely (see FU-034 — don't surface options the user can't make
work).

## Configuring DDTree

When DFlash is enabled on an MLX model, the launch modal exposes a **Tree
budget** slider (0 - 64). The budget is the number of tokens the target
verifies per step, the root included:

- **0** — linear DFlash: the draft's single best path, 8 tokens per verify
  (the drafters are trained for 16; on an M4 Max with Qwen3-4B 16 ran slower
  than plain decoding on prose, 8 ran ahead of it).
- **4 - 8** — a small draft tree. Each node is verified at its depth in the
  tree and sees only its own ancestors, so the output is still exactly what
  plain greedy decoding produces. On an M4 Max with Qwen3-4B (bf16 and
  4-bit) a budget of 8 ran 1.4× (code) to 2× (prose) faster than linear
  DFlash, mostly because an 8-row verify pass costs far less than a 16-row
  one on Apple Silicon.
- **12 - 64** — wider trees accept more tokens per step, but each extra
  verify row costs time, so on the same machine these were slower than 8.

DDTree runs on targets built only from attention layers over a plain KV
cache (Qwen3, Qwen3-Coder). Hybrid models with recurrent layers (Qwen3.5 /
3.6, Qwen3-Next) keep one sequential state and cannot score sibling
branches in one pass, and Gemma 4's sliding-window layers use a rotating
cache; on those the budget is ignored at load with a note, and linear
DFlash runs. DDTree falls back to linear DFlash on any failure, and DFlash
falls back to standard generation.

## How routing works

`RuntimeController._select_engine` doesn't pick DFlash directly — DFlash
runs inside the MLX worker (`backend_service/mlx_worker_speculative.py`)
or the vLLM engine, gated on:

1. `speculative_decoding=true` on the load request.
2. DFlash backend probe succeeded (`dflashAvailable`).
3. Target model resolves to a draft in `DRAFT_MODEL_MAP` (via
   `model_resolution.resolve_dflash_target_ref` for fuzzy matching).
4. MTPLX did **not** fire — MTPLX takes priority when both apply (the
   `_select_engine` code routes the MLX hint to MTPLX before DFlash).

Failed conditions show up in `runtimeNote` so the UI can tell the user
exactly why DFlash didn't kick in.

## CLI

```bash
# Load with speculative decoding
./scripts/chaosengine-cli load Qwen/Qwen3.5-14B --spec

# Probe whether DFlash is available + which draft was resolved
./scripts/chaosengine-cli status | jq '.capabilities.dflashAvailable, .runtime.runtimeNote'
```

## Install

DFlash is **not bundled** — install it manually for your platform:

```bash
# Apple Silicon
.venv/bin/pip install dflash-mlx
```

On Linux with an NVIDIA GPU, install vLLM under **Settings > Accelerators**. It
goes into its own environment (`~/.chaosengine/vllm-venv/`) because it pins its
own PyTorch. On Windows the same tab installs vLLM in WSL.

Or use the Setup tab's "Install DFlash" action when it appears. The
backend's pin is enforced in two places:
[`pyproject.toml`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/pyproject.toml)
and
[`scripts/stage-runtime.mjs`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/scripts/stage-runtime.mjs).
The pre-build check fails if these drift.

## See also

- [MTPLX](mtplx.md) — native MTP heads, takes priority over DFlash for
  Qwen3.5 / 3.6 / DeepSeek / Coder-Next.
- [Cache strategies](cache-strategies.md) — DFlash currently only works
  with native f16 cache.
