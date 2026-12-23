# TensorFold: exact speculative decoding

**TensorFold** is an optional inference engine for Apple Silicon and NVIDIA cards. It runs a model family with
hand-written kernels and drafts several tokens per step, from the model's own MTP head or, for some families, a small
draft model. Every draft is **checked against the target model**, so a drafted reply is the same as one-token-at-a-time
decoding: the speedup costs no quality.

TensorFold is the [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) project (Apache-2.0). ChaosEngineAI
runs its program, version 1.4.7, as a local server and talks to it over HTTP, the same way it runs MTPLX and
`llama-server`.

## What it adds

- **An accelerator for models we already run.** For checkpoints TensorFold is tested with, turning on speculative
  decoding with TensorFold installed sends the load through it. Leave it off and the same model loads on the standard
  engine, so the tick box is also your A/B switch.
- **An engine for models the others cannot load.** Some families (for example Qwen3.8 Flash Next, GLM-5.3-Flash,
  DeepSeek-V4-Flash and Ternary Bonsai 2) always run on TensorFold. If it is not installed, the load says so and offers
  the install.

## Supported models

The canonical lists live in
[`_tensorfold.py`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/backend_service/inference/_tensorfold.py)
(`TENSORFOLD_FAMILIES`, Mac) and
[`_tensorfold_native.py`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/backend_service/inference/_tensorfold_native.py)
(`NATIVE_MODELS`, NVIDIA). **Model families it serves**, in the TensorFold block of the launch settings, lists what your
install can run.

On a Mac:

| Family | Tested checkpoint | Routing | Memory |
|---|---|---|---|
| Qwen3.8 dense (reads images) | `Vontra/Qwen3.8-27B-MLX-4bit` | accelerator | |
| Qwen3.6 MoE | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` | accelerator | |
| Nemotron 3.5 Lightning | `Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` | accelerator | |
| Gemma 4 26B-A4B | `mlx-community/gemma-4-26b-a4b-it-4bit` | accelerator, older engine | |
| LFM3-1.7B, LFM2.5-24B-A2B | `LiquidAI/LFM3-1.7B-MLX-4bit`, `LiquidAI/LFM2.5-24B-A2B-MLX-4bit` (also 6 and 8 bit) | accelerator | |
| Spark-X2.6-4B | `XHToken/Spark-X2.6-4B` | accelerator | |
| Nanbeige4.3-33B (M5 or later) | `Nanbeige/Nanbeige4.3-33B`, `-INT4` | accelerator; INT4 TensorFold only | |
| MiniMax-M3.1-Flash (reads images) | `BobClawblaw/MiniMax-M3.1-Flash-MLX-mix256k`, `-mix34` | accelerator | 256 GB |
| Qwen3.8 Flash Next | `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP` | TensorFold only | 128 GB |
| GLM-5.3-Flash | `Vontra/GLM-5.3-Flash-MLX-4bit-MTP` | TensorFold only | 256 GB |
| DeepSeek-V4-Flash | `mlx-community/DeepSeek-V4-Flash-4bit` | TensorFold only, older engine | 256 GB |
| Ternary Bonsai 2 | `prism-ml/Ternary-Bonsai-2-27B-mlx-2bit` | TensorFold only, older engine | 32 GB |

On an NVIDIA card:

| Model | Checkpoint | Graphics memory at 8K context |
|---|---|---|
| Qwen3.8-27B with DFlash 2 (reads images) | `TensorFold/Qwen3.8-27B-MLX-4bit` | about 19 GB |
| Qwen3.6-35B-A3B with MTP | `TensorFold/Qwen3.6-35B-A3B-MLX-4bit-MTP` | about 20 GB |
| Gemma 4 31B (reads images) | `mlx-community/gemma-4-31B-it-4bit` | about 22 GB |
| Nemotron 3.5 Lightning 30B-A3B | `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` | about 20 GB |
| Nemotron 3.5 Bolt 74B-A9B | `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` | about 26 GB |
| LFM2.5-24B-A2B | `LiquidAI/LFM2.5-24B-A2B-MLX-4bit` | about 16 GB |
| Qwen3.5-2B (reads images) | `mlx-community/Qwen3.5-2B-MLX-4bit` | about 3 GB |

Matching is by **exact repo id**, not the fuzzy name matching DFlash and MTPLX use. TensorFold reads specific weight
layouts, so another conversion of the same model will not work even when the name is close.

## Install

Open **Select model**, pick a model TensorFold serves, and press **Install TensorFold** in the launch settings. The app
downloads the program for your computer, checks it, and puts it in `~/.chaosengine/tensorfold-native/`. It reads your
card and driver first and says why if this computer cannot run it.

- **Mac:** Apple Silicon.
- **Linux:** x86_64 or ARM64 with an NVIDIA card of the Ampere generation or newer and driver R580 or later.
- **Windows:** there is no ready-made program. Build `tensorfold-native` from source and point
  `CHAOSENGINE_TENSORFOLD_NATIVE` at it.

From a terminal:

```bash
./scripts/chaosengine-cli tensorfold-install --wait
./scripts/chaosengine-cli tensorfold-status
```

### The older Python engine

Three Mac families (Gemma 4 26B-A4B, DeepSeek-V4-Flash and Ternary Bonsai 2) still run on TensorFold's earlier Python
engine, version 0.6.6 (MIT). It lives in its own environment, `~/.chaosengine/tensorfold-venv/`, and needs an arm64
Python 3.11 to 3.13:

```bash
./scripts/install-tensorfold.sh
```

Only this engine has the two extras **Add image support** and **Add structured output**; the new program has both built
in.

## How routing works

Inside `RuntimeController._select_tensorfold` (called from `select_engine`):

1. **Explicit backend.** `backend == "tensorfold"` always selects it (and refuses GGUF files or a missing install with
   a clear message).
2. **TensorFold-only family.** TensorFold if installed, otherwise an error that says to install it and how much memory
   the checkpoint needs.
3. **Tested checkpoint.** Speculative decoding requested **and** TensorFold installed. It outranks MTPLX and DFlash when
   several could serve the model.
4. **Anything else** falls through to the usual rules.

TensorFold keeps its own KV caches, so the launch settings lock the cache strategy to Native while it runs. When memory
is short, the app lowers the context window so that it starts, and says so.

Loading a TensorFold model unloads everything else first.

## Images and structured output

**Image input.** For the models marked "reads images", the paperclip in Chat takes pictures while TensorFold serves the
model: JPEG, PNG or WebP, up to four per message. Pictures count for the current message only. TensorFold's authors call
this experimental.

**Structured output.** A JSON schema set in the sampler panel, or sent as `response_format` to the OpenAI-compatible
API, is enforced while decoding.

## How the engine behaves

- **Local folder, offline.** The server starts on the model's own folder with `HF_HUB_OFFLINE=1`. The one thing the
  engine fetches itself is the small draft model.
- **Reasoning and tool calls** stream as separate channels, so a thinking model shows its reasoning and a tool call is
  executed rather than printed.
- **Metrics.** Speed, time to first token and the average accepted draft tokens per step show under **Model details**.
- **Reply budget.** When the context leaves too little room for the requested reply, the message says how many tokens
  fit.

## Fallback contract

When TensorFold cannot start (not installed, port in use, weights incomplete, a model the kernels reject):

- For checkpoints another engine can also load, the app uses that engine and says so in `runtimeNote`.
- For TensorFold-only families there is nothing to fall back to, so the load fails with the reason.

## Known limits

- **Native cache only**, as above.
- **Big models need big computers.** The launch settings warn when yours has less memory than a checkpoint needs.
- **Not for AMD or Intel cards.**

See also: [MTPLX](mtplx.md), [DFlash](dflash.md), [Cache strategies](cache-strategies.md).
