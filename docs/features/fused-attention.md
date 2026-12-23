# Fused attention

Fused attention is a runtime toggle that asks the engine to use a single
fused kernel for the attention block instead of the unfused
`softmax(QK^T / sqrt(d)) V` sequence. It's a transparent speed win where it's
supported, and a no-op everywhere else.

## When it helps

- **Apple Silicon, MLX worker.** mlx-lm uses the fused kernel on recent chips
  (M3 and newer). The win is in reading the prompt and grows with the model.
- **llama.cpp GGUF.** The bundled / Homebrew `llama-server` accepts
  `--flash-attn` when the model architecture supports it. Generally a win
  for prompt eval; effect on token generation is smaller.
- **vLLM (Linux + CUDA).** Always uses fused attention internally. The toggle
  is effectively a no-op here.

## When it doesn't

- **CPU-only inference.** No fused kernel path; toggle is a no-op.
- **MLX worker on older silicon.** The fused kernel falls back to the
  unfused implementation; the toggle remains safe to enable.
- **Some quant types on llama.cpp.** Older quants (Q3_K, Q2_K) sometimes
  reject `--flash-attn`; the engine logs the rejection in `runtimeNote`
  and falls back to standard attention.

## Where the toggle lives

- **Select model.** The **Fused attention** box in the launch settings. The app
  remembers it for the next load.
- **CLI.** `--fused-attention` / `--no-fused-attention` on
  `chaosengine-cli load`.

## How it interacts with cache strategies

| Strategy | Fused-attention behaviour |
|---|---|
| Native f16 | Fully supported on both MLX and `llama.cpp`. |
| TurboQuant (MLX) | Supported — the cache and the attention kernel are orthogonal. |
| TurboQuant (`llama-server-turbo`) | Supported. The turbo fork inherits llama.cpp's flash-attention path; the turbo cache types compose with it. |
| TriAttention (vLLM) | vLLM picks the kernel; the toggle is a no-op. |

If you enable fused attention and the engine downgrades it for any reason,
`runtimeNote` reports the downgrade so you can see what the backend
actually did.

## Diagnostics

**Model details** under a reply names the engine and cache, and a note when
something was changed at load. To check from a terminal:

```bash
./scripts/chaosengine-cli runtime
```
