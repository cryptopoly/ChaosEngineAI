# Inference engines

Every LLM inference path in ChaosEngineAI implements the same
`BaseInferenceEngine` interface defined in
[`backend_service/inference/base.py`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/backend_service/inference/base.py).
The `RuntimeController` picks one per model load and the routing layer
proxies through whichever engine is active.

## Engines

### MLX worker — `MLXWorkerEngine`

The default on Apple Silicon. Loads `mlx-lm` models inside a separate
Python subprocess (`backend_service/mlx_worker.py`) and speaks JSON-RPC
over a pipe to the FastAPI parent.

Why subprocess: a stuck `mlx.generate()` would hang the FastAPI thread
otherwise. Memory hogs stay isolated; killing the worker reclaims the
GPU memory.

The worker is split into sibling modules (`mlx_worker_*.py`), each with one
job, such as loading, prompts, cache or speculative decoding.

Supports: most `mlx-lm`-compatible models, vision (`mlx-vlm`), DFlash +
DDTree speculative decoding, TurboQuant MLX cache, multimodal inputs.

### llama.cpp — `LlamaCppEngine`

The default on Linux + CUDA and Windows. Wraps `llama-server` (or
`llama-server-turbo` for TurboQuant) as a subprocess.

The engine picks which binary to use via
`_select_llama_binary(strategy)` — the active cache strategy's
`required_llama_binary()` returns `"standard"` or `"turbo"`, and the
binary path is resolved against:

1. For `llama-server`: a CUDA build installed from Settings > Accelerators,
   when it finds a CUDA device.
2. `CHAOSENGINE_LLAMA_SERVER` / `CHAOSENGINE_LLAMA_SERVER_TURBO`. The packaged
   app sets these to the programs it carries.
3. `PATH`, then `~/.chaosengine/bin/` and the usual install folders.

Cache types are pre-validated against the binary's `--help` output to
catch mismatched flags before the server boots. The full
`--cache-type-k turbo{2,3,4}` set is only valid on the turbo fork; the
standard binary only accepts `f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl,
q5_0, q5_1`.

Supports: every GGUF model in the curated catalog, vision (mmproj),
speculative decoding with MTP heads or a draft file beside the model.

### MTPLX — `MtplxEngine`

Apple Silicon only, gated on `mtplxAvailable` + the model carrying MTP
heads. Spawns `mtplx start --model <path> --port N` from the isolated
venv at `~/.chaosengine/mtplx-venv/` and proxies `/v1/chat/completions`
through it.

Why a separate venv: MTPLX ships its own forked `mlx` runtime that
can't co-exist with upstream MLX in the same site-packages.

Fallback contract: `MtplxEngine.load_model` raises on any startup
failure. The `RuntimeController` catches that and falls back to
`MLXWorkerEngine`. The fallback path records the reason in
`runtimeNote`.

See [MTPLX deep dive](../features/mtplx.md).

### TensorFold — `TensorFoldEngine`

TensorFold 1.x is one native program (`TensorFoldNativeEngine`), on Apple
Silicon and on NVIDIA cards, in `~/.chaosengine/tensorfold-native/`. The older
Python version (`TensorFoldEngine`, `~/.chaosengine/tensorfold-venv/`) still
serves models that need it. Both proxy `/v1/chat/completions`, the same shape
as `MtplxEngine`. Every speculative draft is verified
against the target model, so replies are identical to serial decoding.

It does two jobs: an accelerator for checkpoints stock MLX also loads (chosen
when speculative decoding is requested), and the only runtime for families
`mlx-lm` has no architecture for (always chosen). The child runs with a
scrubbed environment so the packaged app's `PYTHONHOME` / `DYLD_*` don't leak
in.

Fallback contract: a startup failure falls back to `MLXWorkerEngine` for models
stock MLX can also load; for TensorFold-only families the error reaches the
user.

See [TensorFold deep dive](../features/tensorfold.md).

### Splash — `SplashEngine`

Macs with an M3 or newer and macOS 26.4 or newer. Runs a few GGUF models with a
DFlash 2 draft when speculative decoding is on, from `~/.chaosengine/splash/`. A
startup failure falls back to `llama.cpp`.

### vLLM

Linux + CUDA (and Windows through WSL2), for HF safetensors checkpoints,
with DFlash drafts where one is registered. Three engines share the name:

- **`VllmVenvEngine`** (Linux, gated on `vllmVenvAvailable`). Starts
  `vllm serve` from vLLM's own environment, `~/.chaosengine/vllm-venv/`, on
  127.0.0.1 with a free port and a key made for that start, and proxies chat.
  vLLM pins its own PyTorch and a newer `huggingface-hub` than the app uses,
  so the two never share a folder.
- **`VllmWslEngine`** (Windows). The same server started inside WSL2.
- **`VLLMEngine`** (in-process `LLM` class). Used only for a vLLM found in
  the backend's own Python while the environment above is not installed, and
  for TriAttention.

The two server engines share `backend_service/inference/_vllm_server.py`
(readiness, chat, streaming, the share of GPU memory). They run the native
cache only.

TriAttention patches vLLM in-process through the cache strategy's
`apply_vllm_patches()` hook and works on vLLM 0.18 and older, so it needs a
backend whose own Python holds both.

### Remote OpenAI — `RemoteOpenAIEngine`

Forwards every chat / completion request to a configured remote
OpenAI-compatible provider, set up in Settings > Providers.

### Mock — `MockInferenceEngine`

Returns canned responses without spawning anything. Used by the test
suite's `FakeRuntime`.

## Common contract

Every engine implements:

- `load_model(model_ref, **kwargs) → LoadedModelInfo`
- `unload_model() → None`
- `generate(payload) → GenerationResult` (non-streaming)
- `generate_stream(payload) → Iterator[StreamChunk]` (streaming)
- `process_pid() → int | None` (for hardware telemetry attribution)
- `update_profile(**kwargs) → None` (per-turn overrides)

Generation results carry:

- `text` — the completion.
- `metrics` — tok/s, TTFT, eval-token count.
- `runtimeNote` — engine + binary + cache strategy + speculative decoding
  state. Critical for routing diagnostics — the UI surfaces this verbatim
  in **Model details** under a reply.

## Subprocess lifecycle

The `RuntimeController` tracks every subprocess it spawns. On a load → unload →
load cycle, the previous worker is shut down before the new one starts.

If a subprocess dies unexpectedly (out of memory, a crash), the parent reports
it, the runtime state goes back to `idle` or `error`, and the user can load
again. A server that is still running but no longer belongs to a loaded model is
ended and listed in `recentOrphanedWorkers` (`GET /api/runtime`) — see
[Orphan workers](../troubleshooting/orphan-workers.md).

## See also

- [Routing](routing.md) — `_select_engine` decision tree.
- [Cache strategies](../features/cache-strategies.md).
- [Runtime paths](runtime-paths.md).
