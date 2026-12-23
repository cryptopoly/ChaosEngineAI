# Engine routing

When a load request lands, `select_engine` in
[`backend_service/inference/engine_selection.py`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/backend_service/inference/engine_selection.py)
(called through `RuntimeController._select_engine`)
picks which engine handles it. The decision is deterministic — same
inputs, same engine, every time.

## Inputs

```python
def _select_engine(
    self,
    *,
    backend: str,                # "auto" | "mlx" | "gguf" | "vllm" | "remote"
    runtime_target: str | None,  # resolved on-disk path
    path: str | None,            # caller-supplied path hint
    model_ref: str = "",         # canonical HF repo id
    canonical_repo: str | None = None,
    speculative_decoding: bool = False,
) -> BaseInferenceEngine:
```

## Decision tree

The function follows this order:

1. **Explicit remote / cloud.** If `backend in {"remote", "openai",
   "cloud"}` → `RemoteOpenAIEngine`.

2. **MTPLX-only packs.** A model packed for MTPLX 3 → `MtplxEngine`, or an
   error that names MTPLX when it is not installed. No other engine reads it.

3. **TensorFold.** `_select_tensorfold`: an explicit
   `backend == "tensorfold"`, a model from a TensorFold-only family, or a
   tested checkpoint with speculative decoding on and TensorFold installed →
   the native TensorFold engine, or the older Python one. See
   [TensorFold](../features/tensorfold.md) for the registry and the rules.

4. **Splash.** `_select_splash`: a GGUF model from its registry, with
   speculative decoding on and Splash installed → `SplashEngine`.

5. **Explicit MLX.** If `backend == "mlx"`:
   - If `speculative_decoding` and MTPLX is available and the model
     has MTP heads (`has_mtp_heads(canonical_repo or model_ref)`) →
     `MtplxEngine`.
   - Otherwise → `MLXWorkerEngine`.
   - If MLX isn't usable on this machine → raise with a clear error
     telling the user to fall back to GGUF.

6. **Explicit GGUF.** If `backend in {"gguf", "llama.cpp",
   "llama-cpp"}` and GGUF is available → `LlamaCppEngine`.

7. **Explicit vLLM.** If `backend == "vllm"`:
   - vLLM is installed in WSL2 (Windows) → `VllmWslEngine`.
   - vLLM's own environment is installed (Linux) → `VllmVenvEngine`, unless
     TriAttention is chosen and the backend's own Python can run it.
   - Else vLLM is importable in the backend's own Python → `VLLMEngine`.

8. **Auto-detect.** If the target looks like a GGUF path
   (`_looks_like_gguf(target)`) and GGUF is available →
   `LlamaCppEngine`. Otherwise:
   - If MLX is usable → `MLXWorkerEngine`.
   - Else if GGUF is available → `LlamaCppEngine`.
   - Else → raise (no backend available).

## Speculative-decoding routing

TensorFold outranks both (step 3 above). The MLX branch then handles the
MTPLX vs DFlash priority:

| `speculativeDecoding` | MTPLX available | Has MTP heads | DFlash available | Engine | Speculative mode |
|---|---|---|---|---|---|
| false | — | — | — | `MLXWorkerEngine` | off |
| true | yes | yes | — | `MtplxEngine` | mtplx |
| true | yes | no | yes | `MLXWorkerEngine` | dflash |
| true | yes | no | no | `MLXWorkerEngine` | off + runtimeNote |
| true | no | — | yes | `MLXWorkerEngine` | dflash |
| true | no | — | no | `MLXWorkerEngine` | off + runtimeNote |

DFlash isn't a separate engine — it runs inside the MLX worker
(`mlx_worker_speculative.py`) when `dflashAvailable` + the target
resolves to a draft via `model_resolution.resolve_dflash_target_ref`.

The vLLM engines use the DFlash support built into vLLM 0.28 and newer. MTPLX
has no vLLM equivalent today.

## Fallback ladder

If the chosen engine raises during `load_model()`, the controller
catches the failure and tries the next reasonable engine. The full
ladder:

1. **Chosen engine.** Selected by `_select_engine` per the table above.
2. **MLXWorkerEngine.** Hit when MTPLX falls back (see below) — also
   the implicit fallback when the chosen engine wasn't strictly
   required (e.g. the user picked "auto").
3. **LlamaCppEngine.** Hit when MLX isn't usable but a GGUF binary is
   resolvable.

MTPLX → MLX is the documented contract: `MtplxEngine.load_model` raises
`RuntimeError` on any startup failure, and the `RuntimeController`
catches that and immediately tries `MLXWorkerEngine`. The same model
ref loads with one ladder rung difference. TensorFold follows the same
contract, except for families only TensorFold can load, where there is no
rung below it and the error is shown. Splash falls back to `LlamaCppEngine`.

For the llama.cpp engine, the cache falls back from the requested strategy to
native. If the requested
strategy needs the turbo binary and that binary isn't installed, the
engine falls back to native and logs a runtimeNote explaining why.

## Why runtimeNote matters

Every routing decision the controller makes ends up in `runtimeNote`.
The app shows it as **Note** in **Model details** under a reply, so the user can
see what actually happened, not what they asked for. Examples:

- `Using python3 with MLX ... DFLASH speculative decoding active (draft: ...).`
- `DFLASH unavailable for '...': no compatible draft model is registered.`
- `MTPLX: ... Powered by MTPLX`: the MTPLX engine.
- `TensorFold startup failed (...); using standard MLX.`: TensorFold was
  chosen but its server would not start; the model loaded on stock MLX.
- `TurboQuant requires llama-server-turbo (the TurboQuant fork) which is not
  installed. Using native f16 cache instead.`
- `Remote API at ...`: the request went to a remote provider.

The E2E suite's Phase 1 asserts on `runtimeNote` to prove routing
correctness — see [E2E testing](../testing/e2e-testing.md).

## See also

- [Inference engines](inference-engines.md).
- [MTPLX](../features/mtplx.md).
- [TensorFold](../features/tensorfold.md).
- [DFlash](../features/dflash.md).
- [Cache strategies](../features/cache-strategies.md).
