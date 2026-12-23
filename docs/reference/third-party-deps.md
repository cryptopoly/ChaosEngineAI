# Third-party dependencies

ChaosEngineAI incorporates or depends on the following third-party projects.
Each is subject to its own licence. The canonical source for this list is
[`THIRD_PARTY_NOTICES.md`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/THIRD_PARTY_NOTICES.md)
in the repo root; this page is a docs-side mirror.

## Bundled / built-from-source binaries

These may be compiled from source and shipped alongside ChaosEngineAI.

### llama.cpp (upstream)

- **Repository:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Licence:** MIT
- **Binary:** `llama-server`, `llama-cli`
- **Usage:** Standard GGUF inference backend.

### llama-cpp-turboquant (TurboQuant fork)

- **Repository:** [TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
- **Licence:** MIT (inherited from upstream llama.cpp)
- **Binary:** `llama-server-turbo`, `llama-cli-turbo`
- **Usage:** Adds turbo2 / 3 / 4 KV cache quantisation types used by the
  TurboQuant cache strategy. Actively maintained fork with support for
  recent model architectures (Gemma 4, etc.).

### stable-diffusion.cpp

- **Repository:** [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
- **Licence:** MIT
- **Binary:** `sd`. Installed from the app as the project's own published
  build, or built with `scripts/build-sdcpp.sh`
- **Usage:** GGUF image models (FLUX, FLUX 3 Image Klein, Qwen-Image,
  Ideogram), MiniMax H3, and image and video upscaling.

## Optional third-party cache strategies

| Strategy | Package | Repository | Licence |
|---|---|---|---|
| TriAttention | `triattention` | [WeianMao/triattention](https://github.com/WeianMao/triattention) | See upstream |
| TurboQuant MLX | `turboquant-mlx-full` | [manjunathshiva/turboquant-mlx](https://github.com/manjunathshiva/turboquant-mlx) | Apache 2.0 |
| TeaCache (diffusion) | vendored patches | [ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache) | Apache 2.0 |

TeaCache is vendored as per-model `teacache_forward` Python files under
`cache_compression/_teacache_patches/` (the upstream isn't published as a pip
package). The Apache 2.0 copyright headers are preserved in each vendored
file.

## Optional speculative decoding

| Package | Repository | Licence |
|---|---|---|
| `dflash-mlx` | [bstnxbt/dflash-mlx](https://github.com/bstnxbt/dflash-mlx) | MIT |
| vLLM built-in DFlash (CUDA) | `vllm>=0.28` — replaces the PyPI `dflash` package | Apache-2.0 |
| `mtplx` | [youssofal/mtplx](https://github.com/youssofal/mtplx) | Apache 2.0 |
| TensorFold (native program) | [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | Apache 2.0 |
| Splash | [incoai/splash](https://github.com/incoai/splash) | Apache 2.0 |

`mtplx` ships a forked `mlx-mtplx` runtime that conflicts with upstream
`mlx`, so it lives in an isolated venv at `~/.chaosengine/mtplx-venv/`.
See the [MTPLX page](../features/mtplx.md).

TensorFold is one native program in `~/.chaosengine/tensorfold-native/`. The
older Python version (`tensorfold`, MIT) in `~/.chaosengine/tensorfold-venv/`
still works when it is installed. See the
[TensorFold page](../features/tensorfold.md).

Splash goes into `~/.chaosengine/splash/`, for Macs with an M3 or newer.

## Optional Apple Silicon image and video engines

| Package | Repository | Licence |
|---|---|---|
| `mflux` | [filipstrand/mflux](https://github.com/filipstrand/mflux) | MIT |
| `ltx-2-mlx` | [dgrauet/ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) | MIT |
| `mlx-video` | [Blaizzy/mlx-video](https://github.com/Blaizzy/mlx-video) | MIT |

Not bundled. Image Studio and Video Studio install them when a model needs
them.

## Voice, music and other add-ons

The speech, music, sound effect, lip sync and upscaling engines, and the
licences of the models you download, are listed in
[`THIRD_PARTY_NOTICES.md`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/THIRD_PARTY_NOTICES.md).

## Ported algorithms

### DDTree (Diffusion Draft Tree)

Ported from [liranringel/ddtree](https://github.com/liranringel/ddtree) into
[`backend_service/ddtree.py`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/backend_service/ddtree.py)
with adapter to dflash-mlx's per-family target ops. MIT licensed upstream.

## Frontend / shell

- [Tauri 2](https://tauri.app/) — Apache 2.0 / MIT dual.
- [React 18](https://react.dev/) — MIT.
- [Vite](https://vitejs.dev/) — MIT.

## Internationalization

| Layer | Package | Licence |
|---|---|---|
| Frontend i18n | `i18next` | MIT |
| Frontend React bindings | `react-i18next` | MIT |
| Frontend ICU formatter | `i18next-icu` | MIT |
| Frontend lang detection | `i18next-browser-languagedetector` | MIT |
| ICU message format | `intl-messageformat` | BSD-3-Clause |
| Python message catalogs | `Babel` | BSD-3-Clause |
| Rust localization | `rust-i18n` | MIT |

## Adding a new dependency

When adding a new direct or vendored dependency:

1. **Check the licence.** Must be permissive (MIT, Apache 2.0, BSD, or
   similar). GPL / AGPL / SSPL are not compatible.
2. **Add an entry** to [`THIRD_PARTY_NOTICES.md`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/THIRD_PARTY_NOTICES.md).
3. **Pip package?** Add to `_INSTALLABLE_PIP_PACKAGES` in
   `backend_service/routes/setup/__init__.py` so the app can install it.
4. **System binary?** Add to `_installable_system_packages()` in the same
   file.
5. **Update the docs.** Mirror the entry here.
6. **Pre-build check.** Phase 4 (Licence notices) validates that
   `THIRD_PARTY_NOTICES.md` lists every direct + vendored dep.

## See also

- [Coding guidelines → Adding dependencies](../contributing/coding-guidelines.md)
- [Pre-build check](../testing/pre-build-check.md)
