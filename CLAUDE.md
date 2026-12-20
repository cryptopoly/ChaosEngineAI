# ChaosEngineAI — Project Guide

**Project hub:** private, in ProjectHub, outside this repository (since 2026-11-18). Read the briefing given at session start (or run `hub context`) first: status, open decisions, work in progress. Log decisions with `hub decision add`, deferred work with `hub backlog add --type followup`, and add `hub status update` after each batch. Progress logs, plans, research and review reports (the old `docs/hub/`, `docs/progress/`, `docs/plans/`, `docs/research/`) moved there too. The old `FOLLOW_UPS.md` is archived in the hub.

## Architecture Overview

ChaosEngineAI is a desktop AI inference app built with:
- **Frontend**: React + TypeScript + Vite
- **Desktop shell**: Tauri (Rust) — `src-tauri/`
- **Backend**: Python FastAPI sidecar — `backend_service/`
- **Inference engines**: MLX (Apple Silicon), llama.cpp (GGUF), vLLM (CUDA)
- **Cache strategies**: Pluggable compression via `cache_compression/` registry

### Key Directories

| Path | Purpose |
|------|---------|
| `src/` | React frontend (components, hooks, utils, types) |
| `src-tauri/src/lib.rs` | Tauri bridge — runtime extraction, binary resolution, sidecar bootstrap |
| `backend_service/` | Python FastAPI backend |
| `backend_service/inference/` | Core inference engine package — `controller.py` (RuntimeController), `engines/`, `binaries.py`, `capabilities.py`, `conversion.py`, `jsonrpc.py` |
| `backend_service/state/` | App state package — `__init__.py` (ChaosEngineState facade), `documents.py`, `benchmarks.py`, `openai_compat.py`, `payloads.py`, `settings_state.py`, `sessions.py`, `downloads.py`, `metrics.py`, `logs.py` |
| `backend_service/mlx_worker*.py` | MLX subprocess worker — `mlx_worker.py` orchestrator + `mlx_worker_{request,prompt,prompt_cache,io,diagnostics,multimodal,cache,eval,loader,generate,lifecycle,speculative}.py` siblings |
| `backend_service/routes/` | API endpoints (34 route modules plus the `setup/` package) |
| `backend_service/helpers/` | System stats, settings, persistence, cache estimation |
| `cache_compression/` | Cache strategy registry + adapters (native, turboquant, triattention, plus diffusion-only fbcache/teacache/taylorseer/magcache/pab/fastercache). Renamed from `compression/` so it doesn't shadow Python 3.14's stdlib `compression` namespace package. Legacy ids `chaosengine` and `rotorquant` were dropped in FU-030 and now coerce to `turboquant` via `registry.resolve_legacy_id`. |
| `dflash/` | DFlash speculative decoding — draft model registry + availability detection |
| `scripts/` | Build, install, and update scripts |
| `tests/` | Python tests (pytest) |
| `src/**/*.test.ts` | TypeScript tests (vitest) |

### Binary Routing

The app supports two llama-server binaries:
- **`llama-server`** (standard, Homebrew) — for the native cache strategy
- **`llama-server-turbo`** (TurboQuant fork) — for the TurboQuant strategy, installed to `~/.chaosengine/bin/`

Each `CacheStrategy` declares `required_llama_binary()` → `"standard"` or `"turbo"`. The `LlamaCppEngine._select_llama_binary()` method in `backend_service/inference/llama_cpp_engine.py` routes to the correct binary. Cache types are pre-validated against the binary's `--help` output before startup.

---

## Build Checklist

Run before every release, PR, or significant change. Automated via `./scripts/pre-build-check.sh`.

### 1. Tests
- [ ] `cd /Users/dan/ChaosEngineAI && .venv/bin/python -m pytest tests/ -q` — all Python tests pass
- [ ] `npm test` — all TypeScript tests pass
- [ ] `npx tsc --noEmit` — no type errors
- [ ] `./scripts/e2e_test_suite.py --smoke` — fast smoke (≤60s) confirms backend + CLI surface intact
- [ ] `cargo test --manifest-path src-tauri/Cargo.toml` — Tauri shell tests (sidecar lifecycle, port wait)
- [ ] `.venv/bin/python scripts/audit-catalog-repos.py` — every Hub repo and pinned file in the catalogs exists (needs network; run when a catalog row changes and before a release)
- [ ] `./scripts/e2e_test_suite.py` (full) — every phase passes (or correctly skips). **Required for release builds and any PR touching inference routing, engine implementations, cache strategies, or setup install endpoints.** See [docs/E2E_TESTING.md](docs/E2E_TESTING.md).
- [ ] **New feature gate**: any user-visible feature, new engine wiring, new model family in catalog, new install endpoint, or new cache/spec-dec strategy MUST land alongside an E2E check in the relevant phase of `scripts/e2e_test_suite.py`. PRs that add a feature but no E2E check are incomplete. See *Adding new checks* in `docs/E2E_TESTING.md`.

### 2. Licences
- [ ] `THIRD_PARTY_NOTICES.md` is up to date — all bundled/vendored deps listed with correct licence types
- [ ] No new dependencies added without checking licence compatibility (must be MIT, Apache 2.0, BSD, or similar permissive)
- [ ] Shipped binaries (llama-server, llama-server-turbo) include MIT licence notice

### 3. Upstream Dependencies
Check for updates to external repos we build from or depend on:

| Dependency | Repo | Branch | Check Command |
|-----------|------|--------|---------------|
| llama.cpp (standard) | `ggml-org/llama.cpp` | tag `b13549` (moved from b13171 on 2026-12-20 on the Mac: 378 commits; adds Glimmer 1.5 vision and video in mtmd, Mistral NemoChonk Nano and Flash with MTP, a disk prompt cache, Metal k-quant MUL_MAT_ID and many CUDA MoE kernels; `--help` only adds flags (`--moe-cache-fit`, `--cache-disk`, `--chat-input-special`, `--kv-unified-preempt`, `--service-sock`); same asset names, new Windows CUDA digests checked against the release's published digests, cudart zips unchanged; through the app's engine on the Mac, Qwen4-35B-A3B Q4_K_M 8k context, the macOS archives of both tags: 83 -> 83 tok/s warm, with MTP 72 to 73 -> 63 to 79; **not yet run on CUDA** (the Linux 4090 box: installer, `--version`, Qwen3.6 and Qwen4 tok/s); b13171 moved from b13099 on 2026-12-14 on the native Linux RTX 4090 box: 72 builds; `--help` differs only in `--ui-agent`, now deprecated and ignored; `--version` prints `1.1.1-dev (build 13171, commit 88405c1af)`; new Windows CUDA digests; the Linux CUDA 13.5 archive installed through the app's installer; through the app's engine, 8k context, the same text out: Qwen3.6-35B-A3B Q4_K_M 184.5 -> 184.8 tok/s, with MTP 282 -> 278; Qwen4-35B-A3B Q4_K_M 158 -> 157, with MTP 196 -> 196; b13099 moved from b13056 on 2026-12-09 on the native Linux RTX 4090 box: 43 commits; CUDA fuses the GDN conv state and prologue chains (#33868) and adds a sparse flash-attention decode for a q8_0 K/V cache (#33682), metal and vulkan fixes, a server fix that keeps a stop request made while the model loads; new Windows CUDA digests taken from the release's published digests, cudart zips unchanged; the Linux CUDA 13.5 archive installed through the app's installer, `--version` reports build 13099; the b13056 folder was replaced by the installer, so `--help` was not diffed; Qwen3.6-35B-A3B Q4_K_M through the app's engine, 8k context: 172.8 -> 187 tok/s decode, with MTP 242 to 252 -> 261 to 291, `llama-bench` tg128 181.6 -> 201.3 and pp512 10.8k -> 11.3k; Qwen4-35B-A3B Q4_K_M (33.5 GB, experts spill to system RAM) 138 to 140 tok/s plain and 150 to 158 with MTP on a quiet machine, no clean b13056 comparison; b13056 moved from b13044 on 2026-12-07 on the Mac: 12 commits, F8_E4M3 lightning indexer on Metal and CUDA, a faster Metal F16/BF16 matmul, Vulkan and SYCL work; `--help` unchanged; same asset names, new Windows CUDA digests checked against the downloaded archives, cudart zips unchanged; no model run yet, Mac or CUDA; b13044 moved from b12969 on 2026-12-07: 75 commits; Qwen 4 MTP fixes, a batch larger than n_batch now returns an error instead of aborting, named tool choice in the qwen3-coder parser, CUDA concat and im2col speed-ups, web UI changes; `--help` unchanged; `--version` prints `1.1.1-dev (build 13044, ...)`; new Windows CUDA digests, cudart zips unchanged; installed through the app's installer into a throwaway home with the CUDA 13.5 archive sha256-verified; on the 4090 through the app's engine, 8k context, b12969 -> b13044 with the same text out: Qwen3.6-35B-A3B Q4_K_M 170.5 -> 171.9 tok/s, with MTP 264 -> 263; Qwen4-35B-A3B Q4_K_M 133 -> 134, with MTP 158 -> 156; moved from b12946 on 2026-12-04: 23 commits; adds the Qwen4 architecture (`qwen4_moe`, #33626, commit 74e7f4465), so the Qwen 4 catalogue row (`ggml-org/Qwen4-35B-A3B-GGUF`, 33.5 GB Q4_K_M) loads only from here; new Windows CUDA digests, cudart zips unchanged; installed through the app's installer into a throwaway home with the CUDA 13.5 archive sha256-verified, `--version` reports build 12969; Qwen4-35B-A3B Q4_K_M on the 4090 through the app's engine, 8k context: loads in 22 s, 22.3 GB VRAM, about 132 tok/s warm, about 154 with the MTP sidecar; moved from b12946 on 2026-12-03 (b12858 -> b12946: 88 commits; new architectures Ergo, Apertus v1.5 and clef-omni, no catalog row; Olala chat parser; `--help` unchanged; `--version` now prints `1.1.0-dev (build N, commit H)`; same asset names, new Windows CUDA digests, cudart zips unchanged; installed through the app's installer into a throwaway home, both CUDA 13.5 archives sha256-verified, the CUDA 12.4 zip's digest checked by download; Qwen3.6-35B-A3B Q4_K_M on the 4090, 8k context: 145 to 160 -> 163 to 171 tok/s warm, load 17 to 23 -> 8 to 17 s; Linux CUDA 13.5 archive run in WSL2; b12927 was skipped, b12946 is the newest tag with prebuilt assets; moved from b12675 on 2026-11-30: 183 commits; new architectures `hy_v4_flash`, `minicpm5_moe` and `raon1` plus Inkling 2 DSpark and Inkling 2 Mini DFlash2 drafting, none with a catalog row or draft-map entry (FU-630); `--help` only gains `--ui-agent`; prompt-cache fixes; llama-server now answers 400 to a response format sent with tools, so [request_guards.py](backend_service/helpers/request_guards.py) offers no tool when a schema is asked for, which is what b12675 did; FP8 / NVFP4 GGUF weights now need their scale tensors (no catalog row uses them); same asset names and CUDA versions, new Windows CUDA digests, tagless cudart zips unchanged; installed through the app's installer into a throwaway home with both CUDA 13.5 archives sha256-verified, the CUDA 12.4 zip's digest checked by download; `--version` reports build 12858; Qwen3.6-35B-A3B Q4_K_M on the 4090 through the app's engine, 8k context, b12675 -> b12858: 159 to 173 -> 175 to 180 tok/s decode, with MTP 234 to 277 -> 264 to 299, 20 expert layers in system RAM 86 to 87 -> 88 to 90, load 11 to 15 s on both; moved from b12651 on 2026-11-24: 24 commits, none in the server's flags, chat parsing, reasoning, KV types or speculative decoding; a prompt-cache entry is now kept until its restore succeeds (`server-slot-sched.cpp`), CUDA few-row MMQ quantization no longer divides by zero on all-zero blocks, FLASH_ATTN_EXT gains an indexed bias (CUDA falls back for it), `llama-quantize` gains a target-size / bpw option, Metal NVFP4 and BF16 matmul, web UI changes; same asset names, new Windows CUDA digests, tagless cudart zips unchanged; installed through the app's installer into a throwaway home with both CUDA 13.5 archives sha256-verified, the CUDA 12.4 zip's digest checked by download; `--version` reports build 12675; Qwen3.6-35B-A3B Q4_K_M on the 4090, full GPU, 8k context, flash attention on: 164 tokens/s decode on both b12651 and b12675, load 13.6 s against 6.5 s, FU-616; moved from b12649 on 2026-11-23: two commits, an Inkling chat parser/grammar fix (b12650) and WebGPU ROLL support (b12651); new Windows CUDA digests pinned in `llama_cuda.py`, installed through the app's installer into a throwaway home with both archives sha256-verified, `--version` build 12651, Qwen3.6-35B-A3B Q4_K_M on the 4090 answered at 41.6 tokens/s; moved from b12441 on 2026-11-23, from b12387 on 2026-11-16, from b12317 on 2026-11-14, from b11981 on 2026-11-11; same asset names, new Windows CUDA digests, tagless cudart zips unchanged; CUDA 13 archives are still named `13.5` (no longer `13.4`), so `llama_cuda.py` follows; b12649 prints `--version` as `version: 1.0.0-dev (build N, commit H)`, which `routes/setup/llama_server.py` now also reads; the web UI ships as its own `-ui.tar.gz` asset; adds Inkling 2 Mini, token-aware chat parsing (b12638), `reasoning_effort = none` passed to templates that take it (b12624), a 400 when grammar and `ignore_eos` are both set (b12489, the app sends neither); b12441 added Inkling 2, MiniMax-M3.1, DFlash2 NoPE handling and server fixes; adds everything through b12387, which carried `kolibri1`, `flint`, `glm5-next`, `muse-spark`, `lfm3` since b11981; pinned in [scripts/update-llama-cpp.sh](scripts/update-llama-cpp.sh) `LLAMA_CPP_REF` and [scripts/stage-runtime.mjs](scripts/stage-runtime.mjs) `LLAMA_CPP_TAG`; pin only a tag whose release has the prebuilt assets, b11982 had none when checked) | `git ls-remote --tags https://github.com/ggml-org/llama.cpp 'refs/tags/b1*' \| sort -t/ -k3 -V \| tail -1` |
| llama-server-turbo | `TheTom/llama-cpp-turboquant` | `feature/turboquant-kv-cache` | `git ls-remote https://github.com/TheTom/llama-cpp-turboquant.git refs/heads/feature/turboquant-kv-cache` |
| dflash-mlx | `bstnxbt/dflash-mlx` | tag `v0.1.10`, pinned by commit `9ca0028` in [pyproject.toml](pyproject.toml), `_INSTALLABLE_PIP_PACKAGES` and [scripts/stage-runtime.mjs](scripts/stage-runtime.mjs) (pre-build-check asserts all three match; bump together with the worker glue in [dflash_compat.py](backend_service/dflash_compat.py), [mlx_worker_lifecycle.py](backend_service/mlx_worker_lifecycle.py) and [mlx_worker_speculative.py](backend_service/mlx_worker_speculative.py), which call its private module layout; untagged `main` adds the Qwen3.8 DFlash2 drafts, FU-057) | `git ls-remote --tags https://github.com/bstnxbt/dflash-mlx.git` |
| turboquant-mlx-full | `manjunathshiva/turboquant-mlx` | — | `.venv/bin/pip index versions turboquant-mlx-full 2>/dev/null` |
| DDTree (ported algorithm) | `liranringel/ddtree` | `main` | `git ls-remote https://github.com/liranringel/ddtree.git HEAD` |
| TensorFold 1.x (native binary, CUDA text engine) | `ashhart/TensorFold` | release `v1.4.7` (moved from v1.4.2 on 2026-12-20 on the Mac: macOS archive sha256 checked against its `.sha256`; its `capabilities --json` (now the fixture `tensorfold_caps_macos_1_4_7.json`) adds muse_glimmer(_text), nemochonk, mistral_large5, nanbeige and inkling2_loop_text, and qwen4_moe(_text) / mistral(_contrastive), already in 1.4.2's Mac build, had no row: all now note-only rows; serve gains `--no-pull` (serve fetches a missing model by itself from 1.4.7), which the engine now passes when listed; no model served, the Mac has no small TensorFold checkpoint, and the Linux binary was not run; v1.4.2 moved from v1.4.1 on 2026-12-14 on the native Linux RTX 4090 box: the Linux x86_64 archive sha256-checked and run through the app's engine, Qwen3.5-2B 4-bit gives the same text at about 493 tok/s against 492; the macOS binary was not run; upstream issue #5223 was closed on 1 December; v1.4.1 moved from v1.4.0 on 2026-12-09 on the native Linux RTX 4090 box, owner-approved: the Linux x86_64 archive installed through the app's installer (sha256 from its `.sha256` file), `capabilities --json` (now the CUDA test fixture `tensorfold_caps_cuda_1_4_1.json`) reports chip `nvidia-sm89` with the CUDA backend although the release notes list sm_80/86/110/120/121 only, so the app's gate reads "ready" on the 4090; same 29 families as 1.3.10 and 1.4.0 plus `ernie5_5_moe` (a note-only row here), serve flags only gain new ones; Qwen3.5-2B 4-bit through the app's engine at about 473 tok/s with the same structured-output reply as before; the binary refuses a context window of 4,096 tokens or fewer on the Qwen3.5 family (`error: InvalidQwenPrompt`; 4,128 fails, 4,160 starts; the same on 1.4.0), so the engine raises a smaller ask to 4,224 and says so; v1.4.0 moved from v1.3.10 on 2026-12-07 on the Mac, owner-approved the day it shipped: 2,157 commits, Qwen4 sizing on 64 GB Macs, TFQ V2b packs, a Qwen4 DFlash2 drafter, a CUDA Flash Next crash fix; all three archives sha256-checked against their `.sha256` files, same names and licence set, unpacked by the app's `safe_extract`; the macOS binary's `capabilities --json` (now a test fixture) lists the same 30 types as 1.3.10, only gemma4 / qwen4 / qwen4_exp / qwen4_text gain `exlr8`, and its serve flags only gain new ones; CUDA families read from `cuda_families.zig` (same types, Ripple and Qwen4 formats added), the Linux binary not run, so the 1.3.10 CUDA fixture stays until a WSL2 run; no Windows Vulkan or `mlx_tf` archive any more; no model run on either; v1.3.10 moved from v1.3.8 on 2026-12-07: 655 commits; the Linux x86_64 archive, sha256-checked and run in WSL2 on the RTX 4090 with the app's serve flags, gives the same greedy tokens for Qwen3.5-2B 4-bit at the same speed (about 430 tok/s), and its `capabilities --json` (now the CUDA test fixture) lists the same families, formats and `kernel_sms` as 1.3.8, adding only the serve flags `--check-request` and `--handover`; Metal adds `inkling2` (EXL3; row with a note and no repos, read from `metal.zig`, not run); 1.3.10 also ships a Windows x86_64 Vulkan archive for AMD Radeon GPUs (`vulkan_tf`, a separate engine the app does not run), still no Windows CUDA archive; moved from v1.3.7 on 2026-12-03: CUDA adds `hy_v4_flash` and `sensenova_loop`, tfq5 formats; Metal adds `qwen2` (TFQ5; row with a note and no repos, read from `metal.zig`, not run); LICENSES adds GigaChat4-MIT and drops mlx-omarchy-MIT; the Linux x86_64 archive run in WSL2 on the RTX 4090 gives the same token hash for Qwen3.5-2B 4-bit as 1.3.7; no Windows archive; moved from v1.3.4 on 2026-11-30: same archive names, `LICENSES/` gains `Tencent-Hy-1.0.txt`, the Linux x86_64 archive run in WSL2 on the RTX 4090 serves Qwen3.5-2B 4-bit on sm_89 with the same token hash and speed as 1.3.4 (474 to 484 tok/s) though `kernel_sms` lists 80/86/110/120/121, and its `capabilities --json` is the CUDA test fixture; rows added for the unlisted types, Metal list read from `zig/src/native/metal.zig` and not run, FU-632; upstream issue #5223 (Nemotron 3.5 Lightning drafts corrupt output on Metal) is open; moved from v1.2.9 on 2026-11-23 on Windows without a binary run, FU-561: same archive names and licence set; the CUDA registry adds `muse_spark` (EXL3, two GB10s) and dense `qwen3_5` lists ModelOpt NVFP4 / mixed; Metal adds Hy4-flash (`hy_v4_flash`); new family sources gpt_oss, idol, inkling2, nemo_audio, qwen3_asr, ricursive, uocr; the family rows were not compared with a 1.3.4 `capabilities --json` (needs the Mac or Linux), so unlisted types show as not offered until rows are added; v1.2.9 moved from v1.2.8 on 2026-11-16: speed, an Ollama-style API, `serve --config`, no new or removed families; v1.2.8 added Flint on M5 Macs, listed not offered since it refuses thinking off; Apache-2.0; Linux x86_64 / aarch64 and macOS arm64 archives (the Mac installs and runs this lane too), **no Windows archive**: Windows adopts a source build or a self-hosted archive; pinned in [_tensorfold_native.py](backend_service/inference/_tensorfold_native.py) `NATIVE_VERSION`, bump with the registry in the same file and the family rows in [_tensorfold.py](backend_service/inference/_tensorfold.py) (every `capabilities --json` family has a row; one the app cannot offer has no repos and a `note`, FU-168); the Python 0.6.6 pin below is only the Mac fallback for `native=False` families) | `git ls-remote --tags https://github.com/ashhart/TensorFold.git` |
| Splash (Mac text engine, D0219) | `incoai/splash` | release `1.9.0` (moved from 1.8.1 on 2026-12-20 on the Mac: archive sha256 checked, installed through the app's installer into a throwaway home, Qwen4-35B-A3B Q4_K_M loaded on Splash with DFlash 2 drafting in 39 s and answered at 88 to 98 tok/s on short replies; its `families` adds Muse-Glimmer-1.5-30B, not yet in `FAMILIES` (D0265); a named `tool_choice` must now match the tool's type; 1.8.1 moved from 1.7.8 on 2026-12-14 on Linux without a Mac load; Apache-2.0; the `splash-1.9.0-arm64-macos26.tar.gz` archive, pinned by sha256 in [_splash.py](backend_service/inference/_splash.py) `VERSION` / `ARCHIVE_SHA256`, unpacked into `~/.chaosengine/splash` by [routes/setup/splash.py](backend_service/routes/setup/splash.py); M3 or newer on macOS 26.4+, its own `device-check` decides; serves GGUFs of the families in `FAMILIES` (Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B, Qwen3.8-Flash-Next, Flint, Inkling-2-Mini) when installed and speculative decoding is on, falling back to llama.cpp; on the M4 Max with Qwen4-35B-A3B Q4_K_M it decoded 110 to 341 tok/s against llama.cpp's 73 to 114; releases come almost daily, so a bump needs the archive's new sha256, `engine/splash families` compared with `FAMILIES`, and a real Qwen4 load through the app (E2E phase 1 check `GGUF + Splash DFlash 2`)) | `git ls-remote --tags https://github.com/incoai/splash.git` |
| TensorFold (Python, Mac fallback only) | `ashhart/TensorFold` | commit `cb2ebf0` (= v0.6.6, the last Python release; kept only for the families flagged `native=False`, FU-111; pinned in [scripts/install-tensorfold.sh](scripts/install-tensorfold.sh) `TENSORFOLD_REF` — bump together with the facts in [_tensorfold.py](backend_service/inference/_tensorfold.py)) | `git ls-remote --tags https://github.com/ashhart/TensorFold.git` |
| mflux | `filipstrand/mflux` | release `0.25.0` (moved from 0.24.0 on 2026-12-20 on the Mac: given no `--quantize`, 0.25 loads an mflux-community pre-quantized repo sized to the Mac's memory (another download, other pixels), so the engine passes `--quantize none` there from 0.25 on; adds Ideogram 4.6 dev (not wired); filelock 4.3 or newer; through the app's engine at the same seed, FLUX 3 Image Klein pixel-identical to 0.24 and Iris-3B within 2.6 levels on average, same peak memory; Qwen-Image 2.1, FLUX.2 Klein and MOSS-Image not run, their weights are not on the Mac; the warm worker's Qwen-Image 2.1 handler does not apply 0.25's new VAE decode options; 0.24.0 added Iris-3B, MOSS-Image, Anima and FIBO 2, of which only Iris-3B is wired; requires Pillow 13; pinned in [scripts/install-mflux.sh](scripts/install-mflux.sh) `MFLUX_VERSION` — bump together with the family table in [mflux_engine.py](backend_service/image_runtime/mflux_engine.py)) | `curl -s https://pypi.org/pypi/mflux/json \| python3 -c "import sys,json;print(json.load(sys.stdin)['info']['version'])"` |
| Transformers (stt-gpu add-on, GPU dictation rows) | `huggingface/transformers` | release `5.27.1` in the add-on's own `asr-site` folder (moved from 5.27.0 on 2026-12-14 after every GPU row and the aligner gave identical transcripts and word times on the RTX 4090, 67 entries compared; 5.27.0 moved from 5.26.0 on 2026-12-07 on the Mac without a GPU run: same dependencies, the auto classes and aligner calls the worker uses are unchanged in the wheel, Parakeet only gains a configurable subsampler activation (default relu), `USE_HUB_KERNELS` still honoured; every GPU row and the aligner still need the RTX 4090 run; 5.26.0 moved from 5.25.1 on 2026-12-07 after every GPU row and the aligner gave byte-identical transcripts and word times and the same peak memory on the RTX 4090, dependencies unchanged; moved from 5.24.1 on 2026-12-03 after every GPU row and the aligner gave identical transcripts, word times and peak memory on the RTX 4090; 5.25 needs huggingface-hub 2.4 or newer, so `asr-site` carries huggingface-hub 2.5.0, and turns Hub kernels on by default, so the ASR worker sets `USE_HUB_KERNELS=NO`; moved from 5.24.0 on 2026-11-30, FU-640, and from 5.23.0 on 2026-11-23, FU-562, each after every GPU row and the aligner gave identical transcripts and word times on the RTX 4090; tokenizers 0.23.3, safetensors 0.8.0, accelerate 1.16.0 beside it; pinned in [voice_env_asr.py](backend_service/voice_env_asr.py) `ASR_SITE_PACKAGES`, which also holds the import check's version; the speech GPU add-on keeps Transformers 5.2 for Chatterbox; a bump needs the GPU rows in [voice_stt_cuda.py](backend_service/catalog/voice_stt_cuda.py) re-run, since [voice_worker_asr.py](backend_service/voice_worker_asr.py) calls the auto classes, `processor.decode(..., durations=...)` and the forced aligner's `prepare_forced_aligner_inputs` / `decode_forced_alignment`; the rows' Hugging Face repos are pinned by commit in the same catalog, FU-271) | `curl -s https://pypi.org/pypi/transformers/json \| python3 -c "import sys,json;print(json.load(sys.stdin)['info']['version'])"` |
| GPU runtime set (torch, diffusers, transformers and the rest; Windows and Linux) | PyPI, `download.pytorch.org` | torch `2.15.0` and torchvision `0.29.2` in [_gpu_pins.py](backend_service/routes/setup/_gpu_pins.py), everything else in [gpu_constraints.txt](backend_service/gpu_constraints.txt) (a package the release bundle also carries stays on its `release-constraints.txt` version); bump together after a fresh install into a throwaway folder and real renders on FLUX.2 Klein, FLUX 3 Image Klein, MOSS-Image, LTX-2.3 nf4 and Kandinsky 6.0 | `pip index versions torch --index-url https://download.pytorch.org/whl/cu134` |
| MediaPipe (lip-sync score add-on) | `google-ai-edge/mediapipe` | release `1.5.0` (moved from 1.4.0 on 2026-12-20 on the Mac: five clips with faces scored byte-identical, same dependencies, only VideoTracker renamed MaskTracker, which the score does not call; 1.4.0 moved from 1.3.0 on 2026-12-14: 17 lip-sync clips scored byte-identical; 1.3.0 moved from 1.2.3 on 2026-12-07: a spoken and a sung research take scored byte-identical; same dependencies and wheel platforms) with opencv-python-headless `5.1.0.95`, matplotlib `3.11.2` (MediaPipe imports it), scipy `1.17.1` and soundfile `0.13.1` (with cffi `2.0.0` and pycparser `3.0`, the score's own imports at the `release-constraints.txt` versions, since `-I` hides the bundle's copies, D0165) and their small dependencies, wheels only, `--no-deps --target` into `~/.chaosengine/addons/lipsync-score/site` (D-132); pinned in [lipsync_score_addon.py](backend_service/lipsync_score_addon.py) `PACKAGES`, with the face model `face_landmarker.task` (float16 v1, from `storage.googleapis.com/mediapipe-models`) pinned by SHA-256 in the same file; numpy, Pillow and packaging come from the backend, whose import folders the score appends after the site folder; the score runs as `python -I lip_sync_score.py --site ... --path ...`; bump scipy and soundfile together with `release-constraints.txt` (a test checks they match); a bump needs a known take re-scored to the same numbers (the research takes under the lip-sync experiments) and `tests/test_lipsync_score_addon.py`; opencv 5.1 needs macOS 15 on a Mac | `curl -s https://pypi.org/pypi/mediapipe/json \| python3 -c "import sys,json;print(json.load(sys.stdin)['info']['version'])"` |
| ltx-2-mlx | `dgrauet/ltx-2-mlx` | commit `fb838fb` (main 2026-12-07, v0.18.0 plus 13: attention-mask, STG and guidance-rescale fixes; a negative `--image` frame index is now a guide before the clip, so the end frame is passed as `last`; no dependency change; no render yet; moved from `895201d` = v0.18.0; not on PyPI, installed from the pinned commit into its own venv by [scripts/install-ltx2-mlx.sh](scripts/install-ltx2-mlx.sh) `LTX2_MLX_REF`; bump together with the command line and file names in [ltx2_mlx_runtime.py](backend_service/ltx2_mlx_runtime.py); weights pack `dgrauet/ltx-2.3-mlx-q4`, LTX-2.5 packs are gated) | `git ls-remote https://github.com/dgrauet/ltx-2-mlx.git HEAD` |
| stable-diffusion.cpp (`sd`, image + video GGUF lane, MiniMax H3) | `leejet/stable-diffusion.cpp` | commit `f5917dd` (build 1278, 2026-12-20, moved from `999f489` on 2026-12-20 on the Mac, Metal build: 35 commits, Pika H3 Flex LoRA templates, an FP16 overflow guard in H3 feed-forward layers, Ideogram doc tidy-up; no flag added or removed; the H3 Legacy CLI section and the Kandinsky upscale script unchanged; Qwen-Image 2.1 (Q4_K, 1024 px) through the app within 0.09 of 255 of the old build (max 42), the same speed in direct runs (79 to 103 s against 83 to 89 s at 10 steps); no H3, FLUX 3 Klein or upscale run, and not yet built on CUDA; `999f489` (build 1243, 2026-12-14) moved from `4e1f8e1` on 2026-12-14 on the native Linux RTX 4090 box, CUDA 13.5 build: 30 commits, Ideogram 4.6, Spark and Sol attention, a smaller-tile VAE retry; `--help` only adds `--dgl-input` and new `--attn-type` values and renames the `--lora-apply-mode` values (old names still work, the app passes neither); Qwen-Image 2.1 (Q4_K) and FLUX 3 Klein (Q8) images and the Kandinsky upscales pixel-identical on both builds through the app's engine, same sampling time and peak VRAM; Ideogram 4.6 needs build 1218 or newer (`_MIN_SD_BUILDS` in sdcpp_image_runtime.py); the upscaler's script is adapted from `dgl-templates/kandinsky_imagesr/upscale.dgl`, so a bump also needs one real upscale; the H3 flags the app passes are unchanged, no H3, LTX or other video run; `4e1f8e1` (master-1206 plus 7, 2026-12-09) moved from `682da3a` on 2026-12-09 on the native Linux RTX 4090 box, CUDA 13.5 build: 9 commits, FastWan 2.2 TI2V, Metal RoPE / IM2COL / flash-attention-auto kernels, a Unix-socket server option, weight prefetch across graph segments, an INT8 LoRA merge fix; `--help` identical (160 flags, none added or removed); Qwen-Image 2.1 (Q4_K) and FLUX 3 Klein (Q8) images pixel-identical on the old and the new build through the app's engine, warm 10.1 -> 7.3 s and 4.8 -> 3.8 s; the H3 docs are unchanged between the two commits, no H3 or video run; `682da3a` (master-1204, 2026-12-07) moved from `da1c031` on 2026-12-07 on the Mac: one commit, CUDA INT8 attention and `--attn-type auto|flash|sage|int8|off`; `--fa`, `--flash-attn` and `--diffusion-fa` stay as aliases and every flag the app passes is still in `--help` (Metal build from `build-sdcpp.sh`); no image yet, Mac or CUDA; `da1c031` moved from `95bb623` on 2026-12-07: 30 commits; Qwen-Image 2.1 and FLUX 3 Klein images pixel-identical on the RTX 4090 through the app's engine at the same speed (20.8 s and 5.5 s warm) and peak VRAM, every sampling step still read as progress; `--help` only adds `--autodl`, `--allow-download-dir`, `--allow-download-host` and `--download-threads` (opt-in model downloads the app never passes), so both build scripts set `-DSD_OPENSSL=OFF` and the binary links no TLS library; MiniMax H3 gets lower VRAM (#2537, #2541) with its doc unchanged, no H3 or video run; `95bb623` (master-1173, 2026-12-02) moved from `b3319c0` on 2026-12-03: Qwen-Image 2.1 and FLUX 3 Klein images pixel-identical on the RTX 4090 at the same speed, peak VRAM 15.2 -> 10.9 GB and 11.9 -> 9.2 GB; no flag the app passes was removed, `--dgl-arg` added; a WebM with sound now needs FFmpeg, so the H3 path sets `SD_FFMPEG_PATH` from the app's ffmpeg and refuses without one; no H3 or video run; `b3319c0` (master-1158, 2026-11-30) moved from `3b12781` on 2026-11-30 with no flag removed after Qwen-Image 2.1 and FLUX 3 Klein images came out pixel-identical on the RTX 4090 at the same speed and peak VRAM, no video run; `3b12781` moved from `532d2c1` on 2026-11-24 after the same Qwen-Image 2.1 image came out pixel-identical on the RTX 4090: 28.4 s wall and 17.6 s sampling against 31.0 s and 20.1 s, peak VRAM 15.0 GB on both; the CLI now runs through upstream's Diffusion Graph Language (DGL), which replaced the old CLI pipeline, and #2405 restored the Qwen-Image 2.1 prefix caching whose loss made `0d71f96` 18 % slower (FU-563); `--help` drops 36 flags the app never passed (`--high-noise-*`, `--skip-layer*`, `--slg-scale`, `--ref-image-args`, PhotoMaker, PuLID, IP-Adapter and others) and adds DGL ones (`--script`, `--check`, `--max-ram`); PNGs now embed the DGL script with absolute local model paths, so the image builder passes `--disable-image-metadata`; moved from `5dcfa79` on 2026-11-16, from `3f8527a` on 2026-11-14; has MiniMax H3 video and the H3-Image doc, no H3-Image row; `_build_h3_cli_args` matches the "Legacy CLI" section of the H3 doc; an omitted `--seed` is 42 again (negative is random) and an omitted `--video-frames` takes the library default, so always pass both; `--fa` / `--diffusion-fa` are deprecated aliases of `--flash-attn` there but kept, since older builds lack `--flash-attn`; pinned in [scripts/build-sdcpp.sh](scripts/build-sdcpp.sh) and [scripts/update-sdcpp.sh](scripts/update-sdcpp.sh) `SDCPP_REF`, tests check both match; a bump needs a real Qwen-Image 2.1 sd.cpp image (the `leejet/Qwen-Image-2.1-GGUF-q4k` row's arguments) on the old and the new build, and a fresh read of the H3 flags in `docs/models/minimax_h3.md` against [sdcpp_video_runtime.py](backend_service/sdcpp_video_runtime.py) `_build_h3_cli_args`; release CI does not build `sd`, so `sdCpp` is null in CI bundles) | `git ls-remote https://github.com/leejet/stable-diffusion.cpp.git HEAD` |
| MTPLX (Mac text engine, MTP) | `youssofal/MTPLX` | release `3.1.0` (floor raised 2026-12-20: `quickstart --help` of 3.1.0 has every flag the engine passes, same dependencies and wheel tags; no model load, the Mac's MTPLX packs were removed; 3.0.1 was 2026-12-11; Apache-2.0; [scripts/install-mtplx.sh](scripts/install-mtplx.sh) asks for `mtplx>=3.1.0,<4` in its own venv, so a new Mac install takes the newest 3.x; the floor is the version [mtplx_engine.py](backend_service/inference/mtplx_engine.py) was written for, read from its source on Linux on 2026-12-14 and **not run**; a bump needs its `start` flags read and a real Mac load) | `curl -s https://pypi.org/pypi/mtplx/json \| python3 -c "import sys,json;print(json.load(sys.stdin)['info']['version'])"` |
| vLLM (Linux, its own environment) | `vllm-project/vllm` | release `0.35.0` (2026-12-08; Apache-2.0; pinned in [vllm_venv.py](backend_service/vllm_venv.py) `VLLM_VERSION`, with the packages it was run with in [vllm_constraints.txt](backend_service/vllm_constraints.txt) (torch 2.14.0, transformers 5.25.1, huggingface-hub 2.7.0); installed into `~/.chaosengine/vllm-venv` by [routes/setup/vllm_venv.py](backend_service/routes/setup/vllm_venv.py), never into the shared extras folder, where its torch replaced the GPU runtime's; on the native Linux RTX 4090 box Qwen3-0.6B loaded in 13 to 24 s warm and streamed 380 to 436 tok/s; a bump needs a real install, load, chat and unload, then a new `pip freeze` in the constraints file; the WSL bridge keeps its own pin, 0.33.0, in [vllm_wsl.py](backend_service/routes/setup/vllm_wsl.py)) | `curl -s https://pypi.org/pypi/vllm/json \| python3 -c "import sys,json;print(json.load(sys.stdin)['info']['version'])"` |
| ACE Music V1 Flash (music, own pack) | `ACE-Music/ACE-Music-V1-Flash` | release `v0.3.2` (moved from v0.1.2 on 2026-12-20 on the Mac: the three archives' digests from the release, installed through the app's installer into a throwaway pack folder, a real 20 s song (19.7 s, 48 kHz stereo FLAC, -16 LUFS) in 23 s with the same weights revision; the service now answers only a loopback Host and refuses a POST with another site's Origin, which the client never sends; not run on Linux or Windows; v0.1.2 was 2026-12-13; program Apache-2.0, weights under the ACE Music community licence, which asks for the linked text "ACE Music" on the screens where music is made or played and in the README: keep `licence.attributionUrl` and the README link; the three archives are pinned by sha256 in [music_acemusic_env.py](backend_service/music_acemusic_env.py) `ASSETS`, its own `setup` builds the Python environment from the release's lock file; weights pinned by revision in [music_models.py](backend_service/catalog/music_models.py); a bump needs the new digests, the HTTP calls in [music_acemusic_client.py](backend_service/music_acemusic_client.py) re-read against `docs/API.md` and a real song, `--phases 11`) | `git ls-remote --tags https://github.com/ACE-Music/ACE-Music-V1-Flash.git` |
| ACE-Step 1.5 (music) | `ace-step/ACE-Step-1.5` | commit `2e59c9d` (2026-12-14, a README-only change after `ca1e85f`, so the lock and `dit_generate` are unchanged; `ca1e85f` was 2026-08-29, 21 commits after `v0.1.8`; installed on demand into `~/.chaosengine/music-venv` by [music_env.py](backend_service/music_env.py) `ACE_REF` from [music_requirements.txt](backend_service/music_requirements.txt), exported from that commit's `uv.lock`, and the commit archive's sha256 in `ACE_ARCHIVE_SHA256` (pip checks it); bump all three together and re-run the step-hook test, which guards the private `dit_generate.tqdm` name; weight revisions are pinned in [music_models.py](backend_service/catalog/music_models.py)) | `git ls-remote https://github.com/ace-step/ACE-Step-1.5.git HEAD` |
| stable-audio-3 (sounds, Stable Audio 3) | `Stability-AI/stable-audio-3` | commit `4007b6f` (2026-11-25; moved from `790793b` on 2026-11-30, only README and prompting-guide links changed, FU-641; MIT, not on PyPI; installed `--no-deps` from the commit archive into the sounds venv by [music_sound_env.py](backend_service/music_sound_env.py) `SA3_REF`, checked by pip against `SA3_ARCHIVE_SHA256` (recompute on a bump); every library it imports is pinned in [sound_requirements.txt](backend_service/sound_requirements.txt); bump together with [music_worker_stableaudio.py](backend_service/music_worker_stableaudio.py), which calls `loading_utils.load_diffusion_cond` and `StableAudioModel.generate`; weight revisions are pinned in [music_models.py](backend_service/catalog/music_models.py), FU-274) | `git ls-remote https://github.com/Stability-AI/stable-audio-3.git HEAD` |
| FlashVSR+ (video upscale quality tier, D0145) | `OpenImagingLab/FlashVSR_Plus` | commit `b515ffc` (2026-11-17; Apache-2.0, not on PyPI; downloaded as the commit archive into `~/.chaosengine/addons/video-upscale-quality/code` by [quality_addon.py](backend_service/video_upscale/quality_addon.py) `FLASHVSR_REF`, checked against `CODE_TREE_SHA256`, a digest of the archive's files that must be recomputed on a bump; its venv pins torch `2.7.1+cu128` and, on Windows, `triton-windows==3.3.1.post21` (tied to the torch minor version, bump both) in [quality_requirements.txt](backend_service/video_upscale/quality_requirements.txt); the Turbo weights `ruchangyao/FlashVSR_plus` are pinned by revision `46b7952` and SHA-256 in [video_upscale_models.py](backend_service/catalog/video_upscale_models.py); [quality_worker.py](backend_service/video_upscale/quality_worker.py) calls `build_inference_pipeline`, `InferenceRequest(lq_video=...)`, `stream_config_for_mode` and wraps the DiT's `forward_stream`, so a bump needs a real run, `--phases 27`) | `git ls-remote https://github.com/OpenImagingLab/FlashVSR_Plus.git HEAD` |
| TriAttention | `WeianMao/triattention` | commit `ee5e2f8` (moved from `a4bc3c8` on 2026-11-30: a faster HF-path key score (`methods/pruning_utils.py`, same top-k on the RTX 4090) and a `scripts/calibrate.py` fix that applies QK-norm, so stats files made earlier for Qwen3-family models should be remade; `vllm/` and `mlx/` are byte-identical, FU-642; pinned in [pyproject.toml](pyproject.toml) `[triattention]` and `_INSTALLABLE_PIP_PACKAGES`, vLLM path only (the MLX path was dropped, B0094); pre-build-check asserts both match) | `git ls-remote https://github.com/WeianMao/triattention.git HEAD` |
| Chatterbox (CUDA speech) | `resemble-ai/chatterbox` | commit `ab55923` (installed with `--no-deps --force-reinstall` into the voice venv by `voice_env.CHATTERBOX_PACKAGE`; PyPI's 0.1.7 has no Multilingual V3, so move back to a PyPI pin once a release carries `t3_model`; Japanese readings come from fugashi + unidic-lite in `voice_ja.py`, never GPL pykakasi) | `git ls-remote https://github.com/resemble-ai/chatterbox.git HEAD` |
| Playwright (E2E, dev only) | `microsoft/playwright` | exact `1.66.1` in [e2e/package.json](e2e/package.json) (own lockfile; the app's `package.json` has no Playwright; bump `@playwright/test`, then `npx playwright install chromium --only-shell`; never `@playwright/mcp`; conditions in `research/playwright-security.md` in the private ProjectHub) | `npm view @playwright/test version` |

**Upstream freshness.** `.venv/bin/python scripts/check-upstreams.py` compares every pin in this table (and the TensorFold families the binary serves against our rows) with the newest release. It reports only and never blocks; `pre-build-check` and the release workflow run it. Bump what is behind, or write down why not (FU-169).

**Security and freshness audit.** `.venv/bin/python scripts/audit-dependencies.py` checks every pinned Python package (`release-constraints.txt`), Rust crate (`src-tauri/Cargo.lock`) and npm package (`package-lock.json`) against osv.dev, and lists what is behind the newest release. Run it before every release; `pre-build-check` runs it and the release workflow runs it before building anything (needs network).
- [ ] No high or critical advisory in a shipped package. Fix it (re-freeze the constraints with `scripts/freeze-release-constraints.py` after upgrading in the test environment), or accept it on purpose in `scripts/dependency-audit-ignore.json` with a reason and an expiry date (an expired entry blocks again).
- [ ] Read the "Out of date" list. It never blocks, but upgrade what you can test: major versions behind are listed first.

### 4. Cache Strategy Health
- [ ] Native strategy `llama_cpp_cache_flags()` only emits standard types: `f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1`
- [ ] TurboQuant strategy returns `required_llama_binary() == "turbo"`
- [ ] Legacy `chaosengine` + `rotorquant` ids coerce to `turboquant` via `registry.resolve_legacy_id`
- [ ] DFlash `_COMMUNITY_PREFIXES` includes all common model repo prefixes
- [ ] New model families added to `DRAFT_MODEL_MAP` if draft checkpoints exist

### 5. Desktop Packaging
- [ ] `scripts/stage-runtime.mjs` stages both `llama-server` and `llama-server-turbo` if available
- [ ] Manifest includes `llamaServerTurbo` field
- [ ] The release bundle's `runtime-*.manifest.json` has `llamaServer` set and an empty `warnings` list (a null `llamaServer` means the prebuilt download failed; FU-107)
- [ ] The runtime archive stages the Setup installers: `tar -tzf src-tauri/resources/embedded/runtime-*.tar.gz | grep backend/scripts` lists `install-mflux.sh`, `install-ltx2-mlx.sh`, `install-mtplx.sh`, `install-tensorfold.sh` and the turbo server builders `build-llama-turbo.sh` / `build-llama-turbo.ps1` (FU-104, B1345)
- [ ] `src-tauri/src/backend.rs` sets `CHAOSENGINE_LLAMA_SERVER_TURBO` env var
- [ ] The runtime archive carries `licenses/` with `THIRD_PARTY_NOTICES.md` and the licence text of each staged binary (`llama.cpp.txt`, `llama-cpp-turboquant.txt`, `stable-diffusion.cpp.txt`)
- [ ] `release-constraints.txt` matches the tested environment: after any dependency upgrade, rerun `.venv/bin/python scripts/freeze-release-constraints.py` and commit the file (release builds install with `-c release-constraints.txt`; without it v0.9.8 shipped huggingface_hub 2.2 / mlx 0.32 / transformers 5.20 against a 1.33 / 0.31 / 5.5 test environment)

### 6. Localization (i18n)
- [ ] `npm run i18n:validate` passes — every locale parity check + ICU syntax compile + orphan key scan
- [ ] No hardcoded user-facing strings introduced in this release (`npm run i18n:extract` adds no key to its "used but NOT in en catalog" list; it reads each file's `useTranslation` namespace, and the only keys listed there by design are those of local `t` wrappers that add a prefix, as in `VoiceSetupCard.tsx`)
- [ ] All 10 shipping locales (`en`, `zh-CN`, `zh-TW`, `ja`, `de`, `ru`, `ko`, `fr`, `es`, `pt-BR`) reach ≥95 % coverage; missing keys auto-fall back to `en` at runtime
- [ ] `backend_service/locales/*/LC_MESSAGES/messages.mo` compiled via `pybabel compile`
- [ ] `src-tauri/locales/*.yml` updated for any new menu / tray strings
- [ ] Pseudo-locale `en-XA` smoke-tested for layout clipping on Setup + Diagnostics tabs (widest text surface)
- [ ] CJK font fallback stack present in `styles.css` (Apple Silicon + Windows + Linux paths)
- [ ] Per-feature translation workflow followed: new en-only strings ship with `null` placeholders in other locales (runtime falls back to `en`); follow-up PR fills translations (see FU-042+ tracker rows for cadence)

---

## Follow-Ups Tracker

Follow-ups are backlog items in ProjectHub since 2026-11-18: FU-123 is now B0123
(`hub backlog show B0123`). Add one with `hub backlog add "Title" --type followup` when you defer work,
and close it with `hub backlog set B0123 --status done --note "..."` when you ship.
The old FOLLOW_UPS.md now lives in the private hub, frozen.

---

## Testing Requirements

### When Modifying These Areas, Run These Tests:

| Area | Test File(s) | Command |
|------|-------------|---------|
| Cache strategies (`cache_compression/`) | `test_cache_strategies.py` | `pytest tests/test_cache_strategies.py -v` |
| DFlash / speculative decoding | `test_dflash.py` | `pytest tests/test_dflash.py -v` |
| Inference / llama.cpp / binary routing | `test_inference.py` | `pytest tests/test_inference.py -v` |
| Setup routes / install endpoints | `test_setup_routes.py` | `pytest tests/test_setup_routes.py -v` |
| Backend services | `test_services.py` | `pytest tests/test_services.py -v` |
| Backend API routes | `test_backend_service.py` | `pytest tests/test_backend_service.py -v` |
| TensorFold engine (registry / routing / installer / engine vs stub server) | `test_tensorfold_*.py` | `pytest tests/test_tensorfold_registry.py tests/test_tensorfold_routing.py tests/test_tensorfold_setup.py tests/test_tensorfold_engine_integration.py -v` |
| TensorFold 1.x native engine (platform keys, release assets, GPU gate, registry, serve command, safe unpack, installer, routing) | `test_tensorfold_native.py` | `pytest tests/test_tensorfold_native.py -v` |
| Voice I/O (lanes, voice venv, worker protocol, routes, text clean-up) | `test_voice_io.py`, `test_voice.py` | `pytest tests/test_voice_io.py tests/test_voice.py -v` |
| Vendored MLX architectures (Kolibri 1) + reasoning-effort template switch | `test_mlx_models.py` | `pytest tests/test_mlx_models.py -v` |
| Release bundle staging (Setup installer scripts) | `test_stage_runtime_scripts.py` | `pytest tests/test_stage_runtime_scripts.py -v` |
| Agent bridge (`/mcp` tools, access switch, shared job queue, stdio relay, output metadata) and Storyboard (project store, timeline, routes, storyboard tools) | `test_mcp_bridge.py`, `test_mcp_relay.py`, `test_job_queue.py`, `test_output_metadata.py`, `test_agent_files.py`, `test_media_input.py`, `test_storyboard_store.py`, `test_storyboard_timeline.py`, `test_storyboard_routes.py`, `test_storyboard_tools.py` | `pytest tests/test_mcp_bridge.py tests/test_mcp_relay.py tests/test_job_queue.py tests/test_output_metadata.py tests/test_agent_files.py tests/test_media_input.py tests/test_storyboard_store.py tests/test_storyboard_timeline.py tests/test_storyboard_routes.py tests/test_storyboard_tools.py -v` |
| Project lead and its Keep going controller for Studio Projects (lead thread and guard, ready check, lead routes, run controller, stop rules, nudge text, persistence and Carry on, render grant, GPU swap; the lead screens) | `test_lead_session.py`, `test_keep_going_*.py`, `src/features/storyboard/__tests__/lead.test.tsx`, `src/features/chat/__tests__/keepGoing.test.tsx`, `e2e/tests/55-project-lead.spec.ts` | `pytest tests/test_lead_session.py tests/test_keep_going_controller.py tests/test_keep_going_state.py tests/test_keep_going_integration.py tests/test_keep_going_recovery.py tests/test_keep_going_swap.py -v`, `npm test`; live backend: `./scripts/e2e_test_suite.py --phases 7` (check `Project lead API`) |
| Shot list templates (B1492: trailer, dialogue scene and music video laid out in app code and checked, music video cut to the song's sections and beats, the writer filling slots, Overview's Shot list row, runs writing shots from the template, the lead's Start fixing the checks once; E2E phase 7 check `Studio flow: shot list templates`) | `test_shot_templates.py`, `test_e2e_shot_templates.py`, `test_shot_checks.py`, `src/features/storyboard/flow/overview/__tests__/templates.test.tsx`, `e2e/tests/70-shot-templates.spec.ts` | `pytest tests/test_shot_templates.py tests/test_e2e_shot_templates.py tests/test_shot_checks.py tests/test_storyboard_plan.py -v`, `npm test`; live backend: `./scripts/e2e_test_suite.py --phases 7` |
| Shot variations (more pictures or more clips of a shot, 1, 2 or 4; the batch turn; `remove_takes`; the size rule and the step clock; discarded takes' files freed once no Undo reaches them (B1510); the Variations panel, the shot card, the viewers' take footer, the Shots page rows, the Board; E2E phase 10 check `Shot variations`) | `test_storyboard_variations.py`, `test_e2e_shot_variations.py`, `test_take_files.py`, `src/features/storyboard/variations/__tests__/*`, `e2e/tests/57-shot-variations.spec.ts` | `pytest tests/test_storyboard_variations.py tests/test_e2e_shot_variations.py tests/test_take_files.py tests/test_storyboard_redo.py tests/test_storyboard_queue.py -v`, `npm test`; live backend: `./scripts/e2e_test_suite.py --phases 10` |
| Video upscale quality tier (FlashVSR+ add-on installer and pinned fetches, worker request, warm-up and 128 grid, segment loop, fit gates, routes; E2E phase 27) | `test_video_upscale_quality.py`, `test_e2e_video_upscale_quality.py` | `pytest tests/test_video_upscale_quality.py tests/test_e2e_video_upscale_quality.py tests/test_video_upscale_jobs.py tests/test_video_upscale_routes.py -v`; real run: `./scripts/e2e_test_suite.py --phases 27` |
| Lip sync (runtime, takes, sync score maths, the sync-scoring add-on and its Setup routes) | `test_lipsync.py`, `test_lipsync_takes.py`, `test_lip_sync_score.py`, `test_lipsync_score_addon.py` | `pytest tests/test_lipsync.py tests/test_lipsync_takes.py tests/test_lip_sync_score.py tests/test_lipsync_score_addon.py -v` |
| Request guards (chat settings, pipeline kwargs, sizes and frames, STT language fallback) | `test_request_guards.py`, `test_voice_library.py` | `pytest tests/test_request_guards.py tests/test_voice_library.py -v` |
| Splash Mac engine (family match, draft discovery, serve command, routing and llama.cpp fallback, pinned install) | `test_splash.py`, `src/components/__tests__/SplashLaunchControl.test.ts` | `pytest tests/test_splash.py -v`; real load: `./scripts/e2e_test_suite.py --phases 1` (check `GGUF + Splash DFlash 2`) |
| vLLM on native Linux (own environment, install job, server engine, routing, TriAttention text) | `test_vllm_venv.py`, `test_vllm_wsl_engine.py`, `src/features/settings/VllmPanel.test.tsx`, `src/api.vllmInstall.test.ts` | `pytest tests/test_vllm_venv.py tests/test_vllm_wsl_engine.py -v`, `npm test`; real load: `./scripts/e2e_test_suite.py --phases 1` (check `vLLM in its own environment, Linux`) |
| Film sound layers (B1491: clip sound levelled and checked for held notes, music in a clip muted unless kept, one ambience bed per scene from the sound model or the scene's clip sound, music and ambience dipped under the spoken lines from their times, layer volumes; the Timeline's sound card, the clip music note, Do the rest's ambience row; E2E phase 7 check `Studio flow: sound layers`) | `test_storyboard_sound_layers.py`, `test_e2e_sound_layers.py`, `src/features/storyboard/sound/__tests__/sound.test.tsx`, `e2e/tests/69-sound-layers.spec.ts` | `pytest tests/test_storyboard_sound_layers.py tests/test_e2e_sound_layers.py tests/test_storyboard_audio_defaults.py tests/test_storyboard_timing_mix.py -v`, `npm test`; live backend: `./scripts/e2e_test_suite.py --phases 7` |
| Lines said in the clip (D0260: a visible speaker's line written into the clip prompt with their voice words, narrator and off-screen lines spoken by a voice, the clip's speech checked by speech-to-text with one remake, the clip's own sound kept and music and ambience dipped under its lines, Speak it with a voice instead and Remake clip; Cast's voice words, Timeline's Voice card, Export's check; a voice picked only for lines a voice speaks and only one that fits the character's age and sex, else Describe a voice or a Cast note (bug N); E2E phase 7 checks `Studio flow: lines said in the clip` and `Studio flow: voices that fit`) | `test_clip_lines.py`, `test_e2e_clip_lines.py`, `test_e2e_voice_fit.py`, `src/features/storyboard/voices/__tests__/clipLines.test.tsx`, `e2e/tests/71-lines-in-clip.spec.ts` | `pytest tests/test_clip_lines.py tests/test_e2e_clip_lines.py tests/test_e2e_voice_fit.py tests/test_storyboard_sound_layers.py tests/test_storyboard_voices.py tests/test_line_fit.py -v`, `npm test`; live backend: `./scripts/e2e_test_suite.py --phases 7` |
| Music video fixes (B1567 to B1577: a non-human cast picture worded by its kind, each shot's song time and lyric in the writer's ask, a lone lead not pasted into shots that do not name them, the checks keeping a beat cut, shot frames placed along the song, no ambience bed under a song with no lines, Carry on with no writer, lyrics with a song attached by path and Write them down from the song, a new music video opening on its Song stage; run 2, B1581 to B1585: no spoken lines from the writer or agent and no line fit stretch in a film cut to its song, no voice or ambience from Do the rest over the song, Export's Back to the song alone for a project already stretched, a music video's cast kept to the lead and the brief's names, no Script Editor banner on macOS (the app bounces its Dock icon), lyrics beside the song's file path; E2E phase 7 check `Studio flow: music video fixes`) | `test_e2e_music_video_fixes.py`, `test_song_film_lines.py`, `test_storyboard_candidates.py`, `test_shot_templates.py`, `test_do_the_rest.py`, `test_shot_checks.py`, `test_storyboard_assemble.py`, `test_storyboard_song.py`, `src/features/storyboard/__tests__/lead.test.tsx`, `e2e/tests/05-storyboard.spec.ts` | `pytest tests/test_e2e_music_video_fixes.py tests/test_song_film_lines.py tests/test_storyboard_candidates.py tests/test_shot_templates.py tests/test_do_the_rest.py tests/test_shot_checks.py tests/test_storyboard_assemble.py tests/test_storyboard_song.py tests/test_storyboard_sound_layers.py -v`, `npm test`; live backend: `./scripts/e2e_test_suite.py --phases 7` |
| Picture check of finished clips (D0234, B1476: eight frames of each new clip judged by the loaded chat model when it sees pictures, the take's `look` record, fail soft; the Clips step's label with Remake clip; one remake by the app in the lead's Keep going run; E2E phase 7 check `Studio flow: picture check of finished clips`) | `test_look_check.py`, `test_e2e_look_check.py`, `src/features/storyboard/flow/clips/__tests__/ClipLookNote.test.tsx` | `pytest tests/test_look_check.py tests/test_e2e_look_check.py -v`, `npm test`; live backend: `./scripts/e2e_test_suite.py --phases 7` |
| LTX-2.3 MLX engine (ltx-2-mlx) routing, catalog, command line | `test_ltx2_mlx_runtime.py` | `pytest tests/test_ltx2_mlx_runtime.py -v` |
| Image upscale (Kandinsky ImageSR 2.0: script, tiles, size and memory limits, route, previews) and the Ideogram 4.6 row | `test_image_upscale.py`, `test_new_media_rows.py`, `src/features/images/__tests__/ImageUpscaleDialog.test.tsx` | `pytest tests/test_image_upscale.py tests/test_new_media_rows.py -v`, `npm test` |
| Music (ACE-Step and ACE Music catalog and fit, music venv, worker protocol, client cancel, library and FLAC tags, routes, `make_music`) | `test_music_*.py`, `src/features/music/__tests__/*.test.tsx` | `pytest tests/test_music_acemusic.py tests/test_music_catalog.py tests/test_music_env.py tests/test_music_worker.py tests/test_music_client.py tests/test_music_library.py tests/test_music_routes.py -v` |
| MLX worker pipe, loads that never download, Stop during a load, the model a new chat gets | `test_jsonrpc_stream.py`, `test_load_without_download.py`, `src/utils/__tests__/chat.test.ts` | `pytest tests/test_jsonrpc_stream.py tests/test_load_without_download.py -v`, `npm test` |
| llama.cpp MTP/DFlash 2 drafter order, draft acceptance parsing, native q8_0/q4_0 KV (FU-178) | `test_llama_fu178.py` | `pytest tests/test_llama_fu178.py -v` |
| llama.cpp mixture-of-experts expert offload (`--n-cpu-moe` arguments, split and fit math, memory check, FU-550) | `test_moe_offload.py` | `pytest tests/test_moe_offload.py -v` |
| Cross-strategy E2E matrix runner | `test_cache_strategy_matrix_runner.py` | `pytest tests/test_cache_strategy_matrix_runner.py -v` |
| Cache speed calibration script | `test_calibrate_cache_speed.py` | `pytest tests/test_calibrate_cache_speed.py -v` |
| Dependency audit script (CVSS scoring, accepted risks, exit codes) | `test_audit_dependencies.py` | `pytest tests/test_audit_dependencies.py -v` |
| Overnight review features (Benchmarks and Conversion, Fine-Tuning adapters, Server Activity model events, GGUF or MLX read from the files, routing from the model's path); E2E phases 211, 212 and 214 to 216 (review group 21, one key per stream) | `test_benchmark_eval.py`, `test_benchmark_cancel.py`, `test_job_progress.py`, `test_conversion_helpers.py`, `test_conversion_quality.py`, `test_finetuning_helpers.py`, `test_model_events.py`, `test_gguf_routing.py`, `test_routing_hints.py`, `test_route_contracts.py` | `HOME=$(mktemp -d) pytest tests/test_benchmark_eval.py tests/test_benchmark_cancel.py tests/test_job_progress.py tests/test_conversion_helpers.py tests/test_conversion_quality.py tests/test_finetuning_helpers.py tests/test_model_events.py tests/test_gguf_routing.py tests/test_routing_hints.py tests/test_route_contracts.py -v`; real models: `./scripts/e2e_test_suite.py --phases 211,212,214,215,216` |
| Chat Models Hugging Face search (Hub requests and rate limit, kinds, quant grouping and per-size download selection, disk space check, README clean-up; the table, repo panel and link pasting; E2E phase 0 check `Hugging Face search`) | `test_hub_models.py`, `src/features/models/__tests__/ChatModelsPage.test.tsx` | `pytest tests/test_hub_models.py -v`, `npm test` |
| Model advice (what pictures each row takes, quality ranks per job in `catalog/advice.py`, the best and faster pick for a computer, Automatic in a film, the pickers' line and notice, the Voice Studio marks, no computer named in text people read; E2E phase 0 check `model advice`) | `test_picture_input.py`, `test_model_advice.py`, `test_e2e_model_advice.py`, `test_no_owner_hardware_text.py`, `src/features/voice/__tests__/voiceAdvice.test.tsx`, `src/components/__tests__/ModelAdvice.test.tsx`, `src/features/storyboard/__tests__/filmModelAdvice.test.tsx`, `e2e/tests/56-model-advice.spec.ts` | `pytest tests/test_picture_input.py tests/test_model_advice.py tests/test_no_owner_hardware_text.py tests/test_e2e_model_advice.py -v`, `npm test` |
| Colour match and finish for Studio Projects (Lab transfer and clamps, scenes and references, per-shot LUT in the shot encode, grain, before/after frames; the Export step's Colour group; E2E phase 16 check `colour match`) | `test_storyboard_colour.py`, `src/features/storyboard/colour/__tests__/colour.test.tsx`, `e2e/tests/67-colour-finish.spec.ts` | `pytest tests/test_storyboard_colour.py -v`, `npm test`; live backend: `./scripts/e2e_test_suite.py --phases 16` |
| Colour theme (D0269: System, Dark or Light in Settings > General > Appearance, the `theme` setting, the page marked before the first paint, the light palette's contrast, the desktop window's colour at startup; E2E phase 7 check `theme round trip`) | `test_theme_setting.py`, `src/hooks/__tests__/useTheme.test.ts`, `src/features/settings/AppearancePanel.test.tsx`, `e2e/tests/72-light-theme.spec.ts` | `pytest tests/test_theme_setting.py -v`, `npm test`, `cargo test --manifest-path src-tauri/Cargo.toml settings` |
| Frontend API client | `src/api.test.ts` | `npm test` |
| Frontend utilities | `src/utils/__tests__/*.test.ts` | `npm test` |

### Minimum Test Expectations
- All existing tests must pass — zero regressions
- New backend features should include at least basic happy-path tests
- Cache strategy changes must test `llama_cpp_cache_flags()` returns valid types
- New API endpoints need at least a shape/contract test

### Cross-strategy E2E matrix runner

`scripts/cache-strategy-matrix.py` sweeps every supported (cache strategy
× spec-dec method × representative model) combination through a running
backend on port 8876 and writes a CSV + Markdown report to
`~/.chaosengine/test-results/`. It also asserts the **FU-030 legacy
alias coercion** — requests with `cacheStrategy=chaosengine` /
`cacheStrategy=rotorquant` must come back loaded as `turboquant`, and
the runner exits with code 2 if either regresses.

```
# Quick smoke (~5 min on M-series; CI-friendly)
.venv/bin/python scripts/cache-strategy-matrix.py --quick

# Full sweep (~20 min; gates a release)
.venv/bin/python scripts/cache-strategy-matrix.py
```

The runner skips cells where the strategy isn't installed, the
turbo binary is missing, the model isn't in the local library, or
the spec-dec method isn't supported on the chosen backend — so a
fresh CI box reports honest skip reasons rather than failing.

---

## Code Quality Guidelines

These rules came out of the v0.7.6 → v0.8.0 refactor + audit. Apply them
to every PR that touches a backend module > 500 LOC, a hook > 400 LOC,
or any file that mutates worker subprocess / file-system / network
state. Skip on trivial typo fixes, doc-only edits, and one-line bug
patches.

### Performance

- **Lazy-import heavy deps.** `torch`, `diffusers`, `mlx`, `mlx_lm`,
  `mlx_vlm`, `transformers`, `nunchaku`, `bitsandbytes`, `huggingface_hub`,
  `gguf` are all multi-second imports. Put them inside the function that
  needs them, not at module top, unless the file is *only* loaded when
  inference is about to run. Backend startup target: `python -X importtime
  backend_service.app` < 2 s.
- **Process isolation for memory hogs.** Models > 1 GB stay in subprocess
  workers (MLX worker, sd-cli, longlive engine). Never load them in the
  FastAPI parent — a stuck pipeline takes the whole backend down with it.
- **Always release before reload.** Before swapping models, call the
  engine's `unload_model()` (or equivalent) so the OS reclaims the RAM
  before the next snapshot is mapped in. Two 47 GB workers = a 96 GB RAM
  exhaustion bug, not a feature.
- **No re-render thunder in React.** New object literals in `useMemo` /
  `useState` initialisers without a stable dep array are silent
  performance killers. Run the React Profiler on any tab > 200 LOC of
  state before shipping.
- **Profile before optimizing.** Don't rewrite a hot path on intuition —
  capture a number first (`scripts/perf-baseline.py`, the React Profiler,
  `python -X importtime`), then validate the win against
  `PERF_BASELINE.md`'s ±5 % gate.

### Security

- **Treat user-controlled paths as hostile.** Anything that comes from a
  request body, a settings file, an env var, or a Hub catalog entry
  must go through `pathlib.Path` + `.resolve()` + a parent-prefix check
  before being passed to `open()` / `subprocess.run` / `shutil.copy`.
  Never `os.path.join` a user string into a system path.
- **List-form subprocess only.** `subprocess.run([bin, *args])` — never
  the shell-string form. No `shell=True`. Quote nothing — let `subprocess`
  do the escaping.
- **No secrets in source.** No HF tokens, no API keys, no bearer tokens,
  no signed URLs in `*.py`, `*.ts`, `*.rs`, `*.toml`, or `*.md`. Use the
  Settings store + `keyring` / Tauri secure storage for runtime secrets.
  CI builds get keys from GitHub secrets, not commits.
- **Validate at the boundary, trust internally.** Pydantic models on the
  FastAPI request edge + `serde` on the Tauri IPC edge + Zod on the
  frontend fetch wrapper. Once the value is past the boundary, internal
  helpers don't need defensive `if not isinstance(...)` re-checks — the
  type system carries the guarantee.
- **GGUF / safetensors are user data.** They can be malicious archives
  on a snapshot a user pasted in. Always load with `local_files_only=True`
  when probing, and surface gated/404 errors as user-readable messages,
  not raw `HfHubHTTPError` traces.

### Modularisation

- **File-size soft caps.** Backend modules > 600 LOC, hooks > 400 LOC,
  components > 500 LOC, Rust modules > 800 LOC are a refactor signal —
  not an automatic block, but a prompt for the next change to extract
  before adding. The v0.8.0 pattern is: pull a coherent subset into a
  sibling module taking dependencies as kwargs, leave thin wrappers in
  the original site, re-export so test mock paths and existing imports
  don't break.
- **Single-purpose modules.** A file's docstring should fit in one
  paragraph. If you can't summarise what it does without "and also …",
  split it. Bundle by *responsibility*, not by *type* (don't dump every
  helper into `helpers.py`).
- **Re-exports preserve call sites.** When extracting from a module that
  has external callers, re-export the moved symbol from the original
  module path. Tests that patch `module._private` keep patching, imports
  in other packages keep working, and the diff stays surgical.
- **No premature abstraction.** Three similar lines is fine. Don't create
  a `BaseEngine` / `Strategy` / `Plugin` interface for two callers — wait
  until there are five. Half-finished abstractions cost more than copies.
- **Cross-platform from the first line.** `pathlib.Path` (Python),
  `PathBuf` (Rust), `path.posix` vs `path.win32` (Node). Never hardcode
  `/tmp`, `~/.cache`, or `\\` — use the platform-aware primitive.

### When to refactor vs ship

- Bug fix → ship the surgical patch, leave the surrounding module alone.
- Feature add → if the target file is already over the soft cap, do an
  extract pass before adding. Otherwise add inline.
- Refactor pass → bundle multiple extracts in a single PR with a clear
  phase number.

## Development Patterns

### Python Backend
- Routes use `FastAPI APIRouter` with type hints
- State accessed via `request.app.state.chaosengine`
- Tests use `unittest.TestCase` + `fastapi.testclient.TestClient`
- Mock runtime with `FakeRuntime` pattern from `test_backend_service.py`

### TypeScript Frontend
- Tests use `vitest` with `vi.mock()` / `vi.stubGlobal()`
- Factory helpers (`makeVariant()`, `makeSession()`) for test data
- API mocking via `vi.stubGlobal("fetch", mockFn)`

### Adding New Dependencies
1. Check licence (MIT/Apache 2.0/BSD only)
2. Add to `THIRD_PARTY_NOTICES.md`
3. If pip package: add to `_INSTALLABLE_PIP_PACKAGES` in `backend_service/routes/setup/__init__.py`
4. If system binary: add to `_installable_system_packages()` in `backend_service/routes/setup/__init__.py`
5. Add update-check entry to the upstream dependency table above

---

## Environment Variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `CHAOSENGINE_LLAMA_SERVER` | Override standard llama-server path | Auto-detected |
| `CHAOSENGINE_LLAMA_SERVER_TURBO` | Override turbo llama-server path | `~/.chaosengine/bin/llama-server-turbo` |
| `CHAOSENGINE_MLX_PYTHON` | Override Python for MLX | `.venv/bin/python` |
| `CHAOSENGINE_LLAMA_BIN_DIR` | Override llama.cpp build dir for staging | `../llama.cpp/build/bin/` |

---

## Writing style for code and copy

Code, comments, UI text, docs and commit messages describe ChaosEngineAI in
its own terms. Don't name or compare against other end-user AI apps there,
even when they run the same models. Looking at how other tools solve a
problem is normal research: keep those notes in the private hub, and in the
repo describe only what we built and why.

Naming these is fine:
- Model names and their authors (*"FLUX.1-schnell"*, *"Wan 2.1"*,
  *"Lightricks reference defaults"*, *"Wan-AI model card"*). When citing
  reference defaults, credit the model author rather than a tool that
  exposes them.
- Hugging Face namespaces (``lmstudio-community/...``, ``mlx-community/...``).
- Open-source libraries we ship or call (``llama.cpp``,
  ``stable-diffusion.cpp``, ``mlx-video``).
- Client programs in setup snippets only (D0181): Settings > Integrations
  and Server > Connect may name the program being connected, since the steps
  need it. Elsewhere describe it by function (*"a web chat front end"*,
  *"an editor extension"*).
