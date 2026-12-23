# ChaosEngineAI — Project Guide

**Project hub:** private, in ProjectHub, outside this repository (since 2026-11-18). Read the briefing given at session start (or run `hub context`) first: status, open decisions, work in progress. Log decisions with `hub decision add`, deferred work with `hub backlog add --type followup`, and add `hub status update` after each batch. Progress logs, plans, research and review reports (the old `docs/hub/`, `docs/progress/`, `docs/plans/`, `docs/research/`) moved there too. The old `FOLLOW_UPS.md` is archived in the hub.

## Read when needed

| File | Read it when |
|------|--------------|
| [docs/agents/area-tests.md](docs/agents/area-tests.md) | you changed code and need its test command (search for the area, do not read it whole) |
| [docs/agents/upstream-pins.md](docs/agents/upstream-pins.md) | you bump, add or remove an external dependency |
| [docs/agents/release-checklist.md](docs/agents/release-checklist.md) | you prepare a release, or changed an area its table names |
| [docs/agents/code-quality.md](docs/agents/code-quality.md) | you touch a backend module > 500 LOC, a hook > 400 LOC, or code that changes worker, file-system or network state |
| [docs/E2E_TESTING.md](docs/E2E_TESTING.md) | you add or run an E2E check |

`AGENTS.md` is not a guide to this repository. It is the guide the app serves to outside agents, shipped in the
app: change it only together with the agent tools.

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
| `backend_service/inference/` | Core inference engine package — `controller.py` (RuntimeController), `engine_selection.py`, `memory_accounting.py`, `stale_processes.py`, `conversion_job.py`, `engines/`, `binaries.py`, `capabilities.py`, `conversion.py`, `jsonrpc.py` |
| `backend_service/state/` | App state package — `__init__.py` (ChaosEngineState facade), `documents.py`, `benchmarks.py`, `openai_compat.py`, `payloads.py`, `settings_state.py`, `sessions.py`, `downloads.py`, `metrics.py`, `logs.py` |
| `backend_service/mlx_worker*.py` | MLX subprocess worker — `mlx_worker.py` orchestrator + `mlx_worker_{request,prompt,prompt_cache,io,diagnostics,multimodal,cache,cancel,eval,imports,loader,generate,lifecycle,speculative}.py` siblings |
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

## Tests

- **Copy, colour, spacing, cosmetic config or docs:** at most one quick check of the thing changed.
- **Normal feature or fix:** run the area's row in [area-tests.md](docs/agents/area-tests.md) once. Then run the full suite
  once at the end of the batch, not after each edit: `.venv/bin/python -m pytest tests/ -q`, `npm test`, `npx tsc --noEmit`,
  and `cargo test --manifest-path src-tauri/Cargo.toml` when `src-tauri/` changed.
- **Subagents** run only the tests for their own files. The lead runs the full suite on the merged result.
- Do not re-run tests that passed unless the code changed since.
- **Migrations, payments, save data, security, permissions, signing, build or deploy settings, and hard-to-reproduce bugs:**
  check as much as needed, however small the edit.
- **New feature gate:** a user-visible feature, engine wiring, model family, install endpoint or cache/spec-dec strategy
  lands with an E2E check in `scripts/e2e_test_suite.py`.
- **Release checklist:** for releases and the areas its table names (for example, inference routing, engines, cache
  strategies and setup install endpoints need the full E2E suite). Not for every edit or PR.

### Minimum Test Expectations
- All existing tests must pass — zero regressions
- New backend features should include at least basic happy-path tests
- Cache strategy changes must test `llama_cpp_cache_flags()` returns valid types
- New API endpoints need at least a shape/contract test

---

## Follow-Ups Tracker

Follow-ups are backlog items in ProjectHub since 2026-11-18: FU-123 is now B0123
(`hub backlog show B0123`). Add one with `hub backlog add "Title" --type followup` when you defer work,
and close it with `hub backlog set B0123 --status done --note "..."` when you ship.
The old FOLLOW_UPS.md now lives in the private hub, frozen.

---

## Security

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

## Performance and structure

Lazy-import heavy packages (`torch`, `mlx`, `transformers`, ...) inside the function that uses them, keep models > 1 GB in
subprocess workers, and unload before loading the next. Full rules, file-size caps and when to refactor:
[code-quality.md](docs/agents/code-quality.md).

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
5. Add an update-check row to the table in [upstream-pins.md](docs/agents/upstream-pins.md)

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
