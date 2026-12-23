# Architecture overview

ChaosEngineAI is three cooperating processes joined by HTTP:

1. A **Tauri shell** written in Rust that owns the OS window, the system
   tray, the in-app updater, and the bundled runtime extraction.
2. A **React + TypeScript frontend** rendered inside the Tauri webview.
3. A **Python FastAPI backend** spawned by the shell, with worker subprocesses
   for each inference engine.

```
┌─────────────────────────────────────────────────────────┐
│  Tauri shell  (Rust, src-tauri/)                        │
│  ├─ WebKit / WebKitGTK / WebView2 renders React         │
│  ├─ Bundled Python runtime extraction at first launch   │
│  ├─ Spawns the Python backend on 127.0.0.1:8876         │
│  ├─ Signed in-app updater (tauri-plugin-updater)        │
│  └─ Tray icon + window menus                            │
└─────────────────────────────────────────────────────────┘
                          │   HTTP
                          ▼
┌─────────────────────────────────────────────────────────┐
│  Python backend  (FastAPI, backend_service/)            │
│  ├─ routes/        — about 400 endpoints                │
│  ├─ state/         — workspace, sessions, downloads,    │
│  │                   metrics, logs, generation          │
│  ├─ inference/     — RuntimeController + engines        │
│  ├─ image_runtime/ — diffusers / mflux / sd.cpp         │
│  ├─ video_runtime/ — diffusers / ltx-2-mlx / mlx-video  │
│  ├─ storyboard/, lead/ — Studio Projects                │
│  ├─ voice_*, music_*   — speech and music               │
│  ├─ mcp_bridge/    — tools for outside agents           │
│  ├─ catalog/       — curated text / image / video lists │
│  ├─ helpers/       — system stats, settings, persist    │
│  ├─ rag/           — workspace knowledge stack          │
│  └─ tools/         — built-in agent tools               │
└─────────────────────────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│  MLX worker  │  │ llama-server │  │ MTPLX server │
│ (subprocess) │  │ (subprocess) │  │ (subprocess) │
└──────────────┘  └──────────────┘  └──────────────┘
```

## Why three processes

Models that live in RAM are big. A 27B MLX model occupies ~30 GB of unified
memory; a stuck pipeline can take ~minutes to clean up. The backend's
inference engines run in **separate subprocesses** so a wedged generation
never takes the whole FastAPI parent down with it:

- The MLX worker speaks JSON-RPC over a pipe to the parent.
- `llama-server`, MTPLX, TensorFold, Splash and vLLM run as HTTP servers on
  dynamic local ports; the parent proxies requests.
- The voice and music workers, mflux, ltx-2-mlx, mlx-video and
  stable-diffusion.cpp run as processes of their own too. Diffusers runs inside
  the backend, on a thread of its own.
- Each subprocess is supervised by the parent; if it dies the parent
  surfaces the death cleanly and lets the user retry.

The Tauri shell is itself a subprocess parent — it kills the backend on
clean exit and watches for orphans. The `RuntimeController` tracks its
own subprocess children for the same reason.

## The Python package layout

The chat side of the backend:

```
backend_service/
├── app.py                    FastAPI app + lifespan + DI wiring
├── inference/
│   ├── __init__.py           Public re-exports (facade only)
│   ├── controller.py         RuntimeController — the orchestrator
│   ├── engine_selection.py   Which engine loads a model
│   ├── memory_accounting.py  What loaded models take and give back
│   ├── stale_processes.py    Stray model processes
│   ├── conversion_job.py     Runs a conversion to MLX
│   ├── base.py               Engine interface + types
│   ├── _mtp.py               MTP model registry
│   ├── _tensorfold.py        TensorFold model registry + routing helpers
│   ├── _tensorfold_wire.py   TensorFold request/stream translation
│   ├── _splash.py            Splash model registry
│   ├── capabilities.py       Backend probe (mlx, gguf, vllm, mtplx)
│   ├── binaries.py           Binary path resolution + bundled bin dir
│   ├── conversion.py         MLX conversion helpers
│   ├── jsonrpc.py            JsonRpcProcess for subprocess IPC
│   ├── llama_cpp_engine.py   GGUF / llama-server adapter
│   ├── mlx_engine.py         MLX worker adapter
│   ├── mtplx_engine.py       MTPLX subprocess adapter
│   ├── tensorfold_native_engine.py  TensorFold (native program)
│   ├── tensorfold_engine.py  TensorFold (older Python version)
│   ├── splash_engine.py      Splash subprocess adapter
│   ├── vllm_venv_engine.py   vLLM on Linux
│   ├── vllm_wsl_engine.py    vLLM inside WSL 2
│   └── simple_engines.py     RemoteOpenAIEngine + MockInferenceEngine
├── state/
│   ├── __init__.py           ChaosEngineState facade
│   ├── sessions.py           Chat session persistence
│   ├── documents.py          Per-session document attachments
│   ├── benchmarks.py         Benchmark history
│   ├── downloads.py          Download manager
│   ├── generation.py         A chat reply, streamed or in one piece
│   ├── chat_turn.py          Steps both kinds of reply share
│   ├── chat_stream.py        Frames of a streamed reply and its watchers
│   ├── lifecycle.py          Backend lifecycle (start/stop)
│   ├── logs.py               LogManager
│   ├── metrics.py            Hardware telemetry
│   ├── openai_compat.py      /v1/* OpenAI shim state
│   ├── payloads.py           Request schema parsing
│   ├── settings_state.py     User preferences persistence
│   └── _helpers.py           Title / system-prompt / catalog helpers
├── mlx_worker.py             MLX subprocess orchestrator
├── mlx_worker_*.py           Its parts: request/prompt/io/...
├── image_runtime/            Image diffusion runtime manager
├── video_runtime/            Video diffusion runtime manager
├── sdcpp_{image,video}_runtime.py  stable-diffusion.cpp adapters
├── mlx_video_runtime.py      Subprocess engine for LTX-2 rows
├── routes/                   FastAPI endpoint modules
└── helpers/                  Cross-cutting helpers
```

The facade pattern is repeated: a top-level module owns the *public*
import surface, sibling modules own the *implementation*. Tests that
patch `module._private` continue to patch through the facade because
the symbols are re-exported.

## Routing layer (`routes/`)

Each part of the API lives in its own file under `backend_service/routes/`. The main ones:

| File | Endpoints |
|---|---|
| `auth.py` | `/api/auth/session` |
| `agent.py` | `/api/agent/*`, `/mcp` |
| `benchmarks.py` | `/api/benchmarks/*` |
| `cache.py` | `/api/cache/preview` |
| `chat.py` | `/api/chat/*` (sessions, generate, variants, delve) |
| `compare.py` | `/api/chat/compare` |
| `diagnostics.py` | `/api/diagnostics/*` |
| `finetuning.py` | `/api/finetuning/*` |
| `health.py` | `/api/health` |
| `images.py`, `image_upscale.py` | `/api/images/*` |
| `metrics.py` | `/api/metrics/gpu` |
| `models.py`, `model_hub.py` | `/api/models/*` |
| `music.py`, `music_library.py` | `/api/music/*` |
| `openai_compat.py` | `/v1/*` |
| `server.py` | `/api/server/*` |
| `settings.py` | `/api/settings/*` |
| `setup/` | `/api/setup/*` — one submodule per installer |
| `storage.py` | `/api/settings/storage/*` |
| `storyboard*.py` | `/api/storyboard/*` |
| `video.py`, `video_lipsync.py`, `video_upscale.py` | `/api/video/*` |
| `voice.py`, `voice_clone.py`, `voice_files.py` | `/api/voice/*` |
| `workspaces.py` | `/api/workspaces/*` |
| `html_challenges/` | `/api/chat/html-challenges/*` submodule |

Every route module accesses runtime state through
`request.app.state.chaosengine` — a `ChaosEngineState` facade that owns
the `RuntimeController`, the session store, the download manager, and the
log buffer.

## See also

- [Inference engines](inference-engines.md) — engine adapter details.
- [Routing](routing.md) — `_select_engine` + fallback ladder.
- [Catalog vs library](catalog-vs-library.md) — how models are discovered.
- [Runtime paths](runtime-paths.md) — where everything lives on disk.
