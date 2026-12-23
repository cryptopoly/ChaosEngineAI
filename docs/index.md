# ChaosEngineAI

**The local AI model runner for serious tinkerers.**

ChaosEngineAI is a desktop app for running AI models on your own computer: chat,
images, video, voice, music, and whole films. It pairs a Tauri + React window
with a Python FastAPI backend that drives `llama.cpp`, Apple MLX, and
(optionally) vLLM.

!!! warning "Work in progress"
    ChaosEngineAI is under active development. Expect rough edges, breaking
    changes between versions, and features that come and go between releases.
    Issue reports and feedback are welcome.

## What's in this guide

- [Getting started](getting-started/installation.md) — install the desktop
  app and get your first model.
- [Usage](usage/chat.md) — walkthroughs for Chat, Compare, HTML Challenge,
  the image, video, voice and music Studios, Studio Projects, the local
  server, and Benchmarks.
- [Features](features/mtplx.md) — deep dives into speculative decoding
  (DFlash, DDTree, MTPLX, TensorFold), cache strategies, and the agent bridge.
- [CLI](cli/overview.md) — automating the entire app surface from the
  terminal with `chaosengine-cli`.
- [Testing](testing/overview.md) — Python + TypeScript unit tests, the
  E2E suite, the pre-build gate, and how to extend each.
- [Architecture](architecture/overview.md) — how the Tauri shell, the
  FastAPI backend, and the inference engines fit together.
- [Troubleshooting](troubleshooting/faq.md) — common failure modes and
  how to recover from them.
- [Contributing](contributing/development-setup.md) — coding guidelines,
  development workflow, and the feature-coverage gate.
- [Reference](reference/api.md) — backend HTTP API, environment
  variables, third-party dependencies, and changelog.

## At a glance

ChaosEngineAI is three cooperating layers:

```
┌─────────────────────────────────────────────────────────┐
│  Tauri shell  (Rust + React + TypeScript)               │
│  ├─ React UI in src/                                    │
│  ├─ In-app updater (signed releases from GitHub)        │
│  └─ Spawns and supervises the Python backend            │
└─────────────────────────────────────────────────────────┘
                          │  HTTP  /  IPC
                          ▼
┌─────────────────────────────────────────────────────────┐
│  Python backend  (backend_service/)                     │
│  ├─ Workspace + library + warm pool state               │
│  ├─ OpenAI-compatible HTTP server                       │
│  ├─ Engine adapters + cache strategy registry           │
│  └─ DFlash / DDTree / MTPLX speculative decoding        │
└─────────────────────────────────────────────────────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
  │  llama.cpp   │ │ MLX runtime  │ │   vLLM       │
  │  (GGUF)      │ │ (Apple Si)   │ │ (Linux/CUDA) │
  └──────────────┘ └──────────────┘ └──────────────┘
```

See [Architecture overview](architecture/overview.md) for the details.

## Source of truth

The canonical source for every claim on this site is the repository itself:

- [README.md](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/README.md)
- [CLAUDE.md](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/CLAUDE.md)
- [CHANGELOG.md](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/CHANGELOG.md)
- [THIRD_PARTY_NOTICES.md](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/THIRD_PARTY_NOTICES.md)

When the docs disagree with the code, the code wins — please file an issue.
