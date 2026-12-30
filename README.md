<p align="center">
  <img src="./ChaosEngineAI_AppIcon_1024.png" alt="ChaosEngineAI" width="200" />
</p>

<h1 align="center">ChaosEngineAI</h1>

<p align="center">
  <strong>The local AI model runner for serious tinkerers.</strong><br/>
  Find, download, convert, serve, chat and talk with, benchmark, and generate images, video and speech from open-weight models — all on your own machine.
</p>

<p align="center">
  <img alt="Status" src="https://img.shields.io/badge/status-work%20in%20progress-f59e0b?style=flat-square" />
  <img alt="Platform" src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-1f2937?style=flat-square" />
  <img alt="Shell" src="https://img.shields.io/badge/shell-Tauri%202-24c8db?style=flat-square" />
  <img alt="Backend" src="https://img.shields.io/badge/backend-Python%20%2B%20llama.cpp-3776ab?style=flat-square" />
  <img alt="Acceleration" src="https://img.shields.io/badge/Apple%20Silicon-MLX-000000?style=flat-square" />
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-4b5563?style=flat-square" />
</p>

> ⚠️ **Work in progress.** ChaosEngineAI is under active development. Expect rough edges, breaking changes between versions, and features that appear (and occasionally disappear) from one release to the next. Feedback and issue reports are very welcome.

<p align="center">
  <img src="./docs/tour.gif" alt="ChaosEngineAI tour" width="900" />
</p>

---

## Why ChaosEngineAI

ChaosEngineAI is a desktop app for running AI models on your own computer. It pairs a Tauri + React window with a Python backend that drives `llama.cpp`, Apple MLX and (optionally) vLLM, so one window covers everything from "I want to try this Hugging Face model" to "make me a one-minute film from this idea."

- **One app, the whole pipeline.** Find models, download them, serve them over an OpenAI-compatible API, chat by typing or by voice, compare and benchmark them, and make images, video, speech, music and whole films.
- **Knows what your computer can run.** Every model shows whether it fits (Fits, Tight, Won't fit) before you download it. The Dashboard and the Studios name the model they recommend for your computer, with the reason, from a laptop with 16 GB up to a workstation.
- **Installs what a model needs.** Engines such as stable-diffusion.cpp, the LTX video engine, the voice runtime and the music pack have an Install button where you need them.
- **Mac, Windows and Linux.** `llama.cpp` GGUF everywhere, MLX engines on Apple Silicon, and CUDA engines on NVIDIA cards for text, images, video, voice and music.
- **Studio Projects** *(beta)*. Turn a few words or a song into a film, step by step: style, cast, shots, pictures, clips, timeline, export. **Do the rest for me** does the steps that are left, with a chat model on your computer as the writer. Redo one shot without redoing the rest, and share a project as one `.chaosfilm` file.
- **Voice, all on your machine.** Dictate into the chat box, have replies read aloud, or press Call and talk to the model; transcribe recordings with speaker labels; clone or design a voice. Nothing is uploaded.
- **Music and Audio.** Songs with lyrics, or instrumentals, from 10 seconds to 10 minutes with [ACE Music](https://acemusic.ai) V1 Flash or ACE-Step 1.5, and sound effects, on Apple Silicon or an NVIDIA card. A Library keeps every track.
- **Agent bridge.** Let an AI agent make images, video, speech, music and films through MCP tools, one job at a time on the same queue as the Studios. Off until you switch it on.
- **Speculative decoding and cache compression.** DFlash, DDTree, MTPLX, TensorFold and Splash speed up replies without changing what the model would have said; TurboQuant and TriAttention shrink the cache for long contexts.
- **Agent tools in chat.** Web search, a calculator, a code executor and a file reader that models can call during a conversation.
- **Hybrid when you want it.** Point the app at remote OpenAI-compatible providers as a fallback.
- **Self-updating.** Ships with a signed in-app updater.

---

## Feature Highlights

- 🧭 **Models** page for each of Chat, Images, Video, Voice, and Music and Audio: the curated catalog and what is already on disk in one list, with Hugging Face search on the Chat page; filter by Installed, Available, Downloading or Needs attention, and download a model with one click
- 🎯 **Recommended for your computer**: Fits / Tight / Won't fit on every row (estimates are marked as estimates), a "Best fit" mark for the pick of each family, and one recommended model on the Dashboard and in the Studios
- 💬 **Chat** with document attachments and inline citations, image inputs for models that can see, tool calls, collapsible reasoning, branching, in-thread compare, mid-thread model swap, skills and retry
- 🎙️ **Voice in Chat**: dictation, read-aloud on every reply, and hands-free calls you can interrupt; every turn is saved in the thread
- ⚖️ **Compare**: one prompt through two to four models, one after another, each with its own settings and figures
- 🧪 **HTML Challenge**: two to four models build the same page; live previews, automatic checks, history, and Continue, Repair and Retry
- 🖌️ **Image Studio**: aspect ratio and size buttons, quality presets, reference images, and a time and memory line before you start
- 🎬 **Video Studio**: LTX-2.3 and LTX-2.5 with sound, Wan 2.1 / 2.2, Kandinsky 6.0 Lite, HunyuanVideo, CogVideoX and more; start and end pictures, lip sync, and cancel
- 🔍 **Upscale**: a video or a picture, 2x or 4x
- 🏛️ **Galleries and Libraries** for images, video, voice and music: search, filter, reuse the settings, or send an item to a film
- 🎞️ **Studio Projects** (beta): films from a brief, a song or your own files, with captions, colour matching, a music track and an MP4 export up to 4K
- 🎵 **Music and Audio Studio**: songs, instrumentals and sound effects
- 🗣️ **Voice Studio**: **Speak** (text to speech), **Voices** (clone, design, browse) and **Transcribe** (speaker labels, a click-a-word editor, and TXT, Markdown, SRT, VTT and JSON export)
- 🚀 **Server**: an OpenAI-compatible API for your other tools, with an API key, optional LAN access and connection steps
- 📜 **Server > Activity**: a timeline per model and structured events with the plain log lines underneath
- 📊 **Benchmarks**: throughput, perplexity and task accuracy, with a history to compare runs
- 🔁 **Conversion** of Hugging Face checkpoints to MLX (Apple Silicon)
- 🔌 **Integrations**: ready-made snippets for editor assistants and command-line agents, and the agent bridge
- 🩺 **Diagnostics and Accelerators** in Settings: checks with repair buttons, and one place to install engines
- 🔠 **UI scale** from 85% to 125%, light and dark themes, stronger borders, and nine translations
- ☁️ **Remote providers** for OpenAI-compatible APIs, with keys stored locally and masked in the UI
- 🔄 **In-app updates**: signed and verified
- 🍎 **Notarized macOS builds**, 🐧 **AppImage + .deb** for Linux (x86_64 and ARM64), **NSIS installer** for Windows

---

## Complete Feature Map

### Local runtimes & serving

- `llama.cpp` GGUF, Apple MLX, optional vLLM (Linux, or WSL2 on Windows), plus remote OpenAI-compatible providers as fallbacks
- OpenAI-compatible local server with preferred port, optional LAN access, an API key that is on by default, live request counts and test commands
- A warm pool keeps recently used models ready
- Signed in-app updates and bundled desktop runtimes for release builds

### Chat, prompting & agent workflows

- Many threads with pinned sessions, saved history and per-thread model settings
- Branch from any reply, compare variants inside a thread, or swap the model for one reply
- Retry a reply; the app asks first when later messages would go
- Document uploads with inline citations; picture attachments for models that can see
- Thinking Off, Low, Med or High, with collapsible reasoning
- **Settings** in the composer: tools, skills, temperature, samplers (`top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `mirostat`, JSON schema) and the KV cache for one turn
- Tools: `web_search`, `calculator`, `code_executor`, `file_reader`
- **Skills**: instructions you import from a folder or zip; scanned on import and off by default
- Delve: a second look at a reply by the model itself

### Models, discovery & media

- One **Models** page each for Chat, Images, Video, Voice, and Music and Audio, with fit marks, sizes and licence chips
- Several model folders, including your own; downloads with progress, pause, resume and cancel
- Deleting asks first and names every model that shares the files
- Images: FLUX.1, FLUX.2, FLUX 3 Image Klein, Qwen-Image, Z-Image, Stable Diffusion, Ideogram 4.6 dev and more, through mflux, diffusers or stable-diffusion.cpp
- Video: LTX-2.3 and LTX-2.5 with sound (Apple Silicon and NVIDIA), Wan, Kandinsky, HunyuanVideo and CogVideoX, with live progress and cancel
- Upscaling of videos and pictures
- Conversion from Hugging Face or local checkpoints to MLX on Apple Silicon
- Hugging Face token for gated models, under Settings > Providers

### Voice, music & films

- Install the voice runtime from **Voice > Models** with one button; it lives in its own folder and everything can be deleted again from the same page
- Speech to text with Parakeet, Nemotron, Whisper and Cohere Transcribe; more models on an NVIDIA card
- Quick voices (Kokoro) and natural voices (Qwen3-TTS, Chatterbox, VoxCPM2, Orpheus); cloning and voice design on the models that can
- **Voice Library** and **Music and Audio Library** keep every recording, transcript, clip and track
- **Studio Projects** (beta): see the [guide](docs/usage/storyboard.md)
- The first time you use the microphone, macOS asks for permission

### Performance & evaluation

- DFlash, DDTree, MTPLX, TensorFold and Splash speculative decoding, with fallback to normal generation
- LLM cache strategies: native f16, TriAttention, TurboQuant; for llama.cpp also q8_0 and q4_0 caches
- Diffusion cache strategies on NVIDIA cards: First Block Cache, TeaCache, TaylorSeer and PAB
- Launch settings: context, max tokens, fit in memory, fused attention, experts in system RAM, speculative decoding, with a memory bar that shows the effect
- Benchmarks for throughput, perplexity and task accuracy (MMLU / HellaSwag), with saved history

### Settings & integrations

- Move the data folder or the model folder to another drive
- Remote providers with masked keys
- Connection snippets for editor assistants and command-line agents; agent access over MCP
- LoRA adapter discovery (Fine-Tuning, an experimental tab; training is not built yet)

---

## A Tour of the App

Some of the pictures below are from earlier versions; those screens look different now.

### Dashboard: *System overview*
![Dashboard](./Screenshots/v0.9.9/dashboard.png)

**Start here** names the best chat model for this computer and links the other Models pages. Below it: live figures for memory, disk and the running models, and what the app did recently.

### Chat > Models: *Find, download and manage language models*
![Chat Models](./docs/screenshots/models-chat.png)

One list for every chat model: the ones on disk, the curated catalog and Hugging Face search results. Every row shows whether it fits this computer (an "est." marks an estimate) and what it can do. While you type, Hugging Face results join the same table; open a row to pick a size and read the model card. Pasting `owner/repo` or a huggingface.co link opens that repository.

### Select model: *Configure and launch*
![Model Selection](./Screenshots/4.%20Model_Selection_Modal_v2.png)

Click the model name in the chat composer. Pick a model and press **Load for Chat**. **Launch settings** holds the cache strategy, four presets, context length, speculative decoding and a memory bar.

### Images > Models: *Find, download and manage image models*
![Image Models](./docs/screenshots/models-image.png)

The same single list for image models, with provider, task, size, the memory it needs and whether it fits.

### Video > Models: *Find, download and manage video models*
![Video Models](./docs/screenshots/models-video.png)

Video models in the same layout. The list shows the builds for your kind of computer.

### Images > Studio: *Generate images from text*
![Image Studio](./docs/screenshots/image-studio.png)

Pick a model, write a prompt, choose an aspect ratio, a size and a quality preset, and press **Generate image**. **More options** and **Expert** hold the rest. A line above the button shows the time and memory a run takes, marked Measured or Estimated.

![Image Processing](./Screenshots/8.%20Image%20Processing.png)

A run shows its progress and can be cancelled, or put away with **Hide** while it goes on.

![Image Completion](./Screenshots/9.%20Image%20Completion.png)

A finished image can be used again with the same settings, upscaled, or shown in its folder.

### Video > Studio: *Generate video, with sound*
![Video Studio](./docs/screenshots/video-studio.png)

The same layout for video, with resolution and length. LTX-2.3 and LTX-2.5 make stereo sound that follows your prompt, so describe the sound too. If the engine is missing, the Studio shows its Install button.

### Images > Gallery: *Browse and reuse generated images*
![Image Gallery](./Screenshots/10.%20Image%20Gallery.png)

All your generated images in one place, with search and filters. **Use in storyboard** sends an image to a film.

### Chat: *Local AI chat*
![Chat](./Screenshots/v0.9.9/chat.png)

Threads on the left, the conversation on the right. The microphone dictates into the message box, the speaker button on a reply reads it aloud, and **Call** starts a hands-free conversation. **Voice** chooses the voices. **Settings** in the composer holds tools, skills and samplers.

### Voice > Studio: *Speak, voices and transcripts*
![Voice Studio](./docs/screenshots/voice-studio.png)

**Speak** turns text into speech. **Voices** lists every voice on this computer and is where you clone or design one. **Transcribe** takes a recording or any audio or video files, with speaker labels and translation to English; click a word to play from there. Everything is kept in the **Voice Library**.

### Voice > Models: *Speech recognition and voices*
![Voice Models](./docs/screenshots/voice-models.png)

**Voice setup** shows what each task needs and installs it. Below it: speech to text models and speech models, with size, fit and delete.

### HTML Challenge: *Which model builds the best page?*

Pick two to four models, set thinking, temperature and seed for each, and give them one prompt. They run one after another, each with a live preview. A check says whether the page is complete, broken or blank. Every run is saved; **Continue HTML**, **Repair HTML** and **Retry** ask a model to finish or fix its own page.

### Server: *OpenAI-compatible local API*
![Server](./Screenshots/11.%20Server_v2.png)

The address, the API key, the loaded model, LAN access and the port, with test commands and the steps to connect another app. **Activity** shows what each model did, with the log lines underneath: the first place to look when something feels off.

### Benchmarks > Run: *Run a new benchmark*
![Benchmarks](./Screenshots/13.%20Benchmarks_v2.png)

Choose a model, a mode (throughput, perplexity or task accuracy) and a prompt or dataset.

![Benchmark running](./Screenshots/14.%20Benchmark_Running_v2.png)

![Benchmark complete](./Screenshots/15.%20Benchmark_Complete_v2.png)

The result is saved to the history.

### Benchmarks > History: *Compare saved runs*
![Benchmark History](./Screenshots/16.%20Benchmark_History_v2.png)

Every benchmark you have run. Pick two runs to see the difference.

### Tools > Conversion: *Convert models to MLX format* (Apple Silicon)
![Conversion](./Screenshots/17.%20Conversion_v2.png)

Pick a Hugging Face checkpoint or a local folder and convert it to MLX.

![Conversion running](./Screenshots/18.%20Conversion_Running_v2.png)

### Settings
![Settings](./Screenshots/20.%20Settings_v2.png)

General (theme, size, language), Storage (model folders and the data folder), Providers (Hugging Face token, remote providers), Integrations (agent access, snippets), Skills, Diagnostics, Accelerators (engines to install) and Disk usage.

---

## Download & Install

Head to the [Releases](https://github.com/cryptopoly/ChaosEngineAI/releases/latest) page for signed builds:

| Platform | File | Notes |
|---|---|---|
| **macOS** (Apple Silicon) | `ChaosEngineAI_*_aarch64.dmg` | Signed + notarized |
| **Linux** (x86_64) | `ChaosEngineAI_*_amd64.AppImage` | Portable, in-app updates supported |
| **Linux** (x86_64, Debian/Ubuntu) | `ChaosEngineAI_*_amd64.deb` | Install with `sudo apt install ./<file>`; download the next version from Releases |
| **Linux** (ARM64) | `ChaosEngineAI_*_aarch64.AppImage`, `ChaosEngineAI_*_arm64.deb` | Experimental |
| **Windows** | `ChaosEngineAI_*_x64-setup.exe` | Unsigned for now — SmartScreen will warn on first run |

The app checks GitHub Releases for updates on launch. Updates are cryptographically signed.

Then open **Dashboard** and press the button under **Start here** to get a chat model that suits your computer. See [First run](docs/getting-started/first-run.md).

To take the app and its files off your computer again, see [Remove ChaosEngineAI](docs/getting-started/installation.md#remove-chaosengineai).

---

## Quick Start (from source)

Prereqs: Rust 1.94+ (from [rustup](https://rustup.rs); the one in Ubuntu's packages is older), Node 20+, Python 3.11+, and (on macOS) Xcode command-line tools.

```bash
# 1. The Python environment of the backend
#    On a Mac with Apple silicon write ".[desktop,mlx-lm,mlx-vlm]" to get MLX too
#    On Windows the second line starts with .venv\Scripts\pip

python3 -m venv .venv
.venv/bin/pip install -e ".[desktop]"

# 2. Install JS dependencies

npm install

# 3. Stage the bundled Python runtime + llama.cpp binaries into src-tauri/
npm run stage:runtime

# 4. Launch the desktop app in dev mode (Tauri shell + Vite HMR)
npm run tauri:dev
```

That's it — the Python backend is spawned by the Tauri shell, the React UI hot-reloads, and you can start exploring.

---

## Architecture

ChaosEngineAI is three cooperating layers:

```
┌─────────────────────────────────────────────────────────┐
│  Tauri shell  (Rust)                                    │
│  ├─ React + TypeScript UI  (src/)                       │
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
│  └─ DFlash / DDTree speculative decoding                │
└─────────────────────────────────────────────────────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
  │  llama.cpp   │ │ MLX runtime  │ │   vLLM       │
  │  (GGUF)      │ │ (Apple Si)   │ │ (Linux/CUDA) │
  └──────────────┘ └──────────────┘ └──────────────┘
```

- **`src/`** — React 18 + TypeScript UI. Single-window workspace with a sidebar nav covering LLM, image, video and voice screens.
- **`src-tauri/`** — Tauri 2 Rust shell + bundled runtime.
- **`backend_service/`** — Python service that owns model lifecycle, the warm pool, the OpenAI-compatible API, the benchmark runner, and speculative decoding (DFlash + DDTree).
- **`backend_service/routes/`** — FastAPI routes for chat, compare mode, benchmarks, images, server controls, and settings.
- **`cache_compression/`** — Pluggable cache/compression strategy system. Ships with native f16 and optional adapters for [TriAttention](https://github.com/WeianMao/triattention) and [TurboQuant](https://pypi.org/project/turboquant-mlx-full/).
- **`dflash/`** — DFlash speculative decoding integration: draft model registry, fuzzy matching for quantized variants, MLX and vLLM backend detection.

---

## Cache Compression Backends

ChaosEngineAI uses a pluggable cache strategy system. Out of the box, models run with the native f16 KV cache (no compression). Install any of the optional backends below and they appear under **Cache strategy** in the launch settings.

| Backend | Install | Bits | Platforms | Description |
|---|---|---|---|---|
| **Native f16** | Built-in | — | All | Full-precision KV cache. Maximum quality and speed, no compression. The default, and the one speculative decoding works with. |
| **[TriAttention](https://github.com/WeianMao/triattention)** | `pip install -e '.[desktop,triattention]'` in a separate environment | 1-4 | Linux + CUDA only (vLLM 0.18 or older) | KV cache compression integrated into vLLM's scheduler. It patches vLLM inside the backend's own Python, so it does not run with the vLLM that the app installs, which is newer and runs as a separate server. Not supported on macOS (the MLX hook is attached but mlx-lm's generation loop never calls it, so it has no effect there). |
| **[TurboQuant](https://pypi.org/project/turboquant-mlx-full/)** | `./.venv/bin/python3 -m pip install turboquant-mlx-full` (Apple Silicon) or `scripts/build-llama-turbo.sh` (CUDA / Metal via llama.cpp fork) | 1-4 (MLX) / turbo2/3/4 (llama.cpp) | Apple Silicon (MLX), CUDA + Metal (llama.cpp fork) | **Memory saver, not a speed option.** Hadamard / Walsh-Hadamard rotation-based KV cache compression: a much smaller cache for long contexts, at the cost of slower generation (and, on MLX, no chat-history cache reuse and no speculative decoding). The MLX path uses `turboquant-mlx-full` for native MLX caches; the llama.cpp path uses the forked `llama-server-turbo` binary built by `scripts/build-llama-turbo.sh`. |
| **[TeaCache](https://github.com/ali-vilab/TeaCache)** | Built-in (vendored `teacache_forward` patches under `cache_compression/_teacache_patches/`) | n/a (rel_l1_thresh) | Diffusion DiT (FLUX, HunyuanVideo, LTX-Video, CogVideoX) | Diffusion-side cache that skips redundant forward passes between adjacent timesteps. Default `rel_l1_thresh=0.4`. |
| **[FBCache](https://github.com/huggingface/diffusers)** | Built-in (diffusers 0.36+ `apply_first_block_cache` hook) | n/a (threshold) | Diffusion DiT (FLUX, SD3.5, Wan, HunyuanVideo, LTX-Video, CogVideoX) | Model-agnostic first-block cache for DiTs. Default threshold 0.12. |
| **TaylorSeer** | Built-in (diffusers 0.38+ `TaylorSeerCacheConfig`) | n/a | Diffusion DiT (FLUX, Wan, HunyuanVideo, LTX-Video, CogVideoX) | Taylor-series predictor caches skipped forward passes. Surfaced in Image + Video Studio pickers. |
| **MagCache** | Built-in (diffusers 0.38+ `MagCacheConfig`) | n/a | Diffusion DiT (FLUX only without calibration) | Magnitude-aware caching using `FLUX_MAG_RATIOS`. CLI / API only until calibration UX lands. |
| **PyramidAttentionBroadcast (PAB)** | Built-in (diffusers 0.38+ `PyramidAttentionBroadcastConfig`) | n/a | Diffusion DiT | Broadcasts attention across timestep pyramids. Surfaced in Image + Video Studio pickers. |
| **FasterCache** | Built-in (diffusers 0.38+ `FasterCacheConfig`) | n/a | Diffusion DiT | Tight cache windowing for big DiTs. CLI / API only — not surfaced in the picker yet. |

Install optional backends into the backend runtime (`./.venv/bin/python3 -m pip install ...`), then restart ChaosEngineAI. TriAttention is Linux/CUDA only. The TurboQuant MLX path needs `turboquant-mlx-full` from PyPI; the TurboQuant llama.cpp path needs the forked `llama-server-turbo` binary built locally via `scripts/build-llama-turbo.sh`.

> Older settings that name the removed strategies `chaosengine` or `rotorquant` load as `turboquant`.

The diffusion strategies are offered in the Studios on NVIDIA cards (**Expert > Diffusion cache**), the LLM ones in chat. A new method is one file in `cache_compression/`.

---

## Speculative Decoding

Speculative decoding drafts several tokens at once and lets the model check them in one pass. At temperature 0 the reply is the same as without it. Gains are largest on code and reasoning; creative writing can run slower, so leave it off for stories. Switch it on under **Select model > Launch settings**. The box shows only what fits the chosen model, with an Install button when an engine is missing.

### DFlash

A small draft model proposes a block of tokens; the target model verifies them in a single forward pass.

**Supported model families:** Qwen3, Qwen3.5, Qwen3.6, Qwen3.8 27B, Qwen3-Coder, Llama 3.1 8B, gpt-oss (20B, 120B), Gemma 4, Kimi K2.5 / K2.6, MiniMax M2.5 / M2.7, and Nemotron 3.5 Bolt (GGUF).

**Requirements:** `dflash-mlx` on Apple Silicon, vLLM 0.28 or newer on an NVIDIA card, or `llama.cpp` for GGUF models with a GGUF drafter. The native f16 cache. The draft model is found by name in the [z-lab](https://huggingface.co/z-lab) collection.

### DDTree (Diffusion Draft Tree)

Extends DFlash on Apple Silicon: it builds a tree of likely drafts and verifies the whole tree in one pass. Set the **Tree budget** slider above 0 to use it; 0 is plain DFlash. DDTree falls back to DFlash, and DFlash falls back to normal generation. Both always give the temperature 0 reply, whatever the temperature is set to.

### MTPLX (Multi-Token Prediction)

Apple Silicon only, powered by [`mtplx`](https://github.com/youssofal/mtplx) (Apache 2.0). Instead of a separate draft model it uses prediction heads that were trained into the model itself.

**Supported model families:** Qwen3.5, Qwen3.6, Qwen3.8 27B, DeepSeek V3 / R1, Qwen3-Coder-Next, the [Youssofal](https://huggingface.co/Youssofal) MTPLX builds, and the MTPLX packs of Qwen 4, Inkling 2 Mini and Ternary Bonsai 2, which only MTPLX loads.

**Install:** press **Install MTPLX** in the launch settings. It gets its own environment at `~/.chaosengine/mtplx-venv/`. Details: [docs/features/mtplx.md](docs/features/mtplx.md).

### TensorFold (exact speculative decoding)

An optional engine built on [`TensorFold`](https://github.com/ashhart/TensorFold), for Apple Silicon and for NVIDIA cards (Ampere or newer) on Linux. It runs a model family with its own kernels and verifies every draft against the model. Some models (Qwen3.8 Flash Next, GLM-5.3-Flash) run only on it.

**Install:** press **Install TensorFold** in the launch settings, or run `./scripts/chaosengine-cli tensorfold-install`. Windows has no published build. Details: [docs/features/tensorfold.md](docs/features/tensorfold.md).

### Splash

A Mac engine (Apple M3 or newer, macOS 26.4 or newer) that runs a few GGUF chat models with a DFlash 2 drafter, such as Qwen 4 35B A3B and Qwen3.8 27B. With speculative decoding on, such a model loads on Splash instead of `llama.cpp`. Press **Install Splash** in the launch settings.

---

## Image & Video Generation

Images and videos run on the engine that suits your computer: mflux and [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) or [mlx-video](https://github.com/Blaizzy/mlx-video) on Apple Silicon, Hugging Face Diffusers on NVIDIA cards and Macs, and [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) everywhere. The Models pages show the builds for your kind of computer and whether each one fits; the Studios name the recommended one.

### Image models

| Model | Provider | Engines | Notes |
|---|---|---|---|
| **FLUX 3 Image Klein** | Black Forest Labs | mflux, diffusers, stable-diffusion.cpp | Takes reference pictures. The 4-bit build (6.3 GB download) suits computers with 16 GB. Non-commercial or revenue-limited licence |
| **FLUX.2 Klein 4B / Dev** | Black Forest Labs | mflux, diffusers | |
| **FLUX.1 Schnell / Dev** | Black Forest Labs | mflux, diffusers, stable-diffusion.cpp, Nunchaku (NVIDIA) | |
| **Qwen-Image, Qwen-Image-2.1 and Turbo** | Alibaba Qwen | mflux, diffusers, stable-diffusion.cpp | |
| **Z-Image Turbo** | Alibaba Tongyi | diffusers | |
| **Ideogram 4.6 dev** | Ideogram | stable-diffusion.cpp | Written text in pictures |
| **Iris-3B Turbo** | Sperid Labs | mflux | Apple Silicon |
| **Stable Diffusion 3.5 Medium / Large Turbo, SDXL** | Stability AI | diffusers | |
| **MOSS-Image SFT** | OpenMOSS | diffusers | NVIDIA |

Each model has its own size limit, and a size that does not fit in memory is refused with one that does.

### Video models

| Model | Provider | Engines | Notes |
|---|---|---|---|
| **LTX-2.5, LTX-2.3** | Lightricks | ltx-2-mlx or mlx-video (Apple Silicon), diffusers (NVIDIA) | Sound, start and end pictures. LTX-2.5 is a gated Hugging Face repo: accept its licence and add your token |
| **LTX-2**, distilled and dev | Lightricks | mlx-video | Apple Silicon. Older than LTX-2.3, and a much larger download (93 GB) |
| **LTX-Video** | Lightricks | diffusers | Small and quick |
| **Wan 2.1 T2V 1.3B / 14B** | Alibaba | diffusers | From words only |
| **Wan 2.2** | Alibaba | diffusers | TI2V 5B on NVIDIA, T2V A14B |
| **Kandinsky 6.0 Lite** | Kandinsky Lab | diffusers | NVIDIA; with sound |
| **HunyuanVideo** | Tencent | diffusers | |
| **CogVideoX** | Zhipu | diffusers | |

MiniMax H3 (video and pictures) stays hidden until you confirm its territory limits on the Models page.

---

## Building a Release

Releases are tag-driven. Push `vX.Y.Z` and the GitHub Actions release workflow builds signed bundles for macOS, Linux, and Windows in parallel, generates the `latest.json` updater manifest, and stages a draft release.

```bash
# locally, if you want to cut a build by hand:

npm run stage:runtime:release
npm run tauri:build
```

Release artifacts land in `src-tauri/target/release/bundle/`.

For an unsigned local macOS app + DMG without Apple signing/notarization or Tauri updater signing configured:

```bash

npm run release:macos -- --skip-sign --skip-notarize
```

That writes the local app + DMG to `releases/macos/`.

---

## Headless Automation — `chaosengine-cli`

Every feature in the desktop app is also reachable from the terminal via `scripts/chaosengine-cli` — a Python 3 wrapper (stdlib only, zero new dependencies) that talks to the same FastAPI backend the Tauri shell uses. It reaches every backend route through a generic `call <METHOD> <PATH>` and has over 100 typed shortcuts.

**Subcommand categories:** `serve`, `status`, `load`, `unload`, `prompt`, `chat`, `bench`, `mtplx-install`, `mtplx-status`, `tensorfold-install`, `tensorfold-status`, `image-generate`, `video-generate`, `session-*`, `setup-*`, `diagnostics-*`, and more. JSON is written to stdout, errors to stderr — composable with `jq` or any other pipeline tool.

The backend on port 8876 must be running: open the app, or use `serve` from a headless install (below).

```bash
# Start the backend (or just leave the Tauri app open)
.venv/bin/python scripts/chaosengine-cli serve &

# Load a model with speculative decoding
./scripts/chaosengine-cli load Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed --spec

# Prompt with streaming + per-token metrics
./scripts/chaosengine-cli prompt "Write a Rust quicksort" --max-tokens 256 --stream --metrics

# Chat in the terminal (loads the model first when you name one; /help lists the commands)
./scripts/chaosengine-cli chat mlx-community/Qwen3.6-35B-A3B-4bit

# Benchmark a model with 3 runs
./scripts/chaosengine-cli bench mlx-community/Qwen3.6-35B-A3B-4bit --spec --runs 3
```

Optional PATH symlink so you can call it from anywhere:

```bash
ln -s "$PWD/scripts/chaosengine-cli" ~/.local/bin/chaosengine-cli
```

**Headless install** (no GUI, no Tauri, no npm, no cargo):

```bash
git clone https://github.com/cryptopoly/ChaosEngineAI.git
cd ChaosEngineAI
python3 -m venv .venv
# On a Mac with Apple silicon write ".[desktop,mlx-lm,mlx-vlm]" to get MLX too
.venv/bin/pip install -e ".[desktop]"
.venv/bin/python scripts/chaosengine-cli serve
```

Without MLX you also need an engine such as `llama-server`: see [Headless install](docs/getting-started/headless-install.md).

### E2E test suite

`scripts/e2e_test_suite.py` drives a running backend through chat, the Studios, voice, films, installs and clean-up, and writes JSON + Markdown reports to `~/.chaosengine/test-results/`. `--smoke` runs the quick checks. See [`docs/E2E_TESTING.md`](./docs/E2E_TESTING.md) for the phases.

---

## Project Layout

```
ChaosEngineAI/
├── src/                  React UI (App.tsx is the workspace shell)
├── src-tauri/            Tauri Rust shell + bundled runtime
├── scripts/              Build, release + runtime staging scripts
├── backend_service/      Python backend (engine adapters + HTTP server)
├── cache_compression/    Pluggable cache/compression strategy adapters
├── dflash/               DFlash/DDTree speculative decoding integration
├── tests/                Backend integration tests
├── Screenshots/          UI screenshots used by this README
├── docs/                 Tour GIF + supporting docs
└── ChaosEngineAI_AppIcon_1024.png
```

---

## License & Credits

ChaosEngineAI is currently distributed under the Apache-2.0 license. See [`LICENSE`](./LICENSE).

See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for optional third-party dependency notes.

Built on the shoulders of [`llama.cpp`](https://github.com/ggerganov/llama.cpp), [Apple MLX](https://github.com/ml-explore/mlx), [Tauri](https://tauri.app/), and the broader open-weights community.
