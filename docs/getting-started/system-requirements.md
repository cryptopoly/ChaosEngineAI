# System requirements

ChaosEngineAI supports three classes of inference hardware. Each one ships
with a different default engine, supports a different set of cache strategies,
and exposes a different speculative-decoding path.

## Apple Silicon (recommended)

- **Hardware:** M1 or newer with at least 16 GB unified memory. With 16 GB:
  chat models up to about 8B in 4-bit, pictures with FLUX 3 Image Klein in
  4-bit, voice and dictation. 32 GB runs 14B-class models; 64 GB and more
  runs 27B / 35B-A3B models and LTX video comfortably.
- **OS:** macOS 14 or newer; stable-diffusion.cpp from the app needs
  macOS 26. The
  MLX library inside the app is the build for macOS 26: MLX features (chat,
  image, video, music and voice models that run on MLX) were not checked on
  older versions and may not start there. GGUF chat models run on
  `llama.cpp`, which does not use MLX.
- **Engines:** MLX, `llama.cpp` GGUF (bundled), and optional MTPLX,
  TensorFold and Splash.
- **Cache strategies:** Native f16, TurboQuant (MLX, or the llama.cpp fork).
- **Speculative decoding:** DFlash, DDTree, MTPLX, TensorFold, and Splash on
  an M3 or newer with macOS 26.4 or newer.
- **Image / video:** mflux, ltx-2-mlx for LTX-2.3 and LTX-2.5, mlx-video for
  other LTX-2 rows, Diffusers on Metal, stable-diffusion.cpp.
- **Voice and music:** everything except Stable Audio 3.

## Linux + CUDA

The performance platform for large dense models.

- **Hardware:** NVIDIA card. TensorFold needs Ampere (RTX 30 series) or newer
  with driver 580 or newer; FP8 layerwise casting needs RTX 40 series or newer.
  Video with LTX is made for 24 GB; voice and ACE Music work from 8 GB,
  pictures from 10 GB (the smallest picture model needs about 9 GB). The app
  says for each model whether it fits.
- **OS:** Ubuntu 22.04 LTS / Debian 12 / any recent x86_64 Linux with a
  matching NVIDIA driver. stable-diffusion.cpp from the app needs a newer one
  (Ubuntu 24.04, Debian 13, Fedora 40). ARM64 packages are experimental.
- **Engines:** `llama.cpp` GGUF (the CUDA build installs from Settings >
  Accelerators), vLLM (same tab, in its own environment), TensorFold,
  Diffusers on CUDA.
- **Cache strategies:** Native f16, TurboQuant (via the `llama-server-turbo`
  fork), all diffusion caches. TriAttention needs a separate environment with
  vLLM 0.18 or older.
- **Speculative decoding:** DFlash (through vLLM, or `llama.cpp` with a GGUF
  drafter), TensorFold.
- **Image / video:** Diffusers + CUDA, optional SageAttention
  (`pip install sageattention`), Nunchaku SVDQuant transformers, FP8 layerwise
  casting for Wan / HunyuanVideo / FLUX, stable-diffusion.cpp (from
  the app: CUDA on a supported NVIDIA card, Vulkan on others).

MTPLX is **not** supported on Linux — its forked `mlx` is Metal-only. Use
DFlash for speculative decoding on CUDA.

### Linux system libraries

The window needs WebKitGTK 4.1 and GTK 3 (`libwebkit2gtk-4.1-0` and
`libgtk-3-0` on Ubuntu and Debian).

- **`.deb`:** `sudo apt install ./<file>` installs them with the app. `dpkg -i`
  does not; `sudo apt install -f` afterwards adds what is missing.
- **AppImage:** if it stops with `libfuse.so.2`, install `libfuse2t64` (Ubuntu
  24.04 and newer) or `libfuse2`, or use the `.deb`.

## Windows

- **Hardware:** Same NVIDIA GPU requirements as Linux for accelerated paths.
  CPU-only is supported but slow.
- **OS:** Windows 11. Windows 10 may work but isn't routinely tested.
- **Engines:** `llama.cpp` GGUF (Vulkan, CPU or CUDA), Diffusers (CPU / CUDA),
  stable-diffusion.cpp. vLLM runs inside WSL2: **Install vLLM in WSL** in
  Settings > Accelerators.
- **Cache strategies:** Native f16, TurboQuant (CUDA llama.cpp fork), all
  diffusion caches.
- **Speculative decoding:** DFlash through vLLM in WSL2, or `llama.cpp` with a
  GGUF drafter. No MTPLX.

## CPU-only

Everything works in principle, but in practice you'll want at least 32 GB of
system RAM and patience. CPU inference is useful for development and CI; it's
not a daily driver.

## Disk

| Workload | Working size |
|---|---|
| App download | 95 – 175 MB |
| One small LLM (4-8B 4-bit GGUF) | 2 – 6 GB |
| One medium LLM (14-27B 4-bit) | 8 – 20 GB |
| SDXL pipeline | ~14 GB |
| FLUX.1-dev or FLUX.1-schnell | ~34 GB |
| Wan 2.1 T2V 14B, full size | ~80 GB |
| LTX-2.3 distilled q4 (ltx-2-mlx, with its text encoder) | ~28.5 GB |

Plan for at least 100 GB free if you're going to seriously explore image and
video models. Downloads go to the Hugging Face cache
(`~/.cache/huggingface/hub`); **Settings > Storage > Model storage** puts them
on another drive.

## Network

- Hugging Face access (gated models need your token: Settings > Providers).
- Optional outbound HTTPS to a remote OpenAI-compatible provider, if you
  configure one in Settings.

The backend itself binds to `127.0.0.1` by default and never reaches out on
its own, except to look for updates. To reach the API from other devices, turn on
**LAN access** on the Server page (or set `CHAOSENGINE_HOST=0.0.0.0` for a
headless backend).
