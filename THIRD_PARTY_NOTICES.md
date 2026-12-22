# Third-Party Notices

ChaosEngineAI incorporates or depends on the following third-party
projects. Each is subject to its own licence as noted below.

---

## Bundled / Built-from-Source Binaries

These may be compiled from source and shipped alongside ChaosEngineAI.
The desktop runtime carries their licence texts in its `licenses/` folder
(`scripts/stage-runtime.mjs` stages them from the repository's `licenses/`
folder for each binary it bundles, together with this file).

### llama.cpp (upstream)

- **Repository:** <https://github.com/ggml-org/llama.cpp>
- **Licence:** MIT
- **Copyright:** Copyright (c) 2023-2026 The ggml authors
- **Binary:** `llama-server`, `llama-cli`
- **Usage:** Standard GGUF inference backend.

### llama-cpp-turboquant (TurboQuant fork of llama.cpp)

- **Repository:** <https://github.com/TheTom/llama-cpp-turboquant>
- **Licence:** MIT (inherited from upstream llama.cpp)
- **Copyright:** Copyright (c) 2023-2026 The ggml authors
- **Binary:** `llama-server-turbo`, `llama-cli-turbo`
- **Usage:** Adds turbo2/3/4 KV cache quantisation types used by the
  TurboQuant cache strategy. Actively maintained fork with support for
  recent model architectures (Gemma 4, etc.).

> **MIT licence notice (applies to both llama.cpp and the TurboQuant fork):**
>
> Permission is hereby granted, free of charge, to any person obtaining
> a copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including
> without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to
> the following conditions:
>
> The above copyright notice and this permission notice shall be
> included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
> EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.

### Libraries compiled into llama-server and llama-server-turbo

Both builds compile in two header libraries that llama.cpp vendors; their MIT notices ship in the runtime's
`licenses/` folder as `cpp-httplib.txt` and `nlohmann-json.txt`.

| Library | Repository | Version (llama.cpp `b13549`) | Licence | Copyright |
|---------|-----------|------------------------------|---------|-----------|
| cpp-httplib (the HTTP server) | <https://github.com/yhirose/cpp-httplib> | 0.71.0 | MIT | Copyright (c) 2017 yhirose |
| JSON for Modern C++ (nlohmann/json) | <https://github.com/nlohmann/json> | 3.12.0 | MIT | Copyright (c) 2013-2025 Niels Lohmann |

### stable-diffusion.cpp

- **Repository:** <https://github.com/leejet/stable-diffusion.cpp>
- **Licence:** MIT
- **Copyright:** Copyright (c) 2023 leejet
- **Binary:** `sd` (built from `sd-cli` by `scripts/build-sdcpp.sh`; staged into the
  desktop bundle when it is present at build time)
- **Usage:** Cross-platform image and video generation lane (FLUX.1, Qwen-Image-2.1
  and the Wan GGUF rows). The MIT permission notice above applies to it, with the
  copyright holder named here.
- **Downloaded on request:** the release bundles carry no `sd`. The Install button (Settings > Accelerators) downloads
  upstream's own build of the pinned commit, release `master-1278-f5917dd`, checked against the SHA-256 digests in
  `backend_service/sdcpp_release.py`, into `~/.chaosengine/sdcpp-installed-by-app`, and keeps the licence texts that come
  with it: ggml (MIT), libwebp and libwebm (BSD 3-Clause), BoringSSL (Mac, Windows) or OpenSSL (Linux) (Apache 2.0) and,
  in the CUDA build, NVIDIA CUTLASS (BSD 3-Clause).
- **Pinned commit:** `f5917dd` (build 1278), `SDCPP_REF` in `scripts/build-sdcpp.sh`. The upscale script in
  `backend_service/sdcpp_upscale_runtime.py` is adapted from its `dgl-templates/kandinsky_imagesr/upscale.dgl` (MIT).

#### CUDA runtime DLLs beside `sd.exe` (Windows CUDA builds)

A Windows CUDA build of `sd` (`scripts/build-sdcpp.ps1`) loads `cudart64_*.dll`, `cublas64_*.dll` and
`cublasLt64_*.dll` (about 790 MB for CUDA 12.8, about 555 MB for the CUDA 13 `_13` set) from its own folder, and `scripts/stage-runtime.mjs` copies whichever
sit beside it into the installer. These are **NVIDIA proprietary, not permissive**: they are redistributed under the
NVIDIA CUDA Toolkit End User License Agreement (<https://docs.nvidia.com/cuda/eula/>), which lists them as
redistributable if shipped with the application, the EULA is kept with them and the licensee does not claim them as
its own. The build can fetch them from NVIDIA's portable redistributable archives (sha256 checked against NVIDIA's
redistrib JSON). The build copies the EULA text from the toolkit beside `sd.exe` as `NVIDIA-CUDA-EULA.txt`, and
`stage-runtime.mjs` stages it into the runtime's `licenses/` folder with the DLLs (a staged DLL without it is a
manifest warning). Release CI does not build `sd`, so the CI bundles carry none. On Windows with a supported NVIDIA card
the Install button downloads the same three CUDA 12 libraries from the stable-diffusion.cpp release
(`cudart-sd-bin-win-cu12-x64.zip`), straight from its authors to the user's computer.

#### MiniMax H3 weights (user-downloaded, never bundled)

The MiniMax H3 video row (listed once the user confirms a licence statement, D-76) runs on this
binary with weights the user downloads from Hugging Face: `leejet/MiniMax-H3-GGUF`
(the diffusion transformer and the Qwen3-VL-32B text encoder) and the two VAEs from
`Comfy-Org/MiniMax-H3`. They are under the **MiniMax H3 Community License Agreement**
(<https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/0919fb684102ef115126612f3fbb84d1027e7317/LICENSE>),
which applies only outside the European Union, the United Kingdom, the Republic of
Korea and the United States; its text encoder derives from Qwen3-VL-32B (Apache
2.0). ChaosEngineAI ships none of these files. Before they are listed or downloaded,
the user accepts the licence and its Acceptable Use Policy in the app and confirms
either the territory statement or that they hold MiniMax's written authorisation;
each user is responsible for following the licence.

The MiniMax-H3-Image row (gated the same way, under its own key) runs on this binary
with `unsloth/MiniMax-H3-Image-GGUF` (the pruned diffusion transformer), the image VAE
from `Comfy-Org/MiniMax-H3-Image` and the same MiniMax H3 text encoder from
`leejet/MiniMax-H3-GGUF`. The image weights are under the **MiniMax-H3-Image Community
License Agreement**
(<https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE>):
the same excluded territories, and MiniMax's written authorization above US$1 million
of annual revenue or for any hosted service offered to others. ChaosEngineAI ships
none of these files.

---

## Optional Third-Party Cache Strategies

ChaosEngineAI supports optional cache/compression strategy backends.
If installed by the user, each is subject to its own licence:

| Strategy | Package | Repository | Licence |
|----------|---------|-----------|---------|
| TriAttention | `triattention` | <https://github.com/WeianMao/triattention> | See upstream |
| TurboQuant MLX (bundled in the macOS build) | `turboquant-mlx-full` 0.30.0 | <https://github.com/manjunathshiva/turboquant-mlx> | Apache 2.0 (ships a NOTICE file) |
| MegaKernel | — | <https://github.com/Luce-Org/luce-megakernel> | See upstream |
| TeaCache (diffusion) | vendored patches | <https://github.com/ali-vilab/TeaCache> | Apache 2.0 |

### TeaCache (vendored forward patches)

TeaCache is distributed upstream as a collection of per-model Python files
(one ``teacache_forward`` per DiT class) rather than a pip package. When
ChaosEngineAI ships support for a specific diffusion pipeline it vendors
the corresponding ``teacache_forward`` into
``cache_compression/_teacache_patches/`` under the upstream Apache 2.0
licence, preserving the original copyright header in the vendored file.

- **Repository:** <https://github.com/ali-vilab/TeaCache>
- **Licence:** Apache 2.0
- **Usage:** Training-free timestep caching for FLUX, Wan2.1, Wan2.2,
  HunyuanVideo, Mochi, CogVideoX, LTX-Video, and other DiT-based diffusion
  pipelines. 1.5–2.0× image speedup and 1.6–2.1× video speedup with
  negligible visual quality loss at ``rel_l1_thresh=0.4``.

## Optional Speculative Decoding

| Package | Repository | Licence |
|---------|-----------|---------|
| `dflash-mlx` | <https://github.com/bstnxbt/dflash-mlx> | MIT |
| `mtplx` | <https://github.com/youssofal/mtplx> | Apache 2.0 |
| `tensorfold` | <https://github.com/ashhart/TensorFold> | MIT |

These libraries are **not bundled** with ChaosEngineAI. They are
optional pip dependencies that the user may install independently.

### mtplx (MTP speculative decoding on Apple Silicon)

`mtplx` provides native in-model Multi-Token Prediction speculative
decoding for models that ship baked-in MTP heads (Qwen3.5/3.6,
DeepSeek V3/R1, Qwen3-Coder-Next, Youssofal's MTPLX-Optimized
variants and MTPLX 3 packs). Powered by MTPLX —
<https://github.com/youssofal/MTPLX> (the app's load note says so too). It bundles a forked ``mlx-mtplx`` runtime that conflicts
with upstream ``mlx``, so the install lives in an **isolated venv**
at ``~/.chaosengine/mtplx-venv/`` — never co-installed with our main
``.venv``. ChaosEngineAI shells out to the ``mtplx start --model X
--port N`` CLI from ``backend_service/inference/mtplx_engine.py`` and
proxies via the package's own OpenAI-compatible HTTP server. Not
bundled in the desktop ``.app``; installed on demand from the Setup
page on Apple Silicon hosts. See FU-028 in CLAUDE.md.

> **Apache 2.0 licence summary**: free use, modification, and
> redistribution permitted with attribution preserved. Source:
> ``~/.chaosengine/mtplx-venv/lib/python*/site-packages/mtplx-*.dist-info/licenses/``
> (full LICENSE file shipped with the wheel).

### tensorfold (exact speculative decoding on Apple Silicon)

`tensorfold` is a local OpenAI-compatible inference server with per-family
kernels whose speculative drafts are verified exactly against the target
model, so drafted replies are identical to serial decoding. It pins its own
``mlx`` / ``mlx-lm`` ranges, so the install lives in an **isolated venv** at
``~/.chaosengine/tensorfold-venv/`` — never co-installed with our main
``.venv``. ChaosEngineAI shells out to ``tensorfold serve <model dir>`` from
``backend_service/inference/tensorfold_engine.py`` and proxies via the
package's own HTTP server. Not bundled in the desktop ``.app``; installed on
demand from the launch settings or the Setup page on Apple Silicon hosts.

> **MIT licence summary**: free use, modification, and redistribution
> permitted provided the copyright and permission notice are preserved.
> Source: ``~/.chaosengine/tensorfold-venv/lib/python*/site-packages/tensorfold-*.dist-info/``
> (the LICENSE file shipped with the package).

Two optional TensorFold extras can be added on demand from the launch settings
or ``chaosengine-cli tensorfold-install --extras``. They are installed into the
same isolated venv and are never bundled: ``vision`` (image input) brings
Pillow (HPND, a permissive MIT-style licence), ``transformers`` (Apache 2.0) and
``mlx-vlm`` (MIT); ``grammar`` (structured output) brings ``xgrammar``
(Apache 2.0) and, through it, PyTorch (BSD-3-Clause).

### Splash (Mac text engine, optional, D0219)

Splash (<https://github.com/incoai/splash>, Inco AI) is a local inference
engine for Apple silicon with DFlash 2 speculative decoding. It is
**Apache-2.0** licensed; its GGUF kernels include MIT-licensed llama.cpp code,
and its release archive carries its own Python 3.13 and packages, listed in the
archive's `THIRD_PARTY_NOTICES` (all permissive). ChaosEngineAI downloads one
pinned release archive on request (`splash-<version>-arm64-macos26.tar.gz`),
checks it against a sha256 pinned in `backend_service/inference/_splash.py` and
unpacks it into ``~/.chaosengine/splash/`` with its `LICENSE` and
`THIRD_PARTY_NOTICES` beside the engine
(`backend_service/routes/setup/splash.py`). It is never bundled in the
installer. The engine is `backend_service/inference/splash_engine.py`.

### TensorFold 1.x native binary (CUDA text engine on Windows and Linux)

TensorFold 1.x (<https://github.com/ashhart/TensorFold>) is a single native
binary, `tensorfold-native serve`, with CUDA and Metal back ends. It is
**Apache-2.0** licensed (free use, modification and redistribution with the
licence and notice preserved; patent grant included). It has no Python
dependencies, so there is no venv. ChaosEngineAI downloads the release archive
for the platform (Linux x86_64 / aarch64), checks its sha256 against the
published `.sha256` file and unpacks it into
``~/.chaosengine/tensorfold-native/`` (`backend_service/routes/setup/tensorfold_native.py`);
on Windows, where no archive is published, the user's own source build is
copied there. It is never bundled in the installer. The archive's licence file
stays beside the unpacked binary.
The engine is `backend_service/inference/tensorfold_native_engine.py`; the
capability gate and registry are in `_tensorfold_native.py`.
From 1.3.7 the archive's ``LICENSES/`` also holds the Tencent Hy License 1.0
(derived from Apache-2.0, with extra commercial terms for large
model-as-a-service businesses), which the archive's notices name for a
Hy4-flash tensor table; the app offers no Hy4 model.
From 1.4.0 the archive also carries a Qwen tokenizer under
``share/tensorfold/tokenizers/qwen4-ultra/`` with its own Apache-2.0 licence
file, unpacked with the rest.

## Optional Apple Silicon Image Runtime

| Package | Repository | Licence |
|---------|-----------|---------|
| `mflux` | <https://github.com/filipstrand/mflux> | MIT |

`mflux` runs image models (Qwen-Image-2.1, FLUX.1, FLUX.2, Z-Image, ...) natively
on MLX. It pins ``mlx >=0.32`` and ``torch >=2.13``, newer than the stack the
app runs, so it installs into an **isolated venv** at
``~/.chaosengine/mflux-venv/`` and is never co-installed with the main
``.venv``. ChaosEngineAI shells out to its ``mflux-generate-*`` commands from
``backend_service/image_runtime/mflux_engine.py``, one process per image. Not
bundled in the desktop ``.app``; installed on demand from the Image Studio
(``scripts/install-mflux.sh``) or with ``chaosengine-cli mflux-install``.

> **MIT licence summary**: free use, modification, and redistribution
> permitted provided the copyright and permission notice are preserved.
> Source: ``~/.chaosengine/mflux-venv/lib/python*/site-packages/mflux-*.dist-info/``
> (the LICENSE file shipped with the package).

The weights it runs keep their own licences. In particular Qwen-Image-2.1 is
under the Qwen Research Licence (non-commercial use only).

**FLUX 3 Image Klein** (`black-forest-labs/flux-3-image-klein`, Black Forest Labs; the Mac mflux row, the NVIDIA
diffusers row and the sd.cpp GGUF rows `leejet/flux-3-image-klein-GGUF`) is under the **FLUX Kommunity licence v1.0**
(non-permissive): the repo is gated, the user accepts the licence on their own Hugging Face account, use is free for
non-commercial purposes, and commercial use of outputs is allowed only below US$5M annual revenue. ChaosEngineAI
ships and redistributes none of these files.

## Optional Apple Silicon Video Runtime

| Package | Repository | Licence |
|---------|-----------|---------|
| `mlx-video` | <https://github.com/Blaizzy/mlx-video> | MIT |

`mlx-video` is an MLX-native video generation runtime for Apple Silicon
covering Wan2.1 / Wan2.2 / LTX-2 T2V, I2V, and A2V. ChaosEngineAI drives
it as a subprocess from ``backend_service/mlx_video_runtime.py`` — not
bundled, installable on demand from the Setup page on Apple Silicon
hosts. See FU-009 in CLAUDE.md.

| Package | Repository | Licence |
|---------|-----------|---------|
| `ltx-2-mlx` (`ltx-core-mlx`, `ltx-pipelines-mlx`) | <https://github.com/dgrauet/ltx-2-mlx> | MIT |

`ltx-2-mlx` is a pure MLX port of Lightricks LTX-2.3 / 2.5 (text to video with
stereo sound, no PyTorch). It pins its own ``mlx`` / ``mlx-lm`` floors, so it
installs into an **isolated venv** at ``~/.chaosengine/ltx2-venv/`` from a pinned
commit (it is not on PyPI) and is never co-installed with the main ``.venv``.
ChaosEngineAI shells out to its ``ltx-2-mlx generate --distilled`` command from
``backend_service/ltx2_mlx_runtime.py``, one process per clip. Not bundled in
the desktop ``.app``; installed on demand from the Video Studio
(``scripts/install-ltx2-mlx.sh``) or with ``chaosengine-cli ltx2-install``.

The weights it runs keep their own licences: ``dgrauet/ltx-2.3-mlx-q4`` is
derived from Lightricks LTX-2.3 under the LTX-2 community licence (free below
US$10 million annual revenue), and ``mlx-community/gemma-3-12b-it-4bit`` (the
text encoder) is under the Gemma terms of use. Neither is bundled.

### Lip sync (LTX-2.3 audio to video)

Lip sync adds no new package or weights. On NVIDIA it runs the 4-bit diffusers row
``OzzyGT/LTX-2.3-Distilled-bnb-nf4`` (diffusers, Apache 2.0; the conversion is Apache 2.0, the
LTX-2.3 weights stay under the LTX-2 community licence, free below US$10 million annual revenue) in a
worker process (``backend_service/lipsync_worker.py``); the vocal's mel spectrogram uses librosa (ISC)
and soundfile (BSD-3-Clause), both already shipped. On Apple Silicon it shells out to the same pinned
``ltx-2-mlx`` (MIT) ``a2v --distilled`` command (not yet run on a Mac). ffmpeg prepares the vocal and
muxes it into the clip. No weights are bundled.

### Sync scoring for lip-sync takes (optional add-on, installed on demand, never bundled; D-132)

"Install sync scoring" in the Video Studio's lip-sync panel puts these into
``~/.chaosengine/addons/lipsync-score`` (``backend_service/lipsync_score_addon.py``); the score runs
from the backend's own Python as a separate process. Pinned versions, wheels only:

| Package | Version | Licence |
|---|---|---|
| MediaPipe (Google, Face Landmarker) | 1.5.0 | Apache 2.0 |
| opencv-python-headless (OpenCV) | 5.1.0.95 | Apache 2.0 (bundled third-party notices in the wheel) |
| absl-py | 2.5.1 | Apache 2.0 |
| flatbuffers | 25.12.19 | Apache 2.0 |
| matplotlib (imported by MediaPipe at start) | 3.11.2 | Matplotlib licence (PSF-based, BSD-compatible) |
| contourpy | 1.4.0 | BSD-3-Clause |
| cycler | 0.12.1 | BSD-3-Clause |
| fonttools | 4.68.0 | MIT |
| kiwisolver | 1.5.1 | BSD-3-Clause |
| pyparsing | 3.3.3 | MIT |
| python-dateutil | 2.9.0.post0 | Apache 2.0 and BSD-3-Clause |
| six | 1.17.0 | MIT |
| scipy (the score's band-pass and resampling) | 1.17.1 | BSD-3-Clause (bundled third-party notices in the wheel) |
| soundfile (reads the voice) | 0.13.1 | BSD-3-Clause (its wheel bundles libsndfile, LGPL-2.1) |
| cffi | 2.0.0 | MIT |
| pycparser | 3.0 | BSD-3-Clause |

The face model ``face_landmarker.task`` (MediaPipe Face Landmarker, float16 v1, 3.8 MB, Apache 2.0
per Google's model card) is downloaded from
``https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task``
and kept only when its SHA-256 is
``64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff``. numpy, Pillow and
packaging come from the backend.

### Video upscale, fast tier (optional add-on, installed on demand, never bundled)

"Install video upscale (fast)" in Setup puts these into ``~/.chaosengine/addons/video-upscale``
(``backend_service/video_upscale/addon.py``); the model runs in its own worker process
(``backend_service/video_upscale/worker.py``) on the backend's PyTorch. Pinned versions, wheels only:

| Package | Version | Licence |
|---|---|---|
| spandrel (chaiNNer-org) | 0.4.2 | MIT |
| einops | 0.8.2 | MIT |

Weights, downloaded from the ``xinntao/Real-ESRGAN`` GitHub releases on the user's request:
``realesr-general-x4v3.pth`` (v0.2.5.0, 4,885,111 bytes) and ``RealESRGAN_x4plus.pth`` (v0.1.0,
67,040,989 bytes). Real-ESRGAN (Xintao Wang et al.) is BSD-3-Clause; the weights carry no separate
licence statement and are distributed in the repo's releases under it. The SHA-256 of each file is
not pinned yet (the release audit fails until it is).

**SeedVR2 3B (Apple Silicon Macs only, optional, downloaded on request).** ``seedvr2_ema_3b_fp16.safetensors`` and
``ema_vae_fp16.safetensors`` from ``numz/SeedVR2_comfyUI`` at the pinned revision (both SHA-256 pinned in the catalog;
7.3 GB). SeedVR2 (ByteDance Seed, ``ByteDance-Seed/SeedVR``) is Apache-2.0. It runs through ``mflux`` (filipstrand,
MIT) in the image tool's own Python environment (``backend_service/video_upscale/seedvr2_worker.py``).

### Video upscale, quality tier (optional add-on, installed on demand, never bundled)

"Install the quality upscaler" in the Upscale tab (NVIDIA on Windows or Linux only) puts these into
``~/.chaosengine/addons/video-upscale-quality`` (``backend_service/video_upscale/quality_addon.py``); the model runs
in its own worker process from that folder's own Python environment (``quality_worker.py``).

- **FlashVSR+** (OpenImagingLab, <https://github.com/OpenImagingLab/FlashVSR_Plus>) - Apache-2.0. The code is
  downloaded from the commit archive of `b515ffc6dba57fdc9ad84c66cadd87d05f27590a` and checked against a pinned
  digest of its files; it includes its own Triton attention operator (`operators/flashvsr_attn`), same licence.
- **FlashVSR+ Turbo weights** (`ruchangyao/FlashVSR_plus`, revision `46b79520946ac67dec94d1566490690953c7debc`:
  `turbo/dit.safetensors`, `turbo/lq_proj_in.safetensors`, `TCDecoder.ckpt`, 7.0 GB, each pinned by SHA-256) -
  Apache-2.0 (model card). They are fine-tuned from **Wan2.1-T2V-1.3B** (Wan-AI), Apache-2.0.

Pinned packages in that environment (``quality_requirements.txt``), wheels only, from PyPI and the PyTorch CUDA 12.8
index:

| Package | Version | Licence |
|---|---|---|
| torch (PyTorch, with its CUDA 12.8 runtime libraries) | 2.7.1+cu128 | BSD-3-Clause (NVIDIA CUDA libraries: NVIDIA software licence, redistributable as shipped by PyTorch) |
| triton-windows (Windows only; <https://github.com/triton-lang/triton-windows>) | 3.3.1.post21 | MIT |
| triton (Linux, brought by torch) | 3.3.1 | MIT |
| einops | 0.8.1 | MIT |
| imageio | 2.37.0 | BSD-2-Clause |
| imageio-ffmpeg (bundles an ffmpeg binary FlashVSR+ imports; the app's own ffmpeg does the decoding and encoding) | 0.6.0 | BSD-2-Clause (the bundled ffmpeg: LGPL/GPL build from imageio-binaries) |
| numpy | 2.2.6 | BSD-3-Clause |
| packaging | 26.4 | Apache-2.0 or BSD-2-Clause |
| opencv-python-headless | 4.12.0.88 | Apache-2.0 (MIT for the wheel packaging) |
| pillow | 11.3.0 | MIT-CMU (HPND) |
| safetensors | 0.6.2 | Apache-2.0 |
| tqdm | 4.67.1 | MPL-2.0 and MIT |

torch also brings filelock, fsspec, jinja2, MarkupSafe, networkx, setuptools, sympy, mpmath and typing-extensions
(all MIT, BSD or Apache-2.0).

### Nunchaku, CausVid LoRAs and vLLM (optional, installed by the user, never bundled)

- **Nunchaku** (<https://github.com/nunchaku-ai/nunchaku>, MIT HAN Lab) - Apache-2.0. The FLUX.1 Schnell and Dev
  SVDQuant INT4 image rows use it. It is not on PyPI under this name, so the user installs the matching wheel;
  ChaosEngineAI neither ships nor installs it. The weights are `mit-han-lab/svdq-int4-flux.1-schnell` (Apache-2.0,
  like the base model) and `mit-han-lab/svdq-int4-flux.1-dev`, which inherits the **FLUX.1 [dev] Non-Commercial
  License** (non-permissive: non-commercial use only; the user downloads it).
- **CausVid distillation LoRAs** (the two Wan 2.1 "CausVid (4-step)" video rows) - **CC BY-NC 4.0**
  (<https://creativecommons.org/licenses/by-nc/4.0/>, non-permissive: non-commercial use only). The files
  `Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors` and `Wan21_CausVid_14B_T2V_lora_rank32.safetensors` come
  from `Kijai/WanVideo_comfy` on Hugging Face and are made from the CausVid models
  (<https://github.com/tianweiy/CausVid>). The user downloads them on the first run of those rows; ChaosEngineAI ships
  none of them, and the rows' licence chip says the whole row is non-commercial.
- **vLLM** - Apache-2.0. "Install vLLM in WSL" (`backend_service/routes/setup/vllm_wsl.py`) runs `pip install vllm`
  inside the user's own WSL2 distro; nothing is bundled.
- **vLLM on native Linux** - Apache-2.0. "Install vLLM" (`backend_service/routes/setup/vllm_venv.py`) runs `pip install vllm==0.35.0` into `~/.chaosengine/vllm-venv` on the user's computer; nothing is bundled. pip also downloads its dependencies from PyPI (`backend_service/vllm_constraints.txt`): mostly MIT, BSD and Apache-2.0, plus NVIDIA's CUDA libraries under NVIDIA's proprietary licences, pycountry (LGPL-2.1) and certifi, tqdm and orjson (MPL-2.0 in whole or part).

### Sample film (bundled media)

`backend_service/storyboard/sample/film/` ships a four-shot sample project (about 1.4 MB) that this app made on
2026-11-15: the stills with Iris-3B Turbo (Sperid Labs, Apache 2.0) and the clips with LTX-2.5 distilled q4 through
`ltx-2-mlx` (weights under the LTX-2 community licence, whose section 5 says the licensor claims no rights in the
output). No model weights are bundled. The clips are shipped as the model wrote them, with their metadata unchanged
(section 6 of that licence asks that disclosures and provenance on outputs are kept); the stills were resized to
854 x 480 JPEG. The prompts are original to this project.

---

## Ported Algorithms

### DDTree (Diffusion Draft Tree)

- **Upstream:** <https://github.com/liranringel/ddtree>
- **Licence:** MIT
- **Port location:** `backend_service/ddtree.py`
- **Usage:** The tree-building and tree-mask compilation logic is ported
  to ChaosEngineAI's MLX runtime. The draft model bundle is reused from
  DFlash. No upstream code is bundled verbatim; this is a re-implementation
  of the published algorithm.

### Kolibri 1 architecture for mlx-lm (vendored)

- **Upstream:** the community port proposed in
  <https://github.com/ml-explore/mlx-lm/pull/1945>, itself ported from Aleph Alpha's
  vLLM plugin <https://github.com/Aleph-Alpha/aleph-alpha-inference>
- **Licence:** Apache 2.0 (SPDX header kept in the file)
- **Location:** `backend_service/mlx_models/kolibri1.py`, copied unmodified
- **Usage:** mlx-lm ships no `kolibri1` architecture yet, so `mlx_lm.load` reads this
  file through its `model_file` hook for Kolibri 1 checkpoints. It is no longer used
  once an mlx-lm release carries the architecture. The weights keep their own
  licence (Apache 2.0, Aleph Alpha).

### LFM3 architecture for mlx-lm (vendored)

- **Upstream:** Liquid AI's reference `modeling_lfm3.py` in
  <https://huggingface.co/LiquidAI/LFM3-1.7B> and the mlx-vlm port of it
  (<https://github.com/Blaizzy/mlx-vlm>, `mlx_vlm/models/lfm3`, commit `701456f1`)
- **Licence:** Apache 2.0 (SPDX header kept in the file)
- **Location:** `backend_service/mlx_models/lfm3.py`, rewritten against mlx-lm's
  model interface (reuses mlx-lm's LFM2 `ShortConv`)
- **Usage:** mlx-lm ships no `lfm3` architecture yet, so `mlx_lm.load` reads this
  file through its `model_file` hook for LFM3 checkpoints. It is no longer used
  once an mlx-lm release carries the architecture. The weights keep their own
  licence (LFM Open License v1.0, Liquid AI).

### MOSS-Image pipeline (vendored)

- **Upstream:** `pipeline_moss_image.py` in <https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT>,
  commit `f972bd4b4b9e3852133cc5da954d87bc32cd8fb9` (OpenMOSS)
- **Licence:** Apache 2.0 (the repo's LICENSE)
- **Location:** `backend_service/image_runtime/moss_image_pipeline.py`, copied unmodified below a
  provenance header; a test checks its sha256
- **Usage:** the MOSS-Image SFT row loads its classes from this copy instead of running the
  repo's code with `trust_remote_code`. The weights keep their own licence (Apache 2.0).

## Test tooling (dev only, never shipped)

### Playwright (browser E2E)

- **@playwright/test 1.65.0** (with `playwright` and `playwright-core`, same version) - Apache 2.0 (Microsoft)
- **Source:** <https://github.com/microsoft/playwright>
- **Location:** `e2e/` sub-package only (own `package.json` and lockfile); the app's `package.json`, lockfile and
  release bundle do not include it. A headless Chromium is downloaded on demand by `npx playwright install chromium`
  into the user cache, and is not redistributed. Security review: `research/playwright-security.md` in the private ProjectHub.

## Internationalization (FU-042)

### i18next (frontend i18n framework)

- **Upstream:** <https://github.com/i18next/i18next>
- **Licence:** MIT
- **Usage:** Core i18n runtime loaded at frontend boot
  (`src/i18n/index.ts`). Powers namespace bundles + locale switching
  for all React surfaces.

### react-i18next

- **Upstream:** <https://github.com/i18next/react-i18next>
- **Licence:** MIT
- **Usage:** React bindings (`useTranslation` hook, `<Trans>` component)
  consumed throughout `src/components/` and `src/features/`.

### i18next-icu

- **Upstream:** <https://github.com/i18next/i18next-icu>
- **Licence:** MIT
- **Usage:** ICU MessageFormat backend for plural / select rules.
  Required for correct Slavic 4-form plurals (`ru`), Polish 4-form
  plurals (`pl`), and the zero/two/few categories needed for Arabic
  (FU-046 RTL phase).

### i18next-browser-languagedetector

- **Upstream:** <https://github.com/i18next/i18next-browser-languageDetector>
- **Licence:** MIT
- **Usage:** Reads `navigator.language` + `navigator.languages` for the
  initial locale negotiation when no OS / Tauri locale is available
  (browser dev mode). In packaged builds the Tauri `tauri-plugin-os`
  locale takes priority and this is a fallback only.

### intl-messageformat

- **Upstream:** <https://github.com/formatjs/formatjs>
- **Licence:** BSD-3-Clause
- **Usage:** Transitive dep of `i18next-icu` for the ICU parser. Listed
  explicitly so its licence is acknowledged.

### Pillow and numpy (bundled with the desktop backend)

- **Pillow** (<https://github.com/python-pillow/Pillow>) - MIT-CMU (HPND). Reads fonts, makes thumbnails and
  decodes pictures.
- **numpy** (<https://github.com/numpy/numpy>) - BSD-3-Clause. Array maths for picture colours and upscaling.

Both are pinned in ``release-constraints.txt``.

### Python runtime and web server (bundled with the desktop backend)

| Component | Version | Repository | Licence |
|---|---|---|---|
| CPython (the embedded interpreter and standard library) | 3.12 (release builds) | <https://github.com/python/cpython> | Python Software Foundation License Version 2 (its `LICENSE.txt` ships in the runtime's `python/home`) |
| FastAPI | 0.135.3 | <https://github.com/fastapi/fastapi> | MIT |
| Starlette | 1.9.0 | <https://github.com/Kludex/starlette> | BSD-3-Clause |
| Uvicorn | 0.44.0 | <https://github.com/Kludex/uvicorn> | BSD-3-Clause |
| pypdf | 6.21.4 | <https://github.com/py-pdf/pypdf> | BSD-3-Clause |
| python-multipart | 0.0.31 | <https://github.com/Kludex/python-multipart> | Apache 2.0 |

Versions are the pins in ``release-constraints.txt``; each wheel's licence file ships in its
``*.dist-info`` folder in the runtime's ``site-packages``.

### Babel (Python message catalogs)

- **Upstream:** <https://github.com/python-babel/babel>
- **Licence:** BSD-3-Clause
- **Usage:** Backend gettext-style translation catalogs under
  `backend_service/locales/{lang}/LC_MESSAGES/messages.{po,mo}`. The
  `pybabel extract / update / compile` toolchain drives the workflow.
  Lazy-imported per CLAUDE.md performance guidelines so it doesn't
  cost startup on workers (mlx_worker, vllm, ddtree) that never read
  translations.

### rust-i18n

- **Upstream:** <https://github.com/longbridgeapp/rust-i18n>
- **Licence:** MIT
- **Usage:** Compile-time message catalog macro for the Tauri shell
  (`src-tauri/locales/*.yml`). Powers localized native menu / tray /
  updater dialog strings via `t!("menu.file")`.

### tauri-plugin-single-instance

- **Upstream:** <https://github.com/tauri-apps/plugins-workspace>
- **Licence:** MIT or Apache-2.0
- **Usage:** Keeps one copy of the desktop app running: a second launch
  focuses the open window (D0171).

### fluent-bundle

- **Upstream:** <https://github.com/projectfluent/fluent-rs>
- **Licence:** Apache-2.0
- **Usage:** Runtime ICU-equivalent for plural / select / select-ordinal
  in Rust. Complements `rust-i18n` for dynamic strings (e.g. updater
  progress with plural categories) that need runtime composition.

### unic-langid

- **Upstream:** <https://github.com/zbraniecki/unic-locale>
- **Licence:** MIT / Apache-2.0 dual
- **Usage:** BCP-47 language tag parsing for `fluent-bundle`. Listed
  explicitly as a transitive dep with permissive licensing.

---

## Voice I/O (STT + TTS backends)

Installed on demand by "Install voice pack" (Voice > Models) into a separate
environment, `~/.chaosengine/voice-venv`; not bundled with the app. Run by
`backend_service/voice_worker.py`.

### mlx-whisper (Apple Silicon STT)

- **Upstream:** <https://github.com/ml-explore/mlx-examples>
- **Licence:** MIT
- **Usage:** Whisper speech-to-text on MLX.

### parakeet-mlx (Apple Silicon STT)

- **Upstream:** <https://github.com/senstella/parakeet-mlx>
- **Licence:** Apache 2.0
- **Usage:** NVIDIA Parakeet TDT speech-to-text on MLX, the default on Apple
  Silicon. Weights: `mlx-community/parakeet-tdt-0.6b-v3` (NVIDIA Parakeet TDT
  0.6B v3, CC-BY-4.0, attribution: NVIDIA).

### faster-whisper (Windows / Linux STT)

- **Upstream:** <https://github.com/SYSTRAN/faster-whisper>
- **Licence:** MIT
- **Usage:** CTranslate2 Whisper. Weights:
  `mobiuslabsgmbh/faster-whisper-large-v3-turbo` and
  `Systran/faster-whisper-{small,base}` (MIT), the repos faster-whisper itself
  maps its size names to. On a machine with an NVIDIA GPU the install also adds
  NVIDIA's `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` wheels from PyPI
  (NVIDIA proprietary licence; downloaded by the user's machine, never
  redistributed by us).

### Speech-to-text on the NVIDIA GPU (the `stt-gpu` add-on, Windows / Linux)

- **Packages** (installed on request into the voice environment, `asr-site` folder; not shipped by us):
  Transformers 5.27.1, tokenizers, safetensors, accelerate, huggingface-hub (Apache-2.0); regex (Apache-2.0 AND CNRI-Python);
  psutil (BSD-3-Clause); PyTorch and torchaudio CUDA 12.8 wheels (BSD-3-Clause, with NVIDIA's CUDA libraries under
  NVIDIA's licence, downloaded by the user's machine).
- **Weights** (downloaded by the user from Hugging Face): `Qwen/Qwen3-ASR-1.7B-hf` and `Qwen/Qwen3-ASR-0.6B-hf`
  (Apache-2.0); `nvidia/parakeet-tdt-0.6b-v3` (CC-BY-4.0, attribution: NVIDIA); `ibm-granite/granite-speech-5.0-2b`
  (Apache-2.0); `CohereLabs/cohere-transcribe-2.0` and `CohereLabs/cohere-transcribe-2.0-nano` (Apache-2.0);
  `nvidia/nemotron-3.5-asr-streaming-0.6b` and `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`
  (OpenMDW-1.1, <https://openmdw.ai/license/1-1/>); `Qwen/Qwen3-ForcedAligner-0.6B-hf` (Apache-2.0, Alibaba Qwen:
  word timings for the transcripts of the families that return none; Japanese and Korean are not used, so the
  `nagisa` and `soynlp` packages it would need are not installed).

### mlx-audio (Apple Silicon TTS)

- **Upstream:** <https://github.com/Blaizzy/mlx-audio>
- **Licence:** MIT
- **Usage:** Kokoro text-to-speech on MLX. Weights: `prince-canuma/Kokoro-82M`
  (Kokoro-82M by hexgrad, Apache-2.0).

### kokoro-onnx (Windows / Linux TTS)

- **Upstream:** <https://github.com/thewh1teagle/kokoro-onnx>
- **Licence:** MIT
- **Usage:** ONNX Kokoro; model and voice files from the project's GitHub
  release (Kokoro-82M, Apache-2.0).

### misaki and spaCy (text front-end for Kokoro on MLX)

- **misaki** — <https://github.com/hexgrad/misaki> — Apache-2.0. Installed as
  `misaki[en]`; `misaki[zh]` with the optional Mandarin Chinese voices.
- **spaCy** — <https://github.com/explosion/spaCy> — MIT, with its
  `en_core_web_sm` 3.8.0 model (MIT), installed with the voice pack so misaki
  never downloads it at run time.
- **espeak-ng** (through `espeakng-loader`) — GPL-3.0-or-later; a separate
  library used for languages misaki has no rules for. Installed on the user's
  machine by the voice pack, not shipped by us.

### Silero VAD and ONNX Runtime (voice-call turn detection)

- **Silero VAD** — <https://github.com/snakers4/silero-vad> — MIT. The ONNX
  model file is downloaded from `onnx-community/silero-vad` (MIT) at a pinned
  revision when the voice pack is installed.
- **ONNX Runtime** — <https://github.com/microsoft/onnxruntime> — MIT. Runs the
  VAD model in the voice environment.

### Speaker labels (diarization)

- **sherpa-onnx** — <https://github.com/k2-fsa/sherpa-onnx> — Apache-2.0.
  Installed in the voice environment; runs the two models below on the CPU.
- **pyannote segmentation 3.0** — <https://huggingface.co/pyannote/segmentation-3.0>
  — MIT. ONNX export from `csukuangfj/sherpa-onnx-pyannote-segmentation-3-0`,
  downloaded at a pinned revision when the voice pack is installed.
- **3D-Speaker CAM++ (VoxCeleb, English)** — <https://github.com/modelscope/3D-Speaker>
  — Apache-2.0. ONNX file from `csukuangfj/speaker-embedding-models`,
  downloaded at a pinned revision.

### FFmpeg video tools (joining, mixing, tagging)

FFmpeg is **not bundled** with ChaosEngineAI and we host no FFmpeg build (decision D-49). The app finds it in this
order: a file the user chose, a download the app made, the `imageio-ffmpeg` package, and (for tagging only) a program
on the system `PATH`. The app runs it as a separate program and never links it into our code. Its Setup row and the
"Video tools are needed" prompt install it on request.

- **imageio-ffmpeg** (all systems, the one-click install). Upstream: <https://github.com/imageio/imageio-ffmpeg>
  (the Python wrapper, BSD-2-Clause) and <https://ffmpeg.org> (the program). The user's machine installs it from PyPI
  when they choose Install video tools; we distribute nothing. The macOS build we checked (ffmpeg 9.0,
  `ffmpeg-macos-aarch64-v9.0`, imageio-ffmpeg 0.8.1; the Windows file is 9.0.2) is configured with `--enable-gpl`, `libx264` and `libx265`, so the
  binary as a whole is licensed under the **GNU General Public License, version 2 or later**; its configuration line
  is printed by `ffmpeg -version`. Source: <https://ffmpeg.org/releases/>, x264 at
  <https://code.videolan.org/videolan/x264>, x265 at <https://bitbucket.org/multicoreware/x265_git>. The ltx-2-mlx
  environment keeps its own libx264 ffmpeg and is not affected by this entry.
- **BtbN LGPL builds** (Windows and Linux, optional, on request in Setup). Upstream:
  <https://github.com/BtbN/FFmpeg-Builds>, release `autobuild-2026-10-31-12-59` (ffmpeg n9.0.2, `lgpl` variant, built
  without `--enable-gpl` and `--enable-nonfree`; licence **LGPL-2.1-or-later**; source and build scripts at the
  release page and in that repository). The app downloads the pinned file from that release, checks its SHA-256
  against a value stored in the app, and runs it only after the check. The `lgpl` variant includes libass (ISC),
  FreeType (FTL: "Portions of this software are copyright The FreeType Project"), HarfBuzz (MIT), FriBidi (LGPL-2.1),
  libvpx (BSD-3-Clause) and openh264 (BSD-2-Clause, compiled from source by the builder; Cisco's patent licence
  covers only Cisco's own binary); the full list is in the build's `ffmpeg -buildconf`. BtbN, not us, distributes
  these files. This software uses code of FFmpeg licensed under the LGPLv2.1.
- **H.264 encoding:** libx264 when the ffmpeg in use has it, otherwise the system's encoder (VideoToolbox on macOS;
  NVENC, AMF or Quick Sync where the machine has them; openh264 as a last resort).

### PyAV (audio decoding)

- **Upstream:** <https://github.com/PyAV-Org/PyAV>
- **Licence:** BSD-3-Clause for PyAV itself. Its PyPI wheels bundle FFmpeg libraries built with `--enable-gpl`
  (libx264 and libx265; checked on the macOS arm64 wheel of av 14.1.0, where libavutil reports "GPL version 3 or later"),
  so treat the bundled libraries as **GPL-3.0-or-later**, not LGPL. They are installed from PyPI on the user's machine
  (voice venv), not shipped by us. Sources: <https://github.com/PyAV-Org/pyav-ffmpeg>.
- **Usage:** Decodes recordings and dropped audio / video files, so no
  `ffmpeg` command is needed.

### Japanese G2P chain (jf_* voices, Setup page only)

Installed individually from the Setup page, instead of `misaki[ja]` — see the comment in
`backend_service/routes/setup/__init__.py` for the unidic-lite rationale.

- **fugashi** — <https://github.com/polm/fugashi> — MIT AND BSD-3-Clause
- **jaconv** — <https://github.com/ikegami-yukino/jaconv> — MIT
- **mojimoji** — <https://github.com/studio-ousia/mojimoji> — Apache-2.0
- **pyopenjtalk** — <https://github.com/r9y9/pyopenjtalk> — MIT (bundles
  OpenJTalk components under their modified-BSD licence)
- **unidic-lite** — <https://github.com/polm/unidic-lite> — MIT wrapper
  (bundled UniDic dictionary data under the BSD-style UniDic licence)

## Music (ACE-Step 1.5)

Installed on demand by "Install music pack" (Music > Models) into a separate environment,
`~/.chaosengine/music-venv`; not bundled with the app. Run by `backend_service/music_worker.py`.
Weights are downloaded by the user into the Hugging Face cache at pinned revisions; none ship with the app.

### ACE-Step 1.5 (code)

- **Upstream:** <https://github.com/ace-step/ACE-Step-1.5>, pinned to commit
  `2e59c9d00d62c86ddb3d3b779203a20663f001f7` (package `ace-step` 1.5.0).
- **Licence:** MIT ("Copyright (c) 2026 ACEStep").
- **Usage:** text-to-music library driven through its Python API by our worker. The library copies its own
  model code into the checkpoint folder before loading, so the code that runs is from the pinned commit.

### ACE-Step 1.5 weights

- `ACE-Step/Ace-Step1.5` (revision `19671f406d603126926c1b7e2adc169acbcade22`: 2B turbo DiT, VAE,
  Qwen3-Embedding-0.6B text encoder, 1.7B planner LM) and `ACE-Step/acestep-v15-xl-turbo`
  (revision `d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee`).
- **Licence:** MIT on every model card (`license: mit`), not gated. The authors state the model was trained on
  legally compliant data and that generated music may be used commercially; the README asks users to check that
  a track is original, to disclose AI involvement and to get permission when adapting protected material.

### Packages the GPU bundle installs (not bundled)

The Setup "Install GPU runtime" job (`backend_service/routes/setup/gpu_bundle.py`) installs, among others: ftfy
(Apache-2.0; cleans the text prompt for Wan image-to-video) and bitsandbytes (MIT; 4-bit NF4 weights, with a
`win_amd64` wheel on PyPI), next to torch (BSD-3-Clause), diffusers, transformers, accelerate (Apache-2.0), gguf and
torchao (Apache-2.0).

### Packages the music pack installs (not bundled)

`backend_service/music_requirements.txt` (exported from the pinned `uv.lock`) installs, among others: PyTorch and
torchaudio (BSD-3-Clause), torchcodec (BSD-3-Clause), MLX and mlx-lm (MIT), transformers, diffusers, accelerate and
huggingface-hub (Apache-2.0), numpy (BSD-3-Clause), soundfile (BSD-3-Clause; bundles libsndfile, LGPL-2.1),
gradio, lightning, peft, torchao and modelscope (Apache-2.0 or BSD; pulled in by the library, not used for
inference). Checked against PyPI metadata on 2026-11-24, the rest are MIT, BSD, Apache, PSF, ISC or HPND except: the one
below; `frozendict` 2.4.7 (LGPL-3.0-only, a library installed from PyPI, replaceable by the user); the MPL-2.0 packages
`certifi`, `orjson` (MPL-2.0 AND (Apache-2.0 OR MIT)) and `tqdm` (MPL-2.0 AND MIT); and NVIDIA's CUDA runtime wheels
(`nvidia-*`, NVIDIA proprietary licence, as for the GPU bundle), which the user's machine downloads from PyPI.

- **pytorch-wavelets 1.3.0: not installed (dropped 2026-11-07, D-37, FU-138).** PyPI says "Free To Use But Restricted".
  Its LICENSE file is MIT (copyright 2020 Fergal Cotter) for the parts that are new, but the dual-tree (DTCWT) parts derive
  from Nick Kingsbury's MATLAB toolbox ("for research purposes only"), and importing the package loads that code. ACE-Step
  uses it only for the optional DCW correction, which the MLX path computes natively (Haar), so we removed it from
  `music_requirements.txt` and verified a generation without it.
  PyWavelets (MIT AND BSD-3-Clause) stays.

## Music (ACE Music V1 Flash, optional)

Installed on demand by "Install the ACE Music pack" (Music and Audio > Models) into `~/.chaosengine/ace-music`; not
bundled with the app. Driven over its local HTTP API by `backend_service/music_acemusic_client.py`.

- **Program:** <https://github.com/ACE-Music/ACE-Music-V1-Flash>, release `v0.1.2`, the Linux x86_64, Windows x86_64 and
  macOS arm64 archives pinned by SHA-256 in `backend_service/music_acemusic_env.py`. **Licence:** Apache-2.0. Its own
  `setup` installs the Python environment from the release's lock file: vLLM (Apache-2.0) and PyTorch (BSD-3-Clause) with
  NVIDIA's CUDA runtime wheels on an NVIDIA GPU, MLX (MIT) on a Mac.
- **Weights:** `ACE-Music/ACE-Music-V1-Flash` (revision `24af681c6be59f85cca8213a898de2e0b854ea04`), downloaded by the
  user; none ship with the app. **Licence:** ACE Music v1 Flash Community License Agreement (TimeDomain, Inc.): free for
  personal and commercial use under US$500,000 of yearly revenue, no hosted music generation service without a separate
  licence, no training of other models on the model or its songs, and an acceptable use policy. The app shows these terms
  before the download. The agreement also asks a product that uses the model to show the text
  "[ACE Music](https://acemusic.ai)" as a link on the screens where music is made or played and in its README, which the
  Music Studio, the Music Library and our README do.

## Sound effects (Stable Audio Open and Stable Audio 3, optional)

### Stable Audio Open Small (downloaded by the user, not bundled)

- **Source:** <https://huggingface.co/stabilityai/stable-audio-open-small>
- **Licence:** Stability AI Community License Agreement (last updated July 5, 2024),
  <https://huggingface.co/stabilityai/stable-audio-open-small/blob/ea2772170fc06f80dfd02bea6e57a44d9d4bc9d3/LICENSE>
- "This Stability AI Model is licensed under the Stability AI Community License, Copyright (c) Stability AI Ltd. All Rights Reserved."
- **Powered by Stability AI.** The model is gated: the user accepts the licence on their own Hugging Face account.
  Free for individuals and organisations with annual revenue under US$1,000,000; commercial use requires registration with
  Stability AI; outputs may not be used to train other foundation models. Not redistributed by ChaosEngineAI.
### Stable Audio Open 1.0 (downloaded by the user, not bundled)

- **Source:** <https://huggingface.co/stabilityai/stable-audio-open-1.0> (pinned revision `f21265c1e2710b3bd2386596943f0007f55f802e`)
- **Licence:** Stability AI Community License (the model card's wording; the same agreement as above, last updated July 5,
  2024, <https://stability.ai/community-license-agreement>). The repo's own `LICENSE.md` is behind the gate and was not read
  by us; the owner's real test reads it once the licence is accepted. Same terms handled as for Small: gated, **Powered by
  Stability AI**, free under US$1,000,000 annual revenue, no training other foundation models on outputs, not redistributed.
- Trained on CC0, CC BY and CC Sampling+ audio (Freesound, Free Music Archive); attribution lists are in the model repo and are
  not fetched by the app.

### Stable Audio 3 Small SFX, Small Music and Medium (downloaded by the user, not bundled)

- **Source:** <https://huggingface.co/stabilityai/stable-audio-3-small-sfx> (revision `05ca3857881c94a2b84026b1111c537d78f5f9f0`),
  <https://huggingface.co/stabilityai/stable-audio-3-small-music> (`8bdfb53c6b0fbc62113cd571fd37373efe15fa14`) and
  <https://huggingface.co/stabilityai/stable-audio-3-medium> (`d4d3579395a8ac0df4ab13b5b1d7138ce7290f81`).
- **Licence:** Stability AI Community License Agreement (last updated July 5, 2024; each repo's `LICENSE.md`, read at the
  pinned revisions on 2026-11-20). Same terms as for Stable Audio Open: gated, **Powered by Stability AI**, free under
  US$1,000,000 annual revenue, no training other foundation models on outputs, not redistributed by ChaosEngineAI.
- **T5Gemma text encoder** (`t5gemma-b-b-ul2`, inside each repo): redistributed by Stability AI under the **Gemma Terms of
  Use** (`LICENSE_GEMMA.md`); the gate also accepts the use restrictions of section 3.2 (Gemma Prohibited Use Policy). The
  repos' `NOTICE` file reads: "Gemma is provided under and subject to the Gemma Terms of Use found at
  ai.google.dev/gemma/terms". The app downloads `LICENSE.md`, `LICENSE_GEMMA.md` and `NOTICE` with the weights.
- Trained on licensed (AudioSparx) and Creative Commons (Freesound CC0, CC BY, CC Sampling+) audio, per the model cards.

- **stable-audio-tools 0.0.20** - MIT (Stability AI), installed on demand into the isolated sounds environment.
- **stable-audio-3** - MIT (Stability AI), <https://github.com/Stability-AI/stable-audio-3> at commit
  `4007b6f2987bcb760626c2b4ae3e3541753984e9`, installed on demand (`--no-deps`) into the same sounds environment. On an NVIDIA
  GPU the environment takes PyTorch 2.7.1 from the PyTorch CUDA 12.8 index (BSD-3); no flash-attn is installed.
- **T5-base** (`google-t5/t5-base`) - Apache 2.0, downloaded on demand as the text encoder.
- Sounds-pack dependencies are installed on demand (versions in `backend_service/sound_requirements.txt`): PyTorch and
  torchaudio (BSD-3), transformers and huggingface_hub (Apache 2.0), pytorch-lightning (Apache 2.0), einops, einops-exts,
  vector-quantize-pytorch, nnAudio, v-diffusion-pytorch (MIT), alias-free-torch (Apache 2.0), torchsde (Apache 2.0).
  The other pinned packages in that file were checked against their PyPI metadata on 2026-11-24 and are MIT, BSD,
  Apache 2.0, PSF, ISC or HPND, with these exceptions, all installed from PyPI on the user's machine and never bundled:
  `frozendict` 2.5.1 (LGPL-3.0-only; a dependency of einx, used as a library and replaceable by the user), `soxr` 1.1.0
  (LGPL-2.1-or-later, the libsoxr resampler it wraps), and the MPL-2.0 (file-level copyleft) packages `certifi` and `tqdm`
  (MPL-2.0 AND MIT).

## Voice cloning and watermark (optional, on demand)

- **Qwen3-TTS 12Hz Base, CustomVoice and VoiceDesign, 0.6B / 1.7B** (Alibaba Qwen; MLX conversions by mlx-community on
  Apple Silicon, the upstream `Qwen/Qwen3-TTS-12Hz-*` weights on an NVIDIA GPU) - Apache 2.0, downloaded on demand.
- **AudioSeal 0.2.1** (Meta Platforms) - MIT licence for code and model weights (`facebook/audioseal`, revision
  `3c19eba53390776cf2cc9ed5f6c9ac67ce72ecba`); installed on demand into the voice venv for the cloned-voice watermark.
  omegaconf 2.3 and antlr4-python3-runtime 4.9 - BSD-3-Clause; einops 0.8 - MIT.

## More speech models (optional, on demand, D-70)

Downloaded by the user from Voice Models, never bundled. Each is pinned to a full revision in
`backend_service/catalog/voice_models.py` (Apple Silicon) or `voice_models_cuda.py` (NVIDIA GPU).

- **Chatterbox-Turbo** (Resemble AI, `ResembleAI/chatterbox-turbo`) - MIT. Apple Silicon: the MLX conversion
  `mlx-community/chatterbox-turbo-8bit` (its card lists apache-2.0; the upstream MIT licence is shown).
- **Chatterbox Multilingual V3** (Resemble AI, `ResembleAI/chatterbox`) - MIT. Apple Silicon:
  `mlx-community/chatterbox-multilingual-v3` (MIT), with the default voice file `conds.safetensors` from
  `mlx-community/chatterbox-8bit` (card apache-2.0, upstream MIT).
- **S3TokenizerV2 weights** (`mlx-community/S3TokenizerV2`, no licence field) from the S3Tokenizer code
  (xingchensong/S3Tokenizer, Apache-2.0); fetched with both Chatterbox models.
- **VoxCPM2** (OpenBMB, `openbmb/VoxCPM2`) - Apache-2.0. Apple Silicon: `mlx-community/VoxCPM2-8bit` (Apache-2.0).
- **Orpheus 3B 0.1 fine-tuned** (Canopy Labs, `canopylabs/orpheus-3b-0.1-ft`) - licence field Apache-2.0; the model
  card lists `meta-llama/Llama-3.2-3B-Instruct` as its base model (Llama 3.2 Community Licence). Apple Silicon:
  `mlx-community/orpheus-3b-0.1-ft-8bit` with the tokenizer files of `mlx-community/orpheus-3b-0.1-ft-bf16`;
  NVIDIA GPU: `unsloth/orpheus-3b-0.1-ft-GGUF` (Q8_0) through the bundled llama-server.
- **SNAC 24 kHz codec** (Hubert Siuzdak, hubertsiuzdak/snac) - MIT. Apple Silicon: `mlx-community/snac_24khz`;
  NVIDIA GPU: the ONNX decoder `onnx-community/snac_24khz-ONNX` (MIT).
- **mlx-audio** (MIT, listed above) runs all four on Apple Silicon; it adds no watermark of its own.

### Speech GPU add-on (Windows / Linux with an NVIDIA GPU, installed on demand into the voice venv)

Verified on an RTX 4090 (ProjectHub progress/docs-progress/rtx4090-progress.md). Each package and its licence:

- `chatterbox-tts` 0.1.7 - MIT (installed without its pinned dependencies), from the upstream repository at commit
  `ab55923c` (the Multilingual V3 model is not in the PyPI release); it applies Resemble's PerTh watermark
  through `resemble-perth` 1.0.1 - MIT.
- `fugashi` 1.5.2 - MIT (bundles MeCab bindings, BSD-3-Clause) and `unidic-lite` 1.0.8 - MIT, with the UniDic
  dictionary under its BSD-3-Clause option: Japanese readings for Chatterbox, in place of `pykakasi` (GPL-3.0, not used).
- `voxcpm` 2.0.3 - Apache-2.0 (installed without its dependencies).
- `qwen-tts` 0.1.1 (Alibaba Qwen) - Apache-2.0: runs Qwen3-TTS on the GPU. It needs transformers 4.57.3, which Chatterbox's
  5.2 rules out in the same environment, so it and its own copies of transformers 4.57.3, huggingface-hub 0.36.0 and
  accelerate 1.12.0 (all Apache-2.0) go into a folder inside the voice venv (`qwen-site`, installed `--no-deps`) that
  only the Qwen3-TTS worker puts on its import path. `sox` 1.5.0 - BSD-3-Clause (a pure-Python wrapper `qwen-tts`
  imports; the sox program is not used).
- PyTorch 2.9.1 and torchaudio 2.9.1 (CUDA 12.8 wheels) - BSD-3-Clause; torchcodec 0.8.1 - BSD-3-Clause.
- transformers 5.2.0, diffusers 0.29.0, safetensors 0.5.3 - Apache-2.0; s3tokenizer 0.3.0 - Apache-2.0;
  wetext 0.2.1 - Apache-2.0, with its `kaldifst` 1.9.0 - Apache-2.0 (pinned: 1.9.1 has no Windows wheel).
- librosa 0.11.0 - ISC; conformer 0.3.2, pyloudnorm 0.2.0, spacy-pkuseg 1.0.2, einops 0.8, inflect 7.6,
  addict 2.4.0, pydantic 2 - MIT; omegaconf 2.3 - BSD-3-Clause; soundfile 0.13 - BSD-3-Clause.
- Left out on purpose: pykakasi (GPL-3.0), gradio, funasr, modelscope, datasets, matplotlib.

## Weights you download yourself

ChaosEngineAI does not ship or redistribute any model weights. The model catalogues list models that you download
from Hugging Face yourself, onto your own computer and (for gated repos) under your own Hugging Face account. Each
download is under the licence shown on its model card, and you accept that licence, not ChaosEngineAI's. The table
below names every model family the catalogues offer (text, image, video, music, sounds, speech, speech-to-text and
drafters), grouped by family rather than by quantisation or conversion. Community conversions (GGUF, MLX, 4-bit,
diffusers) keep the licence of the upstream weights they were made from, even when the conversion's card lists
another one or none.

Checked on 2026-11-24 against each upstream model card's licence field on the Hugging Face Hub and, for every
restricted licence, the licence text itself. This is a plain summary, not legal advice: the model card and its
licence file are what count, and they can change.

**Restricted** in the last column means at least one of: non-commercial use only, a revenue or user cap above which
you need another licence, a territory limit, an acceptable-use policy that restricts what you may do, or a gated repo
where you accept terms on Hugging Face before downloading. "None" means a permissive licence (Apache-2.0, MIT,
CC-BY-4.0, OpenMDW-1.1) whose only conditions are keeping the licence and notices when you share the files.

### Text models

| Family | Upstream model card | Licence | Restrictions |
|---|---|---|---|
| Gemma 4 (E2B to 31B) | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | Apache-2.0 ([Gemma 4 licence page](https://ai.google.dev/gemma/docs/gemma_4_license)) | None. Not gated. |
| Qwen 3.8 (27B) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Apache-2.0 | None. |
| Qwen 3.8 Flash-Next | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Qwen Community License 1.0 | **Restricted:** the model name must be shown in a product with over 100 million monthly active users or US$20 million monthly revenue; a model-as-a-service or AI work assistant business needs a separate licence from Qwen for commercial use. |
| Qwen 3.5, Qwen 3.6, Qwen3 Coder Next | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B), [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [Qwen/Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next) | Apache-2.0 | None. |
| Qwen 2.5 (3B, 7B, 32B, Coder 7B) | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Apache-2.0; **3B: Qwen Research Licence** | **Restricted (3B only):** research and evaluation only, no commercial use. The other sizes: none. |
| Bonsai and Ternary Bonsai | [prism-ml/Bonsai-8B-gguf](https://huggingface.co/prism-ml/Bonsai-8B-gguf) | Apache-2.0 | None. |
| Nemotron 3 Nano | [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8) | [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/) | Commercial use allowed. When you share the weights, keep the licence and the line "Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License"; suing over the model ends your licence. |
| Nemotron 3.5 Lightning, Nemotron 3.5 Bolt | [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) | [OpenMDW-1.1](https://openmdw.ai/license/1-1/) | None. |
| MiniCPM 5 | [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) | Apache-2.0 | None. |
| Kolibri 1 | [Aleph-Alpha/Kolibri-1](https://huggingface.co/Aleph-Alpha/Kolibri-1) | Apache-2.0 | None. |
| Flint | [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint) | Apache-2.0 | None. |
| Devstral Small | [mistralai/Devstral-Small-2507](https://huggingface.co/mistralai/Devstral-Small-2507) | Apache-2.0 | None. |
| Mistral Nemo | [mistralai/Mistral-Nemo-Instruct-2407](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407) | Apache-2.0 | None. |
| Mistral Large 3 | [mistralai/Mistral-Large-3-675B-Instruct-2512](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512) | Apache-2.0 | None. |
| Llama 3.3 | [meta-llama/Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) | Llama 3.3 Community License | **Restricted:** gated; acceptable use policy; "Built with Llama" when you share it or a product built on it; companies with over 700 million monthly active users need a licence from Meta. |
| Llama 4 Scout | [meta-llama/Llama-4-Scout-17B-16E-Instruct](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) | Llama 4 Community License | **Restricted:** as Llama 3.3, and its acceptable use policy does not grant the multimodal model's rights to individuals living in, or companies based in, the European Union (end users of a product built on it are not affected). |
| Phi 4 | [microsoft/phi-4](https://huggingface.co/microsoft/phi-4) | MIT | None. |
| DeepSeek V4 | [deepseek-ai/DeepSeek-V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | MIT | None. |
| GLM-5, GLM-5.1, GLM-5.3-Flash | [zai-org/GLM-5.1](https://huggingface.co/zai-org/GLM-5.1), [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | MIT | None. |
| MiniMax M2 (M2.7) | [MiniMaxAI/MiniMax-M2.7](https://huggingface.co/MiniMaxAI/MiniMax-M2.7) | MiniMax M2.7 Non-Commercial License | **Restricted:** non-commercial use only; commercial use needs MiniMax's prior written authorisation and "Built with MiniMax M2.7". |
| MiniMax M3, MiniMax-M3.1-Flash | [MiniMaxAI/MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3), [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) | MiniMax Community License | **Restricted:** commercial use needs "Built with MiniMax M3" (or M3.1-Flash) shown, and a one-time notice to MiniMax; above US$20 million yearly revenue, prior written authorisation. |
| Ornith 1.0 and 1.5 | [deepreinforce-ai/Ornith-1.0-9B](https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B), [ornith-ai/Ornith-1.5-9B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-9B-GGUF) | MIT | None. |
| Kimi K2.6 | [moonshotai/Kimi-K2.6](https://huggingface.co/moonshotai/Kimi-K2.6) | Modified MIT | **Restricted:** a product with over 100 million monthly active users or US$20 million monthly revenue must show "Kimi K2.6" in its interface. |
| LFM2.5, LFM3 | [LiquidAI/LFM2.5-24B-A2B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF), [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) | LFM Open License v1.0 | **Restricted:** commercial use is limited for organisations at or above US$10 million annual revenue (the licence's "Threshold"); non-commercial and research use is free. |
| Nanbeige 4.3 | [Nanbeige/Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) | Apache-2.0 | None. |
| Spark-X2.6 | [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B) | Apache-2.0 | None. |
| Granite Switch 4.1 | [ibm-granite/granite-switch-4.1-8b-GGUF](https://huggingface.co/ibm-granite/granite-switch-4.1-8b-GGUF) | Apache-2.0 | None. |
| Muse Glimmer | [meta-models/Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) | Apache-2.0 | None. |
| Inkling 2 | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Apache-2.0 | None. |
| DFlash and DFlash 2 drafters (speculative decoding) | [z-lab/Qwen3.6-27B-DFlash](https://huggingface.co/z-lab/Qwen3.6-27B-DFlash), [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) | MIT or Apache-2.0, per drafter | None for the Qwen, Gemma 4, Llama 3.1, gpt-oss and Kimi drafters (the Kimi one is gated). **`z-lab/MiniMax-M2.7-DFlash`: check the model card** (licence "other", gated). A drafter does not change the licence of the model it speeds up. MTP and DFlash drafters packed inside a model repo share that repo's licence. |

### Image models

| Family | Upstream model card | Licence | Restrictions |
|---|---|---|---|
| FLUX.1 Schnell | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | Apache-2.0 | Gated (accept on Hugging Face); otherwise none. |
| FLUX.1 Dev | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | FLUX.1 [dev] Non-Commercial License | **Restricted:** gated; non-commercial use only. Also covers the int4 conversion [noted above](#nunchaku-and-vllm-in-wsl-optional-installed-by-the-user-never-bundled). |
| FLUX.2 (dev, klein 4B, klein 9B, dev Turbo) | [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev), [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | dev, klein 9B and `fal/FLUX.2-dev-Turbo`: FLUX Non-Commercial License; klein 4B: Apache-2.0 | **Restricted (dev, klein 9B, dev Turbo):** gated; non-commercial use only. klein 4B: none. |
| FLUX 3 Image Klein | [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | FLUX Kommunity licence v1.0 | **Restricted:** see [the notice above](#optional-apple-silicon-image-runtime). |
| Stable Diffusion 3.5 (Medium, Large Turbo) | [stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) | Stability AI Community License | **Restricted:** gated; free while you and your affiliates earn under US$1 million a year, then a licence from Stability AI; commercial use means registering with Stability AI; acceptable use policy. |
| SDXL | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | CreativeML OpenRAIL++-M | **Restricted:** use restrictions (OpenRAIL attachment) that pass on to anyone you share it with. |
| Ideogram 4.6 dev | [leejet/Ideogram-4.6-dev-GGUF](https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF) | [Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) | **Restricted:** commercial use only while total yearly revenue, affiliates included, is under US$1,000,000; not to be sold or offered to others commercially as a service or API. Downloaded by the user, never shipped. |
| Kandinsky ImageSR 2.0 | [kandinskylab/Kandinsky-ImageSR-2.0-GGUF](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF) | MIT (its VAE is the FLUX.1-schnell one, Apache-2.0) | None. |
| Qwen-Image (original, 2512, Edit, Edit 2511) | [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image), [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) | Apache-2.0 | None. |
| Qwen-Image 2.1 and 2.1 Turbo | [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) | Qwen Research Licence | **Restricted:** non-commercial use only; see [the notice above](#optional-apple-silicon-image-runtime). |
| Z-Image (Turbo, base) | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Apache-2.0 | None. |
| Iris-3B | [speridlabs/iris-3b](https://huggingface.co/speridlabs/iris-3b) | Apache-2.0 | None. |
| MOSS-Image | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | Apache-2.0 | None. |
| ERNIE-Image (and Turbo) | [baidu/ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image) | Apache-2.0 | None. |
| Nucleus-Image | [NucleusAI/Nucleus-Image](https://huggingface.co/NucleusAI/Nucleus-Image) | Apache-2.0 | None. |
| HiDream-I1 | [HiDream-ai/HiDream-I1-Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full) | MIT | **Restricted through a component:** its pipeline also loads `meta-llama/Meta-Llama-3.1-8B-Instruct` (Llama 3.1 Community License, gated) and `google/t5-v1_1-xxl`; the card asks you to follow their terms. |
| GLM-Image | [zai-org/GLM-Image](https://huggingface.co/zai-org/GLM-Image) | MIT | It includes tokenizer and ViT weights from X-Omni: check the model card for their terms. |
| Sana Sprint (0.6B, 1.6B) | [Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers) | Apache-2.0 | **Restricted through a component:** the card points to the Gemma Terms of Use and Gemma Prohibited Use Policy for its Gemma-2-2B-IT text encoder. |
| MiniMax-H3-Image | [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | MiniMax-H3-Image Community License Agreement (text encoder: MiniMax H3 Community License Agreement) | **Restricted:** territory-limited; US$1 million revenue cap; see [the notice above](#minimax-h3-weights-user-downloaded-never-bundled). |

### Video models

| Family | Upstream model card | Licence | Restrictions |
|---|---|---|---|
| LTX-Video (0.9.x) | [Lightricks/LTX-Video](https://huggingface.co/Lightricks/LTX-Video) | LTXV RAIL-M licence, one file per version (linked from the card) | **Restricted:** RAIL-M use restrictions that pass on to anyone you share it with. |
| LTX-2 and LTX-2.3 (NVIDIA diffusers rows, Mac MLX rows) | [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3), [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) | **Restricted:** free below US$10 million annual revenue (affiliates counted together), a paid licence above it; use restrictions in its Attachment A. Conversions keep these terms even where their card says otherwise or nothing. The `ltx-2-mlx` rows also download `mlx-community/gemma-3-12b-it-4bit`, under Google's Gemma Terms of Use. See also [the video runtime notice above](#optional-apple-silicon-video-runtime). |
| LTX-2.5 | [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) | [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) (11 August 2026, amended 11 November 2026) | **Restricted:** gated; organisations at or above US$10 million annual revenue need a paid licence for anything other than non-commercial use; use restrictions. |
| Wan 2.1, Wan 2.2 | [Wan-AI/Wan2.1-T2V-14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers), [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) | Apache-2.0 | None. |
| Kandinsky 6.0 Lite | [kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers) | MIT | None. |
| HunyuanVideo | [tencent/HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo) | Tencent Hunyuan Community License | **Restricted:** territory-limited, the licence does not apply in the European Union, the United Kingdom or South Korea; acceptable use policy. The `hunyuanvideo-community` conversion the app downloads lists no licence and keeps these terms. |
| Mochi 1 | [genmo/mochi-1-preview](https://huggingface.co/genmo/mochi-1-preview) | Apache-2.0 | None. |
| CogVideoX (2B, 5B, 1.5 5B) | [THUDM/CogVideoX-5b](https://huggingface.co/THUDM/CogVideoX-5b), [THUDM/CogVideoX-2b](https://huggingface.co/THUDM/CogVideoX-2b) | 2B: Apache-2.0; 5B and 1.5 5B: CogVideoX License | **Restricted (5B, 1.5 5B):** free for academic research; commercial use needs registering for a free basic commercial licence, up to 1 million visits a month. 2B: none. |
| MiniMax H3 | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | MiniMax H3 Community License Agreement | **Restricted:** territory-limited; see [the notice above](#minimax-h3-weights-user-downloaded-never-bundled). |

### Music and sounds

| Family | Upstream model card | Licence | Restrictions |
|---|---|---|---|
| ACE-Step 1.5 | [ACE-Step/Ace-Step1.5](https://huggingface.co/ACE-Step/Ace-Step1.5) | MIT | None; see [the notice above](#ace-step-15-weights). |
| ACE Music V1 Flash | [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) | ACE Music v1 Flash Community License Agreement | **Restricted:** US$500,000 revenue cap; no hosted music service; no training of other models; link to [acemusic.ai](https://acemusic.ai); see [the notice above](#music-ace-music-v1-flash-optional). |
| Stable Audio Open (1.0, Small) | [stabilityai/stable-audio-open-small](https://huggingface.co/stabilityai/stable-audio-open-small) | Stability AI Community License | **Restricted:** gated; US$1 million revenue cap; "Powered by Stability AI"; see [the notice above](#sound-effects-stable-audio-open-and-stable-audio-3-optional). |
| Stable Audio 3 (Small SFX, Small Music, Medium) | [stabilityai/stable-audio-3-medium](https://huggingface.co/stabilityai/stable-audio-3-medium) | Stability AI Community License and Gemma Terms of Use | **Restricted:** as Stable Audio Open, plus the Gemma Prohibited Use Policy for its text encoder; see [the notice above](#sound-effects-stable-audio-open-and-stable-audio-3-optional). |

### Speech and speech-to-text

| Family | Upstream model card | Licence | Restrictions |
|---|---|---|---|
| Qwen3-TTS (Base, CustomVoice, VoiceDesign) | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Apache-2.0 | None. |
| Chatterbox (Turbo, Multilingual V3) | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox), [ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | MIT | None. |
| VoxCPM2 | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | Apache-2.0 | None. |
| Orpheus 3B | [canopylabs/orpheus-3b-0.1-ft](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft) | Apache-2.0 (licence field) | **Check the model card:** the repo is gated and its card names Llama 3.2 3B Instruct (Llama 3.2 Community License) as the base model; see [the notice above](#more-speech-models-optional-on-demand-d-70). |
| Kokoro 82M | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 | None. |
| Whisper (large-v3-turbo, small, base) | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo), [openai/whisper-small](https://huggingface.co/openai/whisper-small) | large-v3-turbo: MIT; small and base: Apache-2.0 (card licence fields); the `faster-whisper` conversions: MIT | None. |
| Parakeet TDT 0.6B v3 | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC-BY-4.0 | None beyond attribution when you share it. |
| Fluid Speech Pro | [FluidVoice-Labs/fluid-speech-pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro) | CC-BY-4.0 | Commercial use allowed with credit: "Fluid Speech Pro by FluidVoice". Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra, both CC-BY-4.0. |
| Nemotron 3.5 ASR (streaming 0.6B) and Nemotron 3.5 Transcribe (30B-A4B) | [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), [nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | OpenMDW-1.1 | None. |
| Qwen3-ASR (0.6B, 1.7B) and Qwen3-ForcedAligner | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), [Qwen/Qwen3-ForcedAligner-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) | Apache-2.0 | None. |
| Cohere Transcribe 2 and 2 Nano | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | Apache-2.0 | None. |
| Granite Speech 5.0 | [ibm-granite/granite-speech-5.0-2b](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) | Apache-2.0 | None. |
