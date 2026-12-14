# Image Studio

Image Studio is the prompt-to-image workspace. It runs Stable Diffusion–class
models locally via Hugging Face Diffusers (on MPS or CUDA) or via the
stable-diffusion.cpp engine (cross-platform, lightweight) and exposes the
output through the Image Gallery.

## Supported models

| Model | Provider | Speed (M-series) | Default resolution |
|---|---|---|---|
| **FLUX.1 Schnell** | Black Forest Labs | ~4 s / 1024² | 1024 × 1024 |
| **FLUX.1 Dev** | Black Forest Labs | ~7 s / 1024² | 1024 × 1024 |
| **Stable Diffusion 3.5 Medium** | Stability AI | ~6 s / 1024² | 1024 × 1024 |
| **SD 3.5 Large Turbo** | Stability AI | ~2 s / 1024² | 1024 × 1024 |
| SDXL family (incl. SDXL-Turbo, SDXL-Lightning) | Various | ~2 – 8 s | 1024 × 1024 |
| SD 1.5 / 2.x family | Stability AI / community | ~2 s | 512 × 512 |
| Qwen-Image, Z-Image (+ Turbo) | Tongyi / community | ~3 – 8 s | 1024 × 1024 |

Find and download new models from **Images > Models**. That page lists every
image model in one place, installed or not; filter it by **Installed**,
**Available**, **Downloading** or **Needs attention**, and use **Open Studio**
to come back here.

![Images > Models: one list of every image model, with fit chips and a Best fit
ribbon](../screenshots/models-image.png)

Each row shows whether the model fits this machine (Fits, Tight, Won't fit;
an "est." marks an estimate) and the newest model of a family that fits
comfortably carries a **Best fit** ribbon.

![Image Studio with the Recommended for this machine panel](../screenshots/image-studio.png)

## Recommended for this machine

Under the prompt, **Recommended for this machine** lists the steps, size and
other settings that suit your hardware. Each suggestion has a reason and a
**Measured** or **Estimated** tag, and **Apply recommended** sets them in one
click. Controls the loaded model's engine ignores are hidden.

## Image sizes

There is no fixed 2048 px limit. Each model has its own limit (FLUX.2 and
Qwen-Image-2.1 go up to 4096) and the memory check accounts for pixels, so a
size that would not fit in memory is refused with one that does. Models
without a VAE, such as Iris-3B Turbo, render at 768 px or more; a smaller
request is raised and the result's note says so.

## Composing a generation

The right rail collects every input the runtime needs:

- **Prompt** + optional **negative prompt**.
- **Aspect ratio / quality preset.** Square (1024²), portrait (768×1344),
  landscape (1344×768), wide (1536×864), or custom.
- **Steps**, **CFG**, **sampler**, **seed**.
- **CFG decay** (flow-match models only) — linear ramp from initial CFG to
  a 1.5 floor over the schedule.
- **Distill LoRA / transformer.** Auto-populated for Hyper-SD, FLUX
  Turbo-Alpha; you can also point at a Nunchaku SVDQuant transformer for
  CUDA paths.
- **Cache strategy.** FBCache (default, threshold 0.12), TeaCache,
  TaylorSeer, MagCache, PAB, FasterCache. Strategy availability filters
  to whatever the loaded model's pipeline supports.

## Live progress

While the pipeline runs:

- A **step counter** updates in real time from the diffusers
  `callback_on_step_end` hook.
- **Live thumbnails** decode every few steps through a swapped-in TAESD /
  TAEHV tiny VAE — see what's being generated, not just a progress bar.
  Image previews are capped at ~192 px to keep the polled
  `/api/images/progress` endpoint cheap.
- **Phase log** lists each major step: VAE load, transformer load, LoRA
  fuse, denoise, decode.

Cancel mid-run with the **Cancel** button — the pipeline aborts at the
next callback boundary.

## Completion

When the run finishes the output card surfaces the full metadata: model,
prompt, seed, steps, resolution, sampler, cache strategy, distill state,
CFG decay state, and wall time. From here:

- **Open** the file directly.
- **Reveal on disk** in your file manager.
- **Clone settings** — copies the entire payload back into Image Studio
  for a re-run, optionally with a fresh seed.
- **Save** — moves the artifact into the gallery's permanent store; cold
  outputs are pruned after a configurable retention period.

## Image Gallery

Every artifact lands in the gallery automatically. Filter by model, runtime,
frame size, or full-text search across prompts. Each card carries the
full generation manifest so you can reproduce a result exactly.

### Upscaling

**Upscale…** in a card's menu, or on a finished image in the Studio, makes a
copy 2x or 4x larger with restored detail. **Upscale an image…** at the top of
the Gallery does the same for a PNG, JPEG or WebP file from disk. The original
is never changed; the copy is saved to the Gallery and says what it was made
from.

It uses Kandinsky ImageSR 2.0 (MIT, a 4.4 GB download offered the first time)
through stable-diffusion.cpp, tile by tile, so GPU memory stays at about 8 GB
whatever the size. A result can be up to 67 megapixels (8192 × 8192) and 16384
pixels a side. On an RTX 4090, 1024² to 2048² takes about 9 seconds, to 4096²
about 25 seconds, and an 8192² result just under 3 minutes.

## CLI

```bash
# Browse the catalog
./scripts/chaosengine-cli image-catalog | jq '.entries[].repo'

# Download a model
./scripts/chaosengine-cli image-download "black-forest-labs/FLUX.1-schnell"

# Generate
./scripts/chaosengine-cli image-generate "a neon city skyline at night" \
    --model FLUX.1-schnell --steps 4 --width 1024 --height 1024 --seed 42

# Watch progress
./scripts/chaosengine-cli image-progress

# List outputs
./scripts/chaosengine-cli image-outputs | jq '.outputs[] | {id, prompt, model}'
```

See [CLI recipes](../cli/recipes.md) for batch-generation patterns.
