# Image Studio

Image Studio makes pictures from a prompt, on your computer. Every picture is kept in the Image Gallery.

## Supported models

The engine depends on the model and your computer: mflux on Apple Silicon, Hugging Face Diffusers on NVIDIA cards and
Macs, and stable-diffusion.cpp on both and on other cards.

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

Find and download models on **Images > Models**. That page lists every image model for your computer, installed or not,
with its size, the memory it needs and whether it fits (**Fits**, **Tight**, **Won't fit**; an "est." marks an estimate).
**Best fit** marks the pick of each model family, so several rows have it; the one model we recommend for your computer
is named in the Studio. The download also installs the engine the model needs.
MiniMax H3 shows only after you confirm its limits under **Models with territory limits**.

![Images > Models: one list of every image model, with fit chips and a Best fit
ribbon](../screenshots/models-image.png)

Some models are **gated**: Hugging Face asks you to accept the licence first. Do that on the model's page, then add your
Hugging Face token under **Settings > Providers**.

## Make a picture

![Image Studio](../screenshots/image-studio.png)

With no image model installed the Studio shows one card: the model that suits your computer, its download size with the
engine it needs, and **Download model**. The card also says when the model is gated, with a link to the page where you
accept its terms, and when it will be slow here. If none can run here, it says why.

1. Pick the **Model**. The line under it says whether it is installed; **Details** tells more. When another model suits
   your computer better, **Better options** opens to the **Recommended** one, with the reason and a button to get it.
2. If the engine is missing, its install button is under the model, for example **Install mflux engine** (about
   1.3 GB) or **Install** for stable-diffusion.cpp.
3. Write the **Prompt**. If the model takes one, add a **Reference image** with **Choose file** or **From gallery**.
4. Pick the **Aspect ratio**, the **Size** and the **Quality preset** (**Preview**, **Fast**, **Balanced** or **High
   quality**).
5. Press **Generate image**. The line above the button shows the time and memory it takes.

**More options** holds the exact width and height, the number of images, the seed and the negative prompt. **Expert**
holds the engine settings, such as steps, guidance and sampler. See [Studio layout](studio-layout.md).

## Image sizes

Each model has its own limit (FLUX.2 and Qwen-Image-2.1 go up to 4096 pixels). Sizes that need more memory than your
computer has are kept under **More options**, and a size that cannot fit is refused with one that does.

## Live progress

While it runs you see the step, the time and, for most models, a small preview of the picture. **Hide** puts the window
away and the run goes on; **Cancel** stops it. Pictures of a batch that were finished before the stop are kept.

Load the page again and your run is still there, with **Cancel**, and so are the prompt, the model and the settings. A
run that waits for another job shows its place in the queue.

If a run fails, the reason and **Try again** show. When only some pictures of a batch fail, you get the finished ones with
a note that says what went wrong. When the disk of your pictures folder is full, a finished picture is kept in the app's
own folder and its note says where.

## Image Gallery

Every picture lands in **Images > Gallery** by itself. Search the prompts, or filter by model, shape and project. A
card has:

- **Use same settings** and **Vary seed**, to make it again.
- **Open** and **Reveal**, to see the file.
- **Upscale…**, **Use in storyboard** and **Delete**, under **More actions**. **Delete** asks first: the file is
  deleted too and cannot be brought back.

The Gallery shows the images folder set under **Settings > Storage**. After you choose another folder, your earlier
pictures stay in the old one and are listed again when you set it back.

### Upscaling

**Upscale…** on a picture, or **Upscale this** on a new one in the Studio, makes a copy 2x or 4x larger with restored
detail. **Upscale an image…** at the top of the Gallery does the same for a file from disk. The original is never
changed.

It uses Kandinsky ImageSR 2.0 (MIT, a 4.4 GB download offered the first time) through stable-diffusion.cpp, tile by
tile, and needs about 8 GB of memory whatever the size. A result can be up to 67 megapixels (8192 × 8192) and 16384
pixels a side.

## CLI

```bash
# Browse the catalog
./scripts/chaosengine-cli image-catalog

# Download a model
./scripts/chaosengine-cli image-download "black-forest-labs/FLUX.1-schnell"

# Generate
./scripts/chaosengine-cli image-generate "a neon city skyline at night" \
    --model "black-forest-labs/FLUX.1-schnell" --steps 4 --width 1024 --height 1024 --seed 42

# Watch progress
./scripts/chaosengine-cli image-progress

# List outputs
./scripts/chaosengine-cli image-outputs
```

See [CLI recipes](../cli/recipes.md) for batch-generation patterns.
