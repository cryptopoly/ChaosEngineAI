# Video Studio

Video Studio makes short clips from a prompt, on your computer. It has the same layout as
[Image Studio](image-studio.md). To put clips together into a film, use [Studio Projects](storyboard.md).

## Supported models

| Model | Provider | Engines | Notes |
|---|---|---|---|
| **LTX-2.5, LTX-2.3** | Lightricks | ltx-2-mlx or mlx-video (Apple Silicon), diffusers (NVIDIA) | Sound, start and end pictures. LTX-2.5 is a gated Hugging Face repo |
| **LTX-2**, distilled and dev | Lightricks | mlx-video | Apple Silicon. Older than LTX-2.3, and a much larger download (93 GB) |
| **LTX-Video** | Lightricks | diffusers | Small and quick |
| **Wan 2.1 T2V 1.3B / 14B** | Alibaba | diffusers | From words only |
| **Wan 2.2** | Alibaba | diffusers | TI2V 5B on NVIDIA, T2V A14B |
| **Kandinsky 6.0 Lite** | Kandinsky Lab | diffusers | NVIDIA; with sound |
| **HunyuanVideo** | Tencent | diffusers | |
| **CogVideoX** | Zhipu | diffusers | |

Find and download models on **Video > Models**. The page lists the video models for your kind of computer, with the
size, the memory they need and whether they fit. **Best fit** marks the pick of each model family. The download also
installs the engine the model needs. MiniMax H3 shows only after you confirm its limits under **Models with territory
limits**.

![Video > Models](../screenshots/models-video.png)

![Video Studio](../screenshots/video-studio.png)

## LTX-2.3 and LTX-2.5 with sound

These models write stereo sound that follows your prompt, so describe the sound too: footsteps crunching in snow, wind
in the trees, a low engine hum. The status line of such a model says **makes sound**.

- On a Mac they run on an engine of their own. If it is missing, press **Install LTX-2.3 engine** (about 1 GB) in the
  Studio.
- On Windows and Linux with an NVIDIA card, **LTX-2.3 · distilled 4-bit** runs on the GPU runtime. Without such a card
  the 4-bit rows say **Needs NVIDIA** and cannot be downloaded or run.
- LTX-2.5 is gated: accept its licence on Hugging Face and add your token under **Settings > Providers** first.
- The fast (distilled) models have no steps, guidance or negative prompt; those controls are hidden.

## Make a clip

With no video model installed the Studio shows one card: the model that suits your computer, its download size with the
engine it needs, and **Download model**. The card also says when the model is gated, with a link to the page where you
accept its terms, and when it will be slow here. If none can run here, it says why. If the download fails, the reason
and **Try again** show there.

1. Pick the **Model**. The line under it says whether it is installed and the largest size this computer can make. When
   another model suits your computer better, **Better options** opens to the **Recommended** one, with the reason. If the
   engine is missing, its install button is right there.
2. Write the **Prompt**. Add a **Start image** to begin the clip from a picture, if the model takes one. When the picture
   has another shape than the clip, a line says so, and **Use the picture's shape** changes the clip's
   size, if the model makes one that comes closer.
3. Pick the **Aspect ratio**, the **Resolution** (480p up to 1440p) and the **Length** (2, 4, 6 or 8 seconds, or
   **Custom**).
4. Press **Generate video**. The line above the button shows the time and memory it takes.

**More options** holds:

- **FPS**, **Width**, **Height**, **Frames** and the seed. A number the model does not take is rounded to the nearest one
  it does when you leave the field.
- **Negative prompt**, for models that use one.
- **End image**: the clip ends on this picture.
- **Vocal for lip sync**: a WAV or FLAC file the mouth follows. The clip starts from the start image, lasts 3 to 8
  seconds and keeps this sound. A voice without music follows best. The length of the vocal is
  shown beside **Start in the vocal**: the clip can start later in it, but not after its end.

**Expert** holds the engine settings. On an NVIDIA card these include **Diffusion cache**, **Preview VAE** and **FP8
layerwise**. See [Cache strategies](../features/cache-strategies.md).

## While it runs

You see the step, the time left (from the second step on) and, for most models, a small preview. **Hide** puts the window away and the run goes on;
**Cancel** stops it. The finished clip plays in the Studio, with **Use settings**, **Upscale this**, **Reveal file** and
**Open gallery**. **Use settings** puts the clip's prompt, model, size, seed, steps, pictures and vocal back in the form,
and names a file that is gone.

If a run fails, the reason and **Try again** show, with the engine's own words under **Technical details**. When a run was
refused because too little memory is free, **Run anyway** starts it all the same: it may be slow, or stop half way.

Load the page again and your run is still there, with **Cancel**, and so are the prompt, the model and the settings.
**Delete** in the Gallery and the Studio asks first: the file is deleted too and cannot be brought back.

A finished clip is not lost when it cannot be saved in the folder you chose, for example because the disk is full or
gone. The app keeps it in its own folder, and the note on the clip says where.

## Upscaling

**Video > Upscale** makes a clip or any video file larger and sharper. Choose a file with **Browse…**, or press
**Upscale this** on a clip in the Gallery.

- **Fast** and **Fast, stronger clean-up** are for every graphics card and Mac. The page installs them the first time, or
  says what is missing.
- **Quality** adds new detail. It needs an NVIDIA card, takes much longer, and can change faces and written text.

Choose 2x, 4x or a height such as 1080p, tick **Deinterlace first** for tape recordings that show comb-like lines, and
press **Start upscaling**. A stopped run can go on with **Resume** and keeps its file name.

The original is never changed, and a new film never replaces another one: if the name is taken, by a file or by a run
that waits or was stopped, `-2`, `-3` and so on is added. Finished films are still listed after a restart of the app,
with **Show in folder**.

## Programmatic alternative

```bash
# Catalog
./scripts/chaosengine-cli video-catalog

# Download
./scripts/chaosengine-cli video-download "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

# Generate
./scripts/chaosengine-cli video-generate "a fox running through a forest at dawn" \
    --model "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" --frames 33 --fps 16 --seed 42

# Watch progress
./scripts/chaosengine-cli video-progress

# Outputs
./scripts/chaosengine-cli video-outputs
```

See [CLI recipes](../cli/recipes.md) for batch and scripted runs.
