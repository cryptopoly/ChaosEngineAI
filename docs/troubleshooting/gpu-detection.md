# GPU detection

Use this page when the app does not use your graphics card, or when image, video or chat is much slower than it should
be.

## See what the app found

- **Settings > Diagnostics > Details** shows the graphics card, its memory and its driver. The page also names the
  problems it found.
- **Model details** under a chat reply names the engine that wrote it.
- From a terminal:

```bash
./scripts/chaosengine-cli gpu-status
./scripts/chaosengine-cli metrics-gpu
./scripts/chaosengine-cli health | jq '.nativeBackends'
```

`gpu-status` has a `recommendation` when something is wrong.

## Mac with Apple silicon

The graphics card is part of the chip, so there is no driver to install. MLX and llama.cpp both use it: a GGUF model
that shows llama.cpp as its engine still runs on the GPU. `health` should say `mlxUsable: true`; if not, see the
[FAQ](faq.md#mlx-is-not-available-in-this-environment). A Mac does not report the GPU load or temperature, so
`metrics-gpu` leaves them empty.

## Windows and Linux with an NVIDIA card

First run `nvidia-smi` in a terminal. If it fails, install or repair the NVIDIA driver; the app cannot help with that.
[System requirements](../getting-started/system-requirements.md) has the driver versions.

### "Running on CPU"

This bar shows when the card is there but image and video generation cannot use it. Click **Install CUDA torch** in the
bar, or **Install GPU runtime** in Image Studio or Video Studio. Restart when the app asks for it.

If pictures or clips run but a message names a missing package, click **Install GPU runtime again** in
**Settings > Diagnostics**.

From a terminal:

```bash
./scripts/chaosengine-cli gpu-bundle-info        # size and folder
./scripts/chaosengine-cli gpu-bundle-install --wait
./scripts/chaosengine-cli gpu-bundle-status
```

The GPU runtime goes into the app's own folder. It does not touch your own Python or Conda environments.

### Chat models

- GGUF models use the graphics card through the bundled Vulkan build. **Settings > Accelerators** can install the CUDA
  build of llama.cpp, which reads long prompts faster.
- vLLM runs safetensors models. Install it in **Settings > Accelerators**: directly on Linux, inside WSL 2 on Windows.
- When a model is larger than the free memory of the card, part of it runs on the processor and replies are slow. Close
  other models or pick a smaller one.

### Linux permissions

Your user needs access to `/dev/nvidia*`. On some systems that means being in the `video` group.

## Other graphics cards

On Windows and Linux, GGUF chat models, and pictures through stable-diffusion.cpp, run on AMD and Intel cards
through Vulkan. The GPU runtime for images and video needs NVIDIA.

## No graphics card

Chat models run on the processor: pick small GGUF models. Images and videos can run there too, but take very long.

## After a driver update

Restart the app, or let it look again:

```bash
./scripts/chaosengine-cli setup-refresh
```

If the card is still not found, open an issue with the text from **Settings > Diagnostics > Copy diagnostics** and the
output of `nvidia-smi`, or of `system_profiler SPDisplaysDataType` on a Mac.

## See also

- [Model load failures](model-load-failures.md)
- [System requirements](../getting-started/system-requirements.md)
