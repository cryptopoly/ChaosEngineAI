# Model load failures

When a model does not load, the app shows the reason. **Copy diagnostics** in **Settings > Diagnostics** gives the full
picture for a bug report, and the end of the log is here:

```bash
./scripts/chaosengine-cli diagnostics-log-tail --lines 200
```

## Common messages

### `MLX is not available in this environment`

See the [FAQ](faq.md#mlx-is-not-available-in-this-environment).

### `This is a GGUF model which requires llama-server`

llama-server (llama.cpp) comes with the app, so this means its files are damaged or you run from the source code.

- The app: **Settings > Diagnostics > Re-extract runtime**, then **Restart backend**.
- From source, Mac: `brew install llama.cpp`.
- From source, elsewhere: build llama.cpp, or point `CHAOSENGINE_LLAMA_SERVER` at your own `llama-server`.

If a new model does not load on a llama-server you installed yourself, that one may be too old.
`./scripts/chaosengine-cli llama-server-status` compares it with the version the app is tested with.

### `TurboQuant requires llama-server-turbo` or `Cache type ... is not supported`

The model did load, with the normal cache. For GGUF models, TurboQuant needs its own llama-server. Build it with
`./scripts/build-llama-turbo.sh` (it goes to `~/.chaosengine/bin/`), or choose **Native** as the cache.

### `No model weights found in ...`

The folder has no `.safetensors` or `.gguf` files. The download may have stopped early. Look at what is there and
download again; it carries on where it stopped:

```bash
./scripts/chaosengine-cli list-weights "<path>"
./scripts/chaosengine-cli download <repo>
```

### `This may not fit right now`

The model needs more memory than is free. You can still click **Load anyway**, but the computer may become very slow.
Better:

- close other apps, and unload image, video or voice models;
- lower the context length;
- pick a smaller model or a smaller quantisation (4-bit instead of 8-bit);
- keep **Fit in memory** on: on a graphics card, llama.cpp then keeps part of the model in normal memory.

With 16 GB of memory, start with a model that says **Fits** in **Chat > Models**.

### The model needs an engine that is not installed

Some models run on one engine only: MTPLX packs, for example. The message names the engine. Install it from the launch
settings of that model, or from **Settings > Accelerators**.

## Find the cause

1. Read the message, and **Note** in **Model details** when a reply did come.
2. Load a small model, for example LFM3 1.7B (about 1 GB, in **Chat > Models**). If that works, the large model is the problem, not the engine.
3. Load the same model with a short context:
   ```bash
   ./scripts/chaosengine-cli load <repo> --context 4096
   ```
4. Still failing: open an issue with the text from **Copy diagnostics**, the model, its size, the cache and your
   system.

## See also

- [FAQ](faq.md)
- [GPU detection](gpu-detection.md)
- [Orphan workers](orphan-workers.md)
