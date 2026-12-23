# FAQ

## "The backend is not answering"

The window talks to a backend program on `127.0.0.1:8876` (or another port when that one is taken). When it does not answer, a bar at
the top says so, with the reason when the app knows it.

1. Wait a moment. The app starts a stopped backend again by itself and reconnects.
2. Click **Restart backend** in the bar, or in **Settings > Diagnostics**.
3. Still nothing: **Settings > Diagnostics > Re-extract runtime**, then **Restart backend**. This unpacks the app's own
   Python and engines again and helps after a broken install or update.
4. The bar shows **Why it stopped** and **Full log** with the path of the log file. Add both to a bug report.

On Linux, a window that does not open at all often lacks a system library: see
[Linux system libraries](../getting-started/system-requirements.md#linux-system-libraries).

## An engine is missing

Each engine has an Install button where you need it. Installs run in the background and show their progress.

| You need | Where to install it |
|---|---|
| stable-diffusion.cpp (GGUF image models, upscaling) | **Settings > Accelerators**, or the message in Image Studio and Video Studio |
| GPU runtime for images and video (NVIDIA) | **Install GPU runtime** in Image Studio or Video Studio |
| llama.cpp for NVIDIA cards | **Settings > Accelerators** |
| vLLM (Linux, or WSL 2 on Windows, with an NVIDIA card) | **Settings > Accelerators** |
| MTPLX, TensorFold, Splash, DFlash | the launch settings of a model that can use them; DFlash also in **Settings > Accelerators** |
| LTX video and mflux images (Mac) | their Install buttons in Video Studio and Image Studio |
| FFmpeg | **Settings > Accelerators** |
| Voice | the **Voice setup** card in **Voice > Models** |
| Music | **Install the music pack** in **Music and Audio > Models** |

## "MLX is not available in this environment"

MLX needs a Mac with Apple silicon. On other computers, pick a GGUF model: it runs on llama.cpp. **Chat > Models** marks
which models fit your computer.

On a Mac with Apple silicon:

- Try **Restart backend**, then **Re-extract runtime**, both in **Settings > Diagnostics**.
- When you run from the source code, the Python must be native: `file $(which python3)` has to say `arm64`.
- `./scripts/chaosengine-cli health | jq '.nativeBackends.mlxUsable'` says `true` once it works.

## The DFlash setting is not shown

DFlash is offered only when all of these are true:

- the model has a DFlash draft model: see [DFlash](../features/dflash.md);
- it runs on MLX, or on vLLM with an NVIDIA card. GGUF models use other drafts.

If the setting is there but DFlash is not installed, the same place has an Install button.

## Speculative decoding is on but the reply was not faster

Open **Model details** under the reply. It names the engine and says whether a draft was used, and why not if it was not.

- **MTPLX:** the model needs MTP heads and MTPLX must be installed. See [MTPLX](../features/mtplx.md).
- **DFlash:** the first load downloads the draft model, so that load takes longer.
- Creative or random text gains little: the draft guesses wrong more often.

## A page shows "Try again"

When one page fails, the rest of the app keeps running. Click **Try again** on that page. If one chat always fails, open
another one and delete the failing chat from the list.

## A model download stops or stays at 99%

Click **Pause**, then **Resume**. A download carries on where it stopped. The last step checks the files and can take a
minute for a large model.

```bash
./scripts/chaosengine-cli download-status | jq '.downloads'
./scripts/chaosengine-cli download-cancel <repo>
./scripts/chaosengine-cli download <repo>      # carries on
```

A model with an access form on Hugging Face needs your token: **Settings > Providers**.

## Another program gets "401" from the server

Every request needs the API key. **Server > Overview** shows it (**Reveal**, **Copy**). The key is new at each start,
unless you set `CHAOSENGINE_API_TOKEN`. See [Server mode](../usage/server-mode.md).

## See also

- [Model load failures](model-load-failures.md)
- [MTPLX install issues](mtplx-install-issues.md)
- [GPU detection](gpu-detection.md)
- [Orphan workers](orphan-workers.md)
