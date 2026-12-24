# First run

The first time ChaosEngineAI launches it sets up local state, probes the
machine for inference capabilities, and registers itself with the in-app
updater. Here's what happens, in order, so you know what to expect.

## What the app does

1. **Extract runtime.** The desktop app unpacks its bundled Python runtime and
   `llama-server` into its own folder. Dev builds (`npm run tauri:dev`) use
   the editable `.venv` at the repo root instead.
2. **Spawn the FastAPI backend.** The Tauri Rust shell starts the Python
   backend on `127.0.0.1:8876` and waits for `/api/health` to return 200.
3. **Probe capabilities.** The backend introspects which engines are usable
   on this machine: MLX, `llama.cpp`, and the optional engines you
   installed. It checks again after an install.
4. **Read settings.** Settings live in `~/.chaosengine/settings.json` on every
   platform (in the moved data folder if you moved it).
5. **Open the Dashboard.** **Start here** names a chat model for this
   computer. Below it are live figures for memory, disk and the running
   models.

## Where things land on disk

| Path | Purpose |
|---|---|
| `~/.chaosengine/` | The data folder: settings, chats, projects, galleries and libraries. |
| `~/.chaosengine/bin/` | Programs you built yourself, such as `llama-server-turbo` or `sd`. |
| `~/.chaosengine/sdcpp-installed-by-app/` | stable-diffusion.cpp, when you installed it from the app. |
| `~/.chaosengine/mtplx-venv/`, `ltx2-venv/`, `vllm-venv/` | Engines with an environment of their own. |
| `~/.chaosengine/test-results/` | E2E suite JSON + Markdown reports. |
| macOS: `~/Library/Application Support/ChaosEngineAI/`<br>Windows: `%LOCALAPPDATA%\ChaosEngineAI\`<br>Linux: `~/.local/share/ChaosEngineAI/` | The runtime the app unpacked, and the GPU runtime for images and video. |
| `~/.cache/huggingface/hub/` | The Hugging Face cache: downloaded models. |
| `~/Models/` | A folder the app looks in for your own model files. |

**Settings > Storage** moves the data folder or the models to another drive, and
adds more folders to look in. A folder marked **Not there yet** is created with
the first model that needs it. To take the app off the computer, see
[Remove ChaosEngineAI](installation.md#remove-chaosengineai).

## First model

The quickest way: on the **Dashboard**, press the **Get …** button under
**Start here**. It downloads the chat model ranked best for this computer, or,
where none of the ranked models runs, one that fits well. **Chat > Models**
opens at that model, marked **Recommended to start with**, and the Dashboard
shows how far the download is. If it fails, the reason is there with a
**Try again** button. **Chat** offers the same model, and a small one for a
quick try.

To choose yourself, open **Chat > Models**. It lists every chat model in one
place: what is already on disk, the curated catalog, and Hugging Face search
results. Each row says whether it fits this computer (**Fits**, **Tight**,
**Won't fit**), and **Best fit** marks the pick of a family. Open a row to see
its sizes and download one. A small model (LFM3 1.7B, about 1 GB) is a
good way to check that everything works.

Images, Video, Voice, and Music and Audio each have their own **Models** page
with the same marks. Their Studios name the model they recommend for your
computer (the Video Studio once you have a video model). When a model needs an
engine that is not there yet, the page or the Studio shows an Install button.

!!! tip "A computer with 16 GB"
    Pick what is marked **Fits**. For chat, a 4B to 8B model in 4-bit. For
    pictures, **FLUX 3 Image Klein** in 4-bit on stable-diffusion.cpp (3.5 GB).
    Close other large apps before a run.

![Chat > Models with fit chips and Best fit ribbons](../screenshots/models-chat.png)

When the download is done, open **Chat**, click the model name under the message
box, pick the model and press **Load for Chat**. **Launch settings** in the same
window is optional: the app starts with sensible values.

## First-launch troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| The window says "ChaosEngineAI could not start" | The app's Python runtime could not be unpacked (a full disk, for example), or its backend ended while starting | Read the message, make room if the disk is full, then press **Try again**. If it still does not start, restart the computer, then install the app again over this one: chats, projects and models stay. **Copy details** and **Show log file** help with a bug report. |
| The app ran, then says the backend is offline | The backend stopped | Press **Restart backend**. If it happens again, open Settings > Diagnostics once the backend runs and press **Re-extract runtime**. |
| No GPU detected on a computer that has one | The check ran before the driver was ready | Restart the app, or Settings > Diagnostics > **Refresh**. |
| Model load fails with "MLX is not available" | The bundled Python's `mlx` didn't import | Confirm Apple Silicon hardware; on Windows and Linux, use GGUF models with `llama.cpp` instead. |
| An update could not be downloaded or installed | No connection, a full disk, or an app folder that cannot be written to | You can go on with the version you have. Open **Details** in the line above the page to see why, then press **Try again**. |
| A version you skipped is not offered any more | **Skip this version** holds until a newer one is out; **Later** holds only until the next start | Settings > General > About > **Check for updates** offers it again. |

See [Troubleshooting](../troubleshooting/faq.md) for the longer list.

## Next steps

- [System requirements](system-requirements.md) — what each platform / runtime
  combination supports.
- [Chat walk-through](../usage/chat.md) — the most-used tab.
- [CLI overview](../cli/overview.md) — drive the same backend from a terminal.
