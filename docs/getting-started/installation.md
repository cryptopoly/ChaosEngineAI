# Installation

ChaosEngineAI ships as a signed desktop application for macOS, Linux, and
Windows, plus a self-contained source tree that can run headlessly on any
platform that supports Python 3.11+.

## Option 1 — Signed desktop installer

The fastest path is the release page:

[Latest release on GitHub](https://github.com/cryptopoly/ChaosEngineAI/releases/latest)

| Platform | File | Notes |
|---|---|---|
| **macOS** (Apple Silicon) | `ChaosEngineAI_*_aarch64.dmg` | Signed + notarized |
| **Linux** x86_64 (portable) | `ChaosEngineAI_*_amd64.AppImage` | In-app updates supported |
| **Linux** x86_64 (Debian / Ubuntu) | `ChaosEngineAI_*_amd64.deb` | Install with `sudo apt install ./<file>`; download the next version from the release page |
| **Linux** ARM64 | `ChaosEngineAI_*_aarch64.AppImage`, `ChaosEngineAI_*_arm64.deb` | Experimental |
| **Windows** | `ChaosEngineAI_*_x64-setup.exe` | Unsigned for now — SmartScreen will warn on first run |

The app checks GitHub Releases for updates on launch. Updates are
cryptographically signed.

## Option 2 — Build from source

Use this path if you want to hack on the app, ship custom builds, or run on a
platform without a prebuilt installer.

### Prerequisites

- Rust 1.94 or newer (`rustup`, stable channel). The `rustc` in Ubuntu's own packages is older; if both are
  installed, put `~/.cargo/bin` first on your `PATH`
- Node.js 20+ and `npm`
- Python 3.11+ (3.13 also tested)
- On macOS: Xcode command-line tools (`xcode-select --install`)
- On Linux: standard build tools (`build-essential`, `libssl-dev`,
  `libwebkit2gtk-4.1-dev`, `librsvg2-dev`)

### Bootstrap

```bash
git clone https://github.com/cryptopoly/ChaosEngineAI.git
cd ChaosEngineAI

# 1. Python backend
python3 -m venv .venv
#    On a Mac with Apple silicon write ".[desktop,mlx-lm,mlx-vlm]" to get MLX too
.venv/bin/pip install -e ".[desktop]"

# 2. JS dependencies
npm install

# 3. Stage the bundled Python runtime + llama.cpp binaries into src-tauri/
npm run stage:runtime

# 4. Launch the desktop app in dev mode (Tauri shell + Vite HMR)
npm run tauri:dev
```

On Windows, write `.venv\Scripts\pip` for `.venv/bin/pip`.

The Python backend is spawned by the Tauri shell, the React UI hot-reloads,
and the Dashboard fills in within a few seconds.

### Optional extras

In the app you rarely need this table: an engine that a model needs has an
Install button in **Settings > Accelerators**, on the Models page, in the Studio
or in the launch settings.

| Capability | How to install | Notes |
|---|---|---|
| MLX inference on Apple Silicon | `.venv/bin/pip install -e ".[desktop,mlx-lm,mlx-vlm]"` | The app from the release page has it already. `mlx-vlm` is for models that see pictures. |
| TurboQuant MLX cache | `.venv/bin/pip install turboquant-mlx-full` | Apple Silicon only. |
| TurboQuant llama.cpp cache | `scripts/build-llama-turbo.sh` | Builds the `llama-server-turbo` fork into `~/.chaosengine/bin/`. |
| vLLM | Settings > Accelerators → **Install vLLM** | Linux with an NVIDIA card. Its own environment at `~/.chaosengine/vllm-venv/`; never `pip install vllm` into the app's environment, where it replaces the GPU runtime's PyTorch. On Windows the same tab installs it in WSL. |
| TriAttention | `pip install -e '.[desktop,triattention]'` in a separate environment | Linux + CUDA only. Needs vLLM 0.18 or older in the backend's own Python, so it does not run with the vLLM the app installs. |
| MTPLX, TensorFold, Splash | The launch settings of a model that can use them: **Install MTPLX**, **Install TensorFold**, **Install Splash** | MTPLX and Splash are for Apple Silicon; TensorFold also runs on Linux with an NVIDIA card. |
| DFlash speculative decoding | Settings > Accelerators → **DFlash**: on Apple Silicon its own package, on an NVIDIA card vLLM | A draft model is found by name for each chat model. |
| stable-diffusion.cpp: GGUF image models, MiniMax H3 and upscaling | Settings > Accelerators → **Install**, or build it with `scripts/build-sdcpp.sh` (`scripts/build-sdcpp.ps1` on Windows) | See below. |
| LTX video and MLX image engines | **Install LTX-2.3 engine** in Video Studio, **Install mflux engine** in Image Studio | Apple Silicon. |
| GPU runtime for images and video | **Install GPU runtime** in the Studios | Windows and Linux with an NVIDIA card. |
| Voice runtime | Voice > Models → **Voice setup** | All platforms. |
| Music pack | Music and Audio > Models → **Install the music pack** | Apple Silicon, and Windows or Linux with an NVIDIA card. |

After an install from the app nothing needs a restart unless the app says so. After
a command-line install, restart the backend.

### stable-diffusion.cpp

The app installs the project's own published build for your computer:

| Computer | Build | Download | Needs |
|---|---|---|---|
| Mac | Metal | 50 MB | Apple Silicon, macOS 26 or newer |
| Windows with an NVIDIA card | CUDA | about 1 GB | GeForce GTX 10 series or newer, driver 528.33 or newer |
| Windows with another card | Vulkan | 24 MB | |
| Linux x86_64 with an NVIDIA card (GTX 10 series or newer, driver 525.60.13 or newer) | CUDA | 1.1 GB | Ubuntu 24.04, Debian 13, Fedora 40 or newer |
| Linux x86_64, other cards | Vulkan | 41 MB | Ubuntu 24.04, Debian 13, Fedora 40 or newer, and the Vulkan loader (`libvulkan1`) |

Intel Macs, Windows on ARM and Linux on ARM have no published build: build it
yourself with the script. A build of your own in `~/.chaosengine/bin/` is never
touched.

## Verify

Once the app is open:

1. The **Dashboard** should show live figures and **Backend readiness: chat
   engines ready** in the activity feed.
2. **Settings > Diagnostics** should say that all checks are fine, or list what
   to look at.
3. From a terminal, `./scripts/chaosengine-cli health` should print
   `{"status": "ok", ...}`.

If any of the above fail, jump to [Troubleshooting](../troubleshooting/faq.md).

## Remove ChaosEngineAI

1. Quit the app, then remove the program:
    - **macOS:** drag ChaosEngineAI from Applications to the Bin.
    - **Windows:** Settings > Apps > Installed apps > ChaosEngineAI > Uninstall.
    - **Linux:** delete the `.AppImage` file. For the `.deb`,
      `dpkg -l | grep -i chaos` shows the package's name and
      `sudo apt remove <name>` removes it.
2. Your own files and the downloaded engines stay on the disk, so that a new
   installation finds them again. To remove them too, delete these folders.
   Copy what you want to keep first: this cannot be undone.

| Folder | What is in it |
|---|---|
| `~/.chaosengine/` | Chats, projects, pictures, films, voices, music, settings and engines you installed. `secrets.json` in it holds the keys you entered (a Hugging Face token, for example) as plain text. |
| macOS: `~/Library/Application Support/ChaosEngineAI/`<br>Windows: `%LOCALAPPDATA%\ChaosEngineAI\`<br>Linux: `~/.local/share/ChaosEngineAI/` | The app's unpacked runtime and the GPU runtime, often 2 GB and more. |
| `~/.cache/huggingface/hub/` | Downloaded models, usually the largest part. Other programs can use the same folder: to remove only some models, delete them in **Settings > Disk usage** before you remove the app. |
| macOS: `~/Library/WebKit/com.chaosengineai.desktop/` and `~/Library/Caches/com.chaosengineai.desktop/`<br>Windows: `%LOCALAPPDATA%\com.chaosengineai.desktop\`<br>Linux: `~/.local/share/com.chaosengineai.desktop/` | Small files of the window, such as the chosen text size. |

On Windows `~` is your user folder, `%USERPROFILE%`. If you moved the data
folder or the models, **Settings > Storage** shows where they are: look before
you remove the app.
