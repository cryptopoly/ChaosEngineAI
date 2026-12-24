# Environment variables

You need none of these for normal use. They help with servers, development and
unusual setups. They are read when the app or the backend starts, so restart
after a change.

## Server

| Variable | Default | Purpose |
|---|---|---|
| `CHAOSENGINE_HOST` | `127.0.0.1` | The address the backend listens on. `0.0.0.0` lets other devices on your network reach it. |
| `CHAOSENGINE_PORT` | `8876` | Its port. |
| `CHAOSENGINE_API_TOKEN` | new at each start | A fixed API key. The CLI sends it too. |
| `CHAOSENGINE_REQUIRE_AUTH` | the setting in the app | `0` turns the API key off, `1` turns it on. |
| `CHAOSENGINE_BEHIND_PROXY` | off | `1` for a backend started with `serve` behind a web server (reverse proxy): no caller gets the API key from `/api/auth/session`, every caller counts as one from another computer, and your site's own name is accepted. Do not set it for the desktop app. |
| `CHAOSENGINE_ALLOWED_ORIGINS` | none | Web pages that may call the API from a browser, separated by commas. |

`chaosengine-cli` uses the host and port for `serve` and for its own calls. In
the app, set them in **Server > Overview** under **Network**.

## Programs

| Variable | Default | Purpose |
|---|---|---|
| `CHAOSENGINE_LLAMA_SERVER` | found by itself | The `llama-server` to use. An installed CUDA build that works comes first; `CHAOSENGINE_LLAMA_CUDA=0` skips it. |
| `CHAOSENGINE_LLAMA_SERVER_TURBO` | `~/.chaosengine/bin/llama-server-turbo` | The TurboQuant build of `llama-server`. |
| `CHAOSENGINE_LLAMA_CLI` | found by itself | The `llama-cli` to use. |
| `CHAOSENGINE_SDCPP_BIN` | found by itself | The stable-diffusion.cpp program to use. |
| `CHAOSENGINE_TENSORFOLD_NATIVE` | the installed one | The TensorFold program to use, for example your own build on Windows. |
| `CHAOSENGINE_FFMPEG` | found by itself | The FFmpeg to use. |
| `CHAOSENGINE_MLX_PYTHON` | `.venv/bin/python` | The Python for the MLX worker. |
| `CHAOSENGINE_LLAMA_BIN_DIR` | `../llama.cpp/build/bin/` | The llama.cpp build folder that packaging copies from. |

## Folders and downloads

| Variable | Default | Purpose |
|---|---|---|
| `CHAOSENGINE_STORYBOARDS_DIR` | `storyboards/` in the data folder | Where Studio Projects are kept. |
| `HF_HOME` | `~/.cache/huggingface/` | The Hugging Face cache, where models go. |
| `HF_TOKEN` | unset | A Hugging Face token for models with an access form. In the app: **Settings > Providers**. |
| `HF_HUB_DISABLE_TELEMETRY` | `1` | The app turns the usage reports of the Hugging Face library off. |

To move the data folder or the model folder, use **Settings > Storage**.

## Behaviour

| Variable | Default | Purpose |
|---|---|---|
| `CHAOSENGINE_LLAMA_MMAP` | off on NVIDIA systems that share memory with the processor | `1` lets llama.cpp map model files there too. |
| `CHAOSENGINE_MUSIC_OFFLOAD` | automatic | On an NVIDIA card: `1` keeps parts of the music model in normal memory, `0` keeps all of it on the card. |

## See also

- [Runtime paths](../architecture/runtime-paths.md): the folders the app uses.
- [Headless install](../getting-started/headless-install.md)
