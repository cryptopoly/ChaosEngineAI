# Headless install (CLI only)

You don't need the Tauri desktop shell to use ChaosEngineAI. The backend is
self-sufficient — install it into a Python virtualenv, run the FastAPI server,
and drive every feature through [`chaosengine-cli`](../cli/overview.md).

This is the recommended setup for servers, CI, and remote development boxes.

## Prerequisites

- Python 3.11 or newer
- `git`
- ~5 GB free disk (more if you plan to download models)
- An engine for chat models. A Mac with Apple silicon gets MLX with the install
  below. Every other computer needs `llama-server` from
  [llama.cpp](https://github.com/ggml-org/llama.cpp) on its `PATH`:
  `brew install llama.cpp`, a release from its GitHub page, or your own build
  (`CHAOSENGINE_LLAMA_SERVER` can name it instead). With an NVIDIA card the
  backend can also [install an engine](#engines-for-an-nvidia-card) for you.

You do **not** need `rustc`, `node`, `npm`, or `cargo` for headless mode.

## Install

```bash
git clone https://github.com/cryptopoly/ChaosEngineAI.git
cd ChaosEngineAI
python3 -m venv .venv
source .venv/bin/activate

# On a Mac with Apple silicon write ".[desktop,mlx-lm,mlx-vlm]" to get MLX too
pip install -e ".[desktop]"
```

`desktop` is the part the backend cannot start without; a plain
`pip install -e .` installs no packages at all. Other engines (MTPLX, vLLM,
TensorFold and so on) are installed later, when you want them.

Activate the environment again in every new terminal: `serve` runs the backend
with the Python that starts it. On Windows the command is
`.venv\Scripts\activate`, and `python scripts\chaosengine-cli` takes the place
of `./scripts/chaosengine-cli`.

## Run the backend

```bash
./scripts/chaosengine-cli serve
```

This binds FastAPI to `127.0.0.1:8876` and runs in the foreground until you
hit `Ctrl-C`. To run it in the background you can use `nohup`, `tmux`, or a
systemd unit — the backend doesn't fork on its own.

Override host or port via environment variables or flags:

```bash
CHAOSENGINE_HOST=0.0.0.0 CHAOSENGINE_PORT=9000 ./scripts/chaosengine-cli serve

# the other commands then need the same port
./scripts/chaosengine-cli --port 9000 health
```

## The API key

Every call except the health check needs the API key. On the same computer the CLI
gets it by itself. For `curl`, other programs and other computers, set your own
before you start the backend; without it a new one is made at every start:

```bash
export CHAOSENGINE_API_TOKEN=choose-a-long-random-value
./scripts/chaosengine-cli serve
```

If people reach this computer through a web server (reverse proxy), also set
`CHAOSENGINE_BEHIND_PROXY=1` and block `/api/auth/session` in that web server.
Otherwise it can give your key to its visitors. A web server on another computer
also needs LAN access: `CHAOSENGINE_HOST=0.0.0.0`. See
[Behind a web server](../usage/server-mode.md#behind-a-web-server-reverse-proxy)
for an example.

## Smoke test

```bash
./scripts/chaosengine-cli health
./scripts/chaosengine-cli routes | jq '.count'
./scripts/chaosengine-cli status | jq '.runtime.state'
```

A healthy install reports `"ok"`, several hundred routes, and a runtime
state of `"idle"`.

## Engines for an NVIDIA card

Both installs run in the background; the second command of each pair shows how
far it is, until `done` is true.

```bash
# llama.cpp with CUDA, for GGUF models (Linux and Windows)
./scripts/chaosengine-cli call POST /api/setup/install-llama-cuda
./scripts/chaosengine-cli call GET /api/setup/install-llama-cuda/status | jq '{phase, percent, done, error}'

# vLLM, for safetensors models (Linux)
./scripts/chaosengine-cli call POST /api/setup/install-vllm
./scripts/chaosengine-cli call GET /api/setup/install-vllm/status | jq '{phase, percent, done, error}'
```

## Add a model

A small GGUF model (about 1.1 GB) runs on every computer that has
`llama-server`:

```bash
# Catalog search
./scripts/chaosengine-cli search "lfm3"

# Download one file of the repository, and wait for it
./scripts/chaosengine-cli download LiquidAI/LFM3-1.7B-GGUF --file LFM3-1.7B-Q4_K_M.gguf --wait

# Load + prompt
./scripts/chaosengine-cli load LiquidAI/LFM3-1.7B-GGUF
./scripts/chaosengine-cli prompt "Write a Rust quicksort." --max-tokens 256 --stream
```

A repository with `.safetensors` files, such as `Qwen/Qwen3-4B`, needs MLX on a
Mac, or vLLM on Linux with an NVIDIA card (`load Qwen/Qwen3-4B --backend vllm`).

You can also copy a model into one of the model folders: `load <name>` looks there
once more before it says that a model is not downloaded. To see it in lists at once,
run `./scripts/chaosengine-cli call POST /api/models/rescan`.

## OpenAI-compatible endpoint

Once a model is loaded, the same backend exposes
`/v1/chat/completions`, `/v1/models`, and `/v1/embeddings`:

```bash
curl http://127.0.0.1:8876/v1/chat/completions \
  -H "Authorization: Bearer $CHAOSENGINE_API_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "current-model",
    "messages": [{"role": "user", "content": "hi"}]
  }'
```

Point any OpenAI client at `http://127.0.0.1:8876/v1` and give it the same key.

## What you give up

A headless install skips:

- The desktop window (no in-app updater, no signed bundle).
- The React UI (Image Studio, Video Studio, the Dashboard, etc. all live
  there — the headless backend still exposes the underlying HTTP endpoints).
- The cross-platform signed installer pipeline.

Every feature in the desktop app is reachable through the same FastAPI
endpoints — see the [CLI reference](../cli/reference.md) for the per-route
mapping and the [API reference](../reference/api.md) for the raw HTTP surface.
