# CLI overview

`scripts/chaosengine-cli` controls ChaosEngineAI from a terminal. It needs only Python 3 and talks to the same backend
as the app. Every backend route is within reach through `call <METHOD> <PATH>`, and more than 100 shortcuts cover the
common work.

It writes JSON to stdout and errors to stderr. It ends with 0 on success and another number on failure, so it works
with `jq` and in scripts.

## Quick start

```bash
# The backend runs while the app is open. Without the app, from a headless install:
.venv/bin/python scripts/chaosengine-cli serve &

# Is it there?
./scripts/chaosengine-cli health
./scripts/chaosengine-cli status | jq '.runtime.state'

# Find and load a model
./scripts/chaosengine-cli search "lfm3"
./scripts/chaosengine-cli download LiquidAI/LFM3-1.7B-GGUF --file LFM3-1.7B-Q4_K_M.gguf --wait
./scripts/chaosengine-cli load LiquidAI/LFM3-1.7B-GGUF

# Write
./scripts/chaosengine-cli prompt "Write a Rust quicksort" \
    --max-tokens 256 --stream --metrics
```

To call it from anywhere, add a link:

```bash
ln -s /path/to/ChaosEngineAI/scripts/chaosengine-cli ~/.local/bin/chaosengine-cli
```

`serve` needs a [headless install](../getting-started/headless-install.md): it runs the backend with the Python that
starts it. Every other command works with any Python 3.

The installed app carries the same script. Its full path is in **Settings > Integrations > Agent access**, under
**Clients that only start local programs (stdio)**.

## API key

On this computer the CLI asks the running app for the key by itself. For a backend on another computer, set the key
shown in **Server > Overview** there:

```bash
export CHAOSENGINE_API_TOKEN=...
```

## Two layers

### 1. Any route: `call`

```bash
./scripts/chaosengine-cli call GET /api/health
./scripts/chaosengine-cli call POST /api/models/load \
    --body '{"modelRef":"Qwen/Qwen3-4B"}'
./scripts/chaosengine-cli call GET /api/models/search --query q=qwen3
```

`--body` takes JSON, `--file` reads it from a file (`-` for stdin), `--query KEY=VALUE` can be given more than once,
`--stream` prints events as they come, and `--timeout` is in seconds. `routes` lists every route, and
`routes --filter /api/images` only some.

### 2. Shortcuts

| Category | Subcommands |
|---|---|
| Backend | `serve`, `status`, `health`, `runtime`, `routes`, `openapi`, `auth-session`, `mcp` |
| Find models | `search`, `hub-search`, `hub-files`, `list-weights`, `quantized-variants` |
| Models | `load`, `unload`, `download`, `download-status`, `download-cancel`, `download-delete`, `convert`, `reveal`, `delete-model` |
| Chat | `prompt`, `chat`, `chat-cancel`, `compare`, `bench`, `benchmark-run`, `cache-preview`, `tools-list` |
| Sessions | `session-create`, `session-rename`, `session-delete`, `session-fork`, `session-variant`, `session-delve`, `session-documents`, `session-document-upload`, `session-document-delete` |
| Workspaces | `workspaces-list`, `workspaces-rename`, `workspaces-delete`, `workspaces-document-delete` |
| HTML Challenge | `challenges-list`, `challenges-get`, `challenges-file`, `challenges-create`, `challenges-open-file`, `challenges-repair`, `challenges-retry`, `challenges-validate`, `challenges-delete` |
| Server | `server-status`, `server-logs`, `server-events`, `server-shutdown`, `v1-models` |
| Images | `image-generate`, `image-progress`, `image-cancel`, `image-outputs`, `image-output-get`, `image-output-delete`, `image-runtime`, `image-preload`, `image-unload`, `image-library`, `image-catalog`, `image-download`, `image-download-status`, `image-download-cancel`, `image-download-delete` |
| Videos | `video-generate`, `video-progress`, `video-cancel`, `video-outputs`, `video-output-get`, `video-output-file`, `video-output-delete`, `video-runtime`, `video-mlx-runtime`, `video-library`, `video-catalog`, `video-download`, `video-download-status`, `video-download-cancel`, `video-download-delete` |
| Install engines | `mtplx-install`, `mtplx-status`, `tensorfold-install`, `tensorfold-status`, `mflux-install`, `mflux-status`, `ltx2-install`, `ltx2-status`, `gpu-bundle-install`, `gpu-bundle-status`, `gpu-bundle-info`, `cuda-torch-install`, `wan-install`, `wan-status`, `wan-inventory`, `setup-install-package`, `setup-install-system-package`, `setup-refresh`, `turbo-update-check`, `llama-server-status` |
| Diagnostics | `diagnostics-snapshot`, `diagnostics-log-tail`, `diagnostics-reextract`, `gpu-status`, `metrics-gpu` |
| Settings | `settings-get`, `settings-patch`, `settings-storage-get`, `settings-storage-set`, `settings-storage-move`, `settings-storage-move-status` |
| Other | `adapters-list`, `finetuning-status`, `finetuning-start` (not built yet) |

`./scripts/chaosengine-cli <subcommand> --help` lists its options. Studio Projects, voice and music have no shortcuts:
use `call`, with the routes in the [CLI reference](reference.md).

`mcp` connects an outside agent: see [Agent bridge](../features/agent-bridge.md).

## Host and port

The CLI uses `127.0.0.1:8876`. If that port was taken when the app started, it uses another
one: **Server > Overview** shows it.

```bash
# For the whole shell
export CHAOSENGINE_PORT=9000

# For one command: before the subcommand
./scripts/chaosengine-cli --host 192.168.1.5 --port 9000 status
```

`serve` uses the same settings.

## Output

- **stdout**: JSON, except `prompt`, which prints the text. Streams print one JSON object per line.
- **stderr**: errors, and the steps of an install with `--wait`.
- **Exit code**: 0 on success. The error from the backend goes to stderr.

## See also

- [CLI reference](reference.md): every route, grouped by prefix.
- [CLI recipes](recipes.md): whole workflows.
- [Automation](automation.md): CI and scripts.
