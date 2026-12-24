# HTTP API reference

The ChaosEngineAI backend has about 400 routes, in these groups:

- **`/api/*`**: everything the app and the CLI do.
- **`/v1/*`**: the OpenAI-compatible API: `chat/completions`, `models` and
  `embeddings`. Point an OpenAI client at `http://127.0.0.1:8876/v1`.
- **`/mcp`**: the [agent bridge](../features/agent-bridge.md).
- `/api/tags`, `/api/show`, `/api/generate`, `/api/embed` and `/api/version`:
  for programs that ask for a model server host and not for an OpenAI URL.

## Live schema

The backend serves its own OpenAPI document at:

```
GET http://127.0.0.1:8876/openapi.json
```

Pretty-print it:

```bash
./scripts/chaosengine-cli openapi | jq '.paths | keys'
```

The interactive Swagger UI lives at `http://127.0.0.1:8876/docs` and the
ReDoc rendering at `http://127.0.0.1:8876/redoc` when the backend is
running.

## Endpoint inventory

For the full per-route table, see the [CLI reference](../cli/reference.md)
— it's generated from the same OpenAPI document and groups every endpoint
by prefix.

Quick links to the key surfaces:

| Surface | Key endpoints |
|---|---|
| Health + workspace | `GET /api/health`, `GET /api/workspace`, `GET /api/runtime` |
| Models | `GET /api/models/search`, `POST /api/models/load`, `POST /api/models/unload`, `POST /api/models/download`, `POST /api/models/convert` |
| Chat | `POST /api/chat/generate`, `POST /api/chat/generate/stream`, `POST /api/chat/compare`, `POST /api/chat/sessions` |
| HTML Challenge | `GET/POST /api/chat/html-challenges`, `POST .../slots/{slot_id}/repair`, `POST .../slots/{slot_id}/retry` |
| OpenAI shim | `POST /v1/chat/completions`, `GET /v1/models`, `POST /v1/embeddings` |
| Image | `POST /api/images/generate`, `GET /api/images/progress`, `GET /api/images/outputs`, `GET /api/images/outputs/{id}/preview?size=640\|2048`, `GET /api/images/outputs/{id}/file`, `GET /api/images/catalog`, `GET /api/images/library` |
| Video | `POST /api/video/generate`, `GET /api/video/progress`, `GET /api/video/outputs`, `GET /api/video/catalog`, `GET /api/video/mlx-runtime` |
| Setup | `POST /api/setup/install-mtplx`, `POST /api/setup/install-tensorfold`, `POST /api/setup/install-gpu-bundle`, `POST /api/setup/refresh-capabilities` |
| Voice | `GET /api/voice/runtime`, `POST /api/voice/speak`, `POST /api/voice/transcribe` |
| Music | `POST /api/music/generate`, `GET /api/music/library` |
| Studio Projects | `GET/POST /api/storyboard/projects`, `GET /api/storyboard/projects/{project_id}` |
| Diagnostics | `GET /api/diagnostics/snapshot`, `GET /api/diagnostics/log-tail`, `POST /api/diagnostics/reextract-runtime` |
| Settings | `GET/PATCH /api/settings`, `GET/POST /api/settings/storage` |
| Tools | `GET /api/tools`, `GET /api/adapters` |
| Server | `GET /api/server/status`, `POST /api/server/shutdown`, `GET /api/server/logs/stream` |

## Authentication

Every `/api/` and `/v1/` call needs the API key:

```bash
curl http://127.0.0.1:8876/v1/models -H "Authorization: Bearer $CHAOSENGINE_API_TOKEN"
```

Without it the answer is `401`. Three calls work without a key:

- `GET /api/health`. To another computer it says only `status` and `appVersion`;
  with the key, and to programs on this computer, it also names the loaded model,
  the engines and the app's folder.
- `GET /api/auth/session`, which gives the key to programs on this computer. It
  answers `403` to other computers, to a request passed on by a web server, and to
  everybody when `CHAOSENGINE_BEHIND_PROXY=1` is set.
- `GET /api/system/gpu-status`, which says the platform and whether PyTorch can use the
  graphics card.

- **Server > Overview** shows the key. It is new at each start, unless you set
  `CHAOSENGINE_API_TOKEN`.
- **Require the API key** in the same place, or `CHAOSENGINE_REQUIRE_AUTH=0`,
  turns the check off. A web page then still needs its address in
  `CHAOSENGINE_ALLOWED_ORIGINS`.
- Agents on `/mcp` use a token of their own:
  **Settings > Integrations > Agent access**.

The server uses plain HTTP. For use over the internet, put a reverse proxy with
TLS in front of it, and block `/api/auth/session` there: a proxy on the same
computer looks like a program on this computer. The
[example](../usage/server-mode.md#behind-a-web-server-reverse-proxy) shows how, and
when LAN access must be on.

## Long-running endpoints

Three patterns:

**The answer comes when the work is done.** Most routes, also
`POST /api/images/generate` and `POST /api/video/generate`. Set a long timeout.
`GET /api/images/progress` and `GET /api/video/progress` show how far a run is.

**Server-Sent Events.** Streamed replies and logs: a `text/event-stream` with
one JSON object per event. Examples: `POST /api/chat/generate/stream`,
`GET /api/server/logs/stream`.

**A job in the background.** Installs, downloads and work in Studio Projects:
the `POST` returns at once and a status route reports the progress. Example:
`POST /api/setup/install-mtplx` with `GET /api/setup/install-mtplx/status`.

## Error shape

`/api/` routes answer with a `detail` that a person can read:

```json
{"detail": "Unauthorized. Supply the ChaosEngineAI API token as a Bearer token."}
```

For a request with wrong fields (`422`), `detail` is a list that names each
field. On the `/v1/` routes an unknown model gives the OpenAI form; other errors can have only `detail`:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}
```

4xx means the request was wrong or cannot be done now, 5xx that the backend
failed.

## Sentences

Sentences in the answers are English. Some carry `say` beside them (`reasonSay`
and `noteSay` for a `reason` and a `note`): a key and the figures of the sentence,
so that the app can show it in its own language. A program can ignore it.

## Changes between versions

`/api/` routes are made for the app and can change with any version. `/v1/`
follows the OpenAI API ([what a request can hold](../usage/server-mode.md#what-a-request-can-hold)). There is no rate
limit.

## See also

- [CLI reference](../cli/reference.md) — endpoint-by-endpoint listing.
- [Server mode](../usage/server-mode.md) — OpenAI-compatible workflow.
- [Architecture overview](../architecture/overview.md) — how routes map
  to backend modules.
