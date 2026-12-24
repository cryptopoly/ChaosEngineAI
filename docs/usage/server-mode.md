# Server mode (OpenAI-compatible)

The backend always exposes an OpenAI-compatible HTTP surface — it's the same
endpoints the Tauri shell uses internally, and they're reachable to any
OpenAI client that lets you change the base URL.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Standard OpenAI chat completion, streaming or non-streaming. |
| `GET /v1/models` | The loaded model. |
| `POST /v1/embeddings` | Run `llama-embedding` against text inputs. |

Plus the native ChaosEngineAI surface (`/api/chat/generate`, `/api/runtime`,
etc.) for anything OpenAI doesn't model — speculative decoding state, cache
strategy reporting, runtime telemetry. See the
[API reference](../reference/api.md) for the full list.

## The Server page

The server runs whenever the app runs. **Server** in the sidebar has two views, **Overview** and **Activity**.

**Overview:**

- The address, for example `http://127.0.0.1:8876/v1`, with **Load model**, **Restart** and **Test commands**
  (ready-made `curl` lines).
- **API key**: masked until you press **Reveal**; **Copy** always copies the real key. The card says whether the key is
  required now. A new key is made each time the app starts. To keep the same one, set `CHAOSENGINE_API_TOKEN` before you start the app.
- **Connect your app**: the base URL, with Python, JavaScript and settings snippets.
- The model in use, the models kept warm beside it, LAN state and the number of requests. **Copy** on a model's card
  copies the name a program sends as `model`.
- **Network**: **Port** (1024 to 65535), **LAN access** (lets other devices on your network reach the server) and **Require the API
  key**. Press **Save network settings**, then **Restart**.
- **Recent activity**: the last few model events.

**Activity** (this was the Logs page):

- **Model timeline**: one bar per model with its loading, ready, generating,
  idle and warm phases, over 15 minutes, an hour, a day or everything kept.
- **Events**: requested, resolving, loading (weights size), loaded (seconds,
  memory), kept warm, first token (prefill time), generation (tokens per
  second), idle (after the first answer), unloaded (by you, another model, to free memory) and
  failures, each with its request id, engine, cache strategy and speculative
  method. Filter by model, level, request id or text; open a row for the full
  command line, the engine's environment and its last output.
- **Copy selected**, **Export selected** (JSON), **Pause** the live tail,
  **Latest failure**.
- **Log lines**: the plain backend log, searchable.

Events are kept in memory (the newest 1000) and in
`<data dir>/logs/model-events.jsonl` (rotated at 1 MB, three old files kept).
Tokens, API keys, secret file paths and the home folder are hidden before an
event is stored. Read them with `GET /api/server/events` (filters `model`,
`level`, `kind`, `requestId`, `since`, `limit`), the stream
`GET /api/server/events/stream`, or `chaosengine-cli server-events`.

A [headless install](../getting-started/headless-install.md) runs the same backend
without the Tauri shell: `.venv/bin/python scripts/chaosengine-cli serve`.

## Sampler parity

The OpenAI-compatible endpoint accepts the full ChaosEngineAI sampler chain:

- `temperature`, `top_p`, `top_k`, `min_p`
- `repeat_penalty`, `frequency_penalty`, `presence_penalty`
- `seed`, `mirostat` (mode + tau + eta)
- `response_format` with JSON schema for constrained output

Pass them in the request body. `llama.cpp` uses all of them; MLX models use the
temperature, `top_p`, `top_k`, `min_p`, `repeat_penalty` and the seed.

## What a request can hold

- **Model name**: upper and lower case count as the same. While a model is loading, a request waits for it.
- **Instructions**: every `system` and `developer` message reaches the model, joined in order.
- **Pictures**: `image_url` parts that hold the picture itself (`data:image/png;base64,...`). The server never fetches a
  web address, and refuses pictures for a model that cannot read images (`400`).
- **Length**: `max_tokens` or `max_completion_tokens`; more than 32768 is lowered to that.
- **`tool_choice`**: `none` works with every engine. `required` and a named function make a model on llama.cpp call a
  tool; the other engines offer the tools (or only the named one) and the model decides.
- **`response_format`**: `json_schema` and `json_object`. MLX and MTPLX models take them as a wish only. llama.cpp cannot
  use a schema together with tools (`400`), and `json_object` has no effect beside tools.
- **Streams**: `stream_options: {"include_usage": true}` adds a last chunk with the token counts. A model's thinking
  arrives as `reasoning_content`. After ten seconds without news the server sends a comment line, which clients skip.
- **Embeddings**: `encoding_format` `float` or `base64`. Send text, not token numbers.

JSON mode and JSON schemas on TensorFold need its grammar support; without it the answer is a `400` that says how to add it.
`n` and `logprobs` have no effect: there is one answer, without probabilities. Closing the connection ends the answer.

## Integration snippets

**Server > Connect your app** and **Settings > Integrations** hold ready-made snippets with your address, for example
for Continue.dev, Goose and Cursor. By hand, any OpenAI client needs three things: the base URL, the API key and a
model name. `current-model` always means the loaded model.

```python
# OpenAI Python SDK
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8876/v1",
    api_key="YOUR_API_KEY",  # Server > API key
)

resp = client.chat.completions.create(
    model="current-model",
    messages=[{"role": "user", "content": "hi"}],
)
print(resp.choices[0].message.content)
```

```bash
# curl streaming
curl -N http://127.0.0.1:8876/v1/chat/completions \
  -H 'Authorization: Bearer YOUR_API_KEY' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "current-model",
    "messages": [{"role": "user", "content": "hi"}],
    "stream": true
  }'
```

## Security

By default the server listens on `127.0.0.1`: only your own computer can reach it, and every `/v1` and `/api` call
needs the API key (`Authorization: Bearer <key>`); without it the answer is 401.

- **LAN access** opens the server to your network. Anyone who has the key can chat with your models, load and unload
  them, and make files on your computer, so share it only with people you trust. The traffic is not encrypted: beyond
  your own network, put a [web server with TLS in front](#behind-a-web-server-reverse-proxy).
- **Require the API key** can be turned off for a program that cannot send a key. Other websites open in your browser
  are still refused, unless you name them in `CHAOSENGINE_ALLOWED_ORIGINS`.
- Agents use a token of their own: **Settings > Integrations > Agent access**. While other computers can reach the
  server, an agent on one of them can use it with that token too.

### Behind a web server (reverse proxy)

To reach the server from the internet, put a web server with TLS in front of it. On the same computer that web server
connects from `127.0.0.1`, as your own programs do, and those may read the API key without having it. So set three
things:

1. Start the backend for a server, with a key of your own:

    ```bash
    export CHAOSENGINE_API_TOKEN=choose-a-long-random-value
    export CHAOSENGINE_BEHIND_PROXY=1
    ./scripts/chaosengine-cli serve
    ```

    `CHAOSENGINE_BEHIND_PROXY=1` turns `/api/auth/session`, the address that gives out the key, off for everybody,
    counts every caller as one from another computer, and accepts the name of your site. Commands on that computer
    then need `CHAOSENGINE_API_TOKEN` too.

2. Let the web server refuse that address and pass on who is asking. For nginx:

    ```nginx
    server {
        listen 443 ssl;
        server_name ai.example.com;
        ssl_certificate     /etc/ssl/ai.example.com.pem;
        ssl_certificate_key /etc/ssl/ai.example.com.key;

        # Gives the API key to programs on the same computer: never to visitors.
        location = /api/auth/session { return 403; }

        location / {
            proxy_pass http://127.0.0.1:8876;
            proxy_set_header Host $host;
            proxy_set_header X-Forwarded-For $remote_addr;
            proxy_set_header X-Forwarded-Proto $scheme;
            proxy_buffering off;        # answers and progress arrive word by word
            proxy_read_timeout 1h;
            client_max_body_size 200m;  # pictures and sound sent with a request
        }
    }
    ```

3. Leave **Require the API key** on.

**LAN access** must be on (or `CHAOSENGINE_HOST=0.0.0.0` for `serve`) when the web server runs on another computer. It
must also be on when the desktop app itself is behind a web server: do not set `CHAOSENGINE_BEHIND_PROXY` for the app,
because its own window reads the key the same way. With LAN access off and without the setting, a request that names
your site is answered `400 Invalid Host header.`

A request that carries one of the usual proxy headers (`X-Forwarded-For`, `X-Real-IP`, `Forwarded`, `Via` and the
like) never gets the key, with or without the setting. A web server or tunnel that adds none cannot be told from a
program on your computer: then only the setting and the blocked address protect the key.

The app goes online to look for updates and model information, to download the models and
engines you ask for, and to use a remote provider when you set one up. Your chats and files
stay on your computer.
