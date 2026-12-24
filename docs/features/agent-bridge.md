# Agent bridge: let an AI agent make images, video and voice

The agent bridge lets an AI agent that speaks MCP (the Model Context Protocol)
make images, video clips, speech, music, sound effects, transcripts and short films with ChaosEngineAI. The agent calls typed tools and
gets file paths back. It does not need to read our source or docs, and it cannot start two heavy jobs
at once.

## Set it up (about a minute)

1. Install ChaosEngineAI and download at least one model you want the agent to use (for example from **Images >
   Models** or **Video > Models**). The agent cannot download models.
2. Open **Settings > Integrations > Agent access** and switch on **Allow agents to use ChaosEngineAI**.
3. Copy the line for your agent and run it once. For Claude Code:

   ```bash
   claude mcp add --transport http chaosengine http://127.0.0.1:8876/mcp --header "Authorization: Bearer <token>"
   ```

   The card shows the line with your token filled in. It also shows a JSON block for other MCP clients
   and, for clients that can only start a local program, a stdio command.
4. Ask the agent for something: "make a poster of a lighthouse at dusk, then a 3 second clip of waves
   and a one-line voiceover".

The agent guide ([`AGENTS.md`](https://github.com/cryptopoly/ChaosEngineAI/blob/staging/AGENTS.md) at the repo root, shipped inside the app) tells an agent everything
below in one read; see [Agent guide](#agent-guide).

Optional: copy [`SKILL.md`](agent-bridge/SKILL.md) into `~/.claude/skills/chaosengine/` so Claude knows
when to use the tools and the one rule below.

## The one rule

Jobs run **one at a time**. An agent starts a job, then calls `wait_for_job` until it is done. This is
the same queue the Studios use, so an agent job never starts while a Studio is rendering, and a Studio
job waits for a running agent job (the progress panel says "Waiting for an agent job to finish").

## Tools

| Tool | What it does |
|---|---|
| `system_status` | Free memory, platform and the whole job queue: each entry has kind, source, label, position, and an `estimatedSeconds` / `estimatedStartInSeconds` taken from the model catalogue (labelled estimated: a first run is slower). |
| `recommend_models` | For `image`, `video`, `voice`, `stt` or `music`, the best models **not installed** that fit this machine, with size and gated / non-commercial flags. The agent tells you what to download. |
| `list_models` | Installed models with id, size, fit, size limits and frame rules. |
| `list_voices` | Voices that are ready, with language. |
| `generate_image` | Prompt, model, size, steps, seed, optional `reference_images` and `image_strength`. Returns a job id. Sizes are snapped to what the model supports; corrections appear in the job notes. |
| `generate_video` | Prompt, model, size, `seconds` (or `frames`), fps, seed, optional `start_image`, `end_image`, `image_strength`. Returns a job id. Seconds are converted to the model's frame rule. |
| `upload_file` | A small image, sound or video as base64 (the old name `upload_image` still works). Returns a handle (`upload:...`) for the image inputs above (image handles only) and for storyboard imports; for an agent on another machine. |
| `speak` | Text, voice, speed, and where the voice has them `style`, `pitch`, `language`, `expression`. Returns a job id. |
| `transcribe` | An `upload:` handle, or an audio or video file in the app's output folders. Returns a job id. |
| `make_music` | Style `caption`, `lyrics` (or `instrumental`), `seconds` 10 to 600, `bpm`, `key`, `seed`, `variations` 1, 2 or 4, `model`. Returns a job id; the result has the FLAC path of each take in the Music and Audio Library and a `download`. See [Music](music.md). |
| `make_sound` | A sound effect or loop from an English `caption`: 1 to 11 s, longer with the larger models. FLAC in the Music and Audio Library. |
| `make_lipsync_shot` | A 3 to 8 s clip from a start still and a vocal, whose mouth follows the sound. Needs an LTX-2.3 model marked `lipSync` in `list_models`. |
| `job_status`, `wait_for_job`, `cancel_job`, `list_jobs` | Poll, wait up to 60 s, cancel (queued or running; speech and transcripts too), list recent jobs. |
| `storyboard_project` | Film projects (format: `aspect`; `resolution` 480p to 2160p, default 720p; `fps` 24 to 60; `upscale` none, 1440p or 2160p for the export): `create`, `list`, `get` (shots, takes, timeline, revision), `edit`, `plan`, `brand`, `add_ref` / `edit_ref` / `remove_ref` (the cast), `undo`, `redo`, `delete`, `export` (the bundle's `file` name and a `download`), `import` (`project_id` and that `file`, or a `path` in an exports folder). |
| `storyboard_shot` | `add`, `edit`, `remove`, `reorder`, `lock`, `unlock`, `pick_take`, `redo` (marks a shot for the next generate), `import` (a clip or still: an `upload:` handle or a file in the app's output folders), `end_image`, `vocal` (a sound the shot lip-syncs to). |
| `storyboard_audio` | `add`, `edit`, `remove` audio clips (`add` takes an `upload:` handle or a file in the app's output folders); anchor one to a shot so it follows the shot. |
| `storyboard_generate` | New takes for the shots that need work (or `shot_ids`; `what` is `still`, `clip` or `both`): all stills, then all clips. Locked shots are skipped; naming one needs `force`. Refused at once when the picture or clip model it needs is not installed. Returns a job id; `cancel_job` stops the whole batch. The job is `failed` when every shot failed; when some were made it is `done`, `output.state` is `failed` and `notes` say which. |
| `storyboard_batch` | `status`, `pause`, `resume` or `cancel` a running batch. |
| `storyboard_song` | The song a music video is cut to: `attach`, `get`, `edit`, `remove`, `cut_plan`, `lyric_captions`, `vocals`. |
| `storyboard_render` | Render the film to MP4 (`preview` is small and fast; `notify` shows a system banner at the end). Returns a job id; the finished output has the film's `path` and `file` name, a `download`, `warnings` and `extras` (captions, stems, each with a `download`). A failed or interrupted render names how many shots are done; call again to resume. |
| `storyboard_captions` | `generate` (a job: transcribes the voice clips), `set`, `add`, `edit`, `remove` (revision needed), `export_srt` (a `download`). Burn-in, SRT and stems are switched with `storyboard_project` edit `fields.export` (`captionsBurn`, `captionsSrt`, `stems`). |
| `storyboard_export_otio` | An OpenTimelineIO file of the cut for Resolve or Premiere: `file`, `download`, `warnings`. |
| `music_library` | `list` (query, tag, paging), `get` (adds a `download`), `rename` (title and tags), `delete` (permanent). `list` and `get` need only `read`. |
| `list_cloned_voices`, `speak_cloned` | Voices the person cloned in the app (each with a stored permission record) and speech in one of them. Off by default; see [Scopes](#scopes). `speak_cloned` requires `permission_confirmed: true` (recorded in the audit log). Agents cannot create a cloned voice. The output carries the AI tag and the watermark. |

A finished job returns the **absolute path** of the PNG, MP4, WAV or FLAC, plus width, height, duration and
`hasAudio`. `generate_image` can also return the PNG as base64 (`include_preview`). Every PNG and MP4
carries its prompt, model, seed, steps, guidance, size and app version inside the file.

### Input images (for consistency)

Give a file path, not the image data. `list_models` marks the models that take one (`acceptsImageInput`;
images also report `maxReferenceImages`). A model that cannot take an image answers with a clear error;
it never ignores the image.

- **Video:** `start_image` (and `end_image`) on LTX-2.3 and LTX-2.5; `list_models` says which rows take an end image. The clip begins on the start image and ends
  on the end image. `image_strength` 1.0 follows the image closely; lower lets it drift.
- **Image:** `reference_images` on FLUX.1, FLUX.2 Klein and Qwen Image 2.1 (one start image; higher
  `image_strength` stays closer to it) and on FLUX 3 Klein (up to four images, edited or re-drawn from the
  prompt: the way to keep a subject or a style across a set).
- With no width and height, the output takes the shape of the first image.
- **Sound:** `make_lipsync_shot` takes a start still and a vocal.

Every storyboard edit carries the project's `revision`; an old one is refused with the current number, so
the agent and the app can edit the same project. See [Storyboard backend](storyboard.md) and
[Studio Projects](../usage/storyboard.md).

Not offered to agents: model downloads and chat (the [OpenAI-compatible API](../usage/server-mode.md) covers it).

## Using ChaosEngineAI on another machine

An agent can drive a ChaosEngineAI running on a different computer, for example a PC with an NVIDIA GPU on
your home network. The paths in a job result belong to that PC, so files move over HTTP:

- **Send a file in.** `upload_file` takes a small image, sound or video as base64; larger files: `POST` the raw
  bytes to `/api/agent/uploads` with the Agent access token. Either returns a handle like `upload:ab12cd34ef56`.
  Use an image handle wherever a tool takes an image path (`start_image`, `end_image`, `reference_images`), and
  any handle for `storyboard_shot import` and `storyboard_audio add`. The type is read from the bytes: PNG, JPEG
  or WebP images (30 MB), WAV, MP3, FLAC, M4A or OGG sound (200 MB), MP4, MOV or WebM video (1 GB). Handles are
  removed after 24 hours.
- **Storyboard imports from an agent.** `storyboard_shot import`, `storyboard_audio add` and
  `storyboard_project import` take only an `upload:` handle or a file inside the app's output folders (the same
  folders downloads come from). Any other path is refused, so an export cannot carry out a file the app did not
  make or the agent did not send. In the app itself you can still import from any path you pick.
- **Get an output back.** A finished job's `output.download` has `url` (put the app's address in
  front), `bytes` and `sha256`. `GET` that URL with the token. Only files inside the app's own image, video and voice folders can
  be fetched, plus each storyboard project's `exports/` folder (films and bundles); any other path answers 404.
- **Reach the app.** Switch on **Server > Network > LAN access** (or start the backend with `--host 0.0.0.0`), and let
  the firewall allow its port on private networks. The traffic is plain HTTP with a bearer token, which is fine on a home
  network nobody else can join; use a VPN or SSH tunnel anywhere else.
- `transcribe` takes an `upload:` handle for a sound or a video too.

## Jobs survive a restart

Each job writes a small record (`agent_jobs/job-N.json` next to `settings.json`) and keeps it 7 days.
After the app restarts, a job that was queued or running reads `interrupted` with the reason; finished jobs
keep their output. `list_jobs` (newest first, optional `state` and `limit`) finds a job id an agent lost.
Each token may have **20 unfinished jobs**; the 21st is refused with a plain message until some finish or are
cancelled. Cancelling a running speech or transcript job stops the voice worker (it restarts on the next
voice job).

## Agent guide

`AGENTS.md` is the one file an outside agent reads to learn how to use the app: connecting, every tool, the film
workflow, memory and time limits and common mistakes. It is served three ways, all the same text: `GET /api/agent/guide` (any valid token), the MCP resource
`chaosengine://guide` and the MCP prompt `start_here` (which tells the agent to read it first). The server's
`initialize` instructions also point at it. The file is staged into the packaged backend by `scripts/stage-runtime.mjs`.
`tests/test_agent_guide.py` fails when a tool named in the guide's Tools section does not exist or a real tool is missing from it,
so change the guide in the same commit as any tool change.

## Resources, prompts and progress

Besides tools, `/mcp` serves read-only **resources** (`resources/list`, `resources/templates/list`, `resources/read`; every token): `chaosengine://guide`, `chaosengine://system/status`, `chaosengine://music/library`, `chaosengine://music/{id}`, `chaosengine://gallery/recent` (newest images and videos with download links) and `chaosengine://storyboard/{id}` for each film. Lists page with a `cursor` (50 per page). **Prompts** (`prompts/list`, `prompts/get`): `start_here`, `short_film_from_brief`, `poster_set`, `soundtrack_for_project`; each returns a message that tells the agent which tools to call.

**Progress.** When a `tools/call` carries `_meta.progressToken`, the answer is a short `text/event-stream`: `notifications/progress` events (from `wait_for_job`, one a second: step and total when the job reports them, otherwise seconds waited), then the normal response. Without a token the answer is one plain JSON body, as before.

## Tool annotations

Every tool carries the MCP hints `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint`
(always false: the bridge only talks to this computer) and a `title`, so clients can auto-allow the read
tools and warn before `cancel_job` or a storyboard delete. Descriptions start with a verb (Read, Make,
Edit, Send, Stop). `tests/test_mcp_contract.py` checks all of this and a golden snapshot
(`tests/golden/mcp_tools_list.json`); after a deliberate change run it with `UPDATE_MCP_GOLDEN=1`.

## Scopes

A token carries scopes. `read`: status, lists, job status, storyboard `list` / `get`. `generate`: every make
tool, storyboard edits, `cancel_job`. `files`: `upload_file`, `POST /api/agent/uploads`, `GET /api/agent/files`,
storyboard `export`. `clone` (`list_cloned_voices`, `speak_cloned`) is never in a token unless ticked. Cloning has two locks: the token scope (**Allow voice cloning** under **Permissions**, off by default; only the app's own window can tick it) and a stored permission record on the voice; `speak_cloned` also requires `permission_confirmed: true` on every call. Any call that arrives with an agent token (main or read-only) lacking `clone` is refused by the voice routes too, and the app's own token on `/mcp` follows the same tick. An older voice setting, `allowAgentCloning`, counts only for a program on another computer that uses the app's own token; taking the tick away clears it. The same rule holds for films (B1649): a caller who may not clone can neither put a cloned voice into a project (edit, new project, import, Undo, Redo) nor have its lines spoken in one (`POST /api/storyboard/projects/{id}/lines/speak`, Do the rest), while a cloned voice the person chose stays and the rest of the film can be edited; the app's own chat models and a film's lead never choose one. An older token becomes read, generate and files. Under Settings >
Integrations > Agent access, **Permissions** lets you tick cloning and make a **read-only token** (a second
token for a dashboard or watcher). A caller that is not on this computer never gets `clone` unless you also
tick "Also allow cloning from other computers". A tool a token cannot use is left out of `tools/list`, and
calling it answers which scope is missing.

## Safety

- **Off until you turn it on.** While off, the endpoint still answers and every tool call returns
  "Agent access is off. Turn it on in ChaosEngineAI: Settings > Integrations > Agent access."
- **Token.** The agent token is created once and kept between restarts, so the copied line keeps
  working. **Make a new token** in the card stops the old one at once. The token is stored in
  `agent_access.json` in the profile folder (`~/.chaosengine`), like `secrets.json`, so it never moves
  with the data folder into a synced folder. A file an earlier build left in the data folder is read
  once and saved to the profile.
- **This computer only.** The endpoint is on the local address like the rest of the API.
- **Memory checks.** The same checks as the Studios run before a job starts. A refusal comes back as a
  readable error with the numbers.
- **Fixed tool set.** An agent cannot run code inside the app or load plugins through the bridge. Anything
  with the token can spend GPU time and fill the output folders, so keep it private.

## Clients that only start local programs

The stdio relay is `chaosengine-cli mcp`. It forwards each message to the running app. If the app is
closed it answers "ChaosEngineAI is not running. Start ChaosEngineAI, then try again." The card shows
the exact command for your install. It reads the token from `CHAOSENGINE_API_TOKEN` if set, otherwise
from the running app. Progress is passed on as it arrives, and a `wait_for_job` does not hold up a ping,
`job_status` or `cancel_job` sent meanwhile; other calls keep the order they were sent in.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Agent access is off" | Switch it on in Settings > Integrations > Agent access. |
| HTTP 401 from `/mcp` | The token changed. Copy the line again from the card. |
| "No image model is installed" | Download one from Models. `recommend_models` suggests which. |
| A job stays queued | Another job (yours or the Studio's) is running. Check `system_status`. |
| "ChaosEngineAI is not running" | Start the app. |
