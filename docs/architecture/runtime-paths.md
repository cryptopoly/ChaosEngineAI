# Runtime paths

Where ChaosEngineAI keeps its files. **Settings > Storage** moves the data
folder and the models; the defaults are listed here.

## The data folder: `~/.chaosengine/`

The same on macOS, Windows and Linux.

```
~/.chaosengine/
├── settings.json                 Your settings
├── secrets.json                  Hugging Face token and provider keys (plain text)
├── agent_access.json             Token and permissions for outside agents
├── chat-sessions.json            Chats
├── workspaces.json, documents/   Workspaces and the documents of chats
├── benchmark-history.json        Benchmark results
├── images/outputs/               Images you made
├── videos/outputs/               Clips you made
├── storyboards/                  Studio Projects
├── music/, voice/                The Music and Voice Libraries
├── html-challenges/, skills/     HTML challenges and imported skills
├── logs/                         Model events
├── bin/                          Programs you built, such as llama-server-turbo, and FFmpeg
├── sdcpp-installed-by-app/       stable-diffusion.cpp from the app
├── tensorfold-native/, splash/   Engines that are one program
├── mtplx-venv/, mflux-venv/, ltx2-venv/, vllm-venv/
├── voice-venv/, music-venv/, sound-venv/
│                                 Engines with a Python environment of their own
└── test-results/                 E2E suite reports
```

When you move the data folder, your settings, chats and projects move with it.
The keys, the Music and Voice Libraries and the engines stay here. Images and
clips you already made stay in the old folder.

If the moved folder is not there or empty at the start (a drive that is not
connected, a synced folder that is not finished), the app opens the default
folder and says so. It does not make a new, empty folder in its place.

**Settings > Disk usage** shows what takes space and cleans up.

## Models

Downloaded models go to the Hugging Face cache, `~/.cache/huggingface/hub/`
(or where `HF_HOME` points). The app also looks in `~/.cache/mlx/` and
`~/Models/`. In **Settings > Storage** you can move the models to another
drive and add more folders to look in.

## Keys

`secrets.json` is plain text, readable by your user account. To keep a token
out of it, set `HF_TOKEN` before you start the app.

## The packaged runtime

The installed app carries its own Python and `llama-server`. At the first start it unpacks them to a folder of its own; **Settings > Diagnostics >
Re-extract runtime** does that again. `scripts/stage-runtime.mjs` puts them
together for a build, in `src-tauri/resources/embedded/`.

Development runs (`npm run tauri:dev`) use the `.venv` of the source folder.

## Logs

- The backend log of the app is a file in the system's temporary folder,
  `chaosengine-backend-<port>.log`. `diagnostics-log-tail` and **Copy
  diagnostics** read it.
- Model events (loads, first tokens, unloads) are in
  `logs/model-events.jsonl` in the data folder.
- A backend you start yourself writes to the terminal:

```bash
.venv/bin/python scripts/chaosengine-cli serve > chaosengine.log 2>&1
```

## See also

- [System requirements](../getting-started/system-requirements.md): disk sizes.
- [Environment variables](../reference/env-vars.md): paths you can set.
