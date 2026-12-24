# Music: songs and instrumentals with ACE-Step 1.5 and ACE Music

ChaosEngineAI makes songs with vocals and lyrics, or instrumentals, 10 seconds to 10 minutes long, on this
computer. This page covers the backend. For the Models, Studio and Library screens, see
[Music and Audio](../usage/music.md).

## What you need

- **Apple Silicon or an NVIDIA GPU.** `music_env.lane()` is `mlx` on Apple Silicon and `cuda` on Windows or
  Linux x86_64 when `nvidia-smi` is on `PATH`. Linux on ARM64 is refused. On CUDA the same requirements file installs
  with `--extra-index-url https://download.pytorch.org/whl/cu128`; the worker runs the DiT in bf16 with no offload on
  cards of 20 GB or more (ACE-Step's own CPU offload below that, or `CHAOSENGINE_MUSIC_OFFLOAD=1`), reports steps and
  cancels through forward hooks on `handler.model.decoder`, and returns `timings.vram_peak_gb`. The memory gate checks
  host RAM against `estimates.cuda.hostPeakGb` there, not the Mac unified-memory peak. Sound effects run on the same
  two lanes (`music_sound_env.lane()`: `mps` or `cuda`). On a host with neither lane every surface says "Music
  generation needs an Apple Silicon Mac or an NVIDIA GPU on Windows or Linux; nothing is installed or downloaded on
  this computer." (`music_env.UNSUPPORTED_PLATFORM_REASON`, code `music.unsupportedPlatform`), for sounds too, and
  install is refused.
- **The music pack** (**Music and Audio > Models**, `POST /api/music/install`): its own environment in
  `~/.chaosengine/music-venv`, built with plain pip from the app's own Python (3.11 or 3.12), with ACE-Step 1.5 at
  a pinned commit. About 1.6 GB on a Mac, 6.6 GB with the NVIDIA build of PyTorch. If the folder already holds a
  working pack, the install only checks it.
- **Weights**, downloaded through the app's downloader into the Hugging Face cache at pinned revisions:

| Model | Download | Mac: while generating / idle | NVIDIA: graphics memory |
|---|---|---|---|
| ACE-Step 1.5 turbo | 10.1 GB | about 23 GB / 15 GB | about 9 GB |
| ACE-Step 1.5 XL turbo (large) | 20.0 GB, plus turbo | about 47 GB / 40 GB; 64 GB Macs only, unloads every other model first | about 14 GB |

Once loaded, turbo needs about 1 s for 10 s of audio on a Mac and much less on an NVIDIA card. The first track after a
start takes 10 to 30 s more (the model loads).

## ACE Music V1 Flash

A second, newer music model with its own pack and process ([ACE Music](https://acemusic.ai)).

- **The pack** (`music_acemusic_env`, `~/.chaosengine/ace-music`, `POST /api/music/acemusic/install`) downloads the
  pinned release archive for this platform (Linux x86_64, Windows x86_64, macOS arm64), checks its SHA-256 and runs the
  program's own `setup`, which builds a Python environment with vLLM and PyTorch (about 9.5 GB) or MLX (about 1 GB).
  Its config, data and cache folders all sit inside the pack folder, its update check is off and no Hugging Face token
  is passed to it.
- **The weights** are one normal download from `ACE-Music/ACE-Music-V1-Flash` at a pinned revision, only the folders this
  computer loads (`model_folders`): the language model in 16-bit from 21 GB of VRAM, 8-bit from 9 GB and 4-bit below, or
  4-bit MLX on a Mac, plus the audio model and its decoder. The service reads them straight from the Hugging Face cache.
- **Running:** `music_acemusic_client.AceMusicService` starts `acemusic serve` on 127.0.0.1 and a free port, waits until
  it reports ready, posts one song per variation, follows its events for progress, fetches the FLAC and deletes the
  service's own copy. Cancel asks the service to stop the song and keeps the model loaded; after 15 s without an answer
  the service is stopped. It is stopped when idle, when an image or video job needs the memory, and with the app.
- **The first start** on an NVIDIA GPU compiles the language model for that card: 2 minutes on a fast 24 GB card, 10 to 20
  minutes on slower computers by the makers' account; the result is kept in the pack folder and later starts take a minute or two.
- **Limits:** 10 to 600 s, and the style prompt and lyrics together up to 4,096 characters. Scores and covers exist in
  the program but are not offered yet.

## What a track is

- FLAC, 24-bit, 48 kHz stereo, peak-normalised to -1 dBFS, exactly the length you asked for. ACE Music keeps its own
  loudness and takes the length as a target: it ends when the song does, so a few lines of lyrics give a shorter track.
- Saved in the Music and Audio Library: `~/.chaosengine/music/library/<id>.flac` with `<id>.json` (title, style prompt,
  lyrics, seed, model, BPM, key, tags). Rename, tag and delete through `/api/music/library/{id}`; the audio route
  answers `Range` requests.
- A finished track that cannot be saved (disk full, folder not writable) stays in `~/.chaosengine/music/tmp/` and is listed
  under `unsaved` in `GET /api/music/library`. `POST /api/music/library/unsaved/{id}/save` saves it again, `DELETE
  /api/music/library/unsaved/{id}` drops it.
- The same seed with the same settings gives the same file, byte for byte.
- Each file carries `ENCODER` and `COMMENT=chaosengine:{...}` (app version, model, seed, length, BPM and key when
  given, the style prompt, and `machine_generated: true`). Lyrics and local paths are never written into the file.
  The switch **Add a machine-readable AI tag** under Expert (setting `musicEmbedTag`, on by default) turns the tag off
  for private use.

## Controls

Style prompt (up to 512 characters), lyrics (up to 4,096, with `[verse]` / `[chorus]` tags) or Instrumental,
length 10 to 600 s, seed, variations 1, 2 or 4 (seeds `seed`, `seed+1`, ...), and optionally BPM (30 to 300), key
(for example "A minor") and time signature. Cover, repaint and reference audio exist in the engine but are not
offered yet; a request that sends them is refused, not ignored.

You are responsible for rights in lyrics you type. Describe a sound instead of naming an artist.

## Running and stopping

- Music is a heavy job on the shared queue: it waits for a running image, video or agent job, and they wait for it.
- Progress phases: load, encode, compose (8 real diffusion steps), decode, save. `GET /api/music/progress`.
- Cancel (`POST /api/music/cancel`) stops the diffusion within about a second; during the audio decode, which has
  no hook, the worker is stopped after 3 s and the next track starts it again.
- A generate call may carry a `runId` of the caller's own (up to 64 characters). Cancel with the same `runId` in its
  body stops that run and no other, running or waiting; without one it stops the run that is being made. The progress
  answer names both: `runId` for the run being made and `queue.runId` for the one that waits. Images
  (`/api/images/...`) and clips (`/api/video/...`) work the same way.
- The memory gate asks for 23 GB free before a generation (8 GB when the model is already loaded) and says what to
  unload. An idle music worker is stopped when an image or video job needs the memory, and after 10 minutes unused
  (`POST /api/music/settings` with `idleUnloadMinutes`). `POST /api/music/unload` frees it at once; while a track
  is being made or a model loads it answers 409 (cancel the job first), so a job is never cut off as a failure.
- Agents: `make_music` on the agent bridge (see [agent bridge](agent-bridge.md)).

## Sounds: Stable Audio Open and Stable Audio 3

The Studio's Sounds mode runs in its own pack (`music_sound_env`, `~/.chaosengine/sound-venv`): `stable-audio-tools`
0.0.20 for Stable Audio Open Small and 1.0, and the MIT `stable-audio-3` library (commit `4007b6f`, `--no-deps`) for
Stable Audio 3. On an NVIDIA GPU the pack installs PyTorch from its CUDA index and checks that it sees the GPU; it is
about 6.4 GB there and about 1 GB on a Mac. All sound rows are gated (Stability AI Community Licence; Stable Audio 3
also the Gemma Terms of Use for its T5Gemma text encoder, which sits inside each repo).

| Row | Lengths | Download | Graphics memory (NVIDIA) |
|---|---|---|---|
| Stable Audio 3 Small SFX | 1 to 120 s | 3.5 GB | 2.0 GB |
| Stable Audio 3 Small Music | 1 to 120 s | 3.5 GB | 2.0 GB |
| Stable Audio 3 Medium | 1 to 380 s | 10.4 GB | 8.3 GB |
| Stable Audio Open Small | 1 to 11 s | 2.6 GB | 3.6 GB |
| Stable Audio Open 1.0 | 1 to 47 s | 5.7 GB | 13.8 GB |

Stable Audio 3 runs in float16 on CUDA with the authors' defaults (8 steps, cfg 1, pingpong sampler) and is
variable length: the work grows with the clip, from under a second for a few seconds of sound to about 15 s for the
longest. Stable Audio Open 1.0 takes the same time for any length (100 steps over a fixed 47 s window). Before each
CUDA run the worker checks free graphics memory (3 GB for the small rows, 9 GB for Medium, counting what it already
holds) and says another program may be using the GPU. Output is FLAC 24-bit, 44.1 kHz stereo, peak -1 dBFS. The Stable
Audio 3 rows are for NVIDIA cards only: they have not been run on a Mac.

## Licence

ACE-Step 1.5 code and weights are MIT and not gated. The pack leaves out `pytorch-wavelets`; the optional DCW
correction runs natively on MLX without it (see `THIRD_PARTY_NOTICES.md`).

ACE Music's weights have their own community licence: commercial use is free under US$500,000 of yearly revenue, running
a music service for others needs a separate licence, and neither the model nor its songs may train another model. The
Models page shows the terms before the download. The licence also asks for the linked text "ACE Music" wherever its music
is made or played, so the Studio and the Library show it (`licence.attributionUrl`).
