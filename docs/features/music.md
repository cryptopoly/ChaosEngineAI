# Music: songs and instrumentals with ACE-Step 1.5 and ACE Music

ChaosEngineAI makes songs with vocals and lyrics, or instrumentals, 10 seconds to 10 minutes long, on this
computer. This page covers the backend. For the Models, Studio and Library screens, see
[Music](../usage/music.md). Measurements are from the P0 spike (`progress/plans/music-spike.md` in the private ProjectHub) and the P1 check
on an M4 Max with 64 GB.

## What you need

- **Apple Silicon or an NVIDIA GPU.** `music_env.lane()` is `mlx` on Apple Silicon and `cuda` on Windows or
  Linux x86_64 when `nvidia-smi` is on `PATH` (FU-139, built and measured on an RTX 4090 under Windows 11 on
  2026-11-19; Linux and Linux aarch64 are not tested, aarch64 is refused because it needs the cu130 index).
  On CUDA the same requirements file installs with `--extra-index-url https://download.pytorch.org/whl/cu128`
  (the lock pins `torch==2.7.1+cu128` on Windows; Python 3.12 gets no flash-attn or triton, so attention is
  PyTorch SDPA); the worker runs the DiT in bf16 with no offload on cards of 20 GB or more (ACE-Step's own CPU
  offload below that, or `CHAOSENGINE_MUSIC_OFFLOAD=1`), reports steps and cancels through forward hooks on
  `handler.model.decoder`, and returns `timings.vram_peak_gb`. The memory gate checks host RAM against
  `estimates.cuda.hostPeakGb` there, not the Mac unified-memory peak. Sound effects run on the same two lanes
  (FU-274, see "Sounds" below): `music_sound_env.lane()` is `mps` on Apple Silicon and `cuda` where music runs on
  an NVIDIA GPU. On a host with neither lane every surface says "Music generation needs an Apple Silicon Mac or
  an NVIDIA GPU on Windows or Linux; nothing is installed or downloaded on this computer."
  (`music_env.UNSUPPORTED_PLATFORM_REASON`, code `music.unsupportedPlatform`), for sounds too, and install is refused.
- **The music pack** (Music > Models, `POST /api/music/install`): its own environment in
  `~/.chaosengine/music-venv`, built with plain pip from the app's own Python (3.11 or 3.12), with ACE-Step 1.5 at
  a pinned commit. About 1.6 GB on a Mac, 6.6 GB on Windows with CUDA torch. If the folder already holds a working pack, the install only checks it.
- **Weights**, downloaded through the app's downloader into the Hugging Face cache at pinned revisions:

| Model | Download | While generating | Idle | Speed (loaded) |
|---|---|---|---|---|
| ACE-Step 1.5 turbo (default) | 10.1 GB | about 22 GB | about 15 GB | about 1 s per 10 s of audio (60 s in 5 to 6 s; 600 s in 82 s) |
| ACE-Step 1.5 XL turbo (large) | 20.0 GB, plus turbo | about 47 GB | about 40 GB | about 2 s per 10 s; 64 GB Macs only, unloads every other model first |

The first track after a start takes about 25 s more (the model loads).

On an RTX 4090 (24 GB, Windows 11, through the app's routes, warm, one variation): turbo makes 30 s in 0.97 s,
60 s in 1.3 s, 180 s in 3.1 s and 600 s in 10.6 s (30 to 57 times real time), with a VRAM peak of 8.6 GB
(torch reserved) and 2.7 GB of host RAM; a model load takes 9 to 15 s. The music venv is 6.6 GB on Windows.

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
- **The first start** on an NVIDIA GPU compiles the language model for that card: 2 minutes on an RTX 4090, 10 to 20
  minutes on slower computers by the makers' account; the result is kept in the pack folder and later starts take a minute or two.
- **Limits:** 10 to 600 s, and the style prompt and lyrics together up to 4,096 characters. Scores and covers exist in
  the program but are not offered yet.

## What a track is

- FLAC, 24-bit, 48 kHz stereo, peak-normalised to -1 dBFS, exactly the length you asked for. ACE Music keeps its own
  loudness and takes the length as a target: it ends when the song does, so a few lines of lyrics give a shorter track.
- Saved in the Music Library: `~/.chaosengine/music/library/<id>.flac` with `<id>.json` (title, style prompt,
  lyrics, seed, model, BPM, key, tags). Rename, tag and delete through `/api/music/library/{id}`; the audio route
  answers `Range` requests.
- The same seed with the same settings gives the same file, byte for byte.
- Each file carries `ENCODER` and `COMMENT=chaosengine:{...}` (app version, model, seed, length, BPM and key when
  given, the style prompt, and `machine_generated: true`). Lyrics and local paths are never written into the file.
  Settings switch `musicEmbedTag` (on by default, decision D-34) turns the tag off for private use.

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
- The memory gate asks for 23 GB free before a generation (8 GB when the model is already loaded) and says what to
  unload. An idle music worker is stopped when an image or video job needs the memory, and after 10 minutes unused
  (`POST /api/music/settings` with `idleUnloadMinutes`). `POST /api/music/unload` frees it at once; while a track
  is being made or a model loads it answers 409 (cancel the job first), so a job is never cut off as a failure.
- Agents: `make_music` on the agent bridge (see [agent bridge](agent-bridge.md)).

## Sounds: Stable Audio Open and Stable Audio 3

The Studio's Sounds mode runs in its own pack (`music_sound_env`, `~/.chaosengine/sound-venv`): `stable-audio-tools`
0.0.20 for Stable Audio Open Small and 1.0, and the MIT `stable-audio-3` library (commit `4007b6f`, `--no-deps`) for
Stable Audio 3. On an NVIDIA GPU the pack installs `torch 2.7.1+cu128` from the PyTorch CUDA index and checks that
torch sees the GPU; it is about 6.4 GB on Windows (about 0.9 GB on a Mac). No flash-attn is installed: the
library prints that it is missing and falls back to PyTorch attention (plain SDPA, and its own fallbacks for the
autoencoder's sliding window); the figures below are with that fallback. All sound rows are gated (Stability AI Community Licence; Stable Audio 3 also the Gemma Terms
of Use for its T5Gemma text encoder, which sits inside each repo).

| Row | Lengths | Download | RTX 4090 (warm, through the routes) | VRAM peak (torch reserved) |
|---|---|---|---|---|
| Stable Audio 3 Small SFX | 1 to 120 s | 3.5 GB | 5 s in 0.41 s, 10 s in 0.43 s, 120 s in 0.87 s | 2.0 GB |
| Stable Audio 3 Small Music | 1 to 120 s | 3.5 GB | 30 s in 0.51 s, 60 s in 0.63 s, 120 s in 0.87 s | 2.0 GB |
| Stable Audio 3 Medium | 1 to 380 s | 10.4 GB | 5 s 0.76 s, 10 s 1.1 s, 30 s 1.75 s, 60 s 3.0 s, 380 s 15.4 s | 8.3 GB |
| Stable Audio Open Small | 1 to 11 s | 2.6 GB | 0.27 s (fixed window) | 3.6 GB |
| Stable Audio Open 1.0 | 1 to 47 s | 5.7 GB | 15.6 s for any length (100 steps, float32, fixed 47 s window) | 13.8 GB |

Stable Audio 3 runs in float16 on CUDA with the authors' defaults (8 steps, cfg 1, pingpong sampler) and is
variable length: the work grows with the clip. A model load takes 10 s (small) to 17 s (Medium), and Medium's first
clip after a load about 9 s more. Before each CUDA run the worker checks free VRAM (3 GB for the small rows, 9 GB for
Medium, counting what it already holds) and says another program may be using the GPU. Output is FLAC 24-bit,
44.1 kHz stereo, peak -1 dBFS; Small SFX's two channels are nearly identical (L minus R under -47 dBFS), the
music rows are real stereo. The Stable Audio 3 rows list only `cuda`: they have not been run on a Mac.

## Licence

ACE-Step 1.5 code and weights are MIT and not gated. The pack leaves out `pytorch-wavelets`; the optional DCW
correction runs natively on MLX without it (see `THIRD_PARTY_NOTICES.md`).

ACE Music's weights have their own community licence: commercial use is free under US$500,000 of yearly revenue, running
a music service for others needs a separate licence, and neither the model nor its songs may train another model. The
Models page shows the terms before the download. The licence also asks for the linked text "ACE Music" wherever its music
is made or played, so the Studio and the Library show it (`licence.attributionUrl`).
