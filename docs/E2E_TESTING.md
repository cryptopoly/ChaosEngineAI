# End-to-End Testing — ChaosEngineAI

This document is the standardised procedure for proving the app's feature
surface is **100% operable** from the CLI. It's the gate that runs before
every release and the safety net that catches regressions when a feature
ships.

The suite lives at [`scripts/e2e_test_suite.py`](../scripts/e2e_test_suite.py)
and drives the [`scripts/chaosengine-cli`](../scripts/chaosengine-cli) wrapper
sequentially through every major surface in the app.

## Phases

Each phase mirrors a top-level tab in the desktop app. Phases auto-skip when
prerequisites are missing — that's reported as `skip`, not `fail`, so the
suite stays green on environments where (e.g.) llama-server isn't installed
or no FLUX weights are on disk.

| Phase | Surface | What it proves |
|-------|---------|----------------|
| 0 | Environment probe | Backend reachable, OpenAPI advertises ≥100 routes, GPU detected, MTPLX/DFlash/TensorFold registries populated, and every TensorFold catalog row agrees with the registry (exclusive families are tagged for the TensorFold backend; checkpoints that can read images carry the vision tag). Every text catalogue row carries a structured licence (name, https link, commercial use `yes`, `limited` or `no`, gated flag, one-sentence summary; D0135, `scripts/e2e_phases/model_licences.py`, `tests/test_model_licences.py`). |
| 1 | Chat — text generation | MLX + GGUF backends both produce tokens. Cache strategies (Native f16, TurboQuant). Speculative decoding paths (DFlash, MTPLX, TensorFold) route correctly per `runtimeNote` / engine. `cache-preview` returns sane numbers at 32k+ context. `--fused-attention` honoured. **Attached files** (`scripts/e2e_phases/chat_files.py`, with a small MLX model, in a chat of its own that is removed): "Summarise the attached document" cites it and a name that only the document has comes back, a document without text is refused with that reason, and a picture stays with its message by name and is given back. `tests/test_e2e_chat_files.py` runs this check against an in-process app. |
| 2 | Chat Compare | `/api/chat/compare` accepts two-slot payload and returns 200. `chaosengine-cli chat` loads a local MLX model, answers two turns in one chat, starts a second with `/new`, and leaves on `/exit` (skips without a local MLX model). |
| 3 | HTML Challenge | List + create + delete round-trip. Skipped when no MLX text model on disk. |
| 4 | Image Studio | Catalog, library, runtime probes pass. If a model is installed, runs a 4-step 256×256 generation and confirms the artifact lands. Every image row carries the same licence object (D0135), and shows the time that was taken on this kind of computer or none. Saved pictures are listed by address, never inside the list: in process on a throwaway outputs folder 40 pictures list in under 80 KB, an address gives a 640-pixel copy with cache headers, wants the sign-in and refuses other sizes, and a delete answers without the list; then the running backend's own list and its newest picture are read (scripts/e2e_phases/picture_previews.py). Picture runs with a stand-in engine program (`scripts/e2e_phases/picture_runs.py`): Cancel with a `runId` stops that run and no other, and a batch whose last picture fails keeps the finished ones and says why. |
| 5 | Video Studio | Same shape as Phase 4 — catalog, library, mlx-runtime probes. Generation runs against any installed video model. Every video row carries the same licence object (D0135). |
| 6 | Setup probes (read-only) | `mtplx-status`, `tensorfold-status`, `gpu-bundle-info/status`, `turbo-update-check`. Destructive install actions are intentionally NOT run (too slow + side-effecty for a routine suite). |
| 7 | Diagnostics + cleanup | `diagnostics-snapshot` + `log-tail` return data. No orphan MLX / llama-server / MTPLX / TensorFold subprocesses left dangling. Runtime returns to `idle` or `loaded` (not `error`). |
| 8 | Voice I/O | Voice runtime, STT/TTS lanes, synthesize, transcribe, library. With a quick voice and a speech-to-text model installed: Cancel by `runId` drops a speech that waits while the transcript before it ends with its text, and ends a running transcript at once (`scripts/e2e_phases/voice_cancel.py`). |
| 9 | Agent bridge | `/mcp`: the off answer names the Settings path, `tools/list` has the media, storyboard and music tools, `system_status` and `recommend_models` answer, the stdio relay (`chaosengine-cli mcp`) forwards, the agent guide (`AGENTS.md`) is served by `GET /api/agent/guide`, the `chaosengine://guide` resource and the `start_here` prompt with every real tool named in it, and with an installed image model `generate_image` + `wait_for_job` ends in a PNG that carries its settings. Switches Agent access on for the run and restores the previous state. A last check sends a reference image to a model that cannot take one (image and video routes) and expects a 400 that says why; another uploads an image (bad bytes refused), refuses a path outside the output folders, and fetches the image job's output with a matching checksum. The relay is also asked with a progress token (with an image job running, progress must arrive before the answer), and the session route must give a request with a proxy header no key. Run alone: `--phases 9`. |
| 10 | Storyboard core | `/api/storyboard`: create a project, add three shots and edit one (the timeline total follows the trim), a write with an old revision answers 409 with the current revision, import two takes (stand-in bytes), pick one and undo the pick, export a `.chaosfilm` bundle, fetch it and import it as a new project, and refuse a hostile bundle (absolute path in `project.json`, newer format, a `../` entry). **Shot variations** (`scripts/e2e_phases/shot_variations.py`, on its own project with two imported pictures): `POST .../batches` with `what: more-clips` or `more-stills` refuses a count of 3 or 8 (400, "1, 2 or 4"), a count on another kind of batch, more clips on a shot with no picture ("Shot 2 has no picture yet..."), a take that is not the shot's and a `takeId` with two shots; the estimate for 4 has four times the steps of the estimate for 1, four times the seconds when a model is installed (else it names the missing model) and four times the disk, and says why a shot with no picture cannot start; `remove_takes` refuses the take in use, removes the other and Undo puts it back in its place; no batch is left on the project. `tests/test_e2e_shot_variations.py` runs this check against an in-process app. No model runs; the projects it made are deleted. Run alone: `--phases 10`. |
| 11 | Music | `/api/music`: the runtime route has its fields, the catalog's ACE-Step 1.5 turbo row carries the licence (MIT, commercial, not gated, summary lines, URL) and the UI fields, the estimate answers and out-of-range or unsupported requests (5 s, 3 variations, a song without lyrics, `reference_audio`) are refused with 422, and a synthetic library item is listed, renamed, tagged, fetched with a `Range` request (206) and deleted; bad ids are refused. Then a real 20 s instrumental that **skips unless the music pack and the turbo weights are installed**: 48 kHz stereo FLAC of the right length, carrying the `chaosengine:` tag, peak footprint under 26 GB; the track is deleted afterwards. ACE Music: its row carries the link its licence asks for, a description and lyrics over 4,096 characters together are refused, and with its pack and weights installed a real 20 s song comes back as 48 kHz stereo FLAC. Run alone: `--phases 11`. |
| 19 | Skills import (D-62) and scan (D-68) | `/api/skills`: a temp skill with a unique name imports from a folder switched off and rated Low by the security scan, with a binary file skipped and listed; switching it on works and a second import answers 409; a zip with a `../` entry and a zip bomb are refused with 400 and nothing lands outside; a crafted bad skill rates High, switching it on without `acknowledgeFindings` answers 409 and with it 200; delete removes it. No model runs. `tests/test_skills_e2e_phase.py` runs this phase against an in-process app. Run alone: `--phases 19`. |
| 20 | Storyboard 0.10 | `/api/storyboard`: plan, brand kit and Keep for final ops undo and redo (non-ASCII brief); a plan applied, changed in one step and undone, the chat kept across Undo; plan routes refuse no brief (400) and no chat model (409, only checked when none is loaded); style pictures give a palette, a logo and caption look are kept, and a bundle carries them; the final pass counts kept shots and a draft final pass is refused; redo kinds are priced and an upload shot has nothing to redo; Use this one (`pick_take`) and undo; the sample film installs finished and its timeline and clips feed the rough cut; the render plan burns captions in the brand kit's look; a project file left running is reset on open; `/api/workspace` carries `activeGenerations`; `POST /api/files/open` refuses non-media, files outside the app folders and a symlink out; the Chat plan-card pre-check refuses calls that cannot run (in process, temporary store); the Chat turn route answers for a reloaded window, a waiting plan is listed for its chat and answered there, and a refused call's reason reaches the next turn's history. Then, **skipping unless the models are installed**: a real draft with the fast still model (the image engine shows in `activeGenerations` meanwhile) and a draft clip, a cancelled Redo clip that keeps the take in use (FU-181), and a Redo still that keeps the old clip and marks the shot stale. The final pass is priced, never run. Two checks write into the backend's project folder, so set `CHAOSENGINE_STORYBOARDS_DIR` for the suite when the backend uses one. Run alone: `--phases 20`. |
| 22 | Lip sync (D-103, LTX-2.3 audio to video) | `/api/video/catalog` carries the 4-bit LTX-2.3 row's measured `lipSync` figures; `audioPath` on a row that cannot lip-sync is refused; with that row downloaded on a 24 GB NVIDIA card, a Kokoro line (`/api/voice/synthesize`) and a still from the first installed image model make a 121-frame clip through `POST /api/video/generate` that has the line as its sound, the planned 5.04 s and a moving picture. Skips with the reason without the weights, the card, a voice or an image model; a 503 from the memory gate is a skip. Mouth sync is not scored (FU-334). Without any model: `make_lipsync_shot` is listed on `/mcp` and refuses a missing still in words, and a Storyboard shot takes a WAV vocal (`set_vocal_clip`), refuses a text file and clears it. Phase 2 (D-110, FU-371 to FU-373): `lipSyncTakes` 5 is refused (422); song to shots on a throwaway project (two 4 s shots, a synthetic 12 s song) gives each shot its vocal slice with the 0.4 s lead-in (`trimIn` 0 then 0.4) and the sung switch, and `edit_shot` keeps `vocalStart` and `vocalTakes`; with the real model a second shot runs 2 takes, one kept and the other a Video Gallery clip (unscored without MediaPipe, which the note then says). D-132: `/api/setup/lipsync-score/status` answers without the add-on; with the sync-scoring add-on installed both takes of that shot carry a score and the note names the kept take (skips when the add-on is not installed). SF-01, no model run: a throwaway film with one sung shot and the clips model on Automatic names a model that can lip-sync, or `GET .../lead/ready` says which one to get and `POST .../lead/start` is refused. |
| 23 | Storyboard guide (UX audit stream A, D0136 to D0138) | No model runs. Every project payload and `GET /api/storyboard/projects/{id}/guide` carry the `guide` block (quality, coverage, failures, readiness, stages, cast); the character lock (B1315): a character set in every shot, a shot that leaves it out with `castOut`, each shot's effective cast in `guide.cast`, and turning the lock off; lip-sync coverage on a synthetic 24 s song with a 1.5 s and a 4 s shot: "Give each shot its vocal" (no stem) names shot 1 `too-short`, the record is stored on `song.coverage`, and the table after a reload reads skipped / lengthen and waiting / make-lipsync (skips when the backend has no video tools); quality target and draft size; readiness stops (`no-shots`, then `no-clips`) and the stage rail order with `shots`, then `drafts` / `make-drafts` current. In process (temporary store, stand-in still maker using the studio's `cast.apply_to_still`): a take records `cast: words` and the opted-out shot gets no character; a step failing with out of memory stores `out-of-memory` beside the raw text. The Plan path's score (review 2026-12-15): a brief with "no background music in the clips" still has the Sound stage ask for `make-score`, and `GET .../score` names the music model or the one needed; `POST .../plan/fill` lengthens two 3 s shots to the 8 s asked (no chat model runs) and takes the plan's own length when none is sent; the estimate carries `tooLong`, `fromTakes` and `passes.all`. The song checks need the backend on this machine. `tests/test_e2e_storyboard_guide.py` runs the phase against an in-process app. Run alone: `--phases 23` (scripts/e2e_phases/storyboard_guide.py). |
| 24 | Voice error codes (UX audit change 6, D0141 to D0143) | No model runs and no worker starts. A failed voice request keeps its HTTP status and `detail` and gains `code`, `message` (one plain sentence), `action` (the one button) and `extra` (the add-on to tick). In process, with the real voice routes and a stubbed worker: out of memory answers 503 `gpu_memory` / `smaller-model`; runtime not installed, add-on missing (`extra` `kokoro`), model not downloaded, ffmpeg missing and a dead worker each answer their code and action; a bad language stays 400 and a refused clone stays 403 with their codes; an error line inside the read-aloud stream carries the same fields; every code has one plain sentence and a known action. With a backend: an unknown voice comes back with the fields. `tests/test_e2e_voice_errors.py` runs the phase in process. Run alone: `--phases 24` (scripts/e2e_phases/voice_errors.py). |
| 25 | Video upscale (B1316) | A 101-frame clip with a 12 s sound track (duration x rate says 120) goes through the real `/api/video/upscale` routes. Asserts: the probe counts 101 frames; `framesTotal` reads 101 while running and when done; the job reaches `done`; `framesPerSecond` is a number while running and when done; the output decodes to the source's 101 frames (no padded or dropped tail); `?which=input` and `?which=output` first-frame routes answer PNGs. Runs twice: in process with a pixel-doubling stand-in for the model (always runs, needs only ffmpeg), and against the running backend with the real model (skips with its reason when no backend answers, the add-on is not installed or no model is downloaded; the film it makes in the default upscale folder is removed). `tests/test_e2e_video_upscale.py` runs the phase in process. Run alone: `--phases 25` (scripts/e2e_phases/video_upscale.py). |
| 26 | Storyboard character lock on the NVIDIA lane (B1315) | A character set in every shot has its reference picture in every shot's still on FLUX 3 Klein · sd.cpp Q8_0 (up to four reference pictures), except the shots that leave it out with `castOut`. In process, always runs (temporary store, the real catalogue row, the studio's real still builder with only the image route's inner call replaced by a recording stand-in): a shot's effective cast (ticked references first, then every-shot characters it keeps), ticking and leaving out cancel each other, only a character can be in every shot; each shot's still request carries the character's picture in `referenceImagePaths` and its words (`Characters: Mara, ...`) in the prompt, the opted-out shot has neither, the image route accepts the picture, and a still model without reference pictures gets the words and a `castNote` instead of a refusal. Live, **skipping with its reason** when the backend does not answer, the FLUX 3 Klein weights are not downloaded or the backend has no `sd` binary (its own "binary not staged" error): a throw-away project with one character (a flat-colour stand-in picture) in every shot, three shots with their own seeds at 512 x 320, stills made through `POST .../batches`; the batch is done, each still is a PNG of that size and each take records `cast: pictures`; then the same shots with the character left out (same seeds) record no `cast` and come out with different pixels. Takes about a minute on a 24 GB NVIDIA card with the weights cached. The project is deleted. It does not judge identity (the stand-in picture is not a face); that is looked at on real stills. `tests/test_e2e_storyboard_character_lock.py` runs the phase in process, the live part against a stand-in image route. Run alone: `--phases 26` (scripts/e2e_phases/storyboard_character_lock.py). |
| 27 | Video upscale, quality tier (FlashVSR+ Turbo, D0145) | Three checks. **Catalogue** (in process, always): the `flashvsr-plus-turbo` row carries the structured Apache-2.0 licence (commercial yes, not gated), its weights are pinned by Hugging Face revision and SHA-256 and the code by commit and tree digest, it is not in the fast add-on's list, and the fit gates are the spike's (no tier on a Mac, a CPU-only box or a card under 12 GB; 1080p on 12 GB; 2560x1440 needs 20 GB; 4K never). **Segment loop** (in process, always, needs only ffmpeg): a 101-frame 160x120 clip with a 12 s sound track goes through `pipeline.run_job` with the quality runner and the worker's own `process_segment` around a nearest-neighbour stand-in model, in 30-frame segments; the film has all 101 frames at 640x480 and the stand-in saw 30, then 30 + 8 warm-up frames. **Live**, **skipping with its reason** when no backend answers, the tier does not run on that machine (no NVIDIA card, a card under 12 GB) or its add-on is not installed: a 4K request answers 409, then the same clip goes to 640x480 through `/api/video/upscale` with the real model and phase 25's checks apply (done, 101 frames while running and done, a frames-a-second number, PNG first frames) plus the output size; the film is removed. About 20 s on a 24 GB NVIDIA card with the add-on installed (model load included). `tests/test_e2e_video_upscale_quality.py` runs the phase in process. Run alone: `--phases 27` (scripts/e2e_phases/video_upscale_quality.py). |
| 28 | Disk clean-up (`/api/cleanup`, Settings > Disk clean-up) | The route deletes user data, so it runs **only in process on a throwaway home** (temporary storyboard, chat, settings and gallery folders; `HOME` and `USERPROFILE` point at a temporary folder; no model). It has no dry-run flag, so the list is the dry run: seeded projects, threads, a picture and a clip are listed with sizes, and decoys beside them (a file outside every data folder, a picture with no metadata, a non-gallery `.json`) are not; hostile ids (traversal, glob, an absolute path, an id of the wrong kind) are each refused and change neither the disk nor the list; a real delete of ticked items removes exactly those files, reports the bytes the list showed, leaves every unticked item and decoy in place, and a second delete of the same ids is refused; an empty request is a 400. One live check, skipped when no backend answers, calls `GET /api/cleanup/items` only (never a delete) and expects the three groups. `tests/test_e2e_disk_cleanup.py` runs the phase in process. Run alone: `--phases 28` (scripts/e2e_phases/disk_cleanup.py). |
| 30 | Editor (D0224) | No model runs; needs the backend on this machine and an ffmpeg. Media made in a temporary folder: two clips of different sizes and frame rates, a portrait `.mov` (HEVC when the ffmpeg can make it), a red picture and a song. An "Edit my own files" project (`editor: true`); all five files go in with one `add_media` op (one revision; 4 shots with the picture held, 1 music clip), one undo takes the whole add back and redo restores it; `split_shot`, a crossfade and the music's volume and fades; `POST .../proxies` makes a preview copy for the `.mov` and it downloads; an MP4 export comes back 8.5 s long (3 x 2 s clips + 3 s picture - 0.5 s crossfade) with picture and sound, and the frame 1 s before the end is the red picture; `POST .../variant` copies the project with `variantOf` set; the source files are byte-identical afterwards. First, the portrait post shapes: a 4:5 and a 3:4 project at 1080p read back as 1080 x 1350 and 1080 x 1440, each takes one green clip made on a model's grid (1088 x 1344, 1088 x 1440), and each export is the film's size with the picture at every edge (no black bars). Every project made is deleted. Run alone: `--phases 30` (scripts/e2e_phases/editor.py). |
| 31 | Model downloads (MS-03, MS-08, MS-09) | Runs **only in process**, with a throwaway home and model folder and a stand-in Hugging Face on 127.0.0.1 (`scripts/e2e_phases/stand_in_hub.py`): no request leaves the computer, no real model folder is read. A chat, a picture, a clip and a music model larger than the free space (a stand-in figure) are each refused at once with the needed and the free space, and no file is asked for. A 50 MB download loses its connection at 40 MB: the status says that it tries again, the download goes on where it stopped once the line is back, the file is byte for byte what the Hub holds, and the activity feed names it. The end of the app ends a running download process. `tests/test_e2e_model_downloads.py` runs the phase. Run alone: `--phases 31` (scripts/e2e_phases/model_downloads.py). |
| 211 | Benchmarks and Conversion to MLX | `POST /api/benchmarks/run`, `GET /api/benchmarks/progress`, `POST /api/benchmarks/cancel`, `DELETE /api/benchmarks/{id}`, `POST /api/models/convert`, `GET /api/models/convert/progress`, `POST /api/models/convert/cancel` (file `scripts/e2e_phases/phase_21_benchmarks_conversion.py`; 211 = review group 21, stream A). Guards: an unknown mode and `maxTokens` 1 are refused (422), a model that is not on disk is a 400 that names the path; conversion with no source, a dtype outside the list, 9 bits, a missing local path and a GGUF-only base repo are each refused with their own message. Then, **with real models and skipping when there are none**: a throughput run on the smallest local MLX text model and the smallest local GGUF one (speed above zero, tokens generated, first in the history), a perplexity run (WikiText-2, 8 samples) and a task-accuracy run (MMLU, 10 questions, scoring method `next_token` on the run), both skipping when the dataset cannot be fetched; no run carries a `quality` figure; cancel (`POST /api/benchmarks/cancel`) answers `cancelled: false` when idle, a 2000-question accuracy run reports real progress on `GET /api/benchmarks/progress` (questions done of total, correct so far) and, cancelled mid-way, answers `cancelled: true`, saves nothing and keeps the model that was already loaded, and a throughput generation cancelled mid-way leaves no model loaded; the runs are in the saved history, one delete of an unknown id answers 404, and every run the phase made is deleted. Conversion: the smallest local Transformers checkpoint of 10 GB or less (never downloaded) is converted to 4-bit MLX in a temporary folder (config and safetensors present, bits per weight in the log, phases reported on `GET /api/models/convert/progress` while it runs, the result carrying the measured `diskRatio`, `bitsPerWeight` and a `quality` comparison of both models' perplexity or the reason it was skipped, and no `qualityPercent` / `compressionRatio`), a second run into the same folder is refused and leaves it alone, a third run is cancelled through `POST /api/models/convert/cancel` (400 "Conversion cancelled", no folder left), and the converted model loads and answers. The temporary folder is removed. Browser side: `e2e/tests/27-benchmarks-conversion.spec.ts` (mocked runs, no model). Run alone: `--phases 211`. |
| 212 | Fine-Tuning (review stream B) | `/api/adapters` answers with rows and a matching count; two temp adapter folders (a PEFT config and an mlx-lm config) under the backend's data directory are listed with the fields the tab reads and the right base model, then deleted; the training status is `idle`; a bad start body answers 422; a valid `POST /api/finetuning/start` answers 501, starts nothing and leaves the status `idle`, because no training backend exists. When training is built that check fails on purpose and must become a real run. `scripts/e2e_phases/phase_21_finetuning.py`. Run alone: `--phases 212`. |
| 214 | Server Activity (D-88, review stream E) | `/api/server/events`: the route shape; the smallest local Qwen3 0.6B or Qwen2.5 0.5B MLX model is loaded, answers one prompt and is unloaded through the CLI, and the events since then hold requested, loading, loaded (seconds and memory), a generation with tok/s and an unload by the user, the load events sharing one request id; the event stream and the old log stream each send a first line. Skips the model part when no small MLX model is installed. Run alone: `--phases 214`. |
| 215 | GGUF routing from files (review stream GGUF) | GGUF or MLX is read from the model's files, never from "gguf" in a name: the smallest local MLX text model, linked into a temporary folder as `my-gguf-notes-mlx`, loads on MLX (auto and explicit `mlx`) and answers; the smallest local GGUF, linked as a file inside a folder called `mlx`, loads on llama.cpp and answers; a folder with only `config.json` is refused with a plain message naming that file. Only symlinks are made; they are removed at the end. Skips a check when no model of that kind is on disk. Run alone: `--phases 215` (scripts/e2e_phases/phase_gguf_routing.py). |
| 216 | Routing from the model's path, not repo hints (review stream ROUTING, L-16) | The model's own location decides which model it is (L-16): the smallest MLX text model in the Hugging Face cache is loaded with a `canonicalRepo` naming a TensorFold-only catalogue row, then also with that row's `modelRef` and `modelName`; each time it loads on MLX as itself (`ref` and `canonicalRepo` are the cache folder's repo) instead of the old 500 "runs only on TensorFold". A chat message carrying the same wrong hints keeps that repo and answers. Writes nothing to disk; unloads at the end. Skips when no MLX model is in the cache. Run alone: `--phases 216` (scripts/e2e_phases/phase_routing_hints.py). |

Checks for features of the Windows / NVIDIA pass live in `scripts/e2e_phases/rtx4090_pass.py` and run inside phases 0, 1, 4, 5, 6, 7, 8 and 11 (audit: `screens/review-archive/test-coverage-2026-11-20.md` in the private ProjectHub); `tests/test_e2e_rtx4090_checks.py` holds their own logic.

## Where the checks live

`scripts/e2e_test_suite.py` holds the driver, the shared helpers (`_cli_json`,
`_voice_http`, `_check`, the capability probe) and phases 2, 3, 6 and 7. The
other phases are in `scripts/e2e_phases/`: each file has `run(cap, suite)`,
where `suite` is the suite module, and the suite's `phase_N` only calls it.
Phases 0, 1, 4, 5 and 8 to 11 use `phase_NN.py`; phase 1 keeps the MLX checks in
`phase_01.py` and the other engines in `phase_01_engines.py`, and phase 8 keeps
the speech model checks in `phase_08_speech.py`. Add a check to the phase's own
file.

## Pass criteria

Concrete, not "feels right":

- HTTP status codes assert 200 (or 2 in the suite's exit for the call-level
  check).
- For Phase 1 generation checks: `tokS > 0` AND a completion was produced.
- The TensorFold check asserts the loaded engine really is `tensorfold`
  (a silent fallback to standard MLX still produces text, so the token check
  alone would not catch it), and that image input is on exactly when the
  `vision` extra is installed and the checkpoint has a vision tower.
- The TensorFold 1.2.7 families check (FU-168) fails when any LFM3, LFM2.5,
  Spark, Nanbeige or MiniMax checkpoint drops out of the status payload, then
  loads one checkpoint per family that is on disk with speculative decoding
  ticked and asserts the engine is `tensorfold-native`. Nanbeige skips on
  M1 to M4 (TensorFold needs an M5); nothing is downloaded.
- DFlash / MTPLX checks additionally assert the expected token appears
  in `runtimeNote` (`"dflash"` / `"speculative"` / `"mtplx"`). A pass for
  "speculativeDecoding=true" alone is **not** sufficient — backend must
  actually have routed through the speculative engine.
- Phase 7 asserts `recentOrphanedWorkers` is empty (no subprocess leak)
  and runtime state is one of `idle` / `loaded` (not `error`).
- Phase 7 also drives the project lead's API (D0230) on a throwaway project:
  the lead's thread is made and never shows in the chat list, the ready check
  answers with its lines and sizes, Start is refused with no chat model
  loaded, the grant and its hours are bounded, a plain chat has no way to
  start a run, and deleting the project drops its lead. No model, nothing
  renders (`scripts/e2e_phases/keep_going.py`).

## Skip semantics

A check returns `skip` (not `fail`) when:

- A required model isn't on disk (e.g. no MTPLX-bearing model under
  `~/AI_Models/Youssofal/`).
  The suite looks in `~/AI_Models`, the Hugging Face cache and the model
  folders added in the app (Settings), as the running backend lists them. A
  run that says "no .gguf files on disk" on a computer with models has not
  tested chat: check those folders.
- A backend dependency isn't present (e.g. no `llama-server` binary, no
  installed image-generation pipeline).
- A capability the user has explicitly not installed (MTPLX venv missing,
  TensorFold venv missing, DFlash pip package missing) and the check needs it.

`skip` is the suite's way of saying *"can't tell — environment doesn't
have what this check needs."* It's safe; only `fail` raises a regression
alarm.

## How to run

### Full sweep (every phase, every check)

```bash
# In one shell — keep the backend running for the entire suite
.venv/bin/python scripts/chaosengine-cli serve

# In another shell
./scripts/e2e_test_suite.py
```

Wall time depends on hardware and which models are on disk. M-series with
27B MLX models on hand: 10–25 minutes. Add another 10–20 if Phase 4 / 5
actually run generation (depends on installed image/video pipelines).

### Smoke pass (skip heavy chat generation)

```bash
./scripts/e2e_test_suite.py --smoke
```

Runs phases 0, 2, 3, 4, 5, 6, 7 — skips Phase 1's model-load × prompt
loop. Typical wall time: < 60s. Use this in CI or to validate the suite
itself.

### Specific phases

```bash
./scripts/e2e_test_suite.py --phases 0,1,7
```

### Custom report location

```bash
./scripts/e2e_test_suite.py --report-dir /tmp/my-results
```

## Output

Two files per run, written to `~/.chaosengine/test-results/` by default:

- `e2e-YYYYMMDD-HHMMSS.json` — full machine-readable report
  (capabilities probe, phase results, per-check pass/fail/skip + reason +
  elapsed seconds).
- `e2e-YYYYMMDD-HHMMSS.md` — human-readable summary table.

Stderr streams a one-line phase-start / phase-end log so you know what
the suite is doing without `tail -f`-ing the report.

### Exit codes

- **0** — every phase passed (or was correctly skipped). Suite is happy.
- **1** — at least one phase had a `fail` check. **Regression**.
- **2** — backend was not reachable; suite could not run.

## Cleanup

Every check that loads a model is wrapped to `unload` afterwards. The
Phase 7 "no orphan workers" check guarantees nothing leaked. If a check
fails partway through a model-load cycle, the suite still issues the
follow-up `unload` so the next check starts from a clean slate.

Chats: the run uses the app's real chat history, which keeps the newest 200.
Before the first phase the suite saves the chat list to the report folder
(`chat-sessions-before-<stamp>.json`); at the end, however the run ends, it
deletes every chat made since, saving them to
`chat-sessions-made-by-run-<stamp>.json` first, and reports a failure if any
earlier chat is gone (scripts/e2e_phases/chat_guard.py). Chats made by hand
during a run are removed with the run's, so don't chat while it runs.

## When this suite is the right tool

Use the E2E suite when:

- Cutting a release. Required gate before pushing tags.
- Landing any change that touches inference routing
  (`inference/controller.py`, `inference/engine_selection.py`, engine implementations, cache strategy
  registry, setup install endpoints).
- Bumping an upstream dependency that touches model load paths
  (`mlx-lm`, `llama.cpp`, `diffusers`, `mlx-video`, `dflash-mlx`,
  `turboquant-mlx-full`, `mtplx`, `tensorfold`).
- Verifying a UX bug fix that depends on backend behaviour — the suite
  catches whether the *backend* did what the UI claims.

Use plain `pytest tests/` (unit/integration) when:

- Changing pure-function helpers, formatting, parsing, validation.
- Editing TypeScript-only changes.

The two suites are complementary — pytest covers fast, mocked-engine
correctness; E2E covers real-engine routing and feature operability.

## Adding new checks

When a new feature ships, the procedure is:

1. Identify which phase the feature belongs to (text generation → 1,
   image → 4, video → 5, install endpoint → 6, etc.).
2. Add a check function inside that phase. Convention:

   ```python
   def _your_check():
       # Skip if prerequisite missing — return ("skip", reason, {}).
       # Return ("pass", "", {detail}) on success.
       # Return ("fail", reason, {detail}) on failure.
       ...

   phase.checks.append(_check("your-check name", _your_check))
   ```

3. Run `./scripts/e2e_test_suite.py --phases <N>` against a live backend
   to confirm the new check passes.
4. Commit the suite change in the same PR as the feature.

Discoverability is the key invariant — if a feature ships without an E2E
check, future "is the app still working?" runs are silently incomplete.
The "New feature gate" in CLAUDE.md and the release checklist
(`docs/agents/release-checklist.md`) enforce this.
