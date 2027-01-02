# Changelog

## v0.10.0 - 2026-11

Full notes in [RELEASE_NOTES_v0.10.0.md](RELEASE_NOTES_v0.10.0.md). Includes the Linux ARM64 beta (v0.9.10-beta.1).

### Added

**Chat and Studio tools**

- **Studio Projects (beta): Do the rest for me.** One button in a film does every step that is left, with a chat model on this computer as the writer, and stops before Export so you see the film first. The steps, the models and the time show before it starts, and every step also works by hand.
- **Studio Projects: shot variations.** Ask for 1, 2 or 4 more pictures of a shot, or more clips from one of its pictures, from the shot card, the large viewer, the Shots page or the Board, or for every shot at once. The time is shown before Start. The versions are grouped under their picture; **Use this** puts one in the film, **Compare** and **Discard** (with Undo) help choose. A new version never replaces the one in the film by itself, and a second request waits its turn.
- **Studio Projects**: type a brief and press Start, and the length, size and name are read from it. The Board is in the main row of tabs, any picture opens large, and a new film can be 480p to 4K in 16:9, 9:16, 1:1, 4:5 or 3:4, with how each size fits this computer.
- **Recommended models**: the best quality model this computer can run is named per job (pictures, clips, music, speech, speech to text), with a faster one beside it. A model that works from words only says so wherever a picture would be used, and names one that takes pictures.
- **Music in a film**: clips are asked for the scene's sound only, never music, because music inside clips starts again at every cut; the film gets one track under all its shots (D0236). A film on a computer with no music model is finished without music and says so. The track is made longer than the film and fades out at its end, over the end card too.
- A brief that asks for the title at the start or the end gets a title card; the shot list keeps each shot to a length this computer can render at the film's size.
- The chat model stays loaded while a picture, clip or track is made if both fit with room to spare.
- Chat has no Studio switch and no Keep going any more: films are made in Studio Projects. Old Studio chats still open and link to their project.
- **Terminal chat**: `chaosengine-cli chat [model]` is an interactive chat in the terminal (one backend chat across turns, `/new`, `/system`, `/think`, `/stats`, Ctrl-C stops a reply), with the same model loading options as `load`.
- **Do the rest for me** runs under the app's own control: the app nudges the writer model after a reply that made nothing, frees GPU memory while a render runs, stops a run whose waited job makes no progress, and checks the film length against the brief (FU-188, FU-191, FU-197, FU-198, FU-207, FU-219).
- **Plan card** for Studio renders: prices the settings that will run, Draft, Standard and Final buttons, Expert settings priced and validated, draft stills priced with the draft model; the card comes back after a reload and can be answered (FU-240, FU-241, S-J).
- `wait_for_job` blocks up to 30 minutes in Chat with a live progress line (elapsed and time left), one card per waited job, and message and tool-call times (FU-208).
- **Skills** imported from a folder or zip: stored off by default, a rule-based security scan on import with a rating and findings, "I read the findings" before a High-rated skill can be switched on, a per-chat Skills switch in the composer (D-62, D-68).
- The **Prompts** library and the backend and tab of **Plugins** are gone (D-87).
- Tool prompt for MLX models prints allowed values, ranges, defaults and nested keys; text tool calls of LFM2.5 (`<|tool_call_start|>`) are parsed; a call that only lacks its closing braces or its opening tag is mended; a tool-call scorecard (FU-196, FU-192, FU-230, FU-231).
- Chat Models: "Best fit", "Fastest", "Newest" and "Most popular" chips on the recommended rows (Hugging Face download counts cached daily, never awaited); the Dashboard names the best-fit row and opens on "Start here" for a new user (FU-456, FU-457, FU-463, D-105).
- **Experts in system RAM** in the launch dialog (llama.cpp `--n-cpu-moe`) with a "Fits with offload" badge; **KV cache type** f16 / q8_0 / q4_0 for the native strategy on llama.cpp; draft acceptance read from llama-server; a DFlash-family drafter outranks MTP (FU-550, FU-178).
- Launch dialog shows one memory bar (in use now, model, cache, limit) for every engine.
- Settings: 110 % and 125 % UI scale, a stronger-borders accessibility switch, a clean-up panel in Settings > Disk (projects, chat threads, gallery items), a "Show experimental tabs" switch; below 1180 px the sidebar becomes a top bar with a menu drawer (S-L).
- Server > Activity: structured model events (requested to unloaded) in a bounded ring and rotated file, a per-model timeline, a filterable event list with detail, copy and export; `chaosengine-cli server-events` streams them; Logs folds into it (D-88).
- Benchmarks: Delete run, Copy CSV, Cancel that stops the backend; Conversion: Cancel, free-space check; progress dialogs show what the job reports instead of a timed guess.

**Agent bridge and Storyboard**

- **Agent bridge**: an MCP endpoint (`/mcp`) so an agent such as Claude Code can make images, video, speech, music, sounds, lip-sync shots and storyboards with 28 tools on the same queue as the Studios. Switch it on in Settings > Integrations > Agent access. Agent jobs and Studio jobs run one at a time; files can be sent in and fetched out for an agent on another machine. An `AGENTS.md` guide is served at `/api/agent/guide`, as the `chaosengine://guide` resource and as the `start_here` prompt (D-61).
- **Storyboard**: a film as a project folder of shots, takes and audio lanes. The Board adds shots, imports or makes takes, locks and redoes shots, marks stale shots, sets cuts and crossfades, has undo and redo and "Make missing", and a freestyle board tab with picture cards. The Mixer has lanes with moving and trimming, ducking, an inspector, a rough-cut player that plays the takes without a render, and MP4 export at 16:9, 9:16 or 1:1 with a -16 LUFS default, a corner logo, title and end cards. An AI label (a metadata tag, forced when a clip is marked as a cloned voice) and `.chaosfilm` bundles for sharing and backup. "Use in storyboard" from the Image and Video Galleries, the Voice Library and Music.
- **Plan tab**: brief, proposed shots with a suggested count, style references with a palette, brand kit, per-shot rework and a direction chat; draft and final passes on a fast default still model; take compare side by side; durable batches that pause and resume across a restart; a bundled four-shot sample film (S2, S6, S8 to S15).
- **Song to music video**: attach a song (tempo, beat and section analysis), a cut plan with cuts snapped to phrase starts, lyric captions, and "song to lip-sync shots" that slices the vocal at each shot with a 0.4 s lead-in. Shots of 2 s and up can lip-sync (silence pads the run to its 3 s minimum). Shots made under a song start with their own clip sound muted, so the song plays clean; the Mixer lane header and the shot editor switch it back (FU-371, FU-380, FU-607, FU-609).
- **Guided flow**: a stage rail from song to export with the next step as a button, a lip-sync coverage table with a fix for each skipped shot and one "Does someone sing on screen?" question, Draft tags with their size and "Choose for final", a plain sentence and one action for a failed shot, a "Ready to export?" check in three groups with "Export anyway", and a Music video template.
- **Characters across shots**: switch **In every shot** on a character card (on for the first character of a song project) and leave them out of single shots in the shot editor. Each still gets its characters' descriptions, plus their pictures when the still model takes reference pictures (mflux rows on Apple Silicon; FLUX 3 Klein on stable-diffusion.cpp on NVIDIA, up to 4). The agent tools set both.
- Chat gets the storyboard tools only for a turn about a film.
- **Models in your own folders run everywhere**: an image, video, music or voice model in a library folder you added (for example on another drive) is opened from there, and a later download of the same model goes beside it. It used to show as installed and then fail.
- In **Do the rest for me**, a writer model that fills the graphics card steps aside while a render runs; the plan card shows free GPU memory on a card that has its own.
- **Image and video from images**: reference images in Image Studio (FLUX.1, FLUX.2 Klein, Qwen Image 2.1 and FLUX 3 Klein on the MLX engine; on NVIDIA, FLUX 3 Klein through stable-diffusion.cpp takes up to 4) and a start image and optional end image in Video Studio (LTX-2.3 and LTX-2.5); the same inputs on the agent tools.

**Voice, music and sounds**

- **Voice I/O**: a mic in the chat composer (click or hold to talk, optional auto-send), read-aloud on every reply with an auto-read setting, Voice Studio (record or drop audio and video files, editable transcripts with timestamps, TXT/SRT/VTT export; speech with download) and Voice Models (model picker, 54 voices in 9 languages with previews). Runs on this computer only: Parakeet / Whisper and Kokoro on MLX on Apple Silicon; faster-whisper (CUDA when available) and kokoro-onnx on Windows and Linux.
- **Voice calls** in Chat: a Call button opens a hands-free conversation with the loaded model. Silero VAD detects when you stop talking, the reply is spoken sentence by sentence while it is still being written, and speaking over the model interrupts it (the cut-off reply stays in the thread). Space mutes, Esc ends. Turn pause and interruption are in Chat's Voice popover. An older voice runtime is offered the update this needs in Voice setup.
- **Voice Studio, Transcribe**: drop several audio or video files at once (or record) and they are transcribed one after another, each kept in the Library with its audio. Optional speaker labels ("Speaker 1", "Speaker 2", renameable) and translation to English (Whisper Small and Base). The transcript editor plays from any time or word you click, highlights the word being spoken, lets you edit a line in place (its times stay) and exports TXT, Markdown, SRT, VTT or JSON. "Summarise in chat", "Action items" and "Meeting notes" put the transcript into the chat composer with a prompt. The model and language can be kept as the default, each model says whether it finds the language itself, and one that is not downloaded shows its size.
- **Voice Studio, Speak**: long texts are spoken paragraph by paragraph with progress and Cancel; `[pause]` adds a pause; any voice can be previewed with one click; export WAV or MP3. Only the controls the chosen voice can use are shown, the last five clips stay on screen, files are named from the first words and the voice, and **Show file** opens the folder.
- **One Voice setup card**: Quick speech, Natural voices, Clone or design, GPU speech-to-text and Calls each read Ready, Missing (what, how big) or Not on this machine (why). Pick Basic or Full for this GPU and press one Install; single parts sit under **Choose parts**. Voice opens on the Studio, whose tasks are **Speak**, **Clone a voice** (permission, sample, name, model, then "Speak with it") and **Transcribe**. Voice > Models shows one recommended model per task with the rest under All models, and Voice errors are a plain sentence with one action.
- **Voice Library** replaces Voice Gallery: search, filter by transcripts or speech, open a transcript in the editor, play, export, delete one or several. Items saved in the Gallery move to the Library on first open.
- **Music**: songs with lyrics and instrumentals, 10 to 600 s, with ACE-Step 1.5 turbo and XL turbo. Apple Silicon (XL turbo for 64 GB Macs) and, new, Windows and Linux x86_64 with an NVIDIA GPU (a 3-minute song in about 3 s turbo or 4 s XL warm on a 24 GB NVIDIA card; 6.6 GB music pack; offload follows free video memory). A music pack in its own environment, Music Models, Music Studio (Options and Expert), a Music Library with rename, tags, filter and "Make another like this", and a prompt-free AI tag in the FLAC file with a switch for private use (FU-139).
- **ACE Music V1 Flash**, a second music model with a pack of its own (Windows, Linux x86_64 and Apple Silicon): songs in 30 languages or instrumentals, 10 to 600 s. Its licence is shown before the download; only the files this computer loads are downloaded. From 8 GB of GPU memory; on a 24 GB NVIDIA card a 3-minute song takes about a minute.
- **Stable Audio 3** (small SFX, small music, medium) beside Stable Audio Open on the NVIDIA lane; the Mac sounds pack does not install it (FU-274, FU-493).
- **Speech-to-text on the NVIDIA GPU** (Voice setup > Choose parts > "More accurate speech to text on this GPU"): Qwen3-ASR 1.7B and 0.6B, Parakeet TDT 0.6B v3, **Fluid Speech Pro** (FluidVoice's fine-tune of Parakeet for 25 European languages, CC-BY-4.0, NVIDIA only), Nemotron 3.5 ASR, Granite Speech 5.0; word timings (native for the Parakeet models, a forced aligner for others) and speaker labels (FU-270, FU-271). Transformers 5.24.1 in the add-on's own folder (FU-562, FU-640).
- **Natural voices on the GPU**: Chatterbox Turbo and Multilingual V3, VoxCPM2 and Orpheus, with voice design and cloning for the first three; Qwen3-TTS (CustomVoice, VoiceDesign, Base clone) on the NVIDIA GPU with a memory and compute-capability gate (FU-148, FU-322, FU-360).
- A voice list under Clone a voice (kind and language filters, samples, Use in Speak, delete for cloned voices); the voices for read-aloud, calls and backup are chosen in Chat's **Voice** popover; any listed voice can read aloud in Chat or run a call, with a Kokoro backup and a note; every Speak result is saved to the Library; delete for speech and dictation models, add-ons and the voice runtime; cloning model choice when cloning (D-67, D-72, D-73).
- Speak says when it waits behind a video, image or music job.

**Lip sync and sync scoring**

- Lip-sync shots (experimental): a vocal track and a start image make an LTX-2.3 clip where the mouth follows the audio (NVIDIA card with about 22 GB free). **Takes per shot** (3 sung, 1 speech, 4 best), kept by an automatic sync score; a vocal picker in Video Studio (3 to 8 s, start, sung switch, takes, estimate); the same per-shot controls in Storyboard (D-110, FU-372, FU-373, FU-381).
- **Sync-scoring add-on** (MediaPipe, OpenCV, a face model; about 90 MB) installed on demand into its own folder from "Install sync scoring" in the lip-sync panel; without it take 1 is used and the panel says so (D-132, FU-334).

**Video upscaler**

- **Upscale** tab in the Video group, also **Upscale this** on a Video Gallery clip: 2x, 4x, 1080p, 1440p or 2160p (up to 4096 pixels a side), deinterlace (ticked when the file looks interlaced), first frames before and after, cancel and resume (finished parts are kept, also after a restart) and a list of recent jobs. It waits its turn behind other GPU jobs. Sound is copied (re-encoded to AAC only when the container refuses a copy).
- **Fast tier** (default, FU-617): Real-ESRGAN, an add-on under 100 MB installed on demand, run by the app's GPU runtime. The general model stays close to the source but smooths fine texture and can shimmer; x4plus cleans up harder and is far slower. On Windows the fast tier is about 30 % faster than its first build: 22.8 against 17.1 frames a second from 720 x 576 to 1280 x 1024 on a 24 GB NVIDIA card (x4plus gains 4 %).
- **Quality tier** (opt-in): FlashVSR+ Turbo with its own Python and PyTorch (about 10 GB to download on Windows, 13.5 GB on Linux, 20 GB free disk). **NVIDIA only** (Windows or Linux x86_64) with **12 GB or more**: up to 1920 x 1088 on 12 GB, 2560 x 1440 needs 20 GB; **no 4K, no Mac**. On a 24 GB NVIDIA card about 5 frames a second to 1280 x 1024, 3 to 1080p and 1.4 to 1440p. It invents detail: it can change faces and gets changing text, such as a timecode, wrong. Linux also needs a C compiler and the Python headers.
- Frames are counted from the video itself, MPEG-TS captures keep every frame, a steady-frame-rate file that would come out short fails with the reason instead of saving, and the output can be on another drive.
- Storyboard export can upscale each shot with the fast tier before joining, instead of plain resizing.

**Image and video engines**

- **Nunchaku (SVDQuant INT4) FLUX.1** on NVIDIA: FLUX.1 schnell at 1024 px in about 6 s warm. Nunchaku is not on PyPI under that name, so its wheel is installed by the user; Nunchaku rows are CUDA-only (D-133, FU-399, FU-490).
- **LTX-2.3 on diffusers for NVIDIA GPUs** (text, start-picture and start-plus-end-picture video with sound, 4-bit and bf16 rows; about 70 s for a 97-frame clip on a 24 GB NVIDIA card) and **LTX-2.5 4-bit** on NVIDIA (gated, 62 s for 768 x 512 x 97 on a 24 GB card). Model offload by free GPU memory, never on unified memory.
- **FLUX 3 Image Klein** on CUDA (diffusers and a stable-diffusion.cpp Q8_0 row), **Qwen-Image-2.1 Turbo** on stable-diffusion.cpp, **MOSS-Image SFT** and **Kandinsky 6.0 Lite** distilled video with sound (FU-259).
- **FLUX 3 Image Klein in 4-bit** on stable-diffusion.cpp (6.3 GB to download with its text encoder, about 7 GB of memory on a Mac): the first picture model recommended for Macs with 16 and 18 GB. Each build of it is downloaded and deleted alone, and of two builds of one model the better one stays the pick when it is also the quicker, even as a tight fit (Qwen-Image-2.1 in 8-bit on a 64 GB Mac).
- FLUX on CUDA runs fully on the GPU when the card holds the pipeline and offloads to system memory only when it cannot (a large speed-up on 24 GB); diffusion cache strategies work on CUDA; a hardware low-precision format gate (fp8 / NVFP4) reads the card.
- stable-diffusion.cpp pinned at `da1c031` (master-1203, from `95bb623` on 2026-12-07: the same two pictures pixel-identical again, same speed and memory; built without TLS, since the new opt-in model downloads are never used; before that `95bb623` (master-1173), from `b3319c0`; Qwen-Image 2.1 and FLUX 3 Klein pictures pixel-identical to the previous pin at the same speed and with less video memory on a 24 GB NVIDIA card; no flag the app passes was removed; a WebM with sound now needs FFmpeg, so the MiniMax H3 path hands `sd` the app's ffmpeg and refuses before rendering when there is none); builds with CUDA on Windows (`SD_CUDA`) and a Windows installer with that `sd.exe` carries NVIDIA's CUDA runtime DLLs (see `THIRD_PARTY_NOTICES.md`; release CI does not build `sd`).
- **Upscale an image** 2x or 4x from the Gallery, a finished Studio image or a file on disk (Kandinsky ImageSR 2.0, MIT, 4.4 GB download), up to 67 megapixels, with tile progress and cancel: 1024² to 2048² in about 10 s on a 24 GB NVIDIA card.
- **Ideogram 4.6 dev** image row (stable-diffusion.cpp): written text in images and edits from up to 4 pictures; 1024 px in about 8.5 s on a 24 GB NVIDIA card. Commercial use only below US$1 million of yearly revenue.
- stable-diffusion.cpp moved to `999f489` (build 1243, 2026-12-14). Rebuild with the update-sdcpp script: Ideogram 4.6 needs build 1218 or newer.
- **Calmer Image and Video Studios**: the default view holds what a first-time user needs; **Options** and **Expert** folds, a run estimate strip (time, memory, disk, Measured or Estimated) above Generate, one **Models** button and a **More actions** menu. Measured estimates for a Mac with 64 GB and a 24 GB NVIDIA card (FU-165).
- **A picture or clip run can be put away**: **Hide** or Escape closes its dialog while the run goes on, and its progress, Cancel, the finished result or the failure (with **Try again**) show in the Studio's result area. A clip no longer plays by itself when the system asks for less movement.
- **Standard size buttons**: an aspect row and size row in Image Studio (0.5 to 8 MP) and an aspect row and named resolutions in Video Studio; buttons past a model's limit are greyed out with a reason.
- The Studios show a card for a run started elsewhere (agent, Chat, Storyboard) with the denoise step (FU-180).
- **Sidebar**: an accordion where only the active group stays open, with **Make** and **Run** section labels; a Settings switch keeps every group open.

**TensorFold 1.x and the launch dialog**

- **TensorFold 1.x native binary** as the CUDA text engine, pinned at 1.3.10 (from 1.3.8 on 2026-12-07: same tokens, speed and CUDA family list on a 24 GB NVIDIA card, a Metal row for `inkling2` (EXL3) added; before that 1.3.8 from 1.3.7: the CUDA capability report was taken again on a 24 GB NVIDIA card and a Metal row for `qwen2` was added; CUDA family list checked against the Linux archive's own capability report; families nobody has run here are listed as not offered): installer, GPU gate, engine, routing and an install button in the launch settings. Linux x86_64 and ARM64 download the release archive (sha256 checked); Windows has no release archive, so it takes a source build or a self-hosted archive. Through the app on a 24 GB NVIDIA card with Qwen3.8-27B and its DFlash 2 drafter (1.2.x build): 49.6 tokens per second plain, 132 to 206 drafted. The Mac uses the native lane too (96.7 tokens per second drafted against 24.6 on MLX for Qwen3.8-27B, on an earlier release) and keeps the Python 0.6.6 install for families the binary does not serve (FU-111, FU-168).
- The launch dialog sizes TensorFold against the real GPU limit, caps the context it can start at from the binary's figures, and uses TensorFold's own cache size for its fit verdict; the TensorFold box shows on CUDA hosts.

**llama.cpp**

- The Windows and Linux GPU runtime install is pinned (`backend_service/gpu_constraints.txt`: torch 2.15.0, diffusers 0.43.0, transformers 5.24.1) and installs torchvision beside torch; a torch upgrade stops at the tested version (D-155).
- llama.cpp b13044 (from b11981 in v0.9.9, by way of b12858, b12946 and b12969; b13044 gave the same speed and text as b12969 on Qwen3.6 and Qwen4 35B-A3B, with and without MTP; b12969 added the Qwen4 architecture, which the Qwen 4 row needs; the Windows CUDA archives and their digests are pinned; on b12858 Qwen3.6-35B-A3B Q4_K_M decoded at 175 to 180 tokens per second on a 24 GB NVIDIA card at 8k context); on Windows and Linux, Settings > Accelerators installs the **CUDA llama-server** (driver-matched archive, sha256 checked, status "driver too old"). llama.cpp 1.0 prints its version in a new format, which the app reads, and rejects `--no-mmap`, so `--load-mode none` is used (FU-613).
- **vLLM in WSL2**: "Install vLLM in WSL" in Settings > Accelerators installs vLLM inside the user's Ubuntu distro and the app talks to it as an engine; a GPU share sized to free memory, reasoning split, DFlash served over the bridge where it fits; the installer pins vLLM 0.33.0, the version the app was tested with (FU-172, FU-533, FU-645).
- **vLLM on Linux** installs into its own environment (`~/.chaosengine/vllm-venv`, vLLM 0.36.0) from Settings > Accelerators and runs as a separate local server, so installing it no longer replaces the GPU runtime's PyTorch. A vLLM that an earlier version put into the shared packages folder is reported with how to move; nothing is deleted. TriAttention does not run with it: it needs vLLM 0.18 or older in the backend's own Python.

- Engines moved on 2026-12-31: llama.cpp **b13852** (run on Windows with an NVIDIA card), vLLM in WSL **0.36.0** (from 0.33.0; an existing copy was upgraded and answered a chat), and ltx-2-mlx **0.19.3** on the Mac (not run there yet).
- llama.cpp moved to **b13171** on 2026-12-14 (same speed and text as b13099 on Qwen3.6 and Qwen4 35B-A3B). A model with a long vocabulary and a built-in MTP layer now drafts with it: the app looked for the layer only in the first 2 MB of the file (Qwen4-35B-A3B GSQ-RCO: 152 to 216 tokens per second).
- **MTPLX 3** on Apple Silicon: the engine is written for 3.0.1 (Qwen 4 packs, pure-Metal runtime). Not run here yet.
- Splash 1.8.1, TensorFold 1.4.2.

**Models catalogue**

- **Qwen4 35B A3B GSQ-RCO IQ3_XXS**: 14.3 GB of video memory instead of 22.3, about 216 tokens per second with its built-in MTP layer on a 24 GB NVIDIA card; its 21.8 GB table stays on the disk and is read as needed. Also new: Flint 1.1, MiniCPM5 15B and Nanbeige 4.3 3B.
- **Cohere Transcribe 2** and its Nano size for speech to text on an NVIDIA GPU.
- GGUF: Gemma 4 12B QAT and 26B-A4B QAT (each paired with Unsloth's MTP drafter), Gemma 26B Q8_0, Nemotron 3.5 Lightning Q4_0, Qwen3.6-35B-A3B MTP UD-IQ4_XS, Qwen3.8-27B with z-lab's DFlash 2 drafter, Bonsai 2 Q2_0, **Ternary Bonsai 2.5 27B** Q2_0 with vision (7.7 GB; about 86 tokens per second and 8.9 GB of GPU memory at 8k context on a 24 GB NVIDIA card; reasoning effort low or medium), Inkling 2 Mini and a Qwen3.8 Flash Next Q2_0 row for a 24 GB card with expert offload (not run). Rows run on a 24 GB NVIDIA card carry their measured memory and decode speed (FU-456, FU-540, FU-550, FU-259, FU-263 to FU-269).
- **Qwen 4 35B A3B** (ggml-org GGUF, Q4_K_M in three parts, 32.9 GB, with vision and an MTP sidecar): needs llama.cpp b12969 or newer. On a 24 GB NVIDIA card: 22.3 GB of video memory, about 132 tokens per second, about 154 with the MTP sidecar. The per-layer n-gram table stays in system RAM, so it runs on a 24 GB card. The row is pinned to its first shard after ggml-org repacked the files; larger quants are not listed.
- **gpt-oss 20B and 120B** (GGUF and MLX) and **Nemotron 3.5 Bolt 74B-A9B** (NVIDIA's 24 GB build, 22 GB). On a 24 GB NVIDIA card: gpt-oss 20B about 217 tokens per second and 12 GB of video memory; Bolt loads in 16 s, about 13 tokens per second, 21 GB. gpt-oss 120B (63.4 GB; the experts run from system memory on a 24 GB card) and the MLX rows have not been run.
- **MiniMax-H3-Image** on stable-diffusion.cpp (pruned Q4_K_M GGUF), behind its own territory gate: like H3 video it stays hidden until you confirm its licence under **Models with territory limits** on the Models page. It has not been run.
- The CausVid Wan rows carry their CC BY-NC 4.0 licence, so they report non-commercial.
- MTPLX: hidden for MLX checkpoints without MTP weights; a Qwen3.8-27B MTPLX checkpoint is listed (FU-178). dflash-mlx moves from v0.1.5.1 to v0.1.10 (FU-057). The macOS build ships `turboquant-mlx-full` 0.30.0 (the 0.3.0 pin sat below the app's own 0.11 floor; FU-644).
- Pause and resume of Hub downloads continues from the partial file (FU-275); a catalogue download size is shown before a download (FU-471).
- **Licence chips** on text, image and video model cards and the upscaler's rows: the licence name linking to its text, whether commercial use is allowed, limited or not, and **Gated** when Hugging Face asks you to accept it first. SDXL, LTX-Video and Kimi read limited commercial use. A model whose licence could not be read shows none (D0135, D0144).

**Launch settings and memory**

- Every launch slider has an (i) note (KV cache type, experts in system RAM, cache bits, FP16 layers, context, max tokens, temperature); the always-visible hints are gone and sliders sit two per row.
- Max Quality, Balanced, Max Speed and Min Memory set the KV type, max tokens and temperature, put experts back to Automatic and take the largest context window whose cache fits the memory left after the weights.
- The memory bar sits first in Performance preview. It counts only the card's share of an expert-offloaded model and follows the experts slider. The card memory of the loaded chat model counts as free, since it unloads before the next one loads, and the bar says how much it counted.
- Memory estimates were checked against llama.cpp on a 24 GB NVIDIA card and corrected: Gemma 4 global layers use their own KV head count (the 12B's 32K cache is 0.8 GB, not 4.3), sliding-window layers count llama.cpp's 512-token micro-batch, Qwen4's sparse-attention index cache and hybrid models' recurrent state are counted, built-in MTP layers count only when drafting with them, and the vision projector and drafter count on the card. Estimates read the GGUF that loads, never a projector or sidecar.
- **Compare** and **HTML Challenge**: each model is judged on its own (a pick loads nothing, so there is no "Load anyway" and no busy-machine box), the cache is sized from the model's own files (Bonsai 27B at 256K is 16 GB of cache, not a 60 GB guess), and each slot sends its own experts-in-system-RAM count.
- The chat launch dialog offers **Install CUDA build** (with progress, or Hide) for a GGUF model on an NVIDIA PC that runs the bundled Vulkan build. On a 24 GB NVIDIA card (b12969) the CUDA build reads prompts 16 to 23 % faster and replies at the same speed. After an app update that needs a newer build it says **Update CUDA build** and names both versions, here and in Settings > Accelerators.

**App, backend and startup**

- The app starts the backend again when it dies on its own (after 2 s, up to three deaths a minute). After the third, the offline banner shows a Restart button with the exit reason and log path. Stop, quitting, a backend that never answered and a backend the app did not start are never restarted.
- One copy of the app at a time: a second launch focuses the open window.
- Faster start: GGUF headers are read once per file and kept on disk (`gguf_header_cache.json`), so the first workspace on a folder of 25 models took 0.65 s on the first launch after this change and 0.2 s after that, from 4.3 s. Launch probes of a port nobody listens on give up after 250 ms instead of about 2 s, the window checks for the backend every second, and the backend builds itself once (the installed runtime answers health in 2.9 s, from 4.4 s).
- Image Studio refuses a CPU load that cannot fit in RAM instead of letting the system kill the backend.
- On a discrete CUDA card, loading a GPU model unloads other GPU models instead of keeping them warm in video memory.
- Video Gallery and the Video Studio strip show **poster frames** (cached under the outputs folder) instead of fetching each clip whole.
- Agent tool calls refuse Windows paths mangled by JSON (a lost backslash) with a plain error (D0168).
- The data-folder move copies each film project's `media/` folder; only exports and render caches stay behind.

**Calmer pages (UX declutter)**

- One title per page in the header with page actions beside it; the platform chips moved to Settings > Diagnostics.
- Image, Video and Music Studios, Benchmarks and Upscale use one split layout: prompt and the main button on the left with a pinned cost strip, the newest result large on the right. One status line names what is missing (engine, pack, model, licence), and sizes the computer cannot run are not offered. Option groups are closed with a summary, an "N changed" mark and Reset. The Music model picker moved from Expert to the top.
- Upscale asks one question, the upscaler, with a tile each for Fast, Fast with stronger clean-up and Quality; only the sizes that upscaler can make are offered.
- Voice Studio: a ready setup folds into one chip beside the tabs; Advanced keeps pitch and seed.
- Projects: one navigation row (Overview, the stages, Cast), format chips and rename in a Project settings popover, the shot editor's seed, sound, trims and speed under **More**, and Export showing the check and the Export button first with brand and captions in closed groups.
- Select Model: the list and Load stay in view, with launch settings in a closed group. The chat composer has the model, thinking, one **Settings** button and Send; tools, skills, temperature, samplers and KV cache moved into that popover.
- Models pages and the four galleries (Image, Video, Music, Voice) each have one toolbar (search, Installed / Available or a Filters menu, sort, grid or list) and one card style. Server has one action row and five tiles; Settings sections share one column width; the first-run Dashboard leads with the best fit and one next step; Fine-Tuning shows one "not available yet" panel.
- On a phone (375 px) every button, chip, tab and field is at least 32 px tall, Compare and HTML Challenge stack in one column, and the Projects navigation row is one scrolling line.

**Linux ARM64, DGX Spark and Linux NVIDIA (from v0.9.10-beta.1, FU-137)**

- **Linux ARM64 packages** (`_aarch64.AppImage`, `_arm64.deb`) with the Python runtime and a CPU build of llama.cpp, built on Ubuntu 22.04 ARM runners; updater manifest entries per architecture.
- **Optional CUDA llama-server on Linux** (x86_64 and ARM64): Settings > Accelerators shows an Install button when `nvidia-smi` is present; it installs into `~/.chaosengine/bin/llama-cuda/` and is used only when the app sees a CUDA device, otherwise the CPU build stays.
- **Shared-memory GPUs** (DGX Spark GB10, GH200): the app reads system memory when `nvidia-smi` reports "Not Supported", so the GPU is detected and estimates use the shared pool; llama-server loads with `--no-mmap` there (`CHAOSENGINE_LLAMA_MMAP=1` keeps mmap).
- The GPU runtime install picks the PyTorch build that matches the CPU and driver (CUDA 13.0 first on ARM64 and on drivers 580 and newer, 12.8 on 570 and newer; on the Windows tip, the newest CUDA the driver supports); no CUDA 12 voice libraries on ARM64.
- `scripts/linux-gpu-check.sh` writes a local GPU report for testers; `scripts/check-platform-wheels.py` checks the ARM64 wheels.

**Windows**

- The CUDA llama-server, CUDA stable-diffusion.cpp, Nunchaku, vLLM in WSL2, TensorFold (own build), music, speech-to-text and voice add-ons, and lip sync above run on Windows with an NVIDIA GPU.
- Packaging: release staging guards the NSIS 1.9 GB archive limit; `build.sh` stages a clean `.venv-release` with `release-constraints.txt`; unpacked runtimes of earlier builds are removed, keeping any in use.

**Languages**

- The nine shipping translations cover every text of the pages, the steps of a film included, and use one word for one thing. Some sentences that come from the backend, such as model descriptions and a few error messages, still show in English. A Klingon (`tlh`) locale is registered as experimental and partly translated, outside the coverage gate, with Tauri menu and tray strings and a backend catalogue.

**Other**

- **ffmpeg notice**: `THIRD_PARTY_NOTICES.md` lists the GPL ffmpeg build from imageio-ffmpeg with a source offer, and gains a table of the licence of every catalogue model family whose weights you download yourself.
- Transformers 5.26.0 in the speech-to-text GPU add-on (from 5.24.1 by way of 5.25.1; every GPU row and the aligner gave the same transcripts, word times and peak memory on a 24 GB NVIDIA card). 5.25 needs huggingface-hub 2.4 or newer, so the add-on's own folder carries 2.5.0, and it turns Hub kernels on, so the ASR worker sets `USE_HUB_KERNELS=NO`.
- MediaPipe 1.3.0 in the sync-scoring add-on (from 1.2.3; a spoken and a sung take scored byte-identical).
- Licence notices (a `licenses/` folder with the binaries' MIT texts, and rows for CPython, FastAPI and others in `THIRD_PARTY_NOTICES.md`) ship inside the runtime.
- Other pins: imageio-ffmpeg 0.8.1 (bundled ffmpeg 7.1 to 9.0), stable-audio-3 `4007b6f` (documentation changes only) and TriAttention `ee5e2f8` (if you calibrated TriAttention stats for a Qwen3-family model, make them again).
- `scripts/check-upstreams.py` compares every pin with the newest release (D-78); Playwright 1.65.2 for the E2E suite (own lockfile).
- **Install GPU runtime again** in Settings > Diagnostics, for a runtime that lacks a package or has a broken one. It asks first and names the download and the folder; messages about a missing package name this button.
- `CHAOSENGINE_BEHIND_PROXY=1` for a backend behind a web server (reverse proxy), and a guide with an example for it: nobody gets the API key without having it, and every caller counts as one from another computer.
- **API:** embeddings as base64, `max_completion_tokens`, `tool_choice`, JSON mode, a usage chunk (`stream_options.include_usage`), the model's thinking in streams (`reasoning_content`) and a sign of life while the model is silent. With tools on llama.cpp the text arrives word by word.
- **Chat**: each chat keeps its own draft, also over a reload, and a message that was not taken goes back into its chat. Pictures and files can be pasted, and maths written in `\( \)` and `\[ \]` is drawn. Compare goes on while another page is open.
- **Chat**: pictures stay in the chat, also after a restart; a click shows them large, Retry sends them again, and the next questions still see the last ones.
- **Studio Projects**: Export shows the running film with its time left, Pause and Stop.

### Changed

- Recommendations: more memory no longer gives a lower-ranked model at the sizes computers are sold in, and where no ranked model runs, the newest one that can do the job is recommended (one you have installed still comes first).
- Memory check for pictures and clips: another build of the loaded model (a GGUF file, a LoRA, another bit depth) is checked as a new load, and a loaded picture model makes room before another engine loads its own.
- Loading a model no longer waits for the engine check: it goes by the last answer, which is renewed once the load is over (the first load after a start still waits). A cancel is heard at every point of a load.
- `POST /api/chat/generate` answers 503 with the reason, and keeps no message, when less than 1 GB of memory is free, as the streamed route already did. Both say so when attached pictures were left out, and count a document's text in the context.
- A Studio's Cancel stops only its own job. An agent's running or waiting job is left alone; an agent cancels its own with `cancel_job`.
- Hardware-specific rows follow the host: `cudaOnly` rows (Nunchaku, Wan 2.2 TI2V 5B) are hidden on Apple Silicon (MPS corrupts Wan 2.2 TI2V output); a PC shows only the voice models it can run.
- Dropped cache strategy ids (`chaosengine`, `rotorquant`) load and report as `turboquant` on every engine (FU-185).
- The model's own path decides its repo and engine (GGUF or MLX is read from the files, not from "gguf" in a name); a `canonicalRepo` or `modelRef` hint that disagrees is ignored.
- Benchmarks and Conversion report measured values only: the constant Quality 100 % is gone, task accuracy scores the answer letter the model rates highest (zero-shot MMLU on a 0.6B model went from 47 to 150 of 500), and runs scored differently show no delta.
- The Hugging Face token and remote provider keys are saved in `secrets.json` in `~/.chaosengine`, not in `settings.json`, so moving the data folder does not carry them along; keys in an existing settings file are moved on first start. Remote providers now survive a restart.
- The desktop shell reads `settings.json` where the backend writes it (`~/.chaosengine`, or the moved data folder), so a saved port, remote access, model cache folder and language apply at start; on Windows it had read `%APPDATA%`.
- API keys are masked on screen (dots and the last 4 characters) with a Reveal control; Copy still copies the real key.
- Studio estimates scale with size, frames and steps.
- A llama.cpp request that asks for a JSON schema and offers tools gets the schema and no tool, with a note: the new llama-server refuses the two together.
- The app's page is ready about twice as fast after a start: it begins with 1.1 MB of script instead of 4 MB, and each tab loads when it is first opened.
- File sizes are written one way in Settings, exports, projects and the model picker, in thousands like the Finder and the Hub (35 GB, not 32.6 GB), in the app's language. My Models still shows the older figure.
- Memory warnings and the errors of the image, video, settings and chat screens follow the app's language.
- Music and Audio > Models offers first what Music and Audio Studio recommends (ACE Music V1 Flash, whose licence is accepted before the download).
- Video > Upscale on a Mac installs its picture engine on the page itself.
- Texts name the screens, engines and models that exist, with each language's own menu names. Errors of installs, downloads, loading and conversion follow the app's language.
- Without the API key, `GET /api/health` tells other computers only the status and the version.
- An agent's film job whose shots all failed ends as failed, and a missing picture or clip model is refused before the start. A finished film's answer has the file's path.
- `chaosengine-cli load` finds a model that was copied into a model folder since the last scan; `serve` never ends the script or terminal that started it; repeated `--query` adds up; bad input ends with one sentence.
- Server shows first the address by which other computers reach this one.
- **API:** a request that cannot be done as asked is refused with the reason, where part of it was dropped before: a picture for a model that cannot see pictures, a picture given as a web address, an unknown role or `tool_choice`, tools together with a JSON schema on llama.cpp, JSON mode on TensorFold without its grammar support.
- **API:** model names are found whatever their case, `/v1/models` lists the loaded model once and without its folder, and an answer names the model that wrote it.
- **Settings > Storage**: Reset to default offers to move the models or asks first, and a folder that is listed already, a file or half a path is refused with the reason.
- **Error notices** stay until you dismiss them or the action works; they no longer vanish by themselves.
- **Links in replies** open in your browser, and pictures from the web load only after a click. The desktop window loads nothing but the app's own pages, so on macOS and Linux a web page inside an HTML preview no longer shows.
- **Launch settings** chosen in Select model are kept for the next model and after a restart, and a Max tokens value under 4,096 stays as set.
- **Documents in chat**: the model always gets the names of the attached files. A document that takes up to two thirds of the context goes along whole, and a longer one with its beginning and the passages that fit the question best.
- **Chat** says when a reply was cut at the token limit, and when documents, pictures or earlier messages did not all fit the context.
- **Updates**: a line above every page offers a new version (Download, Later, Skip this version), shows the percent and then asks before it restarts the app when something is running or text is typed. A check, download or install that fails says why, with Try again.
- Closing the window or quitting asks first while a reply, render or download is running; a second press closes.
- **Studio Projects, lip sync**: in a film where a shot has a sung vocal, Automatic takes a clip model that can lip-sync, for all of its clips. When none is ready, the film says so before any picture is made, with the model to get, or makes the clips without lip sync.
- **Studio Projects**: a picture or clip that failed says why in plain words, with a button that helps and the technical details folded away.
- **Voice**: an update of the voice add-on has its own row, size and button, and a failed install names the cause: no network, no room, or no version for this computer.
- **Image and Video Studio without a model** show one card with the next step: which model fits this computer, its size, whether it asks for its terms, and why a download failed, with Try again.
- **Gallery**: cards show the whole picture or poster frame, and Delete asks first.
- A reload of the page finds a running picture or clip again, with Cancel, and keeps the prompt, the model and the settings.
- A picture's expected time is shown only for the kind of computer it was measured on.
- **Voice**: recordings end by themselves (15 minutes, a voice sample at 30 seconds), and the seed of a spoken clip shows on it, with Use this seed.
- Error messages, busy lines, slash commands, Compare and the HTML challenge page follow the chosen language too.
- Clip editor: a new project no longer matches the colours of its clips. An older one in which nobody chose a colour setting is switched off once; films made in Studio Projects keep Medium.
- A film with nothing generated in it is exported without the AI tag, and the Export step says so. A clip made in the app from your own picture still counts as generated, and a cloned voice always sets the tag.
- Video Studio: Use settings also brings back the vocal, its start, Sung vocal and the takes, and names a file that is gone. FPS, sides and frames are limited and rounded when the field is left.
- Video Studio: a clip refused because too little memory is free offers Run anyway; while a clip runs, the page shows the step and the time left, or its place in the queue.
- **First start**: Start here offers a chat model on every computer where one fits, and Chat names the same one with a small one beside it for a quick try. Get opens Chat Models at that model's row and shows the percent, or why it failed with Try again. A double click counts once.
- Settings > About links to the guide, the release notes and the place to report a problem; the guide says how to remove the app and its files. Five chat models lost "24 GB card" in their names; the old names still work.
- The steps of a film speak the language of the app, no longer English on every page (the sentences the app's own guide writes).
- How a model fits, what the model advice, the recommended settings, the export check and a busy computer say, the line of a running job and the activity on the Dashboard follow the language of the app. The API keeps its English sentences and adds a key beside them.

### Removed

- **Enhance** (the button, the auto-enhance switch and the prompt enhancer). Video prompts are sent as typed.
- **Plugins** (backend package, routes, CLI commands, tab); old ids open the Dashboard. **Fine-Tuning** is hidden unless Settings > General > Appearance > Show experimental tabs is on (D-87).
- The **Logs** tab: Server > Activity replaces it and old ids redirect.
- **Mochi 1** from the Video Models catalogue: its repository (`genmo/mochi-1-preview`) is no longer on Hugging Face. A copy already downloaded still runs.
- The install of Wan clips through mlx-video, with the commands `wan-status` and `wan-inventory`: Wan on a Mac runs the way it did. Folders that an earlier version made, `~/.chaosengine/mlx-video-wan` and `~/.chaosengine/mlx-video-wan-raw`, are not used and can be deleted by hand.
- The five FLUX.1 GGUF rows that ran through diffusers. Pictures and films that name one open the full FLUX.1 model.

### Security

- The PDF reader is pypdf 7.4.2: a crafted PDF could use up the memory in the earlier version (GHSA-vxwm-8m4v-3m2w). The app refuses an older one.
- The WSL bridge runs bash with `--exec` (a command-injection fix); agent image, start-frame and audio inputs (lip sync and transcribe included) are held to upload handles and app outputs, so an agent cannot read another file on the machine; ffmpeg is given a protocol whitelist and zip members are checked by their stored name, refusing backslash paths and drive letters (security review 2026-11-20, FU-530 to FU-534).
- Privacy: images and videos made from an input image carried the full local path, including the account name, in their embedded settings. They now carry the file name only.
- Privacy: on an NVIDIA GPU the decoded copies of your voice sample stayed in the temp folder after a cloned voice had spoken. They are now deleted when the voice worker ends; what is left when the app is closed on Windows with a voice model loaded, or after a crash, is deleted at the next start of the app.
- Hugging Face library usage reporting is off by default (`HF_HUB_DISABLE_TELEMETRY=1`; set it to `0` to opt back in).
- llama-server and the TensorFold native server run with a per-start API key, and llama-server runs without its web UI.
- The Vite dev server origins (5173, 5174, 1420) are allowed only with `CHAOSENGINE_DEV=1`, so a packaged app no longer lets a local web server on those ports read `/api/auth/session`; the test client's `testserver` Host passes only under pytest, and `--host` drives the Host check.
- The legacy agent access file is deleted after its token moves to the profile folder, which may be outside a synced data folder.
- `audit-dependencies.py` passes with no high or critical advisory (run on 2026-11-30).

### Fixed

- Do the rest and the model search no longer stand still while the app checks its engines, for example just after Settings > Accelerators was opened.
- Every chat message waited about 3 seconds before generating: the launch settings saved by the backend lack the speculative-decoding fields, and a context above the model's maximum is clamped at load, so each send looked like a settings change, re-requested the model load and refreshed the whole workspace.
- Thinking High on Qwen3.8 failed with "name 'TranscriptLoopFilter' is not defined"; an effort level a model's template rejects is now mapped to the nearest one it accepts.
- **Windows**: llama-server and the other workers end when the backend is force-killed (Job Object); the first model load no longer hangs 300 s in the music and lip-sync workers; a crashed worker restarts where `poll()` stays `None`; diffusers pipelines load without the memory map (Wan 2.2 TI2V 5B had run the system out of commit); unload returns host RAM (mimalloc); image and video pipelines load, run and unload on one thread; the speech add-on installs again (a new `kaldifst` had no Windows wheel); a GPU runtime install no longer leaves half-replaced overlay copies, so the packaged backend starts; GPU metrics no longer block the backend; Hugging Face models no longer count twice in sizes.
- **Memory and GPU**: the memory gate credits the resident pipeline on same-model reuse; the CUDA allocator's cache is handed back after an image or video run; a failed video load no longer holds 19 GB of GPU and 21 GB of RAM; LTX-2.5 loads without its processor (every clip had failed in the installed app).
- **Chat**: a chat whose model cannot load answers with the reason instead of "Internal Server Error"; `thinkingMode` reaches the llama.cpp engine; tool calls stream and return from `/v1/chat/completions`; the 60 s prefill watchdog no longer cancels a tool turn; non-streaming replies wait for the longest reply the request allows; Enter no longer starts a second turn while one runs; a studio turn runs on after a window reload.
- **OpenAI-compatible API**: `/v1/chat/completions` no longer drops a trailing tool result, which made the model repeat the tool call.
- Speculative decoding for a GGUF opened by its folder now goes by the file and not by its name, split files included: a model with built-in draft heads uses them (Qwen3.8-27B wrote about 1.8 times as fast in our check). A GGUF that does not start with its drafter or draft heads now starts without them.
- **GPU runtime update on Windows and Linux**: `accelerate` and `bitsandbytes` are installed without their dependencies, so they no longer replace the CUDA build of PyTorch with the CPU one (the repair then fetched 2 GB again). A package whose file is held by another program for a moment is tried a second time.
- **GPU runtime update on Windows**: packages whose `.pyd` or `.dll` the backend has loaded are moved to `stale-core` before pip runs, and put back if the install does not bring them again. pip deleted half of a loaded numpy and stopped there, so soundfile, soxr and scipy never arrived and lip sync failed (found with the installed app over an older runtime).
- **vLLM in WSL**: the Thinking switch, the sampling settings (top-p, top-k, min-p, seed, penalties) and a reply schema now reach the server, as they already did on Linux. With Thinking off a model still thought, and a short reply came back empty.
- **Windows**: a video upscale whose name and folder are long together stays within the 260 characters Windows allows, and a film's caption file is there when the export reads as done.
- **llama.cpp install**: installing llama-server from the app now turns speculative decoding on where the new binary supports it, without a restart. The install hint matches your system (no Homebrew advice on Windows or Linux).
- **Do the rest for me** stops with the reason when its writer model will not load.
- **Do the rest on an NVIDIA card**: the pictures, clips, spoken lines, sounds and music the app starts itself no longer run while the writing model fills the card. When both do not fit, the model leaves the card once, stays out for all of them, and is loaded again once, also after Stop or a failure.
- **LTX clips on a Mac**: Generate no longer refuses a clip whose model runs on an MLX engine of its own when the GPU runtime lacks a package, and **Install GPU runtime** on a Mac now brings torchvision, which the other clip models and the video upscaler need.
- **Clip memory on a Mac**: a clip that starts from a picture needs far more than one made from words (LTX-2.5, 5 seconds: 26 GB at 720p and 45 GB at 1080p, where the app expected 19 and 22). The fit words, the plan card and the check before a render use the measured figures.
- **LTX-2.5 on NVIDIA**: start and end pictures are compressed at the level the model was trained on, so a clip no longer begins softer than its picture.
- **LTX on NVIDIA**: the distilled models ran four times per step for guidance they were not made for; they now run once, and LTX-2.5 gets the start token its text encoder expects. Not yet timed or compared on a card.
- **Downloads**: a model file over 50 GB is refused before the download starts, not at the end, and gpt-oss 120B comes from a repository that splits it. Muse Glimmer 1.5 comes without its draft model (1.9 GB), which made replies slower.
- **Galleries and Cancel**: deleting one of several pictures or clips with the same id takes that one; with one outputs folder for both, the clip's file goes too. A batch cancelled on the MLX engine keeps the pictures that were finished.
- **After a crash or a forced quit** the app's LTX, mflux and music workers are ended at the next start; a clip could go on rendering with nothing to receive it.
- A new chat keeps the model picked for it while that model is still loading; it could get another one from the library, which then replaced the loaded one (B1459).
- **Model loading on Apple Silicon** no longer hangs when the MLX worker prints a lot (B1458), never downloads a model from a chat message (it says what is missing instead), and Stop ends a load that a message started (B1461). Iris-3B, Ideogram, MiniMax-H3, the upscalers, Orpheus and VoxCPM2 are no longer listed as chat models (B1460).
- **Model loading** no longer waits for another check of the engines (2 to 30 seconds, more on a busy computer) when the last one is more than five minutes old or Settings is running one. An old answer is renewed after the load, and "MLX does not work" is checked again before it refuses a model (B1634).
- **MLX chat models start faster** on a Mac where PyTorch is installed: the engine check and the model's process no longer load PyTorch and scikit-learn, which a text model does not use, and a damaged PyTorch no longer keeps MLX chat models from loading.
- **A chat model never runs program code from its own folder**: one that loads only with such code is refused in plain words. Before, an MLX text model of that kind loaded for ever, and a model that reads pictures ran the code without asking (B1650, D0314).
- **Cloned voices in films follow the same lock as everywhere else** (B1649, D0311): agents use them with one tick box, *Allow voice cloning* under Settings > Integrations > Agent access. Without it, an agent or a program on another computer can neither give a film a cloned voice nor have its lines spoken in one.
- The command for clients that start local programs includes what the Python inside the Linux app needs to start.
- MiniCPM5 MoE and Flint answer on MLX (they loaded, and every message failed). A model that reads pictures says so in the chat when it was loaded for text only. The backend no longer loads PyTorch to look up an MLX model type: more than 300 MB and 4 seconds less.
- **A chat no longer gets stuck when it outgrows the model's context**: a message that was too long is not sent again with the next one, long chats in any language or full of numbers keep answering (Compare and Delve too), a long chat keeps more of its history when the reply limit is above half of the context, and replies of GGUF models show their prompt and reply tokens (B1643).
- Gemma 4 rows show the right release dates (April 2026; June 2026 for the 12B and the QAT GGUFs).
- **Library and routing**: the text model library follows a moved Hugging Face cache, and a repo downloaded only for its drafter is no longer listed as a runnable model; a local model no longer takes another catalogue row's repo (a small Qwen was refused as "runs only on TensorFold"); automatic and agent picks skip stable-diffusion.cpp rows when no `sd` binary is installed (FU-610 to FU-613).
- **Storyboard**: a shot lasts the seconds asked for (clips round up to the model's frame rule and the timeline cuts the take); lyric lines no longer overlap; renders work with ffmpeg 9; a bundle of a project with a non-ASCII name can be fetched; work a crash left queued or running is reset at start; touch targets are 44 px on a touch screen.
- **Cloned voices on an NVIDIA GPU**: Chatterbox speaks with its built-in voice again after a cloned sentence, also after one that failed; it had kept the cloned voice.
- **Voice runtime on a Mac**: a runtime installed or updated since 17 December came with PyTorch 2.16, which the English quick voices and cloned voices cannot use. Installs now keep to a version that works and check it, and a runtime that has it asks for the update in Voice setup.
- **Voice**: VoxCPM2 on Linux works without a C compiler (slower, and it says what to install); Korean, Hindi, Arabic, Urdu and Hebrew replies are spoken sentence by sentence while they arrive; Korean transcripts keep their spaces; long VoxCPM2 texts on a Mac no longer take more memory with every sentence.
- **Voice**: stopping the voice worker no longer leaves Orpheus's llama-server running; cloned voices work on the CUDA lane (m4a samples, NumPy 2); the Windows GPU view of Voice offers only rows that run here.
- **Settings**: the chosen language and clock format now persist (the language pick never reached `settings.json`); the language banner no longer takes the sidebar's place on a non-English system.
- Accessibility and layout: model dialogs trap focus and close on Escape; monochrome SVG icons replace the last emoji glyphs; panels no longer clip at the smallest window or at phone width.
- **Windows start-up**: orphaned backends and llama-server processes are found again (the launch sweep used `wmic`, which Windows 11 no longer has); the embedded runtime is unpacked into a temporary folder and renamed, so an interrupted first launch is redone; the macOS release build installs dflash-mlx and TurboQuant, which it had shipped without.
- Closing a second app window no longer shuts down the first one's backend.
- **llama.cpp**: streaming chat waits up to 30 minutes for a byte and a timeout reads as a plain error; a cancelled load stops the f16 retry chain and never ends up loaded; `--fit` is used only when the binary's `--help` lists it, and the f16 retry keeps Fit in memory.
- The OpenAI-compatible API takes `current-model` (what the Settings snippets write when nothing is loaded) as the loaded model, not as a 404.
- Video status polls survive a failed request and stop after five in a row; the lip-sync score install says why it could not start.
- Galleries show saved images and clips as soon as they load, not after the model catalogue (they had said "nothing yet" for seconds on a cold start); a plain model-folder toggle no longer rescans the library (it took 20 s over a slow drive).
- Music and Sounds panels scroll, so a long list of tracks no longer runs off the bottom; Escape closes the Server test-commands dialog.
- A process psutil cannot read (macOS) no longer breaks the snapshot and app start; the Diagnostics snapshot takes 4 s instead of 61 s.
- **Thinking on Apple Silicon**: models that run through mlx-vlm (Qwen 4, Gemma 4, LFM3-VL) obey the Thinking setting, and their reasoning is no longer shown as the answer.
- **ACE Music** on a slower Mac finishes its song: a song of 3 to 4 minutes was stopped after about five minutes, also while it made progress. The time shown says that it comes from an M5 Max.
- **Stable Audio 3** is asked for whole seconds, as it was trained, and the clip is cut to the length you set: lengths such as 1.5 s were reported to come out as loud noise.
- **Qwen3.5 on Apple Silicon**: a next question no longer makes the model read the whole chat again, only what is new. The first question after a tool call still reads it all.
- **vLLM** opens a model that is in a Hugging Face folder on another drive from there. It was given only the model's name and downloaded the whole model again.
- llama.cpp: a small model is ready up to a second sooner.
- **Small things on several screens**: the restart button for a new model folder is still there after leaving Settings; a voice install says when it waits for a transcript to finish; a film's music and effects models are read again after a read that failed, in place of being taken as not installed; upscaled films wait for Play when the system asks for less movement; galleries show a CFG figure only for pictures and clips made with one; the DFlash texts say that the reply is the same at temperature 0 only.
- Image and Video Studio ask before a restart that would stop running work, also after an install, and offer no engine for a model larger than all of the computer's memory.
- **Studio Projects open faster**: the list of films reads only the films that changed.
- **Studio Projects say what stops them**: a time that did not come is asked for again, Make on Style and Cast is off while no picture model can run, with the reason, and Clips and Overview name the same clip size.
- After an install of the GPU runtime and a restart, Video Studio no longer refuses every clip until the window is reloaded.
- **Security:** a web server in front of the app could hand out the API key to strangers, because its requests come from this computer. The app now refuses the key to any request that a web server passed on. A web server that adds no header of its own needs the setting above.
- The connection for local agents no longer breaks when an agent asks for progress, and a long wait no longer holds up a ping or a cancel.
- **API:** two programs that ask for different models at once no longer cancel each other's load, and a request during a load waits for it. System and developer messages all reach the model, and each picture stays with its own message.
- **API:** an answer ends when its client has gone, and stopping the server no longer waits for long answers. In Chat, Stop during a tool step on llama.cpp works at once.
- **Storage**: after the model folder was moved, Delete, Disk usage and the model lists look in the new folder, and the app's own files are never offered as models to delete. A model folder that is missing (a drive that is not connected) is named in Storage and above the Models pages.
- **Storage**: when the chosen data folder is gone or empty, the app opens the default one with a notice, and the desktop window reads the same settings as the backend.
- Damaged, empty and half copied weight files show as broken, not as installed models.
- An unexpected error or a full disk is told in a sentence in your language, also in Chat, Compare and HTML challenges, where the page showed "Failed to fetch" or raw JSON.
- **Conversion**: a running conversion is shown again after a reload, with Cancel and its result. **Copy diagnostics** leaves out your account name in more spellings.
- **Chat**: when chats cannot be saved (a full disk), a notice stands on every page until a save works again, and the app tries again by itself.
- **Chat**: damaged pictures are refused before they are sent, a chat opens at its end with the keyboard in the message box, and a saved file is announced with its name and place.
- **Documents in chat**: "Summarise the attached document" sent the model nothing of the document. A scan or an empty file is now refused with the reason when it is attached.
- The app no longer restarts for an update in the middle of work, and a start that failed has Try again, Copy details and Show log file.
- **Studio Projects**: a click on a shot during a run is no longer lost, the time for sung clips counts every take, and Do the rest stops when the shots move away from the film's length.
- **Voice**: Cancel ends the speech or transcript it belongs to and no other, one seed holds for a whole text, and a finished transcript or cloned speech that the Library could not take is kept and can be saved again.
- **Video**: finished clips and lip-sync takes are kept when a later one fails or the folder takes no file, and a clip that cannot work here (an NVIDIA-only model without the card) is refused before anything is loaded, with the reason.
- **Upscale**: an upscaled film never takes another one's place, finished ones are still listed after a restart, and Resume goes on when the file is back.
- Pictures: a batch that fails half-way keeps the finished ones and says what went wrong; a full disk no longer loses a picture; Cancel stops only your own run; a run without enough memory says so in plain words; a damaged reference picture is refused before the run, and one that lies on its side is used upright.
- **Studio Projects**: title cards and burnt-in captions are drawn in a font that has their letters, Arabic and Hebrew the right way round, and Export names letters that no installed font has.
- **Studio Projects**: a film with a still in the cut exports for an editor, files keep names in every script, New project and Overview say the same about each size, own files that cannot be read are named while the rest go in, and a cut paste says so.
- **Studio Projects**: a key press never lands on another button after the one with the focus went away.
- **Voice**: nothing spoken or typed is lost. Leaving a page ends the microphone and keeps the recording; a dictation or transcript that failed is kept with Try again; the Transcribe queue, a Speak run and the form of a new voice go on while another page is open; changes to a transcript that could not be saved are tried again.
- **Chat**: a dictation is sent by itself only into the chat it was spoken in.
- **Music and sounds**: a finished track that the Library could not take (a full disk, a locked folder) is kept and can be saved again; Cancel stops only your own track, and after a reload the page shows it again, with the form as you left it.
- **Music and sounds**: the page names a model only when it runs on this computer, long lyrics are not cut without a word, and Delete selected takes only the tracks that are shown.
- **Chat**: the list of loaded models to send the next message through is no longer cut off in the model details.
- A failed export names the shot by its place and title, with the technical text folded away.
- Clip editor: Starts at and Ends at can no longer cross.
- Server page: the key card says when no key is needed, a warning shows before network access without the key is saved, the port field keeps what is typed, and Copy gives the name a program has to send. Agent access says when other computers can reach the server.
- Video Studio: a start picture shows as a small picture, and a line with a button says when its shape is clearly not the clip's. A vocal that would start past its end is refused before the run.
- Video Studio: a failed clip shows a plain sentence first, with the engine's text behind Technical details; on a graphics card the estimate says graphics memory.
- **Downloads**: every model download checks the free space first, waits out a lost connection and goes on where it was, and ends with the app. A refused download is no longer called complete, and one that cannot write to its folder says so. The sizes of the full precision chat models were half of what is fetched.
- **Cancel download** takes only what that download fetched. A model that was complete before stays, and its older version opens again; so does one that was finished in that moment. The app asks before it deletes more than 1 GB of an unfinished download, and deleting a broken copy never touches a complete one in another model folder.
- English words that show for want of a translation have the right number in every language ("1 shot", not "1 shots").
- A model whose first download was given up for a newer version is no longer called broken once the newer version is complete, and **Cancel download** no longer deletes it.
- A film's brief in Russian ("10 шотов по 5 секунд") or Korean ("20초짜리 컷") that gives the length of a shot is no longer read as the length of the film.
- Splash started about 1 time in 64 with a key it took for an option; the model then ran on llama.cpp instead. The same for TensorFold builds that take the key on the command line.
- **Picture and clip downloads fetch only the files that the app opens**: SDXL is 14 GB instead of 62, SD 3.5 Medium 16 GB and SD 3.5 Large Turbo 28 GB. Chat models leave out the second copy of the weights that some repositories hold for another program. Models that are already downloaded stay as they are.
- **The size beside a download is the size of the download**: every picture and clip model shows everything that is fetched, on the Models pages, in Start here, in the Studios, for the free space and on the progress bar (LTX-Video said 2 GB and fetched 28). The sizes of nine chat models and four dictation models are corrected.
- NVIDIA Nemotron 3 Nano 30B FP8 is fetched with its last part, and a complete copy of MiniMax M2.7 is no longer called broken.
- A model whose author changed its files while the app was open downloads without a restart of the app.
- Studio Projects: a long description of a character is cut between two words in the words for the picture model, no longer inside one ("along his lef").
- Sidebar: the dot that says Do the rest is waiting for you sits on the Studio Projects icon. In a small window it fell onto a line of its own.

### Known limits

- The NVIDIA features were tried on one 24 GB card, under Windows 11 and Ubuntu; work since the last full run has tests, and was run on real hardware only where this entry gives a result. RTX 50-series, cards below 24 GB and AMD or Intel GPUs have not been run. Linux ARM64 is experimental: it was tested in a virtual machine without a GPU, never on a DGX Spark.
- The macOS rows of the cross-platform tracker were not re-run on the merged tree (MLX, mflux, ltx-2-mlx, Music on MLX, the packaged DMG, notarisation, the microphone). Lip sync on the Mac (`ltx-2-mlx a2v`) has never run; Stable Audio 3 does not run on the Mac yet (FU-600). The upscaler and the new llama.cpp, TensorFold and stable-diffusion.cpp pins have not been run on a Mac.
- MLX features on a Mac were not checked on macOS versions older than 26, and may not start there: the app carries the MLX library built for macOS 26. GGUF chat models do not use it.
- Lip sync is a preview: sync scores are better than chance but no person has judged them, and sung shots often have no usable take.
- Voices and music were checked by measurement and read-back, not by listening. The new features were run from the development tree, not the installed app.
- Upscaler: on Linux only the quality tier has been run, under WSL2 on the same card (about 4.2 frames a second to 1280 x 1024 and 2.3 to 1080p); no native Linux run. The quality tier has not been run on a card below 24 GB (its size limits come from peak memory on that card). The fast tier's memory figures are estimates.
- Characters across shots on NVIDIA: checked by eye on one character and three shots on a 24 GB NVIDIA card (FLUX 3 Klein held the face, hair and clothes; small details drift and can be hidden by the camera angle). Not measured beyond that.
- The new stable-diffusion.cpp pin was compared on still images only; no video was run on it.
- TensorFold on Windows needs a binary you build or host yourself. On Linux, loading a vision model fails on a machine without the CUDA 13 cuBLAS library (FU-631). The 1.3.10 Metal family list was read from source; upstream has an open report of drafts corrupting Nemotron 3.5 Lightning output on Metal (FU-632).
- The new rows (Qwen 4, gpt-oss, Nemotron 3.5 Bolt) were run on the 24 GB NVIDIA card only where listed above; no Mac build was run. The memory estimates were checked against llama.cpp on that one card.
- MiniMax H3 video and the MiniMax-H3-Image row stay hidden until you confirm their licence under **Models with territory limits** on Images > Models or Video > Models: they may not be used in every country.

## v0.9.9 - 2026-10

Full notes in [RELEASE_NOTES_v0.9.9.md](RELEASE_NOTES_v0.9.9.md).

### Added

- **Voice I/O** (FU-117): a voice pack in its own environment (MLX Whisper, Parakeet and Kokoro on Apple Silicon; faster-whisper and kokoro-onnx on Windows and Linux), dictation and read-aloud in Chat, voice calls with turn detection and barge-in, Voice Studio (transcription queue, speaker labels, translation, transcript editor, Speak) and Voice Library, which replaces Gallery.
- **LTX-2.5** (`dgrauet/ltx-2.5-mlx-q4`, gated) on the ltx-2-mlx engine and the new LTX default: 128 s against 155 s for LTX-2.3 on the same 4 s clip with sound, 17 GB (FU-128). Sound is badged in the gallery and result window (FU-130).
- **LFM3-1.7B** (Liquid AI) on MLX through a vendored `lfm3` architecture, official MLX 4-bit and 8-bit rows (FU-118).
- Unload / Cancel load button in the chat header.
- **Nemotron 3.5 Bolt E4B** (NVIDIA) and **Granite Switch 4.1** (IBM) catalog families on llama.cpp. Bolt's DFlash drafter is published in a repo of its own, so a model can now be paired with a drafter by repo id (`PINNED_DRAFTERS`) and a download fetches companion files from other repos (`backend_service/helpers/companions.py`): 62 to 160 tok/s on an M4 Max with the drafter (FU-123).
- **Nemotron 3.5 ASR** speech-to-text backend (mlx-audio, Apple Silicon): 40 languages with automatic detection.
- **LTX-2.3 distilled q4** on its own MLX engine (ltx-2-mlx, isolated venv, installed from the Video Studio): 4 s at 768x512 with stereo sound in about 155 s on an M4 Max; the Wan 2.2 TI2V 5B rows are removed (FU-128).
- Request guards: settings a model or engine cannot use are corrected with a note instead of failing or blanking the reply, for chat, image, video and speech recognition (FU-127).
- **Iris-3B Turbo** image variant through mflux 0.24; image variants can pin `downloadFiles` and list `downloadCompanions` for repos that hold several models.
- **LFM3-1.7B GGUF** (official Q4_K_M) on llama.cpp, pinned at b11981 (b11938 added the `lfm3` architecture); the language catalogs cover the whole frontend in all 10 locales (FU-119).
- `scripts/audit-dependencies.py`: checks every pinned Python package, Rust crate and npm package against osv.dev for known vulnerabilities and lists what is behind the newest release. `pre-build-check` and the release workflow run it; a high or critical advisory blocks, and an accepted one needs a reason and an expiry date in `scripts/dependency-audit-ignore.json` (FU-120).

### Security

- Python pins (`release-constraints.txt`): certifi 2026.10.19, pypdf 6.21.4 (the PDF reader also refuses anything older), Pillow 13.0.0, python-multipart 0.0.31, aiohttp 3.14.4, yarl 1.25.1, urllib3 2.8.0, anyio 4.14.2, idna 3.15, msgpack 1.2.3, fsspec 2026.6.0, multidict 6.9.1, filelock 4.2.1, datasets 5.0.1, accelerate 1.15.0; docs tools mkdocs-material 9.7.7 and pymdown-extensions 11.0.2.
- Rust: tokio, rustls, rustls-webpki, webpki-root-certs (the certificate fix), plist and quick-xml, serde_with, anyhow and others, within their compatible ranges. Tauri 2.12 with the updater plugin 2.14, which brings `zip` 9 and closes the three `zip` advisories (the Windows update unpacker). The audit now passes with no accepted advisories (FU-121).
- Frontend: react-syntax-highlighter 16 (removes a PrismJS DOM-clobbering issue), vite 7.3.7, vitest 4.1.12, postcss, nanoid, browserslist and source-map-js. `npm audit` is down to four low-severity KaTeX findings.

### Fixed

- Memory gate: a measured peak footprint is no longer charged 10 % headroom a second time (Qwen-Image-2.1 was refused on a 64 GB Mac below 55 GB free); on a CUDA host the size term is judged against free GPU memory instead of system RAM.
- A width and height over a model's limit keep their aspect ratio; the LTX-2 memory estimate grows with size and frames; the LTX-2 size guard rounds to 64 like the engine.
- Models pages fit the window (narrow template below 1440 px), deleting a model drops its finished download record, tracked-only rows that have files keep delete and pause, best-fit picks prefer rows that run as downloaded and the faster build.

- Hardware-specific options (CUDA boosters, FP8 / NF4, MLX rows) show only on hosts that can run them (FU-124); Iris-3B Turbo renders at 768 px or more (FU-124).
- Tools never ran on GGUF models: llama.cpp returns tool calls as structured data and the engine ignored them, so the answer was empty.
- `release-constraints.txt` pinned pypdf 6.10.2 and the other vulnerable versions, so release builds shipped them.

- Typing in the Discover search blanked the page: LFM2.5, Muse Glimmer and LFM3 had no `readme` lines.
- Tool calls written as `<function=...><parameter=...>` (LFM3, Qwen3-Coder) showed as text and never ran.
- MLX: reasoning that ends in an unopened `</think>` after a tool result showed in the answer.
- MLX: the tokenizer of a vendored architecture could ask on stdin whether to run checkpoint code.
- A crashed voice worker on Windows was reported as "did not answer within 300 s".
- Chat no longer re-requests the model load before every message.
- A reasoning effort the chat template rejects is mapped to the nearest one it accepts.
- MLX DFlash fell back to plain decoding on every reply (dflash-mlx 0.1.5 made `runtime_context` required); linear DFlash now verifies 8 tokens per step (16 lost to plain decoding on prose); DDTree verifies tree nodes at their own positions and is back for attention-only models (FU-112, FU-134).
- DFlash on hybrid Qwen3.5 / 3.6 / Next targets produced garbage with mlx-lm 0.32 (the pinned dflash-mlx read the output head from the wrong object); `backend_service/dflash_compat.py` corrects it and a self-check compares the draft runtime with the model at load (FU-135). The stop token a speculative reply keeps is no longer shown.
- LTX clips carry a `hasAudio` flag read from the mp4; gallery and result window show a Sound badge and the result window plays the clip with sound (FU-130).
- A JSON schema that leaves a llama.cpp reasoning model with no text is retried as plain JSON; a conversation larger than the context answers 400 with both sizes; a Turbo or distilled model asked for many more steps than it is tuned for says what that costs (FU-127).
- The mflux installer moves the old venv aside and restores it when the new install fails to verify (FU-123).
- A fine-grained Hugging Face token without gated-repo access gets a specific message; the import-models panel no longer names other apps (FU-119).
- Wan 2.1 and 2.2 A14B default guidance follow the Wan-AI model cards, and the Wan burn check in the E2E suite reads the last frame of a 17-frame clip (FU-122).
- One **Models** page per area replaces Discover and My Models for Chat, Images and Video, built on shared components in `src/components/models/`; old tab ids redirect with a preset, persisted sidebar ids migrate, image and video model deletes confirm, paused rows show Resume (FU-129).
- **Fit** rating and best-fit pick on every chat, image and video row (`helpers/fit.py`, `helpers/hardware_class.py`); **recommended settings** panel in the Image and Video Studios (`helpers/recommendations.py`); **per-model size limits** replace the 2048 px cap with a pixel-aware memory gate (`catalog/size_limits.py`, `helpers/memory_gate.py`), hard ceiling 8192 (FU-133).
- Preloading an mflux or stable-diffusion.cpp model is a no-op instead of a 500; distilled video rows start the Studio at their own steps and guidance; the video safety estimate no longer applies the diffusers attention heuristic to ltx-2-mlx; the startup timer no longer re-renders the app every second.

## v0.9.8 - 2026-10

First release since v0.9.4; versions 0.9.5 to 0.9.7 were internal. Full notes in [RELEASE_NOTES_v0.9.8.md](RELEASE_NOTES_v0.9.8.md). This file has no entries for v0.9.3 and v0.9.4; their notes are on the GitHub releases page.

### Added

- **Voice I/O** backend (in progress, screens hidden): speech-to-text and text-to-speech with per-platform STT sources and Parakeet on Apple Silicon.
- **TensorFold** exact speculative-decoding lane (Apple Silicon) with optional vision and structured-output extras.
- **llama.cpp speculative lanes**: DFlash 2, EAGLE-3, ngram-mod, chosen from the drafter files beside a GGUF.
- **mflux** image engine (Apple Silicon, isolated environment): Qwen-Image-2.1, FLUX.2 klein, FLUX.1.
- **stable-diffusion.cpp** variants for Qwen-Image-2.1 and FLUX.1 with companion files and live progress.
- **Kolibri 1** (Aleph Alpha, 78B MoE, German and English) on MLX via a vendored architecture; reasoning effort follows the Thinking control.
- New catalog families: Kimi K2.6, Llama 4 Scout, MiniMax M3, Mistral Large 3, Ornith 1, Qwen 3.8, Bonsai, Nemotron 3.5 Lightning, MiniCPM 5.
- `scripts/audit-catalog-repos.py` checks every Hub repo and pinned file in the catalogs.
- Disk usage rows expand into their contents and each has a Delete button behind a confirmation; the shared Hugging Face `blobs` store is protected (FU-109).
- Settings splits Diagnostics into Diagnostics, Accelerators and Disk usage tabs, so the Boost Pack and the disk scan no longer fall off screen when the snapshot refreshes.
- New models: LFM2.5 24B-A2B (MLX 4/8-bit and GGUF), Muse Glimmer 30B GGUF (vision, DFlash 2 sidecar), Kolibri 1 GGUF Q3_K_M, Qwen3.8 Flash Next GGUF, Qwen3.6 35B-A3B MTP through TensorFold, Qwen-Image-2.1 Turbo and FLUX 3 Image Klein through mflux.
- Image input for MLX vision models loaded through mlx-vlm (Gemma 4 on Apple Silicon).
- Memory and speed estimates rebuilt for chat, image and video: real KV-cache layout per architecture, memory pressure from available memory, decode speed from this machine's history or its memory bandwidth, an advisory check before a chat model loads, and engine-aware image and video estimates (FU-110).
- Dashboard process list: Stop per leftover model process and a Stop idle button; unloading cancels a load in flight and a newer load replaces the one running.
- Disk usage breaks the shared Hugging Face blob store down by repo, and a cached repo can be deleted there through the cache API.
- `release-constraints.txt` pins every package in release builds to the tested versions.

### Fixed

- Chat > My Models listed 3D tool parts, encoders, voice models and bare weight files as chat models; discovery now marks them `other` and the Chat filter hides them (FU-108).
- Release bundles shipped without `llama-server` because upstream's "latest" llama.cpp release no longer carries binaries; the build now fetches a pinned tag (FU-107).
- MLX DFlash never ran: since dflash-mlx 0.1.5 every reply fell back to standard decoding while the note said DFlash was active. Qwen3-4B now decodes at 113-138 tok/s against 53 (FU-112).
- Thinking Off was ignored by Qwen3-family models on MLX, and by the DFlash and DDTree paths for every model (FU-112).
- GGUF replies from models that reason with reasoning off came back empty; catalog launches skipped the pinned quant and drafter sidecars; GGUF speculative runs were recorded as plain decoding (FU-114).
- An abandoned MLX reply was read as the answer to the next request ("invalid result payload") (FU-114).
- LFM2.5's reasoning leaked into the answer on MLX; a cancelled quant, a scan taken mid-download or an org name ending in "models" stopped a downloaded model from loading (FU-114).
- Text-to-speech reported ready when mlx-audio arrived without its misaki front-end, and produced no audio; a long espeak data path could exit the backend.
- Linux AppImage backend killed right after startup; loading screen never showed the error (FU-100).
- ModelScope-named and symlinked model folders were not listed (FU-101).
- Wan video rendered burnt on Apple Silicon: UniPC diverges on MPS, now flow-match Euler (FU-102).
- 13 catalog rows pointed at Hub repos or files that do not exist; LoRA variants never downloaded their LoRA (FU-099).
- GGUF rows downloaded every quant in the repo and loaded the largest (FU-087).
- Release bundle shipped no `dflash` package (FU-085) and no Setup installer scripts (FU-104).
- Setup installs of MLX-stack packages polluted the extras overlay (FU-098).
- MTPLX reasoning deltas were dropped (FU-079); hybrid-model chat history was re-read every turn (FU-090).
- Cached snapshots with deliberately skipped files opened as the placeholder image engine (FU-097).
- Tool results were dropped on MLX so models repeated the same call; non-streaming chat with tools answered 500 (FU-105).
- Release tag could differ from the app version, so installs were offered the release they already had (FU-106); the release workflow now fails early on a mismatch.
- Image models larger than free memory are refused before loading; the memory check counts macOS-reclaimable memory.

### Changed

- MLX stack for releases: mlx 0.32.4, mlx-lm 0.32.2, transformers 5.20.2; Setup installs resolve mlx-vlm 0.7.10 and diffusers 0.41.0 (FU-113); checkpoints whose architecture only mlx-vlm ships (Flint, Qwen3.8 Flash Next, GLM-5.3 Flash, DeepSeek-V4, Bonsai) load through it.
- llama.cpp b11810 (adds Kolibri 1 and Flint), Flint catalog rows (GGUF), TensorFold 0.6.6, mflux 0.23.0.
- MLX DDTree is no longer offered: its tree verification was never finished. A tree budget runs linear DFlash (FU-112).
- TurboQuant is presented as a memory saver; its speed estimate uses measured M4 Max ratios (FU-095).
- Removed the DeepSeek-V4 8-bit, BF16 and Pro MLX rows, which no shipped runtime could load; the 4-bit row runs through TensorFold.
- In-range frontend dependency bumps (Tauri JS packages kept in step with the Rust side, vite, vitest, katex).
- Bundled llama.cpp build script pins tag b11277; vLLM floor raised to 0.28; diffusers floor 0.40; `turboquant-mlx-full` floor 0.11.
- CUDA DFlash uses vLLM's built-in method; the PyPI `dflash` package is no longer installed (FU-091).

### Upgrade notes

- No breaking changes; settings, sessions and APIs carry forward.
- Not bundled in release builds (as before): `sd` (stable-diffusion.cpp) and `llama-server-turbo`.
- v0.9.4 was built as 0.9.3, so current installs kept being offered it. The release workflow now fails before building when the tag and the app version differ (FU-106).

## v0.9.2 - 2026-05-16

### Added

- **`chaosengine-cli` — full-surface CLI for headless automation.** 95 typed shortcuts covering chat, prompt, compare, html-challenge, image, video, benchmarks, setup, diagnostics, and server control, plus a generic dispatcher for 100% backend route coverage. Bundled with every install; works without the desktop GUI. `chaosengine-cli serve` boots the backend from any shell.
- **MTPLX native MTP speculative decoding (Apple Silicon).** One-click install from the Setup tab into an isolated `~/.chaosengine/mtplx-venv/` (~500 MB). Supports Qwen3.5 / Qwen3.6, DeepSeek V3 / R1, Qwen3-Coder-Next, and the Youssofal MTPLX-Optimized variants. Default draft depth `3`.
- **GGUF MTP speculative decoding** via llama.cpp PR #22673 — `--spec-type draft-mtp --spec-draft-n-max N` wired into the llama.cpp engine. New catalog entries `ggml-org/Qwen3.6-27B-MTP-GGUF` and `ggml-org/Qwen3.6-35B-A3B-MTP-GGUF`. Requires `llama-server` built from master ≥ 2026-05-16; older binaries fall back to standard decode with a clear note.
- **Phased E2E test suite** (`scripts/e2e_test_suite.py`) — 8 phases, 32+ checks, ~2–3 min full sweep on warm cache. Drives the CLI through every major surface. Required before releases.
- **MkDocs Material documentation site** auto-deployed to `chaosengineai.com/docs/` — ~42 pages covering install, CLI reference, feature deep-dives, troubleshooting, architecture, and contributing.

### Fixed

- TurboQuant cache crash on hybrid-attention MoE models (Qwen3.5 / Qwen3.6 A3B) when generating after load — ArraysCache slots now preserved for hybrid-attn layers.
- My Models library: stale entries whose backing directory was deleted on disk are now pruned automatically; explicit `--path` is trusted over a broken-library-entry for the same ref.
- GGUF vision: mmproj resolver scoped to the model's own directory — fixes `llama-server` startup crash on text-only Gemma-4 and other mismatched-model loads.
- CLI `prompt` and `bench` subcommands now report live tokens/sec + token counts from the real response shape (previously nulls).
- MTPLX no longer pops a browser window on first model load (uses `quickstart` mode); default draft depth raised from 1 to 3.

### Changed

- Pre-build gate (`scripts/pre-build-check.sh`) now runs the E2E smoke and a draft-mtp readiness probe, and flags a stale bundled `llama-server` against the GGUF MTP requirement.
- CLAUDE.md adds a "new feature gate" rule: every user-visible feature ships with an E2E check.

### Tests

- Python: 1,418 pass (was 1,355 at v0.9.0). TypeScript: 371. New CLI smoke suite (39). New MTPLX integration suite (10). New MTP unit tests (5).

### Upgrade notes

- GGUF MTP requires a fresh `llama-server`: `brew upgrade llama.cpp` for Homebrew users. Bundled-binary release builds pick this up on the next stage-runtime cycle.
- MTPLX install is opt-in; skip it if you're staying on DFlash or running CUDA.
- On M5 hardware, MTPLX currently caps at ~95% of plain MLX baseline throughput on a 27B model — subprocess + HTTP-proxy overhead eats some of the per-token win. Optimisation work continues.
- No breaking changes — all v0.9.0 settings, sessions, and APIs carry forward.

## v0.8.0 - 2026-05-10

### Refactor + audit

Multi-week pass through the largest backend / frontend modules to land
the v0.8.0 modularisation goal. Zero feature regressions — 1,302 Python
tests + 340 TypeScript tests pass before and after every commit; all
type checks (mypy, tsc) clean.

**Bundled MLX worker memory leak fix.** `JsonRpcProcess.close()` now
captures and nulls `self.process` up-front + wraps the post-kill
`wait()` in `try/except TimeoutExpired` with a 1 s ceiling, mirroring
`LlamaCppEngine._cleanup_process`. Without the fix, force-killing a
worker that held ~47 GB of MLX weights routinely raised
`TimeoutExpired` on the macOS vm_map teardown, the exception was
swallowed by the route layer's broad `except Exception: pass`,
`self.process` was never nulled, and the next load spawned a second
worker alongside the dying one — Activity Monitor showed two ~47 GB
Python processes; `/api/server/status` reported one model.

**Backend (`backend_service/`)** — major shrinks across the four
biggest modules:

- `state/__init__.py`: 4,418 → 860 LOC (-81%) via
  `state/{logs,metrics,_helpers,documents,benchmarks,openai_compat,
  payloads,settings_state,sessions,downloads,generation,lifecycle}.py`.
  Class methods that moved out are 1-3 line thin wrappers; tests that
  patch `_describe_process` / `_spawn_snapshot_download` /
  `threading.Thread` / `subprocess.Popen` retarget to the new module
  paths; no external import path changes. The facade is essentially
  just construction, validation, and wiring now.
- `inference/__init__.py`: 3,574 → 97 LOC (-97%) via the existing
  `engines/` subpackage (RemoteOpenAIEngine + MockInferenceEngine +
  MLXWorkerEngine + LlamaCppEngine + binaries + capabilities +
  conversion) plus `controller.py` (the full ~1,050 LOC
  RuntimeController class). The package's `__init__` is now just the
  public re-export surface.
- `mlx_worker.py`: 2,115 → 318 LOC (-85%) via
  `mlx_worker_{request,prompt,io,diagnostics,multimodal,cache,eval,loader,
  lifecycle,speculative,generate}.py`. WorkerState methods are 1-3 line
  wrappers; load_model + unload_model + update_profile + cache profile
  helpers + DFLASH + DDTree speculative generation + plain text /
  streaming generation paths + JSON IPC channel + HF snapshot download
  + perplexity / task-accuracy eval + multimodal paths all sit in
  their own cohesive modules now.
- `image_runtime/__init__.py`: 2,097 → 992 LOC (-53%) and
  `video_runtime/__init__.py`: 2,378 → 1,018 LOC (-57%) via
  `transformer_loaders.py` + `pipeline_helpers.py` per package +
  the existing `{types,repos,snapshot,device,placeholder_engine,
  mflux_engine,defaults,warmup}` modules. Quantised transformer
  loaders (NF4, int8wo, GGUF, Nunchaku SVDQuant, BitsAndBytes NF4,
  lightx2v Wan distill swap) + FP8 layerwise casting + device
  probes + dtype pickers + per-step pipeline callbacks +
  finalize_config / swap_scheduler / build_pipeline_kwargs +
  encode_frames_to_mp4 all moved out.
- `routes/setup/`: 1,932 → 353 LOC (-82%) via
  `setup/{longlive,wan_install,turbo,_install_helpers,cuda_torch,gpu_bundle}.py`.
- `routes/html_challenges/`: 1,183 → 2-file package
  (`__init__.py` + `_helpers.py`).
- `helpers/`: 14 sibling modules pulled out of the original
  helpers files (image_artifacts, image_validation, video_artifacts,
  mlx_video_validation, quantization, model_classifier,
  snapshot_integrity, model_family_payload, hf_cache_paths, hf_format,
  hf_errors, system_processes, system_hardware, document_text,
  torch_status). Cumulative shrink: images 983→751, video 769→565,
  discovery 806→429, huggingface 703→525, system 559→252,
  documents 586→478.

**Frontend (`src/`)** — same pattern applied to the largest hooks +
components:

- `api.ts`: 1,430 → 6 domain modules (chat, image, video, models,
  setup, admin). Live-binding circular re-exports preserve every
  existing import path.
- `types.ts`: 1,378 → 230 LOC (-83%) via 11-file `types/` package.
- `useChat.ts`: 1,203 → 1,067 LOC. `optimisticTurns` (the
  push/replace/rollback state machine) + per-session localStorage
  helpers (temperature, reasoning effort) moved to `features/chat/`.
- `useImageState.ts`: 846 → 809 LOC via
  `features/image/{downloadActions,studioPresets,galleryActions}.ts`.
- `useVideoState.ts`: 1,126 → 899 LOC (-20%) via
  `features/video/{downloadActions,modelLifecycle,installActions}.ts`.
- `HtmlChallengeTab.tsx`: 1,677 → 1,103 LOC via the
  `features/chat/html_challenge/` package — 5 child components
  (ChallengeSetupPanel, ChallengeSlotPanel, ChallengeModelCard,
  ChallengePickerModal, ChallengeHistoryCombobox) + 2 helper modules
  (challengeApi.ts fetch wrappers, htmlChallengeTabHelpers.ts pure
  derived-value helpers + slot-state reducers).
- `VideoStudioTab.tsx`: 1,712 → 1,479 LOC via
  `VideoStudioRuntimeBanner.tsx` (~265 LOC of dense runtime status
  callout, chip row, and conditional install action panels for
  LongLive / mlx-video / mp4 encoder / missing tokenizer deps / GPU
  bundle).
- `ImageStudioTab.tsx`: 1,178 → 992 LOC via
  `ImageStudioRuntimeBanner.tsx` (~205 LOC of CUDA torch banner,
  chip row, model preload/unload control row, GPU runtime install
  action stack).
- App.tsx: 2,334 → 2,081 LOC via `features/app/` package
  (`modelActions.ts` for unload/delete handlers,
  `variantPayloads.ts` for pure variant → load/thread payload
  helpers, `conversionActions.ts` for the model conversion flow).
  CUDA torch install hook + capability strip shared component
  also pulled out.

**Rust shell (`src-tauri/src/`)** — full Phase 3 split:

- `binaries.rs` — bundled binary path resolvers (`resolve_llama_server` /
  `resolve_llama_server_turbo` / `resolve_llama_cli` / `resolve_sd_cpp` +
  `resolve_candidate` / `find_in_path` utilities).
- `env_setup.rs` — env-var + path-list helpers (`apply_library_path`,
  `join_paths`, `prepend_env_paths`).
- `runtime.rs` — `EmbeddedRuntimeManifest` + `EmbeddedRuntime` structs +
  20 helpers covering manifest fingerprint, tar extraction, extras-dir
  ABI namespacing, env application.
- `backend.rs` — `impl BackendManager` (~400 LOC) bootstrap → spawn →
  wait_for_port → probe sequence.

lib.rs: 1,335 → 302 LOC (-77%). Just public API surface (Tauri commands,
run() entry, struct decls) remains.

**Performance gate.** `scripts/perf-gate.py` compares a
`scripts/perf-baseline.py` JSON run against the captured floors in
`PERF_BASELINE.md`; default ±5% tolerance, configurable. Initial
floor: `text.tokens_per_second ≥ 297 tok/s` (Qwen2.5-0.5B 4-bit MLX,
Apple Silicon, 2026-05-09). New `.github/workflows/perf-gate.yml` runs
the comparator on `macos-latest` with HF cache restore — triggered via
the Actions "Run workflow" button or by labeling a PR with
`perf-gate`. We deliberately don't bolt this onto every push because
the cheapest gen needs ~700 MB of cached weights.

**Cross-OS parity.** PowerShell ports of the existing bash update
scripts; cross-platform `pre-build-check.mjs`; Windows promoted from
advisory to required in the CI test matrix.

**CLAUDE.md** extended with a Code Quality Guidelines section
(performance / security / modularisation) capturing the patterns this
refactor codified — file-size soft caps (backend 600 LOC, hooks 400,
components 500, Rust 800), unload-before-reload, list-form
subprocess-only, hostile-path validation, lazy imports, no premature
abstraction.

## v0.7.6 - 2026-05-08

### HTML Challenge — side-by-side HTML generation comparison

- New chat sub-tab dedicated to side-by-side comparison of LLMs producing HTML. Configure 2 → 4 model slots, each with its own model selection, full launch settings, thinking mode (`off` / `auto`), reasoning effort (`low` / `medium` / `high`), and seed. Issue a single prompt; every slot streams its HTML response in parallel with a sandboxed live preview underneath the raw text.
- **HTML validation** runs per slot — `valid` / `partial` / `script-error` / `blank-render` / `no-html`. Validation status is fed back from the iframe sandbox so script crashes and blank renders surface immediately.
- **Persistent history** — every challenge run is saved with title + prompt + per-slot manifests (model, settings, thinking mode, reasoning effort, seed, validation status, output path). Re-open from the history view, delete, or open / reveal individual slot HTML files on disk.
- **Retry + repair flows** — re-run a single failed slot, ask the model to `continue` from the partial response, or kick off a `repair` pass that asks the same model to fix its own broken HTML.
- Endpoints: `POST /api/chat/html-challenges` (kick off run, SSE-streamed), `GET /api/chat/html-challenges` (history list), `GET /api/chat/html-challenges/{id}`, `DELETE /api/chat/html-challenges/{id}`, `GET /api/chat/html-challenges/{id}/files/{slot}` (raw HTML), `POST /api/chat/html-challenges/{id}/slots/{slot}/retry`, `POST /api/chat/html-challenges/{id}/slots/{slot}/repair`, `PATCH /api/chat/html-challenges/{id}/slots/{slot}/validation`, `POST /api/chat/html-challenges/open-file`.

### UI scale

- Segmented UI scale control in Settings → Display: 75% / 100% / 125% / 150%. Applies app-wide via a `useUiScale` hook so the entire workspace re-flows around the chosen density. Persisted across launches.

### Chat polish

- **Retry failed generation** — failed assistant messages now expose a Retry button; one click re-issues the previous turn against the active runtime profile without re-typing.
- Chat draft state harden — drafts persist per thread across tab switches.
- Reasoning panel: smaller fixes around streaming preview height + collapse animation.
- Runtime controls panel: tighter spacing + clearer cache strategy / DFlash gating.

### Compare view refactor

- `CompareView` modularized so the two-up Compare mode and the new HTML Challenge multi-slot view share `buildComparePayload` / `cloneLaunchSettings` / `compareTargetLabels` / `useLaunchPreview` instead of duplicating the slot configuration logic.

### Gallery flows

- Image + Video Gallery: filter / sort / re-run flow tightened. Video gallery now mirrors image-gallery's metadata layout + reveal-on-disk + clone-settings actions.

### Packaging

- Bumped the application version to `0.7.6` across the npm, Python, and Tauri package metadata. v0.7.5 was used internally for the HTML Challenge feature branch; superseded directly by 0.7.6.

## v0.7.5 - 2026-05-07

- Internal version bump on the `feature/html-challenge` branch during development. No tagged GitHub Release; superseded by v0.7.6.

## v0.7.4 - 2026-05-06

### Chat experience (the headline)

**Phase 1 — UX foundations**
- Syntax highlighting in code blocks, in-thread search, conversation export, real cancel (mid-stream abort), reasoning-effort levels.
- Reasoning panel: collapsible streaming preview, fixed first-paragraph gap.

**Phase 2.0 — perf surface + watchdogs**
- Prompt-processing feedback + TTFT (time-to-first-token) live indicator.
- Prompt-eval timeout, memory gate, runaway guards (token rate floor, repetition guard), panic + thermal banners, image/video gates that block kicking off a generation when VRAM/RAM headroom is unsafe.

**Phase 2.1 — refactor**
- Decomposed monolithic `ChatTab.tsx` into `ChatSidebar` / `ChatHeader` / `ChatThread` / `ChatComposer`.

**Phase 2.2 — sampler control**
- Full sampler exposure: `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `mirostat`, `reasoning_effort`.
- JSON-schema constrained-output opt-in (`json_schema` field).

**Phase 2.4 / 2.5 — message-tree workflows**
- Conversation branching: fork from any assistant message into a sibling thread.
- In-thread compare: render sibling variants side-by-side under the assistant bubble.

**Phase 2.6 / 2.7 — context & prompts**
- Cross-platform RAG: semantic embedding via `llama-embedding` + cosine retrieval over local docs.
- Prompt presets + variables: fill-form before "Use in Chat" so reusable prompts can take inputs.

**Phase 2.8 — structured tool output**
- Tool call results render as table / code / markdown / image based on returned shape, not raw JSON.

**Phase 2.10 — MCP client**
- Stdio JSON-RPC transport + tool adapter so any local MCP server is callable from chat. Provenance shown per tool result.

**Phase 2.11 / 2.12 — model-aware composer**
- Typed capability declarations (vision / tools / json_schema / reasoning) surface as badges in every model picker.
- Composer auto-gating (e.g. attach-image button hidden when active model has no vision).
- Mid-thread model swap with one-turn override (try a different model for a single response, then revert).

**Phase 2.13 — OpenAI-compatible server**
- Full sampler chain + embeddings parity. Apps that talk to `/v1/chat/completions` no longer lose advanced sampler params on the way through.

**Phase 2.14 — catalog browser**
- VRAM-fit hints on every Discover variant card so you see at a glance what'll actually run on your machine.

**Phase 3.x — substrate transparency**
- KV strategy chip in composer: per-turn cache override (native / turboquant / triattention) without touching launch settings.
- DDTree accepted-token overlay: substrate truth view of which speculative draft tokens were accepted.
- Logprobs viz (advanced-mode gated): per-message confidence summary, MLX logprobs streaming passthrough.
- Substrate routing inspector: per-turn badge above the metrics row showing which engine + binary served the response.
- Per-turn host strip: cross-platform perf telemetry (CPU / GPU / RAM / temp).
- Delve mode: critic-pass on assistant messages.
- Workspace knowledge stacks: shared RAG corpus across sessions.
- Chat-template inspection: detect Gemma + ChatML quirks, llama.cpp chat-template fix.

**Vision / multimodal**
- `--mmproj` wired for llama.cpp vision with sibling detection + `visionEnabled` flag flip.
- `visionEnabled` flag gates image attach across all runtimes.
- mlx-vlm torchvision dep added for Qwen2.5-VL processor build.

### Cache strategies & generation quality (FU-015 → FU-021, FU-026)
- **First Block Cache** (cross-platform diffusion cache hook, registry id `fbcache`) backed by `diffusers.hooks.apply_first_block_cache`. Applies to image + video DiTs (FLUX, SD3.5, Wan2.1/2.2, HunyuanVideo, LTX-Video, CogVideoX, Mochi). Default threshold 0.12 (≈1.8× speedup on FLUX.1-dev with imperceptible drift). Closes the FU-007 Wan TeaCache deferral by replacing per-model vendoring with a model-agnostic hook.
- **TaylorSeer / MagCache / PyramidAttentionBroadcast / FasterCache** strategies wired against the diffusers 0.38 native `enable_cache(<Config>)` API (registry ids `taylorseer`, `magcache`, `pab`, `fastercache`). MagCache is FLUX-only without calibration UX; other DiTs raise a "calibration required" message.
- **SDXL VAE fp16 fix on MPS / CUDA** (FU-017) — probes `madebyollin/sdxl-vae-fp16-fix` via `local_files_only=True` and swaps `pipeline.vae` so SDXL on Apple Silicon stays in fp16 instead of falling back to fp32.
- **Distill LoRA + transformer support** (FU-019) — Hyper-SD-8step + Turbo-Alpha for FLUX.1-dev, CausVid for Wan2.1 1.3B/14B, plus full distilled transformer swap (`distillTransformer*` fields) for Wan 2.2 A14B I2V × lightx2v 4-step distill (bf16 + fp8_e4m3 variants). Distill takes precedence over LoRA when both are pinned.
- **AYS (Align Your Steps) sampler** (FU-020) for SD/SDXL — new `ays_dpmpp_2m_sd15` / `ays_dpmpp_2m_sdxl` samplers using NVIDIA's hardcoded timestep arrays. Flow-match models continue to be gated out.
- **Image-runtime CFG decay parity** (FU-021) with the video runtime — opt-in `cfgDecay` field, linear ramp from initial guidance down to a 1.5 floor inside `callback_on_step_end`. Gated to flow-match repos.

### CUDA quantization foundations (FU-023, FU-024, FU-027)
Backend wiring landed for Windows / Linux CUDA validation; Apple Silicon dev box can't exercise these paths live.
- **Nunchaku / SVDQuant transformer load** (FU-023) — `_try_load_nunchaku_transformer` helper preferred over NF4 / int8wo on CUDA when `nunchakuRepo` pinned + `nunchaku>=1.2.1` importable. Catalog rows for FLUX.1-dev × svdq-int4 + FLUX.1-schnell × svdq-int4.
- **FP8 layerwise casting for non-FLUX DiTs** (FU-024) — `_maybe_enable_fp8_layerwise` helper on both image + video runtimes. Family-correct fp8 dtype (E5M2 for HunyuanVideo per upstream, E4M3 elsewhere). Compute capability gate refuses pre-Ada GPUs (SM <8.9). Studio toggle exposed in both Image + Video Studio.
- **NVIDIA/kvpress install action** (FU-027) — `kvpress>=0.5.3` registered in `_INSTALLABLE_PIP_PACKAGES` so the Setup tab can pre-stage the wheel ahead of integration code.

### MLX video runtime (FU-009 close-out, FU-025 Phases 7 → 9)
- **mlx-video Wan one-shot convert pipeline** under `~/.chaosengine/mlx-video-wan/<slug>/` (override via `CHAOSENGINE_MLX_VIDEO_WAN_DIR`). Helper `backend_service/mlx_video_wan_convert.py` wraps the upstream `python -m mlx_video.models.wan_2.convert` subprocess with `slug_for` / `output_dir_for` / `status_for` / `list_converted` / `run_convert`.
- **Runtime routing for `Wan-AI/Wan2.{1,2}-*`** through `mlx_video_runtime.py` — `_REPO_ENTRY_POINTS["Wan-AI/"] = "mlx_video.models.wan_2.generate"`, `_build_wan_cmd` produces the Wan-shaped CLI (`--model-dir`, `--guide-scale` string, `--scheduler`).
- **GUI install panel under Video Discover** — `WanInstallPanel.tsx` lists every supported Wan repo with raw-size hint + converted badge / install button + live `InstallLogPanel`. Setup endpoints `POST /api/setup/install-mlx-video-wan` + status + inventory mirror the longlive install pattern.
- **Live Wan2.1 MLX smoke validation** — 19.6s end-to-end at 480×272, 5 frames, 4 steps; surfaced + fixed a `status_for` filename gap (mlx-video upstream emits root-level `model.safetensors` + `t5_encoder.safetensors`, not the legacy `transformer*.safetensors` pattern).

### Preview & enhancement UX (FU-018 parts 1+2, FU-022)
- **TAESD / TAEHV preview VAE swap** (FU-018 part 1) — `maybe_apply_preview_vae(pipeline, repo, enabled)` maps repo → tiny VAE id (FLUX.1/2 → taef1/taef2, SD3 → taesd3, SDXL → taesdxl, Wan2.x → taew2_2, LTX-Video / LTX-2 → taeltx2_3_wide, HunyuanVideo → taehv1_5, CogVideoX → taecogvideox, Mochi → taemochi, Qwen-Image → taeqwenimage). Mirrors the stock VAE's dtype + device.
- **Per-step thumbnails via `callback_on_step_end`** (FU-018 part 2) — decodes `callback_kwargs["latents"]` through the swapped tiny VAE, scales to ≤192 px, base64-encodes a PNG, publishes to `IMAGE_PROGRESS.set_thumbnail` / `VIDEO_PROGRESS.set_thumbnail`. Stride caps emit count at ~8 (image) / ~6 (video) per gen. Frontend renders inside `LiveProgress`. Handles standard 4D `(B, C, H, W)` and FLUX's packed 3D `(B, seq_len, 64)` shapes.
- **MLX-native LLM prompt enhancer** (FU-022) — replaces the deterministic per-family template-suffix enhancer. Helper `backend_service/helpers/prompt_enhancer.py` wraps `mlx_lm.load` + `mlx_lm.generate` against `mlx-community/Qwen2.5-0.5B-Instruct-4bit` (~700 MB on disk, ~3s cold load + sub-second per call). Per-family system prompts (`wan` / `ltx` / `hunyuan` / `flux` / `sdxl` / `sd3` / `default`) anchor the rewrite to the DiT's training distribution. Endpoint `POST /api/prompt/enhance`. Apple Silicon only — CUDA / Linux fall back to the legacy template suffix.

### Speculative decoding
- **`dflash-mlx` pin bump** (FU-006) f825ffb → 8d8545d (v0.1.4.1 → v0.1.5.1). 0.1.5+ moved every primitive `backend_service/ddtree.py` consumed off the runtime top-level onto a per-family `target_ops` adapter. Adapter resolved once at the top of `generate_ddtree_mlx` via `resolve_target_ops(target_model)`. Gains: draft model quantization with Metal MMA kernels, branchless Metal kernels + fused draft KV projections, long-context runtime diagnostics. Live smoke validated against `mlx-community/Qwen2.5-0.5B-Instruct-4bit`.

### Windows / CUDA stability
- PowerShell ports of `build-llama-turbo` + `build-sdcpp` for Windows builds.
- MSVC + CUDA detection helpers, CMake generator handling — accept VS Build Tools installs that report `isComplete=0`, append `version=` to `CMAKE_GENERATOR_INSTANCE` for unregistered installs, fix CUDA-integration elevated copy + invalidate stale CMake cache.
- CUDA torch self-debugging install button with expandable per-attempt log + Restart prompt.
- Video Studio dropping GPU warning on CUDA hosts now surfaces inline Install button.
- T5 lazy-import diagnostic runs on generate paths (not just startup) to catch missing-dep failures before kicking off long generations.

### Studio polish & chat
- Restored pre-aec1975 card layout for Image / Video Discover + My Models, dropped the duplicate Wan panel that had been leaking through the catalog tabs.
- KV cache chip filter harmonized with the launch-settings modal so toggle states stay consistent across surfaces.
- Chat cache-fit warning is now VRAM-aware on CUDA hosts; raised chat default `maxTokens` to 4096; surfaced CPU torch on CUDA host with right-sized CogVideoX footprints.
- Fixed Studio cache preview returning 0 GB on chat model selection.

### Test infrastructure & runtime safety
- **`backend_service/runtime_paths.py` — append extras to `sys.path`** instead of `insert(1, ...)`. Prepending broke repo-local adapter shims (notably `turboquant_mlx`, which wraps the upstream `turboquant-mlx-full` install in extras): the raw upstream package shadowed the shim, hiding the shim's exported helpers (`_find_pip_turboquant_path`, `make_adaptive_cache`, `apply_patch`). Surfaced as a pytest collection failure on `tests/test_cache_strategies.py`; was also a latent runtime bug after a user clicked Setup → Install turboquant-mlx-full.

### Packaging
- Bumped the application version to `0.7.4` across the npm, Python, and Tauri package metadata.

## v0.7.3 - 2026-05-04

- Bumped the application version 0.6.0 → 0.7.3 across the npm, Python, and Tauri package metadata. No tagged GitHub Release; superseded by v0.7.4.

## v0.7.2 - 2026-05-02

- Wired the STG (Spatial Temporal Guidance) slider through to the mlx-video subprocess for LTX-2 generations.
- Added preset-row-pair styles for the Studio preset chooser.
- Harmonized the KV cache chip filter with the launch-settings modal so toggle states stay consistent across surfaces.

## v0.6.0 - 2026-04-19

- Renamed the local `compression/` package to `cache_compression/` so it no longer shadows Python 3.14's PEP 784 stdlib `compression` namespace package. Fixes a `ModuleNotFoundError: No module named 'compression._common'` surfacing on Windows with Python 3.14 when PyTorch's import chain reached into the shadowed package.
- Made the My Models library RAM estimate use the actual on-disk size + KV cache heuristic instead of the catalog flagship's `estimatedMemoryGb`, so differently-sized variants of the same family no longer all render as the same ~76 GB value. Added a parallel compressed-cache estimate for the Compressed column.
- Video diffusion models (HunyuanVideo, Mochi, Wan2.x, LTX-Video, CogVideo, etc.) are now tagged `modelType="video"` during discovery and kept out of the chat-oriented My Models list and chat picker. They continue to surface under the dedicated Video section.
- Video-gen memory safety now includes the model footprint (with device-class fragmentation factors) in the safety verdict, preventing the 40-frame Wan 2.1 T2V 1.3B MPS crash on 64 GB Macs.
- Hardened Windows staging: `scripts/stage-runtime.mjs` now clears read-only attributes and retries on transient EPERM/EBUSY during `.runtime-stage` cleanup, and skips the dev-mode tar archive that Tauri ignores anyway. `build.ps1` pre-clears stale staging and installs the project via `pip install -e ".[desktop,images]"` so strict validation has its required extras.
- Bumped the application version to `0.6.0` across the npm, Python, and Tauri package metadata.

## v0.5.3 - 2026-04-18

- Fixed the GitHub Actions release workflow to use the valid `includeUpdaterJson` input for `tauri-apps/tauri-action@v0.6.0`, removing the repeated `uploadUpdaterJson` warnings from release builds.
- Bumped the application version to `0.5.3` across the npm, Python, and Tauri package metadata in preparation for the next release.
