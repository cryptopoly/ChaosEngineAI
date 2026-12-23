## What's new in v0.10.0

### Highlights

- **Make a film from a song.** Storyboard turns a project into shots, takes and audio lanes. Attach a song and the app plans cuts on its phrases and captions the lyrics. Draft first on a fast model, keep the shots you like, then make the final pass. A stage rail shows the next step, a character can be kept in every shot, a Mixer with ducking, a rough-cut player and MP4 export at 16:9, 9:16 or 1:1 finish the job, and a bundled four-shot sample film shows how it works.
- **Let an agent drive the app.** An optional MCP endpoint (off until you switch it on in Settings > Integrations > Agent access) lets an agent such as Claude Code make images, video, speech, music, sounds, lip-sync shots and storyboards, with 28 tools, on the same queue as the Studios.
- **Studio Projects (beta): a chat model on your computer leads the film.** Type a brief and press Start. The lead writes the shots, makes the pictures, clips and music, and renders the film. Let it keep going by itself, or have it ask before each step. The app frees memory for each render and names the best models this computer can run. It is new and can get stuck; the film is always saved and every tab works by hand.
- **Music and sound effects.** Songs with lyrics or instrumentals, 10 to 600 seconds, with ACE-Step 1.5 on Apple Silicon and, new, on Windows and Linux with an NVIDIA GPU (a 3-minute song in about 3 to 4 seconds once loaded on an RTX 4090). Stable Audio 3 adds sound effects and short music on NVIDIA. **ACE Music V1 Flash**, a second and newer music model with a pack of its own, runs on Windows, Linux and Apple Silicon (about 3 times real time on an RTX 4090).
- **Lip sync (preview).** Give Video Studio a vocal and a start image and LTX-2.3 makes a clip where the mouth follows the audio. Each shot can make several takes and keep the best by a sync score.
- **Upscale video.** A fast tier that stays close to the original, and an optional quality tier for NVIDIA cards with 12 GB or more.
- **Windows and Linux with an NVIDIA GPU are first-class.** CUDA llama.cpp, LTX-2.3 and LTX-2.5 video, FLUX 3 Klein, Nunchaku FLUX.1, GPU speech-to-text, natural voices, music, TensorFold 1.x and vLLM (in WSL2 on Windows, in its own environment on Linux).
- **Linux ARM64 and DGX Spark** packages, with the GPU detected on shared-memory machines (from the v0.9.10 beta; see "Known limits").
- **Bigger models on a 24 GB card.** Mixture-of-experts models can keep their expert weights in system RAM ("Experts in system RAM" in the launch dialog), and llama.cpp can run its KV cache at q8_0 or q4_0.
- **Calmer pages.** One title per page, one status line in each Studio, closed groups with a summary and Reset, one toolbar on the model pages and galleries, and a phone-width layout.
- **The app looks after itself.** It starts the backend again if it dies, opens one copy at a time and starts faster.
- **Nine translations** cover every screen, and a Klingon locale is registered as an experiment.

### Chat

- The Studio switch and **Keep going** moved from Chat to **Studio Projects**. Old Studio chats still open and link to their project.
- **Waiting on a job** blocks up to 30 minutes with a live progress line (elapsed and time left). Messages and tool calls show their times.
- **Skills**: import a folder or zip. They are scanned on import, off by default, and a High-rated skill needs an "I read the findings" confirm before you can switch it on. Settings > Skills lists them and the composer has a per-chat switch.
- **Prompts** now live in Chat. The Plugins page is gone.
- **Models**: recommended rows come first on a new machine, with Best fit, Fastest, Newest and Most popular chips. The launch dialog shows one memory bar (in use now, model, cache, limit) for every engine. New chat rows in December: Qwen4 35B A3B in a build that needs 14.3 GB of video memory (about 216 tokens per second on an RTX 4090), Flint 1.1, MiniCPM5 15B and Nanbeige 4.3 3B.
- **Images**: Upscale an image 2x or 4x from the Gallery, the Studio or a file, and the Ideogram 4.6 dev row for written text in images.
- New GGUF rows measured on an RTX 4090: Gemma 4 12B QAT (93 tokens per second, 115 to 120 with its MTP drafter), Gemma 4 26B-A4B QAT (160, about 175 with its drafter), Nemotron 3.5 Lightning Q4_0 (232), and Qwen3.6 35B-A3B MTP UD-IQ4_XS (170, no real gain from its heads). Qwen3.8-27B pairs with z-lab's DFlash 2 drafter (43 plain, 78 to 112 drafted on CUDA). Speculative decoding stays off by default. Larger quants of these families are listed with sizes and the fit check but were not run; the Qwen3.8 Flash Next Q2_0 row for a 24 GB card is untested.
- **Ternary Bonsai 2.5 27B** (Q2_0 GGUF with vision, 7.7 GB): about 86 tokens per second and 8.9 GB of GPU memory at 8k context on an RTX 4090. Reasoning effort is low or medium.
- New rows: **Qwen 4 35B A3B** (32.9 GB, needs llama.cpp b12969; on an RTX 4090 22.3 GB of video memory and about 132 tokens per second, about 154 with its MTP sidecar), **gpt-oss 20B and 120B** (the 20B at about 217 tokens per second and 12 GB on an RTX 4090; the 120B and the MLX rows were not run) and **Nemotron 3.5 Bolt 74B** (22 GB; about 13 tokens per second on an RTX 4090).
- **Launch settings**: every slider has an (i) note, the presets move context, KV type, max tokens and temperature, and the memory bar sits first in Performance preview, counts the loaded chat model's card memory as free and follows the experts slider. Memory estimates were measured against llama.cpp on an RTX 4090 and corrected (Gemma 4 12B's 32K cache is 0.8 GB, not 4.3).
- **Compare and HTML Challenge** judge each model's memory on its own, with no "Load anyway" on a pick and an experts-in-RAM count per slot.
- On an NVIDIA PC the chat launch dialog offers **Install CUDA build** (prompts read 16 to 23 % faster on an RTX 4090, replies the same).
- Text, image and video model cards show a **licence chip**: the licence name with a link, whether commercial use is allowed, and **Gated** when Hugging Face asks you to accept it first.
- Tools: the tool prompt on Apple Silicon lists allowed values and ranges, more kinds of malformed tool calls are mended, and tool calls stream from the OpenAI-compatible endpoint.

### Studios

- **Calmer Image and Video Studios**: the default view holds what a first-time user needs; **Options** and **Expert** folds hold the rest. A run estimate strip above Generate shows time, memory and disk, tagged Measured or Estimated.
- **Standard size buttons**: aspect and size rows in Image Studio (0.5 to 8 MP) and named resolutions in Video Studio; sizes past a model's limit are greyed out with the reason.
- **Reference images** in Image Studio (FLUX.1, FLUX.2 Klein, Qwen Image 2.1 and FLUX 3 Klein on the MLX engine; FLUX 3 Klein through stable-diffusion.cpp on NVIDIA, up to 4) and a **start image and optional end image** in Video Studio (LTX-2.3 and LTX-2.5).
- **NVIDIA video**: LTX-2.3 (text, start picture, start plus end picture, with sound; about 70 seconds for a 97-frame clip on an RTX 4090) and LTX-2.5 4-bit (gated; 62 seconds for 768 by 512 by 97 frames on a 24 GB card), and Kandinsky 6.0 Lite distilled video with sound (110 seconds for 5 seconds at 864 by 480).
- **NVIDIA images**: FLUX 3 Image Klein (7 seconds for 1024 px at 8 steps), Qwen-Image-2.1 Turbo as a Q4 row (7.5 seconds), MOSS-Image SFT (53 seconds, 22 GB), and **Nunchaku (SVDQuant INT4) FLUX.1** (schnell at 1024 px in about 6 seconds warm). Nunchaku is not on PyPI under that name, so you install its wheel yourself; its rows are CUDA-only. FLUX runs fully on the card when it fits and offloads to system memory only when it cannot.
- **Declutter across the app**: one title per page (platform chips moved to Settings > Diagnostics); Image, Video and Music Studios, Benchmarks and Upscale share a split layout with one status line, a pinned cost strip and the result beside the form; Upscale asks one question, the upscaler; Voice Studio folds a ready setup into one chip; Projects have one navigation row; the chat composer has one Settings button; the model pages and four galleries each have one toolbar; on a phone controls are at least 32 px tall and Compare stacks.
- Video Gallery thumbnails are **poster frames**, so a thumbnail no longer loads the whole clip. Image Studio refuses a CPU load that cannot fit in RAM.
- Removed: **Enhance** (the button, the auto-enhance switch and the prompt enhancer). Video prompts are sent as typed.
- Removed: **Mochi 1** from the Video Models catalogue, since its repository is no longer on Hugging Face. A copy already downloaded still runs.

### Voice, music and sounds

- **Music** (Apple Silicon and NVIDIA): a Music Studio with Options and Expert, a Library with rename, tags, filter and "Make another like this", and a prompt-free AI tag in the FLAC file with a switch for private use. The NVIDIA music pack is 6.6 GB in its own folder; turbo needs about 8 GB of video memory and XL 12 to 14 GB.
- **Stable Audio 3** (small SFX, small music, medium) beside Stable Audio Open on NVIDIA. The models are gated on Hugging Face: accept Stability's licence on each model page and add your token in Settings.
- **Speech-to-text on the NVIDIA GPU**: an add-on (Voice setup > Choose parts) with Qwen3-ASR, Parakeet TDT 0.6B v3, **Fluid Speech Pro** (FluidVoice's Parakeet fine-tune, 25 European languages, NVIDIA only), Nemotron 3.5 ASR and Granite Speech 5.0. On a 9-second clip the warm time was 0.15 to 0.2 seconds for Parakeet TDT and 1 to 2.6 seconds for Qwen3-ASR, Nemotron and Granite. Word timings and speaker labels included.
- **Natural voices on the GPU**: Chatterbox (Turbo and Multilingual V3), VoxCPM2 and Orpheus, with voice design and cloning for the first three, and Qwen3-TTS. Cloned speech is watermarked as before.
- **One Voice setup card** shows what each task can do on your computer and what it still needs, with a Basic or Full preset and one Install.
- **Voice Studio** is now **Speak**, **Clone a voice** and **Transcribe**. Speak shows only what the chosen voice can do, keeps the last five clips and names their files; cloning ends on "Speak with it". Read-aloud, call and backup voices are chosen in Chat's **Voice** popover. Voice > Models picks one model per task, and errors say what to do.
- Any listed voice can read aloud in Chat or run a call, with a Kokoro backup and a note. Every Speak result is saved to the Library, and models, add-ons and the voice runtime can be deleted.

### Lip sync (preview)

- On an NVIDIA card with about 22 GB free, a 5-second 768 by 512 shot takes about 70 seconds warm (157 the first time).
- Each shot can make several takes (3 for a sung vocal, 1 for speech, 4 for best quality) and keep the best by a sync score. The score comes from an optional add-on (about 90 MB, "Install sync scoring" in the lip-sync panel); without it, take 1 is used and the panel says so.
- In Storyboard, "song to lip-sync shots" slices the vocal at each shot. Singing works only partly: on one sung 4-second window none of three takes reached the usable bar. Sync scores are better than chance in our measurement, but a person has not judged them. Shots of 2 seconds and up can lip-sync.

### Video upscaler

- Open **Upscale** under Video, or press **Upscale this** on a clip in the Video Gallery: 2x, 4x, 1080p, 1440p or 2160p, with deinterlacing, before and after frames, and cancel and resume. Sound is carried over.
- **Fast** (default, Real-ESRGAN, a download under 100 MB): stays close to the original, smooths fine texture and can shimmer. On Windows it runs about 30 % faster than its first build (22.8 against 17.1 frames a second from 720 by 576 to 1280 by 1024 on an RTX 4090).
- **Quality** (optional, FlashVSR+ Turbo, about 10 GB to download on Windows and 13.5 GB on Linux, 20 GB free disk): **NVIDIA only**, **12 GB or more**, up to 1080p on 12 GB and 1440p with 20 GB. **No 4K and no Mac.** About 5 frames a second to 1280 by 1024, 3 to 1080p and 1.4 to 1440p on an RTX 4090.
- The quality tier **invents detail**. It suits AI footage; it can change faces and gets changing text wrong, so for family tapes use the fast tier.
- A job that would come out with missing frames fails and says so (for files with a steady frame rate). Storyboard export can use the fast tier on each shot.

### Storyboard and agent bridge

- Plan tab (brief, proposed shots with a suggested count, style references, brand kit), a freestyle board tab, take compare, durable batches that pause and resume across a restart, burnt-in captions with a look, a corner logo and title and end cards.
- A **stage rail** from song to export, a lip-sync coverage table with a fix for each skipped shot, draft sizes shown with **Choose for final**, failed shots explained with one action, a **Ready to export?** check and a Music video template.
- **Characters across shots**: switch **In every shot** on a character, and leave them out of single shots. Stills get the character's description, and the pictures when the still model takes them.
- In a song project, shot clips start muted so the song plays clean.
- An AI label (a metadata tag, forced when a clip is marked as a cloned voice) and `.chaosfilm` bundles for sharing and backup. "Use in storyboard" appears in the Image and Video Galleries, the Voice Library and Music.
- The agent bridge serves an `AGENTS.md` guide. Files can be sent in and fetched out for an agent on another machine. A Studio's Cancel stops only its own job.

### Engines and accelerators

- **GPU runtime versions are fixed.** Install GPU runtime on Windows and Linux now installs the tested set (torch 2.15.0, diffusers 0.43.0, transformers 5.24.1) instead of whatever is newest that day, and adds torchvision, without which FLUX 3 Image Klein, Kandinsky video and the fast video upscaler could not run. A PC whose driver cannot take that torch gets the newest build its index has.
- **llama.cpp b13044.** Settings > Accelerators installs the CUDA llama-server on Windows and Linux (archives checked by sha256); Qwen3.6-35B-A3B Q4_K_M decoded at 175 to 180 tokens per second at 8k context on an RTX 4090 (on b12858; the same on b13044). b12969 added the Qwen4 architecture. A request with both a JSON schema and tools gets the schema and no tool, with a note.
- **TensorFold 1.x** (1.3.10) as the CUDA text engine, with its own speculative drafter. On Linux Setup downloads the release archive; Windows has no archive, so you supply a source build or your own archive. Through the app on an RTX 4090 with Qwen3.8-27B: 49.6 tokens per second plain, 132 to 206 drafted (a 1.2.x build). The launch dialog now sizes it against the real GPU limit.
- **vLLM in WSL2**: "Install vLLM in WSL" in Settings > Accelerators installs it in your Ubuntu distro. A 0.6B model answers at about 80 tokens per second through the bridge. Only one small model on a 24 GB card was tried. The installer pins vLLM 0.33.0.
- **stable-diffusion.cpp** (`da1c031`, less video memory for the same pictures on an RTX 4090 than in v0.9.9) builds with CUDA on Windows. Transformers 5.26.0 runs the speech-to-text GPU add-on (identical results on every row on an RTX 4090). dflash-mlx moves to v0.1.10 and TurboQuant MLX to 0.30.0 on Apple Silicon.

### Linux ARM64, DGX Spark and Linux NVIDIA

- **Linux ARM64 packages** (`_aarch64.AppImage`, `_arm64.deb`) with the Python runtime and a CPU llama.cpp, so GGUF chat works on the CPU out of the box.
- **CUDA llama-server on Linux** (ARM64 and x86_64): an Install button in Settings > Accelerators when `nvidia-smi` is present. The app uses it only when it sees a CUDA device; otherwise the CPU build stays.
- **Shared-memory GPUs** (DGX Spark GB10, GH200): `nvidia-smi` reports their memory as "Not Supported", so the app reads system memory, detects the GPU and sizes estimates against the shared pool. llama-server loads with `--no-mmap` there (`CHAOSENGINE_LLAMA_MMAP=1` keeps mmap).
- The GPU runtime install picks the PyTorch build that matches the CPU and driver (CUDA 13.0 first on ARM64 and on drivers 580 and newer), which also helps RTX 50-series cards.
- Testers can run `scripts/linux-gpu-check.sh`; it writes a report on your machine and uploads nothing.

### Windows

- The NVIDIA features above run on Windows 11. The app now ends `llama-server` and the other workers if the backend is killed from Task Manager, and no longer hangs for 300 seconds on the first music or lip-sync load.
- Unloading an image or video model gives its memory back, Wan 2.2 TI2V 5B no longer exhausts system commit on load, and a GPU runtime install no longer leaves the packaged backend unable to start.
- An installer built with the CUDA `sd.exe` carries NVIDIA's CUDA runtime DLLs under NVIDIA's licence (see `THIRD_PARTY_NOTICES.md`).

### The app and backend

- The app starts the backend again when it dies on its own, up to three deaths a minute; then the offline banner shows a Restart button with the reason.
- One copy of the app at a time (a second launch focuses the open window), and closing a second window no longer stops the first one's backend.
- Faster start: GGUF headers are cached on disk (the first workspace on 25 models took 0.65 s, from 4.3 s) and the window finds the backend sooner.
- On a CUDA card, loading a GPU model unloads other GPU models. Agent tool calls refuse Windows paths mangled by JSON with a plain error. Moving the data folder copies each film project's media.

### Settings, Server and languages

- Server > Activity shows a per-model timeline and event list (Logs folds into it); `chaosengine-cli server-events` streams them.
- 110 % and 125 % UI scale, a stronger-borders accessibility switch, and a clean-up panel in Settings > Disk. Below 1180 px the sidebar becomes a top bar with a menu drawer.
- The sidebar keeps only the active group open (a Settings switch keeps every group open).
- Nine translations were last filled on 2026-12-05 (the Storyboard stage rail and export check sentences, and strings added since, such as the backend restart banner, show in English); a Klingon (`tlh`) locale is registered as experimental. The language you choose and the clock format are now saved.
- API keys are masked on screen with a Reveal control, and Hugging Face library usage reporting is off by default (set `HF_HUB_DISABLE_TELEMETRY=0` to opt back in).

### Security

- The WSL bridge no longer allows command injection; agent image and audio inputs are held to uploads and outputs; llama-server runs with a per-start key and no web UI; dev-server origins are allowed only in a development run; ffmpeg is restricted to a protocol whitelist, and archive entries with backslashes or drive letters are refused.
- Images and videos made from an input image no longer carry the full local path (and the account name) in their embedded settings.
- The Hugging Face token and remote provider keys are saved in `secrets.json` in `~/.chaosengine`, so they stay on the machine when the data folder is moved into a synced folder. They are still plain text. Existing keys are moved on first start, and an older version of the app will ask for them again. Remote providers now survive a restart.

### Fixes worth knowing

- A chat whose model cannot load now says why instead of "Internal Server Error".
- The model library follows a moved Hugging Face cache, and a repo downloaded only for its drafter is no longer listed as a model.
- A local model no longer takes another catalogue row's repo (a small Qwen had been refused as "runs only on TensorFold").
- A Storyboard shot lasts the seconds you asked for, and lyric lines no longer overlap.
- Benchmarks and Conversion no longer invent figures: the constant Quality 100 % is gone and task accuracy scores the answer the model rates highest.
- Automatic and agent picks skip stable-diffusion.cpp rows when no `sd` binary is installed.
- Paused Hugging Face downloads resume from the partial file.
- The OpenAI-compatible `/v1/chat/completions` no longer drops a trailing tool result, which made the model repeat the tool call.
- Installing llama-server from the app turns speculative decoding on without a restart, and the install hint matches your system.
- Keep going stops with the reason when the brief's model will not load.
- Gemma 4 release dates are corrected.
- Orphaned backends are found again on Windows 11, and an interrupted first launch is redone.
- Galleries show saved items at once instead of after the model catalogue; the OpenAI-compatible API takes `current-model` as the loaded model.

### Upgrading

- **Plugins are removed** and **Fine-Tuning is hidden** (turn on Settings > General > Appearance > Show experimental tabs to see it). **Enhance** is removed.
- **Logs** is now Server > Activity; old links redirect.
- Cache strategy ids `chaosengine` and `rotorquant` load as `turboquant`.
- Nunchaku and some other NVIDIA-only rows are hidden on Apple Silicon.

### Known limits

- The NVIDIA features were run on one PC with one RTX 4090, under Windows 11 and under Ubuntu 26.04. The additions of mid-December (ACE Music, Ideogram 4.6, image upscale, the new chat and dictation rows, vLLM in its own environment) were run on Ubuntu only. RTX 50-series, cards below 24 GB, and AMD or Intel GPUs have not been tried, and the new features were run from the development tree rather than the installed app.
- **Linux ARM64 is experimental.** It was tested on an Ubuntu 26.04 ARM64 virtual machine without a GPU (deb and AppImage install and start; a GGUF chat ran on the CPU at about 29 tokens per second). Nothing was run on a real NVIDIA GPU on ARM64, including a DGX Spark: GPU detection, the CUDA llama-server, `--no-mmap` and the PyTorch CUDA 13 install are built from documentation. Image and video on the GB10 and vLLM on ARM64 are untested, and voice transcription runs on the CPU there.
- The Apple Silicon checks (MLX, mflux, ltx-2-mlx, Music on MLX, the packaged app, the microphone) were not re-run on the combined build. Lip sync has never run on the Mac, Stable Audio 3 does not run on the Mac yet, and the upscaler and the new engine builds have not been run there.
- MLX features on a Mac were not checked on macOS versions older than 26, and may not start there: the app carries the MLX library built for macOS 26. GGUF chat models do not use it.
- Voices and music were checked by measurement and read-back, not by listening. Lip sync is a preview and sung shots often have no usable take.
- Several downloads are gated by Hugging Face licences (Stable Audio 3, the FLUX.1 schnell base, FLUX 3 Image Klein, LTX); FLUX 3 Image Klein and the FLUX.1 [dev] Nunchaku pack carry non-commercial or revenue-limited licences.
- The upscaler was measured on Windows with an RTX 4090; on Linux only the quality tier has been run, under WSL2 on the same card. The quality tier's size limits for smaller cards come from memory measured on that card.
- Characters across shots on NVIDIA were checked by eye on one character and three shots: face, hair and clothes held, small details drift.
- TensorFold on Windows needs a binary you build or host yourself. On Linux, vision models fail to load without the CUDA 13 cuBLAS library. TensorFold 1.4.2, Splash 1.8.1 and MTPLX 3 have not been run on a Mac.
- MiniMax H3 video and the MiniMax-H3-Image row stay off in this release: its licence does not apply in several regions and a check on its machine-generated tag is open.
- The machine-made translations have not been read by native speakers; corrections are welcome.
