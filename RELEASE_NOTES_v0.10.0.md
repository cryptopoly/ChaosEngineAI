## What's new in v0.10.0

### Highlights

- **Studio Projects (beta): make a film on your computer.** Say what film you want and work through eight steps: Overview, Style, Cast, Shots, Pictures, Clips, Timeline and Export. Every step shows what to do next, every picture and clip is kept, and you pick what the film uses. Export an MP4 at 16:9, 9:16, 1:1, 4:5 or 3:4, up to 4K.
- **Do the rest for me.** One button in a film does every step that is left, with a chat model on your computer as the writer, and stops before Export so you see the film first. You see the steps, the models and the time before you start. It is new and can get stuck; the film is always saved and every step works by hand.
- **Films from a song.** Attach a song and the app cuts the shots to its sections and beats, writes the lyrics as captions and, if someone sings on screen, makes lip-sync clips.
- **Recommended models.** On a new computer the Dashboard starts with "Start here" and names the chat model to get. The Studios name the model they recommend for this computer, with the reason. On the Models pages every row says whether it fits before you download, and **Best fit** marks the pick of each family.
- **Install buttons for the engines.** Settings > Accelerators, the Studios and the Models pages install what a model needs, stable-diffusion.cpp included, on Mac, Windows and Linux.
- **Better on 16 GB.** FLUX 3 Image Klein in 4-bit (6.3 GB download, about 7 GB of memory) makes pictures on a computer with 16 GB, and ACE Music V1 Flash runs from 8 GB of graphics memory.
- **Music and sound effects.** Songs with lyrics or instrumentals, 10 to 600 seconds, with ACE Music V1 Flash or ACE-Step 1.5, on Apple Silicon and on Windows and Linux with an NVIDIA card. Stable Audio makes sound effects.
- **Voice calls, dictation and cloned voices**, all on your computer, with one Voice setup card that installs what is missing.
- **Let an agent drive the app.** An optional MCP endpoint (off until you switch it on in Settings > Integrations > Agent access) lets an agent such as Claude Code make images, video, speech, music, sounds, lip-sync shots and films, with 28 tools, on the same queue as the Studios.
- **Upscale video and images.** A fast video tier that stays close to the original, an optional quality tier for NVIDIA cards with 12 GB or more, and 2x or 4x for a picture.
- **Windows and Linux with an NVIDIA card are first-class.** CUDA llama.cpp, LTX-2.3 and LTX-2.5 video, FLUX 3 Image Klein, GPU speech-to-text, natural voices, music, TensorFold and vLLM (in WSL2 on Windows, in its own environment on Linux).
- **Linux ARM64 and DGX Spark** packages, with the GPU detected on shared-memory machines (see "Known limits").
- **Nine translations** cover every screen, and a Klingon one is there as an experiment.

### Chat

- **Waiting on a tool job** shows a live progress line with the elapsed time and the time left. Messages and tool calls show their times.
- **Voice** in the chat header sets the voices for reading aloud, for calls and for a backup, and what dictation does. **Call** opens a hands-free conversation.
- **Skills**: import a folder or zip under Settings > Skills. They are scanned on import, off by default, and a High-rated skill needs an "I read the findings" confirm before you can switch it on. Each chat has its own switch under **Settings** in the composer.
- **Retry on an earlier reply** asks first when later messages would go, and says how many.
- **Launch settings** show one memory bar (in use now, model, cache, limit) for every engine, notes on each slider, and four presets. Mixture-of-experts models can keep their expert weights in system RAM ("Experts in system RAM"), and llama.cpp can keep its cache at q8_0 or q4_0.
- **Cancel** ends a load at once, together with everything it had started.
- **Compare and HTML Challenge** judge each model's memory on its own.
- **Licence chip** on text, image and video models: the licence name with a link, whether commercial use is allowed, and **Gated** when Hugging Face asks you to accept it first.
- New models include Qwen 4 35B A3B, gpt-oss 20B and 120B, Nemotron 3.5, Gemma 4 QAT with its drafter, Ternary Bonsai 2.5 27B, Flint 1.1, MiniCPM5 15B and Nanbeige 4.3 3B. Added in the last days: Nemotron-Labs Cascade-3, a preview of Mistral 5 Nano, Agent-Venus and a smaller file of Muse Glimmer 1.5. Their pages show the size and whether they fit.
- On an NVIDIA PC the launch settings offer **Install CUDA build** for llama.cpp.
- **Terminal chat**: `chaosengine-cli chat` chats with a model in the terminal.

### Studios

- **Calmer Image and Video Studios**: the default view holds what a first-time user needs; **More options** and **Expert** hold the rest. A line above Generate shows time and memory, tagged Measured or Estimated. A run can be put away with **Hide** and goes on.
- **Size buttons** in both Studios; sizes past a model's limit are greyed out with the reason.
- **Reference images** in Image Studio (up to 4, for models that take them) and a **start image and optional end image** in Video Studio (LTX-2.3 and LTX-2.5).
- **NVIDIA video**: LTX-2.3 and LTX-2.5 in 4-bit (LTX-2.5 is gated on Hugging Face) from text or a start picture, with sound, and Kandinsky 6.0 Lite. The fast LTX models run once per step.
- **New picture models**: FLUX 3 Image Klein, Qwen-Image-2.1 Turbo, Ideogram 4.6 dev for written text in pictures, MOSS-Image SFT, and Nunchaku FLUX.1 (NVIDIA; you install its package yourself).
- **MiniMax H3** (video and pictures) stays hidden until you confirm its licence under **Models with territory limits** on Images > Models or Video > Models: it may not be used in every country.
- **Cancel keeps what is finished**: the pictures of a batch that were done stay in the gallery.
- **Upscale an image** 2x or 4x from the Gallery, the Studio or a file.
- Removed: **Enhance** (the button, the auto-enhance switch and the prompt enhancer). Video prompts are sent as typed.
- Removed: **Mochi 1** from Video > Models, since its repository is no longer on Hugging Face. A copy already downloaded still runs.

### Voice, music and sounds

- **Voice Studio** has **Speak**, **Voices** and **Transcribe**. Speak shows only what the chosen voice can do and saves every clip to the Library. Voices lists every voice on this computer and is where you clone or design one.
- **One Voice setup card** (Voice > Models) shows what each task can do on your computer and what it still needs, with one Install.
- **Speech to text**: Parakeet, Whisper, Nemotron and Cohere Transcribe, with more models on an NVIDIA card. Word timings, speaker labels, several files at once, and TXT, SRT and VTT export.
- **Natural voices**: Qwen3-TTS, Chatterbox, VoxCPM2 and Orpheus, with cloning and voice design on the models that can. Cloned speech is always labelled and watermarked.
- **Music and Audio**: a Studio for songs and sounds, a Library with rename, tags and filter, and a prompt-free AI tag in the FLAC file with a switch for private use. The music and sound packs install from Music and Audio > Models. Several models ask you to accept a licence first.

### Lip sync (preview)

- Give a clip a vocal and a start image and LTX-2.3 makes the mouth follow the audio. It works in Video Studio and per shot in a film. On an NVIDIA card it needs about 22 GB of free graphics memory.
- Each shot can make several takes and keep the best by a sync score. The score comes from an optional add-on (about 90 MB, "Install sync scoring"); without it, take 1 is used and the panel says so.
- Singing works only partly: a sung shot often has no usable take.

### Video upscaler

- Open **Upscale** under Video, or press **Upscale this** on a clip in the Video Gallery: 2x or 4x, or 1080p, 1440p or 2160p when the clip's size allows, with deinterlacing, cancel and resume. Sound is carried over.
- **Fast** (default, Real-ESRGAN, a download under 100 MB) stays close to the original, smooths fine texture and can shimmer. **Fast, stronger clean-up** is slower.
- **Quality** (optional, FlashVSR+ Turbo, about 10 GB to download on Windows and 13.5 GB on Linux, 20 GB free disk): **NVIDIA only**, **12 GB or more**, up to 1080p on 12 GB and 1440p with 20 GB. No 4K and no Mac. It invents detail: it can change faces and gets changing text wrong, so for family tapes use a fast tier.
- A job that would come out with missing frames fails and says so.

### Studio Projects and the agent bridge

- **Overview** holds the brief, the length, the size and every model the film uses. The writer can tidy up the brief, suggest the shots and the cast, and write the style; it changes your words only when you say so.
- **One picture per character**, used in every shot they are in, so a face stays the same. Lines are said by the people in the clip when the clip model makes sound, or spoken by a voice you choose.
- **Draft and full size**: make small, quick clips first, keep the ones you like, then make those at full size.
- **One music track** under the whole film, a little longer than the film and faded out. Clips are asked for the sound of the scene only.
- **Timeline** with lanes for voice, effects, music and titles, music that gets quieter under the voice, and captions made from the voice.
- **Export** checks the film first, matches the colours of the shots, can export another shape or a larger size, resumes after a break, and writes captions, separate audio lanes and a cut for a video editor (.otio).
- **Board** shows the film as cards you can move around; **Editor** cuts your own files into a film without any model.
- An AI label (a metadata tag, always on when a film uses a cloned voice) and `.chaosfilm` bundles for sharing and backup. Pictures, clips, voices and music can be sent to a film from their galleries.
- The agent bridge serves an `AGENTS.md` guide. Files can be sent in and fetched out for an agent on another computer. A Studio's Cancel stops only its own job.

### Engines and accelerators

- **stable-diffusion.cpp installs from the app** (build 1352): Mac (Apple silicon, macOS 26 or newer), Windows and Linux x86_64 (on both a CUDA build for NVIDIA cards, about 1 GB, or a Vulkan build for other cards; Linux needs Ubuntu 24.04, Debian 13, Fedora 40 or newer). Your own build is never touched.
- **llama.cpp b13852.** Settings > Accelerators installs the CUDA llama-server on Windows and Linux; every archive is checked before it is used.
- **TensorFold 1.5.1** as a text engine on Apple Silicon and on Linux with an NVIDIA card. Windows has no published build; you can point the app at your own.
- **Splash 1.9.3** (Apple M3 or newer, macOS 26.4 or newer) speeds up some GGUF chat models with speculative decoding. **MTPLX** is now version 3.
- **vLLM** installs from the app: 0.36.0, in its own environment on Linux and in your Ubuntu distro on Windows ("Install vLLM in WSL").
- **GPU runtime versions are fixed** on Windows and Linux: Install GPU runtime installs the set the app was tested with (torch 2.15.0, diffusers 0.44.0, transformers 5.24.1) instead of whatever is newest that day.

### Linux ARM64, DGX Spark and Linux NVIDIA

- **Linux ARM64 packages** (`_aarch64.AppImage`, `_arm64.deb`) with the Python runtime and a CPU llama.cpp, so GGUF chat works on the CPU out of the box.
- **CUDA llama-server on Linux** (ARM64 and x86_64): an Install button in Settings > Accelerators when `nvidia-smi` is present. The app uses it only when it sees a CUDA device; otherwise the CPU build stays.
- After an NVIDIA driver update the card stops answering until the computer restarts. The app now says so instead of reporting that there is no card.
- **Shared-memory GPUs** (DGX Spark GB10, GH200): the app reads system memory, detects the GPU and sizes estimates against the shared pool. llama-server loads with `--no-mmap` there (`CHAOSENGINE_LLAMA_MMAP=1` keeps mmap).
- The GPU runtime install picks the PyTorch build that matches the CPU and driver (CUDA 13.0 first on ARM64 and on drivers 580 and newer), which also helps RTX 50-series cards.
- Testers can run `scripts/linux-gpu-check.sh`; it writes a report on your computer and uploads nothing.

### Windows

- The app now ends `llama-server` and the other workers if the backend is killed from Task Manager, and no longer hangs on the first music or lip-sync load.
- Unloading an image or video model gives its memory back, Wan 2.2 TI2V 5B no longer uses up the system's memory on load, and a GPU runtime install no longer leaves the backend unable to start.
- **Updating the GPU runtime** keeps the CUDA build of PyTorch. Before, two helper packages could put the CPU build in its place, and the app then downloaded 2 GB again to repair it. A file that another program holds for a moment no longer leaves a package at its old version: the app tries it a second time. On Windows, parts the app has open are moved aside before they are replaced: before, an update of an older runtime could stop halfway and leave lip sync without a package it needs.
- **vLLM in WSL** follows the Thinking switch and the sampling settings of a chat. Before, a model could go on thinking with Thinking off, and a short reply came back empty.

### The app and backend

- The app starts the backend again when it dies on its own, up to three times a minute; then the offline banner shows the reason and **Restart backend**.
- One copy of the app at a time: a second launch focuses the open window.
- Faster start, and faster model loads.
- On an NVIDIA card, loading a GPU model unloads other GPU models.
- Moving the data folder copies each film's media.

### Settings, Server and languages

- Server > Activity shows a timeline per model and an event list; it replaces the Logs page. `chaosengine-cli server-events` streams them.
- 110 % and 125 % UI scale, stronger borders for fields and buttons, and a clean-up panel in Settings > Disk usage. In a narrow window the sidebar becomes a top bar with a menu.
- The sidebar keeps only the active group open (a switch in Settings keeps every group open).
- The language you choose and the clock format are now saved. The translations are made by machine; corrections are welcome.
- API keys are masked on screen with a Reveal control, and Hugging Face usage reporting is off by default (set `HF_HUB_DISABLE_TELEMETRY=0` to opt back in).

### Security

- The WSL bridge no longer allows command injection; agent image and audio inputs are held to uploads and outputs; llama-server runs with a per-start key and no web UI; development-server origins are allowed only in a development run; ffmpeg is restricted to a protocol whitelist, and archive entries with backslashes or drive letters are refused.
- If you run the app behind a web server (reverse proxy), it no longer hands the API key to requests that server passes on. Set `CHAOSENGINE_BEHIND_PROXY=1` there; the server mode guide has an example.
- Images and videos made from an input image no longer carry the full local path (and the account name) in their embedded settings.
- The Hugging Face token and remote provider keys are saved in `secrets.json` in `~/.chaosengine`, so they stay on the computer when the data folder is moved into a synced folder. They are still plain text. Existing keys are moved on first start, and an older version of the app will ask for them again. Remote providers now survive a restart.

### Fixes worth knowing

- A chat whose model cannot load now says why instead of "Internal Server Error".
- The model library follows a moved Hugging Face cache, and models in folders you added run everywhere.
- Benchmarks and Conversion no longer invent figures: the constant Quality 100 % is gone and task accuracy scores the answer the model rates highest.
- Paused Hugging Face downloads go on from where they stopped. Two models that share one repository are downloaded and deleted each on their own.
- The OpenAI-compatible `/v1/chat/completions` no longer drops a trailing tool result, and takes `current-model` as the loaded model.
- The Thinking setting works on Apple Silicon models that see pictures, and their reasoning is no longer shown as the answer.
- **Voice on a Mac**: English quick voices and cloned voices work again with a voice runtime installed since 17 December. If yours has the fault, Voice setup offers the update.
- **Dictation on an NVIDIA card**: if you added the GPU speech-to-text part in an earlier version, Voice setup offers its update. Until then dictation uses Whisper.
- Galleries show saved items at once instead of after the model catalogue.

### Upgrading

- **Pictures and video on an NVIDIA card**: a GPU runtime from an earlier version lacks parts that are now needed, so Image Studio or Video Studio says that the engine is not installed. Click **Install GPU runtime** once. From v0.9.9 this also fetches the tested PyTorch, about 2.5 GB in all; when the PyTorch you have is the tested version, it stays and only the smaller packages are fetched.
- **Video on a Mac**: LTX models on their own MLX engine run as they are. The other video models, and the video upscaler, ask for **Install GPU runtime** once, because they now need one more package (torchvision).
- **The Prompts page** (it was under Tools) is removed. Templates you wrote stay in `prompt_templates.json` in the app's data folder (`~/.chaosengine` unless you moved it), so you can copy the texts.
- **Plugins are removed** and **Fine-Tuning is hidden** (turn on Settings > General > Appearance > Show experimental tabs to see it). **Enhance** is removed.
- **Logs** is now Server > Activity; old links redirect.
- Cache strategy ids `chaosengine` and `rotorquant` load as `turboquant`.
- Nunchaku and some other NVIDIA-only rows are hidden on Apple Silicon.

### Known limits

- The NVIDIA features were tried on one 24 GB card, under Windows 11 and Ubuntu. RTX 50-series, cards below 24 GB, and AMD or Intel cards have not been tried. Most new features were run from the source tree rather than the installed app.
- **Linux ARM64 is experimental.** It was tested in a virtual machine without a GPU: install, start and a GGUF chat on the CPU. Nothing was run on a real NVIDIA GPU on ARM64, including a DGX Spark: GPU detection, the CUDA llama-server, `--no-mmap` and the PyTorch CUDA 13 install are built from documentation. Voice transcription runs on the CPU there.
- Nemotron-Labs Cascade-3, Mistral 5 Nano (preview), Agent-Venus and the smaller Muse Glimmer 1.5 file are listed with their size and licence checked, but we have not run them.
- Installing stable-diffusion.cpp from the app is new. If its programs do not start on your system, the app says so.
- MLX features on a Mac were not checked on macOS versions older than 26, and may not start there: the app carries the MLX library built for macOS 26. GGUF chat models do not use it. Stable Audio 3 does not run on the Mac yet.
- The version of ACE Music V1 Flash in this release made songs on Linux; it was not run on Windows. ACE-Step 1.5 was run on Windows.
- Voices and music were checked by measurement and read-back, not by listening. Lip sync is a preview and sung shots often have no usable take.
- Several downloads are gated by Hugging Face licences (Stable Audio, the FLUX.1 schnell base, FLUX 3 Image Klein, LTX); FLUX 3 Image Klein and the FLUX.1 [dev] Nunchaku pack carry non-commercial or revenue-limited licences.
- Characters keep their face, hair and clothes across shots, but small details drift.
- TensorFold on Windows needs a binary you build yourself. On Linux, vision models on it fail to load without the CUDA 13 cuBLAS library.
