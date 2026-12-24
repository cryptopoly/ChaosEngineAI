# Voice

Voice in ChaosEngineAI runs on your computer; nothing is uploaded. It covers dictation and read-aloud in Chat, voice
calls with the loaded model, and Voice Studio for speaking text, choosing voices and transcribing files.

**Voice** in the sidebar has three pages: **Models**, **Studio** and **Library**. One rule says where things live: **a
model is on Voice > Models, a voice is on Voice Studio > Voices, and the voices Chat uses are chosen in Chat, under
Voice.**

## Voice > Models

![Voice > Models](../screenshots/voice-models.png)

### Voice setup

The card at the top installs what voice needs that is not a model you choose, in a folder of its own, so it cannot
disturb the rest of the app. It lists what voice can do on this computer (**Quick speech**, **Natural voices and
style**, **Clone or design a voice**, **Speech to text on GPU**, **Voice calls**) and what each one still needs.

1. Pick **Full for this GPU** or **Basic: quick voices**. The card shows the size of each. **Choose parts** lets you
   pick them one by one.
2. Press the install button. Later, **Install what is missing** adds the rest.

When the voice runtime needs an update, the card shows it in a row of its own with **Update** and the most it can
download. An update never brings a model along. When an install or update fails for want of a network, of room on the disk
or of a package for this computer, the card says so; the command that failed is under **Details**.

The optional parts are tick boxes. Tick one to install it, untick it to remove it:

- **Quick voices (Kokoro)**: fast voices that need no graphics card.
- **Mandarin Chinese quick voices**.
- On Windows and Linux with an NVIDIA card: **Natural voices, cloning and design on this GPU** and **More accurate speech
  to text on this GPU**.

**In memory now** names the voice model that is loaded, with **Unload** and the idle minutes after which it is freed.
**Troubleshooting** has **Reinstall** and **Remove voice runtime**. Remove asks first; your downloaded models, cloned
voices and the Library stay.

The first time you use the microphone, your computer asks for permission.

### Speech to text

These models turn speech into text for Dictate in Chat, voice calls and Transcribe. The recommended one for your
computer is at the top; **All models** shows the rest. Each has its languages, size and licence, **Download**, and
**Use as default**. A model you pick but have not downloaded downloads before the first file.

| Computer | Models |
|---|---|
| Any | Whisper Large v3 Turbo, Small and Base (99 languages; Small and Base can also translate into English) |
| Apple Silicon | Parakeet TDT 0.6B v3 (25 European languages, very fast), Nemotron 3.5 ASR (40 languages), Cohere Transcribe 2 and 2 Nano (14 languages) |
| NVIDIA card, with the GPU part | Qwen3-ASR 1.7B and 0.6B (30 languages), Fluid Speech Pro (25 European languages), Granite Speech 5.0 2B (6 languages), Nemotron 3.5 Transcribe 30B (40 languages, for very large cards) |

### Speech models

These turn text into speech. You can search, filter by what a model makes (natural voices, style, sound tags, cloning,
design) and sort. Each row has its download size, whether it fits this computer, and its status. A downloaded row has
**Use in Speak**, or **Browse voices** when the model only clones, and a **···** menu with **Delete model**. Deleting a
model never deletes a cloned voice or a Library item.

| Model | What it adds | Mac: download / memory | NVIDIA: download / graphics memory |
|---|---|---|---|
| Kokoro | Quick voices, fast on any computer. A part of Voice setup | 0.3 GB / under 1 GB | the same, no graphics card needed |
| Qwen3-TTS CustomVoice | Nine natural voices that follow a written style | 2.5 to 3.1 GB / 2.9 to 3.5 GB | 2.5 to 4.5 GB / 2.8 to 4.7 GB |
| Qwen3-TTS VoiceDesign | A voice from a written description | 3.1 GB / 3.5 GB | 4.5 GB / 4.6 GB |
| Qwen3-TTS Base | Cloning | 2.5 to 4.5 GB / 4.3 to 6.5 GB | 2.5 to 4.5 GB / 3.4 to 5.3 GB |
| Chatterbox-Turbo | An English voice that performs sound tags; clones from 5 s | 1.2 GB / 1.7 GB | 3.0 GB / 4.3 GB |
| Chatterbox Multilingual V3 | A voice in 23 languages with an Expression slider; clones | 3.2 GB / 3.7 GB | 3.2 GB / 4.6 GB |
| VoxCPM2 | Design or clone a voice in 30 languages | 3.2 GB / 3.8 GB | 5.0 GB / 6.6 GB |
| Orpheus 3B | Eight expressive English voices with sound tags | 3.6 GB / 4.2 GB | 3.6 GB / 3.9 GB |

The quick voices are fast on any computer. Among the natural voices on an NVIDIA card, Chatterbox-Turbo and Orpheus are
quicker than the Qwen3-TTS voices.

## Voice Studio

![Voice Studio > Speak](../screenshots/voice-studio.png)

Voice Studio has three modes: **Speak**, **Voices** and **Transcribe**. **Models** and **Library** at the top lead to
the other two Voice pages.

### Speak

Speak turns text into speech and keeps every clip in the Voice Library. Type or paste the text; a blank line starts a
new paragraph and `[pause]` adds a pause.

The **voice row** names the voice in use, its kind (Natural, Quick, Cloned, Designed) and what it costs. **Change voice**
opens the list, in five groups:

- **Recommended**: the best voices for this computer and your language.
- **Quick**: the Kokoro voices.
- **Cloned**: your cloned voices, and **Clone a voice**.
- **Designed**: a voice made from a written description. It changes on every run unless you set a seed; all sentences
  of one run are made with the same seed.
- **More**: the other natural voices, and **Get more voices**.

Below it are the controls that voice has: **Style**, sound tags, **Speech language**, **Expression**, and **Speed**.
**Advanced** holds the pitch, the seed and, for some cloned voices, **Follow the voice sample closely**. The app offers
only what the voice can do.

**Generate audio** makes the clip. A finished clip has **Send to storyboard**, which puts it in a film project. Its
line names the **seed** it was made with, and **Use this seed** makes the next one with the same.

A text of several paragraphs is spoken part by part, all with one seed. If a part fails, or you press **Cancel**, the
finished parts are kept: **Continue** goes on from the next one, and **Save what is done** makes a clip of what is there.
The text and a run that is going stay when you open another page; the text also stays when the page is loaded again.

### Voices

**Voices** lists every voice on this computer, filtered by kind and language. Each row has a sample button, badges for
where it is used, and **Use in Speak**. At the top are **New cloned voice**, **Design a voice** and **Get more voices**.

### Transcribe

Choose the model and the language, then record, or drop audio and video files (WAV, MP3, M4A, FLAC, OGG, MP4, MOV and
more; several at once is fine). **Label speakers** marks who says what. **Translate to English** works with Whisper
Small and Base.

A recording ends by itself after 15 minutes, and when you leave the page; it is transcribed all the same. The list goes
on while another page is open. A file that failed or was cancelled can be tried again.

Click a time or a word to play from there and double-click a line to edit it. Export as TXT, Markdown, SRT, VTT or
JSON, or send the transcript to a chat. Transcripts are kept in the Library. A change or a transcript that could not be
saved, because the disk is full for example, stays on the page with the reason until it is saved.

### Clone a voice

**New cloned voice** makes a voice from a short recording. It needs an Apple Silicon Mac, or an NVIDIA card with the GPU
part of Voice setup, and a model that can clone.

Only clone your own voice or that of someone who gave permission; not public figures, children or people who have died.
Every clip is labelled as AI-made and watermarked, and neither can be turned off.

1. **Permission**: say whose voice it is and tick the statement.
2. **Sample**: 3 to 30 seconds of the same person speaking clearly; 10 to 20 seconds works best. Upload a WAV, MP3,
   M4A, FLAC or OGG file, or record it. Type its words, or leave them out: a downloaded speech-to-text model then
   writes them down. Without such a model the app says which one to download.
3. **Name**: the speaker's name, and a name for the voice if you want one.
4. **Model**: pick one, then **Save voice**. Beside the button stands what is still missing.

A recording ends by itself at 30 seconds. The form is still there, as you left it, when you come back from another page.

The permission record is kept with the voice. **Delete** removes the voice, its sample and the record. A local log,
`~/.chaosengine/voice/clone-audit.jsonl`, notes when voices are made, used and deleted, never the text. It is not
uploaded.

Agents and other computers cannot use cloned voices unless you allow it; [Agent bridge](../features/agent-bridge.md#scopes)
says how. Agents can never make a new cloned voice.

## In Chat

- **Dictation.** The microphone button in the composer: click it to start and to stop, or hold it while you talk. It
  is listening once the clock runs. A recording whose text did not come is kept, with the reason and **Try again**.
  With **Send the message as soon as dictation finishes** on, a message goes by itself only in the chat it was spoken
  in; if you opened another one meanwhile, the text waits in the message box.
- **Read-aloud.** A speaker button on every reply, or have every reply read.
- **Voice calls.** Press **Call** and talk. The app hears when you stop, the model answers out loud, and you can talk
  over it to interrupt. Every turn is saved in the chat.
- **Voice**, next to Call, holds the choices: the **Read-aloud** voice, the **Calls** voice, the **Backup** voice and
  the **Dictate** model, each with **Change**; whether every reply is read aloud; whether a dictated message is sent at
  once; the reading speed; the pause that ends your turn; and whether you can interrupt by speaking. **Install what is
  missing** gets what a call still needs.

The **Backup** voice reads when the chosen voice cannot speak, and Chat says so. A cloned voice can read replies aloud
but is not used in calls. A voice that starts slowly is labelled **Slow for calls**.

## Voice Library

The Voice Library keeps every transcript and every clip you made. Search it, show only transcripts or only speech,
filter by the kind of voice, and sort. Speech cards have **Play**, **Speak again**, which opens Speak with the same text
and voice, and, under **More actions**, **Send to storyboard**. Clips made with a cloned voice are marked as AI-made.

## For programs

- `POST /api/voice/speak` (JSON) and `POST /api/voice/transcribe` (a form) take a `runId` of your own, up to 64
  characters. `POST /api/voice/speak/cancel` and `POST /api/voice/transcribe/cancel` with the same `runId` stop that run
  and no other, waiting or running. The cancelled request answers 499, and nothing of it is saved.
- `GET /api/voice/speak/queue` names the run that is made now (`runningRunId`) and the first one that waits (`runId`).
- The answer of `speak` has the `seed` that all its sentences were made with; send it again for the same speech. The
  quick voices have none.
- With `save`, `transcribe` answers `saved`. When the Library cannot be written, the text comes back all the same, with
  `saved: false` and the reason in `saveError`. `POST /api/voice/library/transcript` saves it later: a form with the
  answer as a JSON file (`transcript`) and, if you like, the recording (`audio`).
