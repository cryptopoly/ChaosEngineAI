# Music and Audio

**Music and Audio** makes songs with vocals and lyrics, instrumentals, and sound effects. It runs on your computer;
nothing is uploaded. There are three screens in the sidebar: **Models**, **Studio** and **Library**.

It needs an Apple Silicon Mac, or Windows or Linux with an NVIDIA card.

## Install the pack and the model

Open **Music and Audio > Models**. Each row says whether it fits your computer; **Best fit** marks the pick of each model
family. The first card names the song model for your computer, with its licence, its pack and its download in that order. If
no song model fits, the card says so and names the sound model that does. Two things are needed, once:

1. **A model**, with **Download** on its row. Some rows first show **Accept licence**.
2. **The pack** that runs it. The first card or a banner offers **Install the music pack**, **Install the ACE Music pack**
   or **Install the sounds pack**, with its size and the model that needs it. Each pack has a folder of its own, so it
   cannot disturb the rest of the app. If it fails, the notice says why, with the log and **Retry**.

| Model | Makes | Download | Good to know |
|---|---|---|---|
| [ACE Music](https://acemusic.ai) V1 Flash | Songs in 30 languages, instrumentals | about 9 to 11 GB, only the files your computer loads | The recommended one. It really sings the lyrics. From 8 GB of graphics memory; smaller cards take longer. |
| ACE-Step 1.5 turbo | Songs, instrumentals | 10.1 GB | Very fast. Often leaves the lyrics unsung. Uses about 23 GB on a Mac. |
| ACE-Step 1.5 XL turbo (large) | Songs, instrumentals | 20 GB, plus turbo | For Macs with 64 GB of memory, or an NVIDIA card with about 15 GB free. |
| Stable Audio Open Small, Stable Audio Open 1.0 | Sound effects, loops | 2.6 GB, 5.7 GB | Hugging Face asks you to accept the licence. |
| Stable Audio 3 | Sound effects, short music, loops | 3.5 to 10.4 GB | NVIDIA only. Hugging Face asks you to accept the licence. |

The first ACE Music track on an NVIDIA card takes some minutes longer, because the model is prepared for your card
once.

## Make a track

Open **Music and Audio > Studio**. If the pack or the model is missing, the screen says so with one button that takes
you to the right place.

- Pick the model at the top.
- **Song** or **Instrumental**. Instrumental hides the lyrics box.
- **Describe the music.** Up to 512 characters, for example "warm lo-fi hip hop, vinyl crackle, mellow piano,
  85 bpm". Describe the sound, not an artist. If the text names a known artist, a warning says that can
  produce a copy of their style. It does not block you.
- **Title**, if you want one, and **Save to**: the Music and Audio Library only, or also a folder of your own.
- **Lyrics** (songs only). Up to 4,096 characters; ACE Music counts the description too. A longer text stays in the
  field, and the count says by how much it is too long. Mark sections with `[verse]` and `[chorus]`. A song needs lyrics;
  if you have none, switch to Instrumental.
- **Length.** 15 s, 30 s, 1 min, 2 min, or **Custom** for 10 to 600 seconds. ACE Music treats the length as a target:
  with only a few lines of lyrics the song can end sooner.
- The estimate (time, memory and disk; see [Studio layout](studio-layout.md)) and **Make track**.
  Cmd or Ctrl plus Enter does the same.

**Options** holds the things you change less often. Its summary line shows the current values.

| Option | What it does |
|---|---|
| BPM | 30 to 300, or Auto. |
| Key | A major or minor key such as "A minor", or Auto. |
| Variations | 1, 2 or 4 tracks per run. Each one adds the same time again. |
| Seed | Random by default. The same seed with the same settings gives the same file. |

**Expert** holds **Add a machine-readable AI tag** (see [The AI tag](#the-ai-tag)) and **Unload the model after this many
idle minutes** (0 keeps it loaded). The output is always FLAC, 24-bit, 48 kHz, stereo.

### Sounds

Switch the Studio to **Sounds** to make effects and loops: **Describe the sound** (up to 300 characters, English works
best), choose the length, tick **Make it a seamless loop** if you need one, and press **Make sound**.

### What you get

Each finished track appears with a waveform player. Every track is saved to the Library on its own. If it cannot be saved,
for example because the disk is full, the Studio and the Library say so and keep it: free some space and press **Save
again**. On a full disk, do that before you close the app. The buttons are:

- **Open in Library.**
- **Again:** the same settings with a new random seed.
- **Vary:** the same settings with the next seed.
- **Send to storyboard.** See [Studio Projects](storyboard.md).

## Time and memory

- The estimate above **Make track** is for your computer; after the first run it is **Measured**.
- The first track after the app starts takes longer, because the model loads.
- Before a run the app checks that enough memory is free. If not, it offers **Use a shorter length** or says what to
  unload.
- An idle music model is unloaded when an image or video job needs the memory, and after the idle minutes set in
  Expert.

## Cancel and the queue

**Cancel** stops a track while it is being made. Music shares one queue with images, video, films and agent jobs: one
heavy job runs at a time, and yours starts after the one ahead of it. If the page is loaded again in the meantime, the
Studio shows the running track again, with **Cancel**, and what you had typed. Each window shows and cancels only its own
tracks.

## The Library

**Music and Audio > Library** keeps every track and sound effect. Each card has a player, the style prompt, the tags and
these actions:

- **Rename.** Edit the title in place.
- **Add tag** and remove a tag.
- **Make another like this.** Opens the Studio with that track's settings filled in, ready to change.
- **Send to storyboard.** A track goes to a film's Music lane, a sound to its Effects lane.
- **Reveal file.**
- **Delete**, with a confirmation. You can select several cards and delete them together; only cards that are shown count.

You can show all, only music or only sound effects, search titles, prompts and tags, and sort. Files are in
`~/.chaosengine/music/library/` as `<id>.flac` with a `<id>.json` beside it.

## The AI tag

Every track carries a machine-readable tag in the file's metadata: the app version, the model, the seed, the
length, BPM and key when given, the style prompt, and `machine_generated: true`. Lyrics and local paths are
never written into the file.

The tag is on by default. For private use, turn it off under **Expert** with **Add a machine-readable AI tag**. The
Expert summary then reads "AI tag off".

## Rights in lyrics

You are responsible for the rights in lyrics you type. The Studio says so under the lyrics box. Write your own
lyrics, or use words you may use. Describe a sound instead of naming an artist.

## Licence

- **ACE Music V1 Flash** is free to use commercially while you earn under US$500,000 a year; its row lists the other
  terms.
- **ACE-Step 1.5** code and weights are MIT.
- **Stable Audio** models have Stability AI's community licence, which limits commercial use.

Check that a track is original before you publish it, and say clearly when AI was involved.

## Troubleshooting

| What you see | What to do |
|---|---|
| "The music pack is not installed yet." | Open **Music and Audio > Models** and press **Install the music pack**. |
| "The ACE Music pack is not installed yet." | The same page: **Install the ACE Music pack**. |
| "There is not enough free memory for this track. Try a shorter length." | Close other large apps or unload an image or video model, then press **Use a shorter length** or **Retry**. |
| "Music needs an Apple Silicon Mac or an NVIDIA GPU." | Music does not run on this computer. |
| "The music pack could not be installed." | Read the sentence below it, open the log if there is one, then press **Retry**. |
| "No song model fits this computer." | Songs need more memory than this computer has. Where a sound model fits, the Studio offers **Switch to Sounds**. |
| "… is finished but could not be saved." | Free some disk space, then press **Save again**. |
| "The backend did not answer." | Check that the app's backend is running, then try again. |

For the same tool for agents, see [Agent bridge](../features/agent-bridge.md) (`make_music`, `make_sound`). For the
backend facts, see [Music backend](../features/music.md).
