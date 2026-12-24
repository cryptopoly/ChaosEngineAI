# Studio Projects (beta)

Studio Projects turns a few words, a song or your own files into one film. It runs on your computer; nothing is
uploaded.

!!! note "Beta"
    **Do the rest for me** is new and can get stuck. The film is saved as it goes, and every step works by hand.

The idea: a film is a **project folder** of **shots**, **takes** and **sound lanes**.

- A **shot** is one scene: what we see, what moves, and a length.
- A **take** is one attempt at a shot: a picture, a clip or both. Making again adds a take. It never overwrites one.
  You pick which take the film uses.
- **Sound lanes** hold voice, effects and music under the clips.

You can change one shot without making the rest again. Nothing is made again by itself.

**Studio Projects** in the sidebar opens the list of your films. Open one and it fills the screen, with its steps in
one row: **Overview**, **Style**, **Cast**, **Shots**, **Pictures**, **Clips**, **Timeline** and **Export**. A music
video has two more, **Song** and **Lip sync**. Each step shows a short state, such as "3 of 4", and the line under the
row says what to do there. You can open any step at any time. **Board** and **Editor** are two other views of the same
film. Left and right arrow keys move between the steps.

Above the steps are **Projects** (back to the list), the writer (the chat model that writes when you ask, or **No
writer**), **Do the rest for me**, **Project settings** (the film's name), **Undo** and **Redo**.

## Start a film

Type what you want in **What film do you want to make?** and press **Start**. The app reads the length, the size and
the name from your words and opens the film's **Overview** with your words as its brief. Nothing renders until you ask.
The brief holds 4,000 characters. Near the limit a count shows, and a pasted text that was cut says how much was left
out.

You can also start by hand:

- **Blank or template** opens **New project**: **Name**, **Start from** (**Blank**, **Music video** or **Edit my own
  files**), **Aspect ratio**, **Resolution**, **Frame rate** and, folded away, **Models**. A size this computer cannot
  make clips at says so; **Overview** and **Do the rest for me** give the same answer.
- **Music video** starts with a song. See [Music videos](#music-videos).
- **Edit my own files** opens the **Editor**. Add your videos, pictures and a song in one go. They line up in the order
  you pick them; then trim, reorder and export. No model is needed. A file that cannot be read is left out and named;
  the others go in.

## Projects

The list shows your films as cards with their shots, length, format and status, such as **Ready to start**, **In
progress** or **Exported**. **Sort** orders them by last edited, name, created or length.
**Search projects** filters by name (press `/` to jump to it, Escape clears it).

- **Import bundle** reads a `.chaosfilm` file; you can also drop one on the list. The imported project gets a new id.
- **More actions** on a card has **Rename**, **Export bundle** and **Delete**. Delete removes the whole folder and
  cannot be undone. See [Bundles](#bundles-for-sharing-and-backup).

## Overview

Overview holds everything the film is set up with:

- **Your film.** The **Brief**, with **Tidy it up for me**: the writer suggests a better text, and it changes only when
  you press **Use this**. Below it the length (15 s to 5 min, or **Other** up to 10 minutes), the **Shot list**
  (**Automatic**, **None, free**, **Trailer**, **Dialogue scene** or **Music video**: the shape the writer gives the
  shots), the size (480p to 4K), the aspect ratio (16:9, 9:16, 1:1, 4:5 or 3:4) and the frame rate.
- **What it takes.** The time for the pictures, the clips and the music. **Measured** comes from takes this project
  already made here; **Estimated** is worked out.
- **The film so far.** The shots at a glance, **Play film** and **Go to shot**.
- **Models.** One place for every model the film uses: writer, pictures, clips, music, effects and the narrator's
  voice. **Automatic** takes the best one you have installed that fits this computer. When you choose a picture or
  clip model that cannot use pictures, a note names the recommended one. **Get a model** opens the right Models page.

A clip model has its own largest size. When the film is larger, its clips are scaled up when the film is joined. A
different frame rate is converted: frames are repeated or dropped, not made up.

## Do the rest for me

**Do the rest for me** is in the header of every film. It runs the steps that are not done yet, in order: the style,
the cast, the shots, the pictures, the clips, the music and the spoken lines. It stops before **Export**, so you watch
the film first.

1. Write the brief on Overview and have a picture, a clip and a chat model installed.
2. Press **Do the rest for me**. A window lists every step that is left, what it will make, the models it uses and
   about how long it takes. If a model is missing, it is named with a button to get it.
3. Press **Start**. Rendering is approved for up to the hours named there.

It takes the first picture it makes for each step and marks it **Writer's pick**. Pick another one at any time after
the run. Steps you finished yourself are kept: it does not make them again.

While it works, one status line with **Stop** shows on every step. Making, exporting and loading a chat model are off;
you can still edit text, the order and the cast. **Stop** lets the render that is running finish; nothing starts after
it. If it pauses, the line says why. **Carry on** goes on from the film as it is, also after the app was closed. When
what stopped it is put right by hand, the line says that too. When the shots stay too long or too short for the length
you asked for, it stops and names both lengths.

On a computer whose graphics memory cannot hold both, the chat model leaves for the renders and comes back when it is
needed.

## Style

Optional, but it makes the shots look like one film. Write the look in **The style in words**, or press **Write it from
the brief**. **Make 4 pictures** (or 6, 8 or 10) and pick one, or **Add a picture of your own**. **Go on without a style
picture** skips the step.

**How shots use the style**: **Automatic** sends the picture as a reference when the picture model takes one, until a
character has a picture. From then on the character's picture carries the look, and the shots get the style in words.
**Always as words** writes the look into each prompt, **Off** leaves the shots alone. The pictures on **Cast** are made
from the picked style picture either way.

## Cast

Characters and places are optional. A film without a named character works: a street, a crowd, a product.

**Suggest characters from the brief** lets the writer fill the cast; **Add a character** does it by hand. Give each one
a name and **How they look** (**Describe this character** writes it), then **Make 4 pictures** and pick one, or **Add a
picture of your own**. Every shot the character is in uses that one picture, so the face, the eyes and the clothes stay
the same.

- **In every shot** puts the character in all shots.
- **Voice** is the voice that speaks their lines: **Change voice**, **Hear it**, or **Pick voices for me** for all of
  them. **How … sounds in the clips** describes the voice for clip models that make sound.
- **Places (optional)** works the same way for a place the story returns to.

**Add a picture of your own** opens a picker with **This computer** (choose a file, drop or paste a picture), **Image
gallery** and **From a shot**. **Paste a path instead** is at the bottom. The picture is copied into the project.

## Shots

**Suggest shots** writes all shots from the brief, the style and the cast; later it reads **Redo all shots** and asks
first. **Add a shot** adds one by hand. The bar at the top shows whether the shots fill the length you chose.

Each shot has:

- a title and its length (**Shorter**, **Longer**);
- **What we see** and **What moves**;
- **In this shot**: who is in the picture;
- **Spoken lines**: **Add a line** and say who speaks it. A clip model that makes sound can say it in the clip;
  otherwise a voice speaks it on the Timeline;
- **Rewrite** and **Extend**, which the writer does when you ask;
- a lock. A locked shot is left out of everything that is made;
- move up, move down and remove.

A line such as "1 thing to look at" lists suggestions, for example that all shots are equally long. Nothing is blocked;
**Keep as is** puts one away.

## Pictures

One picture per shot, which its clip starts from. **Make a picture for the … shots without one** makes them all. On a
row, choose 1, 2 or 4 variations and press **Make pictures** or **More pictures**, then **Pick** the one for the film.
**Edit the words** changes the prompt. The references on the row show which style and cast pictures go in.

**All pictures and clips** opens every take of the shot, to compare two side by side, use one or discard the others.

## Clips

**New clips, every shot** sets **Draft** (small and quick, to check the motion) or **Full size** (for the film); each
row can differ. **Make a clip for the … shots without one** makes them all. On a row, choose the variations, make more
and pick one. A draft you like has **Make at full size**.

When a clip does not fit this computer's memory, the step says so and offers the longest length that does (**Shorten
to … s**), or the draft size. A clip that starts from a picture needs a clip model that takes one, such as LTX-2.3.

When a picture or clip did not render, its row says why in plain words, with the one button that helps (try again, free
some memory, get the model). The technical text is behind **Technical details**. A new take that failed is named too when the shot
keeps an older one.

**Sound in clips.** Some clip models make sound with the picture. In a film they are asked for the sound of the scene
only, never music: music inside a clip would start again at every cut. The film gets one music track under all its
shots instead.

### More settings

**More settings** on a row opens the shot's editor: where the clip starts from (**A new picture**, **My image**, **Last
frame of the previous shot** or **Text only (no picture)**), seed, trim, speed, sound level, references, **End frame**
(LTX-2 models only), **Vocal for lip sync** and **Import footage**. Import footage adds a take from an image (png, jpg,
webp) or a video (mp4, mov, webm), or from your galleries. The file is copied into the project.

### Older takes

A picture or clip you made before you changed the words, the style, the cast or the model is kept and marked: it may
not match any more. You decide whether to make it again. A shot that starts from the previous shot's last frame depends
on that shot.

## Timeline

Every lane in one place: **Clips**, **Clip sound**, **Voice**, **Effects**, **Music** and **Title**.

- **Make the score** makes the music from the brief, a little longer than the film, and fades it out at the end. Under
  **Music** you can write the words yourself, make 1, 2 or 4 takes and press **Use this**.
- **Voice**: **Speak the lines** speaks the lines written on Shots, each in its character's voice. You can also add a
  line from the Voice Library.
- **Sound layers** sets the levels of voice, clip sound, ambience and music, evens out the clips' own sound, and makes
  the music quieter under the voice (**No dip**, 6, 10 or 14 dB). **Make the ambience** puts one bed of background sound
  under each scene.
- **Effects**: describe a sound, choose the seconds and make it at the playhead.
- **Show the title at the end** adds the film's title.

**Render preview** builds a small, fast version. After you change something the screen says it is out of date. Shots
with no clip yet are left out.

Drag a sound to move it, or its ends to trim it. The plus button on a lane adds audio. Select a clip to change its
gain, fades, trim, **Duck under voice**, **Loop to fill** and **Anchor**, which ties it to a shot so that it moves with
it. A clip whose file is gone shows **Missing** and **Relink**. Space or K plays and pauses, J and L jump 5 s, left and
right move 1 s.

### Captions

Open **Captions** on the Timeline (it starts closed).

- **Make from voice** listens to your voice clips and writes one caption per sentence. It needs a speech to text model
  (Voice > Models). Running it again replaces the captions of those clips; captions you added by hand stay.
- Captions made from a clip **move with that clip**. A caption whose words you trimmed away shows **Trimmed away** and
  is left out.
- Edit the wording in the box, **Remove** a caption, or **Add at playhead** for a line of your own (two seconds long).
- **Write .srt** saves the captions right away, without a render.

## Export

**Check** at the top lists what stops the export and what is worth fixing, each with a button to the right step. Only
the first kind blocks it: otherwise the button reads **Export anyway**. A film of your own files is not asked about style,
and its fixes lead to the **Editor**.

- **Shape** is the film's aspect ratio. **Export in another shape** reframes the shots: they are not made again, so the
  edges are cut or padded.
- **Upscale**: **Same size**, **1440p** or **2160p (4K)**. **Standard stretch** adds pixels, not detail. **Sharper**
  uses the Upscale add-on (Video > Upscale).
- **Loudness target**: -16 LUFS suits web video. Empty leaves the mix as it is.
- **Title and end cards**, 1 to 5 seconds each. Cards and burnt-in captions are drawn in a font on this computer that has
  the letters of their text, in any script. When no font has a letter, **Check** names it before you export.
- **Colour** matches each shot to its scene, with a grade and grain. Your clips are not changed; turn it off any time.
  A film of your own files starts with the matching off.
- **Captions and extras**: the AI tag, an **SRT file**, **Burn in** (captions drawn into the picture) and **Audio lanes
  as separate files**.
- **Export MP4.** When it finishes you see the size and length, with **Reveal file**, and the other files it wrote.
- **Export for an editor (.otio)** and **Project bundle** (below).

The files carry the film's name in its own letters; only what a file name cannot hold is left out.

The film is made from each take's measured length. Crossfades shorten the film by their length. Exports run one at a
time.

### The AI label

**Add a machine-readable AI tag** is on by default. It is a tag in the MP4 with the app version, "machine generated",
the model names and a hash of the project's id and name. It holds no prompts and no folder names. A film that uses a
cloned voice always gets the tag.

A film with nothing generated in it gets no tag: no picture, clip, voice, music or sound in it was made by a model.
**Check** and **Captions and extras** say so. A clip the app makes from your own picture counts as generated. A file
the app made counts wherever you add it from, as long as it still carries the app's own mark or comes from one of the
app's libraries.

### Resuming a long export

While an export runs the app asks the system not to sleep, and a long one ends with a system banner. If the app is
closed mid-export, or you cancel it, the step shows how many shots are done, and **Resume export**. It reuses every
finished shot and makes only the rest.

An export that stops at one shot names it by its place and title, and says when its file cannot be read. **Technical
details** holds the raw text.

### Exporting for an editor

**Export for an editor (.otio)** writes the cut as an OpenTimelineIO file: the clips, each shot's own sound and a track
per sound lane. A still picture becomes a clip on that picture, as long as it is held. Crossfades become dissolves.
Each clip links to the file in your project folder, so it opens on this computer; to open it elsewhere, copy the
project's `media/` folder and relink. Gain, fades and ducking are written as notes on each clip, because the format has
no field for them. Editors read a shot with a changed speed differently; the app warns about it. Check the result in
your editor.

### Lane stems

With **Audio lanes as separate files** ticked, an export also writes one WAV per lane that has clips, each as long as
the film (48 kHz stereo). A stem has its clips' gain, fades, trims and positions, but no ducking and no loudness change.

## Music videos

**Music video** opens the film on its **Song** step.

1. Attach a track from the Music and Audio Library or an audio file (WAV, FLAC, MP3, OGG or M4A), with the lyrics if you have
   them.
2. Answer **Does someone sing on screen?** Then **Cut the song into shots**: to its sections and beats, or, with
   singing, into shots short enough to lip-sync.
3. Go through **Style**, **Cast**, **Shots**, **Pictures** and **Clips** as in any film.
4. **Lip sync** lists which shots sing. Its button makes their clips and opens **Clips**, where you follow them. A
   separate vocal track (a stem) follows best. A shot does not have to sing; a sung clip is 3 to 8 seconds long and
   makes 3 takes, which the time counts.

Only some clip models can lip-sync, such as LTX-2.3. In a film where a shot has a vocal, **Automatic** takes one that
can, and makes every clip of the film with it. When none is on the disk, or the one you chose cannot, **Do the rest**,
**Clips** and **Lip sync** say so before anything is made and name the model to get or choose. When none can run on this
computer, **Film without lip sync** takes the vocals off the shots; Undo brings them back. Until then a run leaves these
shots out, their pictures too, and makes the others.

## Board and Editor

**Board** shows every shot, character, place and style as a card you can drag anywhere. **Order all shots** sets the
film's order from where the cards are: left to right, then top to bottom. **Add pictures** turns pictures into shots,
characters, places or styles. **Keys** lists the keyboard.

**Editor** is the quick cut: trim a clip (its start stays before its end), **Split at playhead**, choose how it comes in
(a cut or a crossfade), move it earlier or later, add files and music, and export. **Save as variant** makes a copy of the film to try another cut; it
uses the same files, so it takes no extra space.

**Undo** and **Redo** cover all edits, on every step. Takes made since stay in the folder.

## Use in storyboard

Other screens can send a file straight into a film:

| From | Button | What happens |
|---|---|---|
| Image Gallery | **Use in storyboard** | A new shot with the image as its picture, or a new take of a shot. |
| Video Gallery | **Use in storyboard** | A new shot with the clip as its take, or a new take of a shot. |
| Voice Library and Voice Studio **Speak** | **Send to storyboard** | A clip on the Voice lane. |
| Music and Audio Studio and Library | **Send to storyboard** | A track on the Music lane, a sound on the Effects lane. |

The menu lists your most recent projects, with the open one first, and **New project…**. Sound is placed at the start
of the first shot.

## Bundles for sharing and backup

**Export bundle** (on Export or a card's **More actions**) writes a `.chaosfilm` file: one zip with the project file and
every media file it uses, nothing else. It leaves out unfinished work and undo history, and holds no paths from your
computer. An older version of the app may refuse a newer bundle and asks you to update.

**Import bundle** checks the file strictly before it unpacks anything: unsafe paths, links, wrong checksums and newer
formats are refused or dropped, and a file that does not match shows as **Missing**.

## What a project folder contains

```
storyboards/<project-id>/
  project.json   shots, takes, sound, defaults, export settings
  media/         every picture, clip, sound and reference, copied in
  cache/         render intermediates (safe to delete)
  history/       one small file per change, for undo
  exports/       finished films and .chaosfilm bundles
```

The folder is in the app's data folder (`~/.chaosengine` unless you moved it). It is self-contained: you can move, zip
or back it up. Paths inside are relative to the folder.

## Where your files go

- **Pictures and clips** made in a film also appear in the **Image Gallery** and **Video Gallery**, marked **From
  project …**. The galleries' **Project** filter shows only one project's items. The project name, project id and shot
  id are also written into the file as names only, no folder paths.
- **Copies in the project.** The project keeps its own copy under `media/`, so deleting an item from a gallery does not
  break the film, and the other way round.
- **Finished films** are written to the project's `exports/` folder and listed under **Film** on Export. They are not
  added to the Video Gallery.

## Limits

- A change you make while a picture or clip is being saved is kept. When two windows change the same thing, the second
  change is not kept, and a notice at the foot of the window says so.
- Captions have one style (white text with an outline at the bottom), and their times are not edited by hand: move the
  clip, or remove and add the caption.
- A project can hold up to 500 shots, 500 sound clips and 50 takes per shot.
- After a restart, work that was running does not go on by itself. The app shows it as interrupted.

## Agents

An agent can do all of this through the [agent bridge](../features/agent-bridge.md), with the `storyboard_*` tools. For
the backend facts, see [Storyboard backend](../features/storyboard.md).
