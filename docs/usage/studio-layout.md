# Studio layout

Image Studio and Video Studio show what a first-time user needs and fold the rest away. This page explains
the layout and the sidebar.

## The default view

Both Studios open on the controls you use every time:

- **Model**, with a status line (installed or not, size, what it can do on this computer) and **Details**. When another
  model suits your computer better, **Better options** opens to the **Recommended** one and says why. If the engine is
  missing, its Install button is right there.
- **Prompt**.
- **Reference image** (Image Studio) or **Start image** (Video Studio), where the model takes one: **Choose file** or
  **From gallery**.
- **Aspect ratio**, and the size: **Size** in megapixels for images, **Resolution** (SD 480p, HD 720p, Full HD 1080p,
  2K 1440p) for videos. Sizes this computer has too little memory for are not offered here.
- **Quality preset** for images: **Preview**, **Fast**, **Balanced**, **High quality**. **Length** for videos: 2, 4, 6
  or 8 seconds, or **Custom**.
- The estimate and **Generate image** or **Generate video**.

The newest result shows large beside the form, with **Use settings**, **Upscale this**, **Reveal file** and **Open
gallery**.

## More options

**More options** is a fold. Its title line shows the current values, so you can see them without opening it.

- Image Studio: **Width** and **Height**, number of images, the seed and the negative prompt.
- Video Studio: **FPS**, **Width**, **Height**, **Frames**, the seed and the negative prompt, **End image**, and
  **Vocal for lip sync**.

## Expert

**Expert** holds the engine settings. Which ones you see depends on the model and your computer: steps, guidance and
sampler, and on an NVIDIA card also **Diffusion cache**, **CFG decay**, **Preview VAE** and **FP8 layerwise**. The line
**Model defaults** means nothing was changed.

## The estimate

The line above the button shows the time, for example "About 40 s", and the memory, for example "Peak 9 GB of 64 GB".
It changes as you change a setting.

- **Measured**: timed for this model on a computer like this one.
- **Estimated**: from the model card or a similar computer, not timed here yet.

When a run is likely to run out of memory, or has only just enough, the Studio asks you to confirm **Run anyway**. If another job is running,
yours waits its turn.

## While it runs

A window shows the progress. **Hide** or Escape puts it away and the run goes on. **Cancel** stops it; pictures of a
batch that were finished stay in the gallery. If a run fails, the reason and **Try again** show.

## The sidebar

**Dashboard** is first, then **Chat**. The rest is in two groups:

- **Make:** Images, Video, Voice, Music and Audio, and Studio Projects.
- **Run:** Benchmarks and Tools.

**Server** and **Settings** are last.

Only the group you are working in stays open, so the list fits a small window. To keep every group open, go to
**Settings > General > Appearance** and turn on **Keep all sidebar groups open**. **Sidebar style** can also be **Tabs**,
which puts a group's pages above the content. In a narrow window the sidebar becomes a bar at the top with a menu.

**Show experimental tabs**, in the same place, lists pages that are not finished yet, such as Fine-Tuning.
