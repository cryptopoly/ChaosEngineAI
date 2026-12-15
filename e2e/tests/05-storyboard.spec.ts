import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { deflateSync } from "node:zlib";
import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { API_BASE, RUN_HOME, TOKEN, goToProjects, openNewProjectDialog, openProject, openProjectTab, projectsNavButton, seedProject } from "./helpers";

// Projects (D-65): the one Projects entry, its list (search, templates), the project shell with its five
// tabs, the Cast with up to four pictures, and the Storyboard, Mixer and Export tabs. Projects with takes
// and a voice clip are seeded through the backend's own API with a tiny still and a two-second tone;
// nothing is rendered, so no model is needed and the render buttons are never pressed.

const main = (page: Page) => page.getByRole("main");
const shell = (page: Page) => page.locator(".project-shell");
/** The step bar (the step flow, schema 4; the stage rail before it): the steps of the film in order, then the Board
 *  and the Editor, as one tab list, with the step line under it. */
const rail = (page: Page) => page.getByRole("navigation", { name: "Stages of the film" });
const stage = (page: Page, name: string) => rail(page).getByRole("tab", { name: new RegExp(`^${name} `) });
/** The workspace header names the open project once (D0176); the project header does not repeat it (D0178). */
const title = (page: Page, name: string) => page.locator(".workspace-header").getByRole("heading", { name });
/** The format moved from the header chips into the Project settings button (D0178); its title says it. */
const settingsButton = (page: Page) => shell(page).locator(".project-settings__button");

/** "Make all unlocked" and the other batches sit under the run bar's closed "More ways to make". */
async function moreWays(page: Page) {
  const more = page.locator(".run-bar__more");
  if ((await more.getAttribute("open")) === null) await more.locator("summary").click();
}

async function newProjectDialog(page: Page) {
  await goToProjects(page);
  return await openNewProjectDialog(page);
}

test("create a project in a portrait aspect ratio and add shots", async ({ page }) => {
  const dialog = await newProjectDialog(page);
  await expect(dialog.getByRole("button", { name: "Create" })).toBeDisabled();
  await dialog.getByRole("textbox").first().fill("Dawn Patrol");
  // Start from Blank by default; the format: Aspect ratio, Resolution (720p chosen), Frame rate.
  await expect(dialog.getByRole("radio", { name: /^Blank/ })).toHaveAttribute("aria-checked", "true");
  await expect(dialog.getByRole("radiogroup", { name: "Aspect ratio" })).toBeVisible();
  await expect(dialog.getByText("Shape", { exact: true })).toHaveCount(0);
  await expect(dialog.getByRole("radio", { name: /^720p/ })).toHaveAttribute("aria-checked", "true");
  await expect(dialog.getByRole("radiogroup", { name: "Frame rate" }).getByRole("radio", { name: "24 fps" })).toHaveAttribute("aria-checked", "true");
  await dialog.getByRole("radio", { name: /^9:16$/ }).click();
  await expect(dialog.getByRole("radio", { name: /^9:16$/ })).toHaveAttribute("aria-checked", "true");
  await dialog.getByRole("button", { name: "Create" }).click();

  // A new project opens on Overview, with its format on the Project settings button.
  await expect(title(page, "Dawn Patrol")).toBeVisible();
  await expect(page.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
  await expect(settingsButton(page)).toHaveAttribute("title", "9:16 · 720p · 24 fps");
  // The bar's current step: Overview, until the film has a brief or shots; Shots says to write them.
  await expect(stage(page, "Overview")).toHaveAttribute("aria-current", "step");
  await expect(rail(page)).toContainText("Step 1 of 8");
  await stage(page, "Shots").click();
  await expect(stage(page, "Shots")).toHaveAttribute("aria-selected", "true");
  await expect(rail(page)).toContainText("Shots · Write the shots.");
  await expect(page.locator("#project-panel-shots")).toBeVisible();
  await openProjectTab(page, "Pictures");
  await expect(page.getByText("0 shots · 0 s · 0 stale")).toBeVisible();
  await expect(page.getByText(/No shots yet\. Add a shot and describe it/)).toBeVisible();

  await page.getByRole("button", { name: "Add shot" }).first().click();
  await expect(page.getByText("1 shot · 4 s · 0 stale")).toBeVisible();
  await page.getByRole("button", { name: "Add shot" }).first().click();
  await expect(page.getByText("2 shots · 8 s · 0 stale")).toBeVisible();
  await expect(page.getByText("Not made yet")).toHaveCount(2);

  // New shots have no prompt yet, so Make leaves them out and says so, with a way to write the first.
  const unwritten = page.locator(".run-bar__unwritten");
  await expect(unwritten).toContainText("Shots 1, 2 have no prompt yet, so Make leaves them out.");
  await expect(page.getByRole("button", { name: /^Make \d+ missing/ })).toHaveCount(0);
  await unwritten.getByRole("button", { name: "Write the prompt" }).click();
  await expect(page.locator(".shot-editor h3")).toHaveText("Shot 1");
  await page.locator(".shot-editor").getByRole("button", { name: "Close" }).click();

  // Undo, in the project header, takes the last shot back out.
  await shell(page).getByRole("button", { name: "Undo" }).click();
  await expect(page.getByText("1 shot · 4 s · 0 stale")).toBeVisible();

  // The back link returns to the list, where the new card is listed with its format.
  await shell(page).getByRole("button", { name: "Projects", exact: true }).click();
  await expect(page.getByRole("article", { name: "Dawn Patrol" })).toContainText("1 shot");
  await expect(page.getByRole("article", { name: "Dawn Patrol" })).toContainText("9:16 · 720p · 24 fps");
});

test("new project: every resolution and frame rate is offered, and the dialog fits 375 px", async ({ page }) => {
  const dialog = await newProjectDialog(page);
  const resolution = dialog.getByRole("radiogroup", { name: "Resolution" });
  for (const name of ["480p", "720p", "1080p", "1440p", "2160p (4K)"]) {
    await expect(resolution.getByRole("radio", { name: new RegExp(`^${name.replace(/[()]/g, "\\$&")}`) })).toBeEnabled();
  }
  await expect(resolution.getByRole("radio", { name: /^480p/ })).toContainText("854 × 480");
  await expect(resolution.getByRole("radio", { name: /^2160p/ })).toContainText("3840 × 2160");
  const fps = dialog.getByRole("radiogroup", { name: "Frame rate" });
  for (const rate of [24, 25, 30, 48, 50, 60]) await expect(fps.getByRole("radio", { name: `${rate} fps` })).toBeEnabled();
  // The cost note is always there; with no video model installed the fit note says how to get a hint.
  await expect(dialog.getByText(/Higher resolutions render slower and use more memory\./)).toBeVisible();
  await expect(dialog.getByText(/Install a video model to see whether each size fits/)).toBeVisible();
  // Templates, including one without any character.
  const start = dialog.getByRole("radiogroup", { name: "Start from" });
  for (const name of ["Blank", "Vertical social", "Short story", "Scene / b-roll"]) {
    await expect(start.getByRole("radio", { name: new RegExp(`^${name.replace("/", "\\/")}`) })).toBeVisible();
  }
  await expect(start.getByRole("radio", { name: /^30 s ad/ })).toHaveCount(0);

  // Aspect ratio changes the pixel sizes shown.
  await dialog.getByRole("radio", { name: /^9:16$/ }).click();
  await expect(resolution.getByRole("radio", { name: /^1080p/ })).toContainText("1080 × 1920");

  // 375 px: nothing sticks out sideways.
  await page.setViewportSize({ width: 375, height: 812 });
  const fits = await dialog.evaluate((el) => {
    const box = el.getBoundingClientRect();
    return {
      inside: box.left >= 0 && box.right <= window.innerWidth,
      pageScrolls: document.documentElement.scrollWidth > window.innerWidth,
      dialogScrolls: el.scrollWidth > el.clientWidth,
    };
  });
  expect(fits).toEqual({ inside: true, pageScrolls: false, dialogScrolls: false });
  await dialog.getByRole("button", { name: "Cancel" }).click();
});

test("a portrait post: 4:5 at 1080p is 1080 × 1350, each shape says what it is for, and Export reframes to 3:4", async ({ page }) => {
  const dialog = await newProjectDialog(page);
  await dialog.getByRole("textbox").first().fill("Bakery Feed Post");
  const shapes = dialog.getByRole("radiogroup", { name: "Aspect ratio" });
  // Five shapes, named by their ratio, each with a few words on what it is for.
  await expect(shapes.getByRole("radio")).toHaveText([
    "16:9Widescreen", "9:16Stories and short videos", "1:1Square post", "4:5Portrait post", "3:4Portrait post, taller",
  ]);
  const resolution = dialog.getByRole("radiogroup", { name: "Resolution" });
  await shapes.getByRole("radio", { name: /^3:4$/ }).click();
  await expect(resolution.getByRole("radio", { name: /^1080p/ })).toContainText("1080 × 1440");
  await shapes.getByRole("radio", { name: /^4:5$/ }).click();
  await expect(shapes.getByRole("radio", { name: /^4:5$/ })).toHaveAttribute("aria-checked", "true");
  for (const [name, size] of [["480p", "480 × 600"], ["720p", "720 × 900"], ["1080p", "1080 × 1350"], ["1440p", "1440 × 1800"], ["2160p", "2160 × 2700"]]) {
    await expect(resolution.getByRole("radio", { name: new RegExp(`^${name}`) })).toContainText(size);
  }
  await resolution.getByRole("radio", { name: /^1080p/ }).click();
  // 375 px: the longer row of shapes still fits the dialog.
  await page.setViewportSize({ width: 375, height: 812 });
  expect(await dialog.evaluate((el) => el.scrollWidth > el.clientWidth || document.documentElement.scrollWidth > window.innerWidth)).toBe(false);
  await page.setViewportSize({ width: 1280, height: 720 });
  await dialog.getByRole("button", { name: "Create" }).click();

  await expect(title(page, "Bakery Feed Post")).toBeVisible();
  await expect(settingsButton(page)).toHaveAttribute("title", "4:5 · 1080p · 24 fps");

  // Export: the film's own shape is chosen and its pixels are named; another shape keeps the resolution.
  await openProjectTab(page, "Export");
  const exportPanel = page.getByRole("region", { name: "Export" });
  const exportShapes = exportPanel.getByRole("radiogroup", { name: "Aspect ratio" });
  await expect(exportShapes.getByRole("radio", { name: /^4:5$/ })).toHaveAttribute("aria-checked", "true");
  await expect(exportShapes.getByRole("radio", { name: /^4:5$/ })).toContainText("Portrait post");
  await expect(exportPanel.getByText("1080 × 1350 px.")).toBeVisible();
  await exportShapes.getByRole("radio", { name: /^3:4$/ }).click();
  await expect(exportShapes.getByRole("radio", { name: /^3:4$/ })).toHaveAttribute("aria-checked", "true");
  await expect(exportPanel.getByText("1080 × 1440 px.")).toBeVisible();
  await expect(settingsButton(page)).toHaveAttribute("title", "3:4 · 1080p · 24 fps");

  await shell(page).getByRole("button", { name: "Projects", exact: true }).click();
  await expect(page.getByRole("article", { name: "Bakery Feed Post" })).toContainText("3:4 · 1080p · 24 fps");
});

/** A plain green PNG of this size, written by hand (no model, no ffmpeg). */
function greenPng(width: number, height: number): Buffer {
  const crc = (data: Buffer) => {
    let c = ~0;
    for (const byte of data) {
      c ^= byte;
      for (let k = 0; k < 8; k++) c = c & 1 ? (c >>> 1) ^ 0xedb88320 : c >>> 1;
    }
    return ~c >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(type, "latin1"), data]);
    const out = Buffer.alloc(body.length + 8);
    out.writeUInt32BE(data.length, 0);
    body.copy(out, 4);
    out.writeUInt32BE(crc(body), body.length + 4);
    return out;
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(width, 0);
  head.writeUInt32BE(height, 4);
  head.set([8, 2, 0, 0, 0], 8); // 8 bits, RGB
  const row = Buffer.concat([Buffer.from([0]), Buffer.alloc(width * 3, Buffer.from([0x30, 0xc0, 0x60]))]);
  const pixels = deflateSync(Buffer.concat(Array.from({ length: height }, () => row)));
  return Buffer.concat([Buffer.from("89504e470d0a1a0a", "hex"), chunk("IHDR", head), chunk("IDAT", pixels), chunk("IEND", Buffer.alloc(0))]);
}

test("the Editor: a picture on a model's grid fills a 3:4 preview, and Finish names the portrait post shapes", async ({ page, request }) => {
  // 1088 x 1440 is what an image model makes for a 1080 x 1440 film; the export fills the frame with it (no bars).
  mkdirSync(RUN_HOME, { recursive: true });
  const picture = path.join(RUN_HOME, "e2e-post-1088x1440.png");
  writeFileSync(picture, greenPng(1088, 1440));
  const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
  const created = await request.post(`${API_BASE}/api/storyboard/projects`, {
    headers, data: { name: "Portrait Post Cut", editor: true, defaults: { aspect: "3:4", resolution: "1080p" } },
  });
  expect(created.ok()).toBeTruthy();
  const made = (await created.json()).project as { id: string; revision: number; defaults: { width: number; height: number } };
  expect([made.defaults.width, made.defaults.height]).toEqual([1080, 1440]);
  const added = await request.post(`${API_BASE}/api/storyboard/projects/${made.id}/ops`, {
    headers, data: { revision: made.revision, op: "add_media", args: { paths: [picture] } },
  });
  expect(added.ok()).toBeTruthy();

  await goToProjects(page);
  await page.getByRole("button", { name: "Open Portrait Post Cut", exact: true }).click();
  const finish = page.getByRole("region", { name: "Finish" });
  await expect(finish).toBeVisible();
  const shape = finish.getByRole("combobox").first();
  await expect(shape.locator("option")).toHaveText(["Wide 16:9", "Tall 9:16 (phone)", "Square 1:1", "Portrait post 4:5", "Taller post 3:4"]);
  await expect(shape).toHaveValue("3:4");
  // The preview is the film's shape and the picture fills it, as the export will.
  const stage = page.locator(".rough-cut__stage").first();
  const still = stage.locator(".rough-cut__layer--still img");
  await expect(still).toHaveCSS("object-fit", "cover");
  const box = (await stage.boundingBox())!;
  expect(Math.abs(box.width / box.height - 3 / 4)).toBeLessThan(0.01);
  // 4:5 is further than 5 % from the picture's shape: it keeps its bars, in the preview as in the export.
  await shape.selectOption("4:5");
  await expect(still).toHaveCSS("object-fit", "contain");
  await expect(settingsButton(page)).toHaveAttribute("title", "4:5 · 1080p · 24 fps");
  const tall = (await stage.boundingBox())!;
  expect(Math.abs(tall.width / tall.height - 4 / 5)).toBeLessThan(0.01);
});

test("new project from the Vertical social template at 1080p 9:16", async ({ page }) => {
  const dialog = await newProjectDialog(page);
  await dialog.getByRole("textbox").first().fill("Night Market Reel");
  await dialog.getByRole("radio", { name: /^Vertical social/ }).click();
  await expect(dialog.getByRole("radio", { name: /^9:16$/ })).toHaveAttribute("aria-checked", "true");
  await expect(dialog.getByRole("radio", { name: /^1080p/ })).toHaveAttribute("aria-checked", "true");
  await expect(dialog.getByRole("radio", { name: /^1080p/ })).toContainText("1080 × 1920");
  await expect(dialog.getByRole("radiogroup", { name: "Frame rate" }).getByRole("radio", { name: "30 fps" })).toHaveAttribute("aria-checked", "true");
  // The template says what it set, before anything is created (P1-2).
  await expect(dialog.getByText("Vertical social set the format to 9:16, 1080p, 30 fps. Change any of them below.")).toBeVisible();
  await dialog.getByRole("button", { name: "Create" }).click();

  await expect(title(page, "Night Market Reel")).toBeVisible();
  await expect(settingsButton(page)).toHaveAttribute("title", "9:16 · 1080p · 30 fps");
  await expect(page.getByText(/^3 shots · 0 with a clip · 0 still only · 0 stale/)).toBeVisible();
  // The next step for a template project is one obvious button: its shots are written, so the pictures are next. The
  // run home has no model, so the button is held and says why.
  await expect(stage(page, "Shots")).toHaveAccessibleName(/^Shots 3 shots, \d+ s$/);
  await expect(stage(page, "Shots")).toHaveClass(/stage-rail__step--done/);
  await expect(stage(page, "Pictures")).toHaveAttribute("aria-current", "step");
  await expect(stage(page, "Pictures")).toHaveAccessibleName("Pictures 0 of 3");
  // The step line describes the step in view: Overview here, the pictures on their own step.
  await expect(rail(page)).toContainText("Step 1 of 8");
  await stage(page, "Pictures").click();
  await expect(rail(page)).toContainText("Step 5 of 8");
  await expect(rail(page).getByRole("button", { name: "Make the pictures" })).toBeDisabled();
  await expect(rail(page).getByRole("note")).toContainText(/No (image|video) model is installed\./);
  await openProjectTab(page, "Pictures");
  await expect(page.getByRole("textbox", { name: /title/i }).first()).toHaveValue("Hook");
});

test("project list: search by name, and nothing found", async ({ page, request }) => {
  await seedProject(request, { name: "Searchable Seagull" });
  await seedProject(request, { name: "Searchable Pelican" });
  await goToProjects(page);
  const search = page.getByRole("searchbox", { name: "Search projects" });
  await search.fill("seagull");
  await expect(page.getByRole("article", { name: "Searchable Seagull" })).toBeVisible();
  await expect(page.getByRole("article", { name: "Searchable Pelican" })).toHaveCount(0);
  await search.fill("searchable");
  await expect(page.getByRole("article", { name: /^Searchable/ })).toHaveCount(2);
  await search.fill("no such film");
  await expect(page.getByText("No project matches no such film.")).toBeVisible();
  await search.press("Escape");
  await expect(search).toHaveValue("");
  await expect(page.getByRole("combobox", { name: "Sort" })).toHaveValue("edited");
});

test("project defaults on Overview: pick 1080p and 50 fps", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Format Film", shots: 1 });
  await openProject(page, project.name, "Overview");
  await expect(settingsButton(page)).toHaveAttribute("title", "16:9 · 720p · 24 fps");
  // Collapsed once the project has shots; the summary still says what is set.
  const overview = page.locator("#project-panel-overview");
  await overview.getByText("Film setup", { exact: true }).click();
  // The size is chosen in one place, Film size; Film setup has the shape, the frame rate, the models and the voice.
  await expect(overview.locator("#disclosure-story-settings").getByRole("radio", { name: /1080p/ })).toHaveCount(0);
  await expect(overview.getByRole("radio", { name: /^(720p|1080p|4K)/ })).toHaveCount(3);
  await overview.getByRole("radiogroup", { name: "Film size" }).getByRole("radio", { name: /^1080p/ }).click();
  await overview.getByRole("radio", { name: "50 fps" }).click();
  await expect(settingsButton(page)).toHaveAttribute("title", "16:9 · 1080p · 50 fps");
  // The voice is a picker over the real voice list, not a blank text box.
  await expect(page.getByText("No voice (automatic)")).toBeVisible();
  await page.getByRole("button", { name: "Change voice" }).click();
  await expect(page.getByRole("searchbox", { name: "Search voices" })).toBeVisible();
  await expect(page.getByRole("radio", { name: "No voice (automatic)" })).toBeChecked();
});

test("a project with no cast: add a shot and nothing asks for a character", async ({ page }) => {
  const dialog = await newProjectDialog(page);
  await dialog.getByRole("textbox").first().fill("Busy Street");
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(title(page, "Busy Street")).toBeVisible();
  // The cast is optional: nothing on the bar asks for it.
  await expect(stage(page, "Cast")).toHaveAccessibleName("Cast To do");
  await expect(stage(page, "Cast")).not.toHaveAttribute("aria-current", "step");
  await expect(rail(page).getByRole("button", { name: "Open Cast" })).toHaveCount(0);
  await openProjectTab(page, "Pictures");
  await page.getByRole("button", { name: "Add shot" }).first().click();
  await expect(page.getByText("1 shot · 4 s · 0 stale")).toBeVisible();
  await expect(page.locator(".run-bar__unwritten")).toContainText("Shot 1 has no prompt yet"); // and no character asked for
  await openProjectTab(page, "Cast");
  await expect(page.getByText(/^Optional\. A name, a few words/)).toBeVisible();
  await expect(page.getByText(/None yet\./)).toHaveCount(2);
});

test("cast: a character with two pictures from the Image gallery and one from a shot still", async ({ page, request }) => {
  // Two saved images with real files, served as the Image gallery.
  const dir = path.join(RUN_HOME, "gallery");
  mkdirSync(dir, { recursive: true });
  const png = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
    "base64",
  );
  const files = ["front.png", "side.png"].map((name) => {
    const file = path.join(dir, name);
    writeFileSync(file, png);
    return file;
  });
  const outputs = files.map((file, i) => ({
    artifactId: `cast-${i}`, modelId: "mock/image", modelName: "Mock image", prompt: `keeper ${i === 0 ? "front" : "side"}`,
    width: 1, height: 1, steps: 4, guidance: 1, seed: i, createdAt: new Date(Date.UTC(2026, 10, 2, 0, i)).toISOString(),
    durationSeconds: 1, previewUrl: "/none.png", imagePath: file, projectId: null, projectName: null,
  }));
  await page.route("**/api/images/outputs", (route) => route.fulfill({ json: { outputs } }));

  const project = await seedProject(request, { name: "Cast Film", shots: 1, takes: 1 });
  await openProject(page, project.name, "Cast");
  await page.getByRole("button", { name: "Add character" }).click();
  const card = page.locator(".cast-card").first();
  // A new card takes the focus on its name. Type the name, Tab, type the look, then go straight to Add picture:
  // nothing typed is lost (P0-1).
  await expect(card.getByRole("textbox", { name: "Name" })).toBeFocused();
  await page.keyboard.type("Keeper");
  await page.keyboard.press("Tab");
  await page.keyboard.type("Old man, wool hat");
  await card.getByRole("button", { name: "Add a picture of Keeper" }).click();
  await page.getByRole("dialog", { name: "Add a picture of Keeper" }).getByRole("button", { name: "Cancel" }).click();
  await expect(card.getByRole("textbox", { name: "What it looks like" })).toHaveValue("Old man, wool hat");
  await openProjectTab(page, "Overview");
  await openProjectTab(page, "Cast");
  await expect(card.getByRole("textbox", { name: "What it looks like" })).toHaveValue("Old man, wool hat");
  await expect(card.getByRole("textbox", { name: "Name" })).toHaveValue("Keeper");

  const addPicture = async (source: "Image gallery" | "From a shot", pick: string | RegExp) => {
    await card.getByRole("button", { name: "Add a picture of Keeper" }).click();
    const picker = page.getByRole("dialog", { name: "Add a picture of Keeper" });
    await picker.getByRole("tab", { name: source }).click();
    await picker.getByRole("button", { name: pick }).click();
    await expect(picker).toBeHidden();
  };
  await addPicture("Image gallery", "Use keeper front");
  await addPicture("Image gallery", "Use keeper side");
  await addPicture("From a shot", "Use Shot 1 · take 1");

  await expect(card.getByRole("button", { name: /^Remove picture/ })).toHaveCount(3);
  await expect(card.getByText("3 of 4")).toBeVisible();
  await expect(page.getByRole("tab", { name: /^Cast/ })).toContainText("1");
  // A picture comes off again, and Undo puts it back.
  await card.getByRole("button", { name: "Remove picture 2" }).click();
  await expect(card.getByRole("button", { name: /^Remove picture/ })).toHaveCount(2);
  await shell(page).getByRole("button", { name: "Undo" }).click();
  await expect(card.getByRole("button", { name: /^Remove picture/ })).toHaveCount(3);
});

test("cast: pictures from a chosen file, a paste and a drop on the tab", async ({ page, request }) => {
  const png = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
    "base64",
  );
  const project = await seedProject(request, { name: "Files Film" });
  await openProject(page, project.name, "Cast");
  await page.getByRole("button", { name: "Add place" }).click();
  const card = page.locator(".cast-card").first();
  await expect(card.getByRole("textbox", { name: "Name" })).toBeFocused();
  await page.keyboard.type("Harbour");
  const picker = page.getByRole("dialog", { name: "Add a picture of Harbour" });

  // Choose file: the native chooser's input, as the user's pick would fill it.
  await card.getByRole("button", { name: "Add a picture of Harbour" }).click();
  await expect(picker.getByRole("tab", { name: "This computer" })).toHaveAttribute("aria-selected", "true");
  await picker.locator('input[type="file"]').setInputFiles({ name: "harbour-front.png", mimeType: "image/png", buffer: png });
  await expect(picker).toBeHidden();
  await expect(card.getByRole("button", { name: /^Remove picture/ })).toHaveCount(1);

  // Paste: a picture pasted into the paste box.
  await card.getByRole("button", { name: "Add a picture of Harbour" }).click();
  const box = picker.getByRole("textbox", { name: "Paste a picture here" });
  await box.focus();
  await box.evaluate((el, b64) => {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const data = new DataTransfer();
    data.items.add(new File([bytes], "pasted.png", { type: "image/png" }));
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, png.toString("base64"));
  await expect(picker).toBeHidden();
  await expect(card.getByRole("button", { name: /^Remove picture/ })).toHaveCount(2);

  // Drop on the tab's empty space: a new character named after the file.
  await page.locator(".cast-tab__drop").evaluate((el, b64) => {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const data = new DataTransfer();
    data.items.add(new File([bytes], "old_lighthouse-keeper.png", { type: "image/png" }));
    for (const type of ["dragover", "drop"]) el.dispatchEvent(new DragEvent(type, { dataTransfer: data, bubbles: true, cancelable: true }));
  }, png.toString("base64"));
  await expect(page.getByRole("article", { name: "old lighthouse keeper" })).toBeVisible();
  await expect(page.getByRole("article", { name: "old lighthouse keeper" }).getByRole("button", { name: /^Remove picture/ })).toHaveCount(1);
});

test("takes: pick another take, then lock the shot and the strip follows", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Takes Film", shots: 1, takes: 2, prompt: "a lighthouse at dawn" });
  // The run home has no video model, which holds Make (FU-474, its own test below): answer as with one installed.
  await page.route("**/api/storyboard/projects/*/estimate", (route) =>
    route.fulfill({
      json: {
        what: "both", shots: 1, stills: 0, clips: 1, seconds: 60, peakGb: 12, totalGb: 64, diskMb: 20,
        basis: "estimated", missing: [], imageModel: "Img", videoModel: "Vid",
      },
    }),
  );
  await openProject(page, project.name, "Pictures");

  await expect(page.getByText("1 shot · 4 s · 0 stale")).toBeVisible();
  const takes = page.getByRole("radiogroup", { name: "Takes" });
  await expect(takes.getByRole("radio")).toHaveCount(2);
  // The takes go by their Variations panel names: both hold the same picture with no clip, so the second is a copy.
  await expect(takes.getByRole("radio", { name: "Picture 1, copy 2 · Active take" })).toBeChecked();
  await takes.getByRole("radio", { name: "Picture 1", exact: true }).click();
  await expect(takes.getByRole("radio", { name: "Picture 1 · Active take" })).toBeChecked();
  await expect(takes.getByRole("radio", { name: "Picture 1, copy 2", exact: true })).not.toBeChecked();

  // The takes are stills with no clip, so the shot still needs its clip: Make missing counts it (P1-1), and the
  // card offers Make clip.
  await expect(page.getByText("1 shot needs work: 1 has a still and needs its clip")).toBeVisible();
  await expect(page.getByRole("button", { name: /^Make 1 missing/ })).toBeEnabled();
  await expect(page.locator(".shot-card").getByRole("button", { name: "Make clip" })).toBeVisible();
  await moreWays(page);
  await expect(page.getByRole("button", { name: "Make all unlocked" })).toBeEnabled();

  const lock = page.getByRole("button", { name: "Lock this shot" });
  await expect(lock).toHaveAttribute("aria-pressed", "false");
  await lock.click();
  const unlock = page.getByRole("button", { name: "Unlock this shot" });
  await expect(unlock).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByText("Locked", { exact: true })).toBeVisible();
  // A locked shot is skipped, so there is nothing left for either Make button.
  await expect(page.getByRole("button", { name: "Make all unlocked" })).toBeDisabled();
  // With nothing to make, the run bar shows no dead Make missing button.
  await expect(page.getByRole("button", { name: "Make missing", exact: true })).toHaveCount(0);
  await unlock.click();
  await expect(page.getByRole("button", { name: "Make all unlocked" })).toBeEnabled();

  // A new take is asked for from the shot menu, beside the other remakes; the card then says so.
  await page.locator(".shot-card").getByRole("button", { name: /^More actions for shot/ }).click();
  await page.getByRole("menuitem", { name: "Make a new take next run" }).click();
  await expect(page.getByText("New take next run")).toBeVisible();
  // These takes are stills without a clip: they say so instead of "Done".
  await expect(page.locator(".shot-card__status")).toHaveText("Still only");
});

test("no video model installed: Make is held and says why (FU-474)", async ({ page, request }) => {
  // The run home has no image or video model; the backend's own estimate names what is missing.
  const project = await seedProject(request, { name: "No Model Film", shots: 1, takes: 1, prompt: "a lighthouse at dawn" });
  await openProject(page, project.name, "Pictures");
  const runBar = page.getByRole("region", { name: "Make shots" });
  await expect(runBar).toContainText("No video model is installed.");
  const make = runBar.getByRole("button", { name: /^Make 1 missing/ });
  await expect(make).toBeDisabled();
  await expect(make).toHaveAttribute("title", /No video model is installed\./);
  await moreWays(page);
  await expect(runBar.getByRole("button", { name: "Make all unlocked" })).toBeDisabled();

  // The rail's batch button (Overview's next-step card before 25 November) is held for the same reason.
  await openProjectTab(page, "Overview");
  // The shot has a still, so its Clips step asks for the clip.
  await stage(page, "Clips").click();
  await expect(rail(page)).toContainText("1 shot has no clip yet.");
  const step = rail(page).getByRole("button", { name: "Make the clips" });
  await expect(step).toBeDisabled();
  await expect(rail(page).getByRole("note")).toContainText("No video model is installed.");
});

test("tabs: arrow keys move along the navigation row and the project reopens on its last tab", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Keys Film", shots: 1 });
  await openProject(page, project.name, "Overview");
  const tabs = page.getByRole("tablist", { name: "Project" });
  // One bar: the eight steps (no song: Song and Lip sync hidden), then the Board and the Editor. No More menu.
  await expect(tabs.getByRole("tab")).toHaveText([/Overview/, /Style/, /Cast/, /Shots/, /Pictures/, /Clips/, /Timeline/, /Export/, /^Board/, /^Editor/]);
  await expect(shell(page).getByRole("button", { name: "More", exact: true })).toHaveCount(0);
  await tabs.getByRole("tab", { name: "Overview" }).focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  await expect(stage(page, "Shots")).toHaveAttribute("aria-selected", "true");
  await expect(stage(page, "Shots")).toBeFocused();
  await expect(page.locator("#project-panel-shots")).toBeVisible();
  await page.keyboard.press("End");
  await expect(tabs.getByRole("tab", { name: /^Editor/ })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("ArrowLeft");
  await expect(tabs.getByRole("tab", { name: /^Board/ })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("ArrowLeft");
  await expect(stage(page, "Export")).toHaveAttribute("aria-selected", "true");
  await expect(page.locator("#project-panel-export")).toBeVisible();
  // Leave and come back through the sidebar: the project is still open, on Export.
  await page.getByRole("navigation", { name: "Primary" }).locator(".nav-button", { hasText: /^Dashboard/ }).click();
  await projectsNavButton(page.getByRole("navigation", { name: "Primary" })).click();
  await expect(title(page, project.name)).toBeVisible();
  await expect(page.locator("#project-panel-export")).toBeVisible();
  await expect(rail(page).getByRole("tab", { selected: true })).toHaveAccessibleName(/^Export /);
});

test("Mixer: captions panel without speech, and with a voice clip", async ({ page, request }) => {
  const silent = await seedProject(request, { name: "Silent Film", shots: 1 });
  await openProject(page, silent.name, "Timeline");
  const captions = page.locator(".captions-panel");
  await expect(captions).toContainText("Captions (0)");
  await captions.locator("summary").click();
  await expect(captions.getByText("Add speech to the voice lane to make captions from it.")).toBeVisible();
  await expect(captions.getByRole("button", { name: "Make from voice" })).toBeDisabled();
  await expect(captions.getByRole("button", { name: "Write .srt" })).toBeDisabled();
  await captions.getByRole("button", { name: "Add at playhead" }).click();
  await expect(captions).toContainText("Captions (1)");
  await expect(captions.getByRole("textbox", { name: "Caption text" })).toBeVisible();
  await expect(captions.getByRole("button", { name: "Write .srt" })).toBeEnabled();
  await captions.getByRole("button", { name: "Remove" }).click();
  await expect(captions).toContainText("Captions (0)");
  // Export is its own tab now; the Mixer has no export panel.
  await expect(page.getByRole("button", { name: "Export MP4" })).toHaveCount(0);

  const spoken = await seedProject(request, { name: "Spoken Film", shots: 1, clonedVoice: true });
  await openProject(page, spoken.name, "Timeline");
  const withVoice = page.locator(".captions-panel");
  await withVoice.locator("summary").click();
  await expect(withVoice.getByText("Add speech to the voice lane")).toHaveCount(0);
  await expect(withVoice.getByRole("button", { name: "Make from voice" })).toBeEnabled();
});

test("Export tab: forced AI tag for a cloned voice, estimate strip, Film list and the bundle", async ({ page, request }) => {
  // A project with no cloned voice lets the AI tag be switched off; one with a cloned voice does not.
  const plain = await seedProject(request, { name: "Plain Film", shots: 1 });
  await openProject(page, plain.name, "Export");
  const exportPanel = page.getByRole("region", { name: "Export" });
  // The AI tag sits in the closed "Captions and extras" group under the settings (D0178); its summary says it is on.
  const extras = exportPanel.locator("#disclosure-export-extras");
  await expect(extras.locator(".disclosure__values")).toContainText("AI tag");
  await extras.locator("summary").click();
  const tag = exportPanel.getByRole("switch", { name: "Add a machine-readable AI tag" });
  await expect(tag).toBeEnabled();
  await expect(tag).toBeChecked();
  await tag.click();
  await expect(tag).not.toBeChecked();
  await expect(exportPanel.getByText("This project uses a cloned voice")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Export bundle" })).toBeVisible();

  const cloned = await seedProject(request, { name: "Cloned Film", shots: 1, clonedVoice: true });
  await page.route(`**/api/storyboard/projects/${cloned.id}/films`, (route) =>
    route.fulfill({
      json: { films: [{ file: "exports/cloned-film.mp4", name: "cloned-film.mp4", bytes: 3_500_000, modifiedAt: 1_790_000_000 }] },
    }),
  );
  await openProject(page, cloned.name, "Export");
  const panel = page.getByRole("region", { name: "Export" });
  await panel.locator("#disclosure-export-extras summary").click();
  const forced = panel.getByRole("switch", { name: "Add a machine-readable AI tag" });
  await expect(forced).toBeChecked();
  await expect(forced).toBeDisabled();
  await expect(panel.getByText("This project uses a cloned voice, so the AI tag is always written.")).toBeVisible();

  await expect(panel.getByRole("radiogroup", { name: "Aspect ratio" })).toBeVisible();
  await expect(panel.getByRole("radiogroup", { name: "Shape" })).toHaveCount(0);

  // Upscale: Same size by default; 4K says it is upscaled from the project size and adds no detail.
  const upscale = panel.getByRole("radiogroup", { name: "Upscale" });
  await expect(upscale.getByRole("radio", { name: "Same size" })).toHaveAttribute("aria-checked", "true");
  await upscale.getByRole("radio", { name: "2160p (4K)" }).click();
  await expect(upscale.getByRole("radio", { name: "2160p (4K)" })).toHaveAttribute("aria-checked", "true");
  await expect(panel.getByText(/Upscaled from 1280 × 720 to 3840 × 2160 at export/)).toBeVisible();
  await upscale.getByRole("radio", { name: "Same size" }).click();
  await expect(panel.getByText(/Upscaled from/)).toHaveCount(0);
  await expect(panel.getByText("Estimate: unknown until the first run")).toBeVisible();
  // "Before you export" became the "Ready to export?" check in three groups (4c96498b, 25 November).
  const ready = page.getByRole("region", { name: "Ready to export?" });
  await expect(ready.getByRole("heading", { name: "Ready to export?" })).toBeVisible();
  await expect(ready.getByText("A cloned voice is used, so the AI tag is always written.")).toBeVisible();
  await expect(panel.getByRole("button", { name: "Export MP4" })).toBeVisible();
  await expect(panel.getByRole("button", { name: /Export for an editor/ })).toBeVisible();

  const films = panel.locator(".film-list");
  await expect(films.getByRole("heading", { name: "Film" })).toBeVisible();
  await expect(films).toContainText("cloned-film.mp4");
  await expect(films).toContainText("3.3 MB");
  await expect(films.getByRole("button")).toHaveCount(1);
});

test("Export: when the film is written, the stage line stops saying to export it", async ({ page, request }) => {
  // The example project: its shots have clips, so Export is allowed.
  const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
  const made = await request.post(`${API_BASE}/api/storyboard/sample`, { headers, data: { name: "Stage After Export" } });
  expect(made.ok(), `sample -> ${made.status()}`).toBeTruthy();
  const project = (await made.json()).project as { id: string; name: string };
  // The render is stood in for: it runs, and its next reading is done. The film's file on disk is what marks the
  // Export stage done, so the project's stage is given as done from the moment the stand-in finishes.
  let job: Record<string, unknown> | null = null;
  await page.route(`**/api/storyboard/projects/${project.id}/render`, async (route) => {
    if (route.request().method() === "POST") job = { renderId: "r-stage", projectId: project.id, preview: false, state: "running", progress: 0.2, message: "shots" };
    else if (job) job = { ...job, state: "done", progress: 1, file: "exports/stage-after-export.mp4" };
    await route.fulfill({ json: { render: job, hasPreview: false } });
  });
  await page.route(`**/api/storyboard/projects/${project.id}`, async (route) => {
    if (route.request().method() !== "GET") return route.fallback();
    const response = await route.fetch();
    const body = await response.json();
    if (job?.state === "done") {
      const stage = (body.guide.stages.stages as Array<{ id: string; status: string; message: string }>).find((item) => item.id === "export");
      if (stage) Object.assign(stage, { status: "done", message: "The film is exported." });
    }
    await route.fulfill({ response, json: body });
  });
  await openProject(page, project.name, "Export");
  const line = page.locator(".stage-rail__panel");
  await expect(line).toContainText("Export the film.");
  await page.getByRole("region", { name: "Export" }).getByRole("button", { name: "Export MP4" }).click();
  // Without leaving the tab: the project is read again when the export ends.
  await expect(line).toContainText("The film is exported.");
});

test("first-run walk: the guide ticks as the work happens, without ever needing a character", async ({ page, request }) => {
  // A project with two shots, the first with an imported still (as a gallery send would make it).
  const project = await seedProject(request, { name: "Walk Film", shots: 2, takes: 1 });
  await openProject(page, project.name, "Overview");
  // The step bar: the seeded shots have no prompt yet, so Shots needs a look; the optional Cast step is to do and
  // the pictures are under way (one of two).
  await expect(stage(page, "Shots")).toHaveAccessibleName("Shots 2 without words");
  await expect(stage(page, "Shots")).toHaveClass(/stage-rail__step--attention/);
  await expect(stage(page, "Cast")).toHaveAccessibleName("Cast To do");
  await expect(stage(page, "Pictures")).toHaveAccessibleName("Pictures 1 of 2");
  await stage(page, "Shots").click();
  await expect(rail(page)).toContainText("Shots · 2 shots have no prompt.");
  await openProjectTab(page, "Overview");
  await expect(page.getByText(/^2 shots · 0 with a clip · 1 still only/)).toBeVisible();
  // Until the lead starts, Overview's one bright button is "Start the lead": the stage line has no button there.
  // "Work by hand instead" goes to Pictures, where a shot is added by hand.
  await expect(rail(page).locator(".stage-rail__button")).toHaveCount(0);
  await page.locator(".lead-panel").getByRole("button", { name: "Work by hand instead" }).click();
  await expect(page.locator("#project-panel-pictures")).toBeVisible();
  await expect(rail(page).getByRole("tab", { selected: true })).toHaveAccessibleName(/^Pictures /);

  // The Storyboard run bar: neither shot has a prompt, so Make leaves both out and says so (review 2026-12-15).
  const runBar = page.getByRole("region", { name: "Make shots" });
  await expect(runBar.getByRole("button", { name: /^Make \d+ missing/ })).toHaveCount(0);
  await expect(runBar).toContainText("Shots 1, 2 have no prompt yet, so Make leaves them out.");
  await expect(page.getByRole("group", { name: "Shot lengths" }).getByRole("button")).toHaveCount(2);

  // Use the still as a reference: the Cast gets an entry with that picture and the guide ticks Cast.
  await page.getByRole("button", { name: "More actions for shot 1" }).click();
  await page.getByRole("menuitem", { name: "Use still as reference" }).click();
  await expect(page.getByRole("tab", { name: /^Cast/ })).toContainText("1");
  await openProjectTab(page, "Cast");
  await expect(page.locator(".cast-card").getByRole("button", { name: /^Remove picture/ })).toHaveCount(1);
  await expect(stage(page, "Cast")).toHaveAccessibleName("Cast 1 1 picked");
  await expect(stage(page, "Cast")).toHaveClass(/stage-rail__step--done/);
});
