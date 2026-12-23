import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { deflateSync } from "node:zlib";
import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { API_BASE, RUN_HOME, TOKEN, goToProjects, writeFixtureMedia, openNewProjectDialog, openProject, openProjectTab, projectsNavButton, seedProject } from "./helpers";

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
  // Pictures has no shots to show yet: it says to write them first, on Shots (where shots are added).
  await openProjectTab(page, "Pictures");
  const pictures = page.locator("#project-panel-pictures");
  await expect(pictures.getByText("No shots yet. Write them first.")).toBeVisible();
  await pictures.getByRole("button", { name: "Go to Shots" }).click();
  await expect(stage(page, "Shots")).toHaveAttribute("aria-selected", "true");

  // The back link returns to the list, where the new card is listed with its format.
  await shell(page).getByRole("button", { name: "Projects", exact: true }).click();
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
  // Start from: the kind of project only. No choice writes shots; the shot list is picked on Overview (polish review M6).
  const start = dialog.getByRole("radiogroup", { name: "Start from" });
  for (const name of ["Blank", "Music video", "Edit my own files"]) {
    await expect(start.getByRole("radio", { name: new RegExp(`^${name}`) })).toBeVisible();
  }
  // D0267: the sample film is hidden until there is a top-notch one.
  for (const name of ["Sample film", "Vertical social", "Short story", "Scene"]) await expect(start.getByRole("radio", { name: new RegExp(`^${name}`) })).toHaveCount(0);
  await expect(dialog.getByText(/pick the shot list: Trailer, Dialogue scene, Music video, or free\./)).toBeVisible();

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

  // Export: the film's own shape is named with its pixels, not asked again (B1533 m11); another shape is offered on
  // asking, with a warning, and keeps the resolution.
  await openProjectTab(page, "Export");
  const exportPanel = page.getByRole("region", { name: "Export" });
  await expect(exportPanel.getByText("4:5 Portrait post · 1080 × 1350 px, as set on Overview.")).toBeVisible();
  const exportShapes = exportPanel.getByRole("radiogroup", { name: "Aspect ratio" });
  await expect(exportShapes).toHaveCount(0);
  await exportPanel.getByRole("button", { name: "Export in another shape" }).click();
  await expect(exportPanel.getByText(/the shots are reframed at export, not made again/)).toBeVisible();
  await expect(exportShapes.getByRole("radio", { name: /^4:5$/ })).toHaveAttribute("aria-checked", "true");
  await expect(exportShapes.getByRole("radio", { name: /^4:5$/ })).toContainText("Portrait post");
  await exportShapes.getByRole("radio", { name: /^3:4$/ }).click();
  await expect(exportShapes.getByRole("radio", { name: /^3:4$/ })).toHaveAttribute("aria-checked", "true");
  await expect(exportPanel.getByText(/1080 × 1440 px, as set on Overview\./)).toBeVisible();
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

test("new project at 1080p 9:16: the dialog sets the kind and format, the shots come later", async ({ page, request }) => {
  const dialog = await newProjectDialog(page);
  await dialog.getByRole("textbox").first().fill("Night Market Reel");
  await dialog.getByRole("radio", { name: /^9:16$/ }).click();
  await dialog.getByRole("radio", { name: /^1080p/ }).click();
  await expect(dialog.getByRole("radio", { name: /^1080p/ })).toContainText("1080 × 1920");
  await dialog.getByRole("radiogroup", { name: "Frame rate" }).getByRole("radio", { name: "30 fps" }).click();
  await dialog.getByRole("button", { name: "Create" }).click();

  await expect(title(page, "Night Market Reel")).toBeVisible();
  await expect(settingsButton(page)).toHaveAttribute("title", "9:16 · 1080p · 30 fps");
  // No shots were written by the dialog; Overview's Shot list is where the shape of the shots is picked.
  await expect(stage(page, "Shots")).not.toHaveAccessibleName(/\d+ shots/);
  await expect(page.getByRole("group", { name: "Shot list" })).toBeVisible();

  // With shots written, the flow runs in order: Style is the current step until it is picked or skipped (journey
  // review M1). On the Pictures step the run home has no model, so its button is held and says why.
  const film = await seedProject(request, { name: "Night Market Shots", shots: 3, prompt: "a lantern stall at night" });
  await openProject(page, film.name, "Overview");
  await expect(stage(page, "Shots")).toHaveAccessibleName(/^Shots 3 shots, \d+ s$/);
  await expect(stage(page, "Shots")).toHaveClass(/stage-rail__step--done/);
  await expect(stage(page, "Style")).toHaveAttribute("aria-current", "step");
  await expect(stage(page, "Pictures")).not.toHaveAttribute("aria-current", "step");
  await expect(stage(page, "Pictures")).toHaveAccessibleName("Pictures 0 of 3");
  // The step line describes the step in view: Overview here, the pictures on their own step.
  await expect(rail(page)).toContainText("Step 1 of 8");
  await stage(page, "Pictures").click();
  await expect(rail(page)).toContainText("Step 5 of 8");
  // On its own step the step line leaves Make and the reason to the step's card (review m14), which points at it.
  await expect(rail(page).getByRole("button", { name: "Make the pictures" })).toHaveCount(0);
  await expect(rail(page).getByRole("note")).toHaveCount(0);
  await openProjectTab(page, "Pictures");
  const make = page.getByRole("button", { name: "Make a picture for the 3 shots without one" });
  await expect(make).toBeDisabled();
  await expect(make).toHaveAccessibleDescription("No picture model is installed. Get one under Images > Models.");
  await expect(page.locator("[data-shot-row]").first()).toContainText("a lantern stall at night");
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
  // Your film (studio flow, WP1): the size with its fit, the shape and the frame rate are always in view.
  const overview = page.getByRole("region", { name: "Your film" });
  await expect(overview.getByRole("radio", { name: /^(720p|1080p|4K)/ })).toHaveCount(3);
  await overview.getByRole("radiogroup", { name: "Size" }).getByRole("radio", { name: /^1080p/ }).click();
  await overview.getByRole("radio", { name: "50 fps" }).click();
  await expect(settingsButton(page)).toHaveAttribute("title", "16:9 · 1080p · 50 fps");
  // The Narrator's voice is a picker over the real voice list, not a blank text box.
  await expect(page.getByText("Narrator's voice")).toBeVisible();
  await expect(page.getByText("Automatic: picked when the lines are spoken")).toBeVisible();
  await page.getByRole("button", { name: "Change voice" }).click();
  await expect(page.getByRole("searchbox", { name: "Search voices" })).toBeVisible();
  await expect(page.getByRole("radio", { name: "Automatic: picked when the lines are spoken" })).toBeChecked();
});

test("a project with no cast: a shot with no words, and nothing asks for a character", async ({ page, request }) => {
  const dialog = await newProjectDialog(page);
  await dialog.getByRole("textbox").first().fill("Busy Street");
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(title(page, "Busy Street")).toBeVisible();
  // The cast is optional: nothing on the bar asks for it.
  await expect(stage(page, "Cast")).toHaveAccessibleName("Cast To do");
  await expect(stage(page, "Cast")).not.toHaveAttribute("aria-current", "step");
  await expect(rail(page).getByRole("button", { name: "Open Cast" })).toHaveCount(0);
  const listed = await request.get(`${API_BASE}/api/storyboard/projects`, { headers: { Authorization: `Bearer ${TOKEN}` } });
  const id = ((await listed.json()) as { projects: Array<{ id: string; name: string }> }).projects.find((p) => p.name === "Busy Street")!.id;
  const fresh = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers: { Authorization: `Bearer ${TOKEN}` } });
  const revision = ((await fresh.json()) as { project: { revision: number } }).project.revision;
  await request.post(`${API_BASE}/api/storyboard/projects/${id}/ops`, {
    headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" }, data: { revision, op: "add_shot", args: {} },
  });
  await page.reload();
  await openProjectTab(page, "Pictures");
  const row = page.locator("[data-shot-row]").first();
  await expect(row).toContainText("Write what we see in this shot first."); // and no character asked for
  await expect(row).toContainText("No style or cast yet: the words alone make the picture.");
  await expect(page.getByText("Shot 1 has no words yet, so Make leaves it out.")).toBeVisible();
  await openProjectTab(page, "Cast");
  await expect(page.getByText(/^No characters yet\. Ask the writer, or add one yourself\./)).toBeVisible();
  await expect(page.getByRole("button", { name: "Go on without characters" })).toBeVisible();
});

test("cast: a character's own pictures from the Image gallery and a shot still; one is picked", async ({ page, request }) => {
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
  await page.getByRole("button", { name: "Add a character" }).click();
  const card = page.locator("[data-flow-step=cast] section[data-ref]").first();
  await card.getByRole("textbox", { name: "Name", exact: true }).fill("Keeper");
  await card.getByRole("textbox", { name: "How they look" }).fill("Old man, wool hat");
  // Typing then going straight to the picker loses nothing.
  await card.getByRole("button", { name: "Add a picture of your own" }).click();
  await page.getByRole("dialog", { name: "Add a picture of Keeper" }).getByRole("button", { name: "Cancel" }).click();
  await openProjectTab(page, "Overview");
  await openProjectTab(page, "Cast");
  await expect(card.getByRole("textbox", { name: "How they look" })).toHaveValue("Old man, wool hat");
  await expect(card.getByRole("textbox", { name: "Name", exact: true })).toHaveValue("Keeper");

  const addPicture = async (source: "Image gallery" | "From a shot", pick: string | RegExp) => {
    await card.getByRole("button", { name: "Add a picture of your own" }).click();
    const picker = page.getByRole("dialog", { name: "Add a picture of Keeper" });
    await picker.getByRole("tab", { name: source }).click();
    await picker.getByRole("button", { name: pick }).click();
    await expect(picker).toBeHidden();
  };
  await addPicture("Image gallery", "Use keeper front");
  await addPicture("From a shot", "Use Shot 1 · picture 1");

  await expect(card.locator(".flow-tile[data-candidate]")).toHaveCount(2);
  await expect(card.getByText("Yours")).toHaveCount(2);
  await expect(card.getByText("2 made. Click one to pick it.")).toBeVisible();
  // One picture is picked; Undo takes the pick back.
  await card.getByRole("button", { name: "Keeper 2", exact: true }).click();
  await expect(card.getByRole("button", { name: "Keeper 2, picked" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("tab", { name: /^Cast/ })).toContainText("1");
  await shell(page).getByRole("button", { name: "Undo" }).click();
  await expect(card.getByRole("button", { name: "Keeper 2", exact: true })).toHaveAttribute("aria-pressed", "false");
});

test("cast: pictures from a chosen file, a paste and a drop on the card", async ({ page, request }) => {
  const png = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
    "base64",
  );
  const project = await seedProject(request, { name: "Files Film" });
  await openProject(page, project.name, "Cast");
  await page.getByRole("button", { name: "Add a place" }).click();
  const card = page.locator("[data-flow-step=cast] section[data-ref]").first();
  await card.getByRole("textbox", { name: "Name", exact: true }).fill("Harbour");
  await card.getByRole("textbox", { name: "Name", exact: true }).blur();
  const picker = page.getByRole("dialog", { name: "Add a picture of Harbour" });
  const tiles = card.locator(".flow-tile[data-candidate]");

  // Choose file: the native chooser's input, as the user's pick would fill it.
  await card.getByRole("button", { name: "Add a picture of your own" }).click();
  await expect(picker.getByRole("tab", { name: "This computer" })).toHaveAttribute("aria-selected", "true");
  await picker.locator('input[type="file"]').setInputFiles({ name: "harbour-front.png", mimeType: "image/png", buffer: png });
  await expect(picker).toBeHidden();
  await expect(tiles).toHaveCount(1);

  // Paste: a picture pasted on the card.
  await card.evaluate((el, b64) => {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const data = new DataTransfer();
    data.items.add(new File([bytes], "pasted.png", { type: "image/png" }));
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, png.toString("base64"));
  await expect(tiles).toHaveCount(2);

  // Drop on the card: one more of its own pictures.
  await card.evaluate((el, b64) => {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const data = new DataTransfer();
    data.items.add(new File([bytes], "harbour-side.png", { type: "image/png" }));
    for (const type of ["dragover", "drop"]) el.dispatchEvent(new DragEvent(type, { dataTransfer: data, bubbles: true, cancelable: true }));
  }, png.toString("base64"));
  await expect(tiles).toHaveCount(3);
  await expect(card.getByText("Yours")).toHaveCount(3);
});

test("takes: a shot's picture is in the film, its clip is missing; locking it leaves it out of Make", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Takes Film", shots: 1, takes: 2, prompt: "a lighthouse at dawn" });
  // The run home has no video model, which holds Make (FU-474, its own test below): answer as with one installed.
  await page.route("**/api/storyboard/projects/*/estimate", (route) =>
    route.fulfill({
      json: {
        what: "both", shots: 1, stills: 1, clips: 1, seconds: 60, stillSeconds: 20, peakGb: 12, totalGb: 64, diskMb: 20,
        basis: "estimated", missing: [], imageModel: "Img", videoModel: "Vid",
      },
    }),
  );
  await openProject(page, project.name, "Pictures");

  // Both takes hold the same picture with no clip: one picture, in the film; both takes are in the shot's takes.
  await expect(page.getByText("1 of 1 shots have a picked picture.")).toBeVisible();
  const row = page.locator("[data-shot-row]").first();
  await expect(row.getByRole("button", { name: "Picture 1, in the film" })).toHaveAttribute("aria-pressed", "true");
  await expect(row.getByRole("button", { name: "All pictures and clips (2)" })).toBeVisible();

  // The shot still needs its clip: Clips counts it and offers to make it from the picked picture.
  await openProjectTab(page, "Clips");
  await expect(page.getByText("0 of 1 shots have a clip in the film.")).toBeVisible();
  await expect(page.locator("[data-shot-row]").first()).toContainText("Starts from picture 1.");
  await expect(page.getByRole("button", { name: "Make a clip for the 1 shot without one" })).toBeEnabled();

  // Locked, the shot is left out of Make, and its row says how to change that.
  const latest = await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers: { Authorization: `Bearer ${TOKEN}` } });
  const film = ((await latest.json()) as { project: { revision: number; shots: Array<{ id: string }> } }).project;
  await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, {
    headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" },
    data: { revision: film.revision, op: "lock", args: { shotId: film.shots[0].id, locked: true } },
  });
  await page.reload();
  await expect(page.getByText("1 shot without a clip is locked.")).toBeVisible();
  await expect(page.getByRole("button", { name: /^Make a clip for/ })).toHaveCount(0);
  await expect(page.locator("[data-shot-row]").first()).toContainText("Shot 1 is locked. Unlock it in Shots to make clips.");

  // Shots unlocks it, by keyboard, while the shot's words stay closed (FE-1); Clips then offers its clip again.
  await openProjectTab(page, "Shots");
  await expect(page.getByLabel("What we see in shot 1")).toBeDisabled();
  await page.getByRole("button", { name: "Unlock this shot" }).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByLabel("What we see in shot 1")).toBeEnabled();
  await expect(page.getByRole("button", { name: "Unlock this shot" })).toHaveCount(0);
  // The control keeps the focus, now to lock it again, and the change is said.
  const again = page.getByRole("button", { name: "Lock this shot", exact: true });
  await expect(again).toBeFocused();
  await expect(page.locator("[data-shot-id]").first().getByRole("status").filter({ hasText: "Shot 1 is unlocked." })).toHaveCount(1);
  await page.keyboard.press("Enter");
  await expect(page.getByRole("button", { name: "Unlock this shot" })).toBeFocused();
  await expect(page.locator("[data-shot-id]").first().getByRole("status").filter({ hasText: "Shot 1 is locked." })).toHaveCount(1);
  await page.keyboard.press("Enter");
  await expect(again).toBeFocused();
  await openProjectTab(page, "Clips");
  await expect(page.getByRole("button", { name: "Make a clip for the 1 shot without one" })).toBeEnabled();
});

test("no video model installed: Make is held and says why (FU-474)", async ({ page, request }) => {
  // The run home has no image or video model; the backend's own estimate names what is missing.
  const project = await seedProject(request, { name: "No Model Film", shots: 1, takes: 1, prompt: "a lighthouse at dawn" });
  await openProject(page, project.name, "Clips");
  const clips = page.locator("#project-panel-clips");
  await expect(clips.getByRole("note").first()).toContainText("No clip model is installed.");
  const make = clips.getByRole("button", { name: "Make a clip for the 1 shot without one" });
  await expect(make).toBeDisabled();
  await expect(make).toHaveAttribute("title", /No clip model is installed\./);
  await expect(clips.getByRole("button", { name: "More clips" }).or(clips.getByRole("button", { name: "Make clips" }))).toBeDisabled();

  // The step line says what to do; on Clips the card holds the step's one Make (design review M4), held above.
  await openProjectTab(page, "Overview");
  // The shot has a still, so its Clips step asks for the clip.
  await stage(page, "Clips").click();
  await expect(rail(page)).toContainText("Make a clip for 1 shot and pick one for each.");
  await expect(rail(page).getByRole("button", { name: "Make the clips" })).toHaveCount(0);
  await expect(make).toBeDisabled();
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

  // The shape is named, not asked again (B1533 m11).
  await expect(panel.getByText(/· 1280 × 720 px, as set on Overview\./)).toBeVisible();
  await expect(panel.getByRole("radiogroup", { name: "Aspect ratio" })).toHaveCount(0);

  // Upscale: Same size by default; 4K says it is upscaled from the project size and adds no detail.
  const upscale = panel.getByRole("radiogroup", { name: "Upscale" });
  await expect(upscale.getByRole("radio", { name: "Same size" })).toHaveAttribute("aria-checked", "true");
  await upscale.getByRole("radio", { name: "2160p (4K)" }).click();
  await expect(upscale.getByRole("radio", { name: "2160p (4K)" })).toHaveAttribute("aria-checked", "true");
  await expect(panel.getByText(/Upscaled from 1280 × 720 to 3840 × 2160 at export/)).toBeVisible();
  await upscale.getByRole("radio", { name: "Same size" }).click();
  await expect(panel.getByText(/Upscaled from/)).toHaveCount(0);
  await expect(panel.getByText(/until the first run/)).toHaveCount(0);
  // "Ready to export?" became Export's one check list, "Check" (studio flow, WP7).
  const ready = page.getByRole("region", { name: "Check" });
  await expect(ready.getByRole("heading", { name: "Check" })).toBeVisible();
  await ready.locator("#disclosure-export-check-details summary").click();
  await expect(ready.getByText("A cloned voice is used, so the AI tag is always written.")).toBeVisible();
  await expect(panel.getByRole("button", { name: "Export MP4" })).toBeVisible();
  await expect(panel.getByRole("button", { name: /Export for an editor/ })).toBeVisible();

  const films = panel.locator(".film-list");
  await expect(films.getByRole("heading", { name: "Film" })).toBeVisible();
  await expect(films).toContainText("cloned-film.mp4");
  await expect(films).toContainText("3.5 MB");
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
  // Before: the line counts the check's own points worth a look (review m9), as many as the check lists.
  await expect(page.locator("#disclosure-export-check-details")).toBeVisible();
  const worth = await page.locator(".flow-check--warn").count();
  await expect(line).toContainText(worth === 0 ? "Export the film." : worth === 1 ? "1 point is worth a look before you export."
    : `${worth} points are worth a look before you export.`);
  await page.getByRole("region", { name: "Export" }).getByRole("button", { name: "Export MP4" }).click();
  // Without leaving the tab: the project is read again when the export ends.
  await expect(line).toContainText("The film is exported.");
});

test("first-run walk: the guide ticks as the work happens, without ever needing a character", async ({ page, request }) => {
  // A project with two shots, the first with an imported still (as a gallery send would make it).
  const project = await seedProject(request, { name: "Walk Film", shots: 2, takes: 1 });
  await openProject(page, project.name, "Overview");
  // The step bar: the seeded shots have no words yet, so Shots needs a look; the optional Cast step is to do and
  // the pictures are under way (one of two).
  await expect(stage(page, "Shots")).toHaveAccessibleName("Shots 2 with no words");
  await expect(stage(page, "Shots")).toHaveClass(/stage-rail__step--attention/);
  await expect(stage(page, "Cast")).toHaveAccessibleName("Cast To do");
  await expect(stage(page, "Pictures")).toHaveAccessibleName("Pictures 1 of 2");
  await stage(page, "Shots").click();
  await expect(rail(page)).toContainText("Shots · 2 shots have no words yet.");
  await openProjectTab(page, "Overview");
  await expect(page.getByText(/^2 shots · 0 with a clip · 1 still only/)).toBeVisible();
  // Overview's step line keeps Next (design review M6), to Style; there is no lead column (B2). The walk goes on to
  // Pictures.
  await expect(page.locator(".lead-panel")).toHaveCount(0);
  await rail(page).getByRole("button", { name: "Next: Style" }).click();
  await expect(page.locator("#project-panel-style")).toBeVisible();
  await openProjectTab(page, "Pictures");
  await expect(page.locator("#project-panel-pictures")).toBeVisible();
  await expect(rail(page).getByRole("tab", { selected: true })).toHaveAccessibleName(/^Pictures /);

  // Pictures: shot 1 has its imported picture; shot 2 has no words yet, so Make leaves it out and says so.
  await expect(page.getByText("1 of 2 shots have a picked picture.")).toBeVisible();
  await expect(page.getByRole("button", { name: /^Make a picture for/ })).toHaveCount(0);
  await expect(page.getByText("Shot 2 has no words yet, so Make leaves it out.")).toBeVisible();
  await expect(page.locator("[data-shot-row]").nth(1)).toContainText("Write what we see in this shot first.");

  // A character with a picture: the Cast gets an entry and the guide ticks Cast.
  const latest = await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers: { Authorization: `Bearer ${TOKEN}` } });
  const revision = ((await latest.json()) as { project: { revision: number } }).project.revision;
  await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, {
    headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" },
    data: { revision, op: "add_reference", args: { kind: "character", name: "Mara", image: writeFixtureMedia().still } },
  });
  await page.reload();
  await expect(page.getByRole("tab", { name: /^Cast/ })).toContainText("1");
  await openProjectTab(page, "Cast");
  // The still is the character's picture in use, shown first on its card.
  await expect(page.locator("[data-flow-step=cast] [data-in-use]")).toHaveCount(1);
  await expect(stage(page, "Cast")).toHaveAccessibleName("Cast 1 picked");
  await expect(stage(page, "Cast")).toHaveClass(/stage-rail__step--done/);
});

/** A 6 s mono WAV of a soft tone (stdlib only), for a song attached by path. */
function writeTone(file: string): string {
  const rate = 8000;
  const n = rate * 6;
  const data = Buffer.alloc(n * 2);
  for (let i = 0; i < n; i++) data.writeInt16LE(Math.round(0.2 * Math.sin((2 * Math.PI * 220 * i) / rate) * 32000), i * 2);
  const head = Buffer.alloc(44);
  head.write("RIFF", 0);
  head.writeUInt32LE(36 + data.length, 4);
  head.write("WAVEfmt ", 8);
  head.writeUInt32LE(16, 16);
  head.writeUInt16LE(1, 20);
  head.writeUInt16LE(1, 22);
  head.writeUInt32LE(rate, 24);
  head.writeUInt32LE(rate * 2, 28);
  head.writeUInt16LE(2, 32);
  head.writeUInt16LE(16, 34);
  head.write("data", 36);
  head.writeUInt32LE(data.length, 40);
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, Buffer.concat([head, data]));
  return file;
}

test("a song attached by its file path takes the lyrics typed beside it (B1585)", async ({ page, request }) => {
  const dialog = await newProjectDialog(page);
  await dialog.getByRole("radio", { name: /^Music video/ }).click();
  await dialog.getByRole("textbox").first().fill("Lyrics By Path");
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(title(page, "Lyrics By Path")).toBeVisible();
  const song = writeTone(path.join(RUN_HOME, "fixtures", "lyrics-by-path.wav"));
  await page.getByLabel("Lyrics (optional)").fill("[verse]\nIntroducing the CryptoRaptor\nGetting you ready for the rapture");
  const box = page.locator(".path-field").filter({ hasText: "Or an audio file" });
  await box.getByRole("textbox").fill(song);
  await box.getByRole("button", { name: "Attach" }).click();
  const auth = { headers: { Authorization: `Bearer ${TOKEN}` } };
  const list = await (await request.get(`${API_BASE}/api/storyboard/projects`, auth)).json();
  const id = (list.projects as Array<{ id: string; name: string }>).find((p) => p.name === "Lyrics By Path")!.id;
  await expect.poll(async () => {
    const saved = await (await request.get(`${API_BASE}/api/storyboard/projects/${id}`, auth)).json();
    return saved.project.song?.lyrics ?? null;
  }).toEqual(["Introducing the CryptoRaptor", "Getting you ready for the rapture"]);
});

test("a new music video opens on its Song stage with the Music video shot list chosen (B1576)", async ({ page, request }) => {
  const dialog = await newProjectDialog(page);
  await dialog.getByRole("radio", { name: /^Music video/ }).click();
  await dialog.getByRole("textbox").first().fill("Raptor Anthem");
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(title(page, "Raptor Anthem")).toBeVisible();
  await expect(stage(page, "Song")).toHaveAttribute("aria-selected", "true");
  await expect(page.locator("#project-panel-shots")).toBeVisible();
  const list = await (await request.get(`${API_BASE}/api/storyboard/projects`, { headers: { Authorization: `Bearer ${TOKEN}` } })).json();
  const id = (list.projects as Array<{ id: string; name: string }>).find((p) => p.name === "Raptor Anthem")!.id;
  const saved = await (await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers: { Authorization: `Bearer ${TOKEN}` } })).json();
  expect(saved.project.plan.template).toBe("music-video");
  // The template choice is where Undo starts: nothing to undo on a new project.
  expect(saved.project.undoStack).toHaveLength(0);
});
