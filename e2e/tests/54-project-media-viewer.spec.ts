import { test, expect } from "./fixtures";
import type { APIRequestContext, Page } from "@playwright/test";
import { API_BASE, TOKEN, goTo, openProject, openProjectTab, writeFixtureMedia } from "./helpers";

// B1465: a project picture or clip opens large from a Pictures or Clips tile, a take, a cast picture and a board card, without
// taking over what those already do on a click, a drag or a key. B1463: an open gallery shows what a job that just
// finished made, without reading the catalogue again. No model is needed: the sample film brings stills and clips.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Payload {
  project: { id: string; revision: number; shots: Array<{ id: string }> };
}

async function post(request: APIRequestContext, url: string, data: unknown): Promise<Payload> {
  const response = await request.post(`${API_BASE}${url}`, { headers, data });
  expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return (await response.json()) as Payload;
}

const viewer = (page: Page) => page.locator(".media-viewer[role='dialog']");

test("Pictures and Clips: a picture or clip opens large from its corner, keys step and close, focus goes back; a click picks", async ({ page, request }) => {
  let payload = await post(request, "/api/storyboard/sample", { name: "Viewer film" });
  const { still } = writeFixtureMedia();
  payload = await post(request, `/api/storyboard/projects/${payload.project.id}/ops`, {
    revision: payload.project.revision, op: "import_take", args: { shotId: payload.project.shots[0].id, still },
  });
  await openProject(page, "Viewer film", "Pictures");
  const row = page.locator("[data-shot-row]").first();
  const open = row.getByRole("button", { name: "Open Picture 2 large" });

  // Keyboard: Enter on the corner button opens the viewer, not the shot editor.
  await open.focus();
  await page.keyboard.press("Enter");
  await expect(viewer(page)).toBeVisible();
  await expect(page.locator(".shot-editor, .drawer[role='dialog']")).toHaveCount(0);
  // Takes go by their Variations panel names: the imported picture is picture 2.
  await expect(viewer(page)).toContainText("Shot 1 · Picture 2");
  await expect(viewer(page)).toContainText("2 of 2");
  await expect(viewer(page).locator("img.media-viewer__media")).toBeVisible();
  // On Pictures the takes show as pictures, the one with a clip too.
  await page.keyboard.press("ArrowLeft");
  await expect(viewer(page)).toContainText("1 of 2");
  await expect(viewer(page).locator("img.media-viewer__media")).toBeVisible();
  await viewer(page).getByRole("button", { name: "Next" }).click();
  await expect(viewer(page)).toContainText("2 of 2");
  await page.keyboard.press("Escape");
  await expect(viewer(page)).toHaveCount(0);
  await expect(open).toBeFocused();

  // A click on another picture picks it (and opens nothing).
  await row.getByRole("button", { name: "Pick Picture 1" }).click();
  await expect(row.getByRole("button", { name: "Picture 1, in the film" })).toHaveAttribute("aria-pressed", "true");
  await expect(viewer(page)).toHaveCount(0);

  // On Clips the same corner plays the clip with controls.
  await openProjectTab(page, "Clips");
  const clip = page.locator("[data-shot-row]").first().getByRole("button", { name: "Open Clip 1 · from picture 1 large" });
  await clip.click();
  await expect(viewer(page).locator("video.media-viewer__media[controls]")).toBeVisible();
  await viewer(page).getByRole("button", { name: "Close" }).click();
  await expect(viewer(page)).toHaveCount(0);
  await expect(clip).toBeFocused();
});

test("D0230: an Overview thumbnail opens large; going to the shot is its own action", async ({ page, request }) => {
  await post(request, "/api/storyboard/sample", { name: "Poster film" });
  await openProject(page, "Poster film", "Overview");
  const sheet = page.locator(".contact-sheet");
  await expect(sheet.locator(".contact-sheet__thumb").first()).toBeVisible();
  const second = sheet.getByRole("button", { name: "Open shot 2 large" });
  await second.focus();
  await page.keyboard.press("Enter");
  await expect(viewer(page)).toContainText("2 of 4");
  await expect(viewer(page).locator("video.media-viewer__media[controls]")).toBeVisible();
  await page.keyboard.press("ArrowRight");
  await expect(viewer(page)).toContainText("3 of 4");
  await page.keyboard.press("Escape");
  await expect(second).toBeFocused();
  // Still on Overview: opening large did not jump to the shot.
  await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Overview/ })).toHaveAttribute("aria-selected", "true");
  await sheet.getByRole("button", { name: "Go to shot 2" }).click();
  await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Pictures/ })).toHaveAttribute("aria-selected", "true");
  await expect(page.locator("[data-shot-row]").nth(1)).toBeFocused();
});

test("Cast and Board: a cast picture and a board card open large; selecting and dragging are unchanged", async ({ page, request }) => {
  let payload = await post(request, "/api/storyboard/sample", { name: "Viewer cast" });
  const { still } = writeFixtureMedia();
  payload = await post(request, `/api/storyboard/projects/${payload.project.id}/ops`, {
    revision: payload.project.revision, op: "add_reference", args: { kind: "character", name: "Mara", image: still },
  });
  await openProject(page, "Viewer cast", "Cast");
  const picture = page.locator(".cast-card", { has: page.locator("input[value='Mara']") }).getByRole("button", { name: "Open picture 1 large" });
  await picture.click();
  await expect(viewer(page)).toContainText("Mara, picture 1");
  await expect(viewer(page).getByRole("button", { name: "Next" })).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(viewer(page)).toHaveCount(0);
  await expect(picture).toBeFocused();

  await openProjectTab(page, "Board");
  const cards = page.locator(".board-card");
  const first = cards.first();
  // One click selects (the board's own behaviour) and the toolbar then offers the picture large.
  await first.click();
  await expect(first).toHaveAttribute("aria-pressed", "true");
  await expect(viewer(page)).toHaveCount(0);
  await page.getByRole("toolbar", { name: "Board tools" }).getByRole("button", { name: "Open large" }).click();
  await expect(viewer(page)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(viewer(page)).toHaveCount(0);
  // A double click opens it too, and several cards step.
  await first.dblclick();
  await expect(viewer(page)).toBeVisible();
  await expect(viewer(page).getByRole("button", { name: "Next" })).toBeEnabled();
  await page.keyboard.press("Escape");
  // Dragging still moves the card.
  const before = await first.boundingBox();
  await page.mouse.move(before!.x + 40, before!.y + 40);
  await page.mouse.down();
  await page.mouse.move(before!.x + 140, before!.y + 100, { steps: 6 });
  await page.mouse.up();
  const after = await first.boundingBox();
  expect(Math.abs(after!.x - before!.x)).toBeGreaterThan(40);
  await expect(viewer(page)).toHaveCount(0);
});

test("Image Gallery: a picture made by a background job appears while the gallery is open", async ({ page }) => {
  const output = (i: number) => ({
    artifactId: `bg-${i}`, modelId: "mock/image", modelName: "Mock image", prompt: `made in the background ${i}`,
    width: 512, height: 512, steps: 4, guidance: 1, seed: i, createdAt: new Date(Date.UTC(2026, 11, 14, 12, i)).toISOString(),
    durationSeconds: 1, previewUrl: "/none.png",
  });
  let finished = 3;
  let outputs = [output(1)];
  let outputReads = 0;
  let catalogReads = 0;
  await page.route("**/api/jobs/finished", (route) => route.fulfill({ json: { finished } }));
  await page.route("**/api/images/outputs", (route) => {
    outputReads += 1;
    return route.fulfill({ json: { outputs } });
  });
  await page.route("**/api/images/catalog", (route) => {
    catalogReads += 1;
    return route.fallback();
  });
  await goTo(page, "Images", "Gallery");
  const cards = page.locator(".gallery-grid > *");
  await expect(cards).toHaveCount(1);
  const readsOnOpen = outputReads;
  const catalogOnOpen = catalogReads;
  // Nothing finished: the list is not read again.
  await page.waitForTimeout(7000);
  expect(outputReads).toBe(readsOnOpen);
  // A job finishes (the project lead made a picture): the gallery shows it without a restart.
  outputs = [output(2), output(1)];
  finished = 4;
  await expect(cards).toHaveCount(2, { timeout: 10_000 });
  expect(catalogReads).toBe(catalogOnOpen);
});
