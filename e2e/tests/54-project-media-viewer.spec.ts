import { test, expect } from "./fixtures";
import type { APIRequestContext, Page } from "@playwright/test";
import { API_BASE, TOKEN, goTo, openProject, openProjectTab, writeFixtureMedia } from "./helpers";

// B1465: a project picture or clip opens large from a shot card, a take, a cast picture and a board card, without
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

test("Shot card and takes: the picture opens large, keys step and close, focus goes back", async ({ page, request }) => {
  let payload = await post(request, "/api/storyboard/sample", { name: "Viewer film" });
  const { still } = writeFixtureMedia();
  payload = await post(request, `/api/storyboard/projects/${payload.project.id}/ops`, {
    revision: payload.project.revision, op: "import_take", args: { shotId: payload.project.shots[0].id, still },
  });
  await openProject(page, "Viewer film", "Storyboard");
  const card = page.locator("article.shot-card").first();
  const open = card.getByRole("button", { name: "Open shot 1 large" });

  // Keyboard: Enter on the picture's button opens the viewer, not the shot editor.
  await open.focus();
  await page.keyboard.press("Enter");
  await expect(viewer(page)).toBeVisible();
  await expect(page.locator(".shot-editor, .drawer[role='dialog']")).toHaveCount(0);
  // Takes go by their Variations panel names: the imported picture is picture 2.
  await expect(viewer(page)).toContainText("Shot 1 · Picture 2");
  await expect(viewer(page)).toContainText("2 of 2");
  await expect(viewer(page).locator("img.media-viewer__media")).toBeVisible();
  await page.keyboard.press("ArrowLeft");
  await expect(viewer(page)).toContainText("1 of 2");
  // The first take of the sample's first shot has a clip: it plays with controls.
  await expect(viewer(page).locator("video.media-viewer__media[controls]")).toBeVisible();
  await viewer(page).getByRole("button", { name: "Next" }).click();
  await expect(viewer(page)).toContainText("2 of 2");
  await page.keyboard.press("Escape");
  await expect(viewer(page)).toHaveCount(0);
  await expect(open).toBeFocused();

  // A take: a click on another take still picks it (and opens nothing); a click on the take in use opens it large.
  const takes = card.getByRole("radiogroup", { name: "Takes" }).getByRole("radio");
  await expect(takes.nth(1)).toHaveAttribute("aria-checked", "true");
  await takes.nth(0).click();
  await expect(takes.nth(0)).toHaveAttribute("aria-checked", "true");
  await expect(viewer(page)).toHaveCount(0);
  await takes.nth(0).click();
  await expect(viewer(page)).toContainText("Shot 1 · Picture 1, clip 1");
  await viewer(page).getByRole("button", { name: "Close" }).click();
  await expect(viewer(page)).toHaveCount(0);
  await expect(takes.nth(0)).toBeFocused();

  // A clip's Play in the middle of the card still plays it in the card.
  await card.getByRole("button", { name: "Play clip" }).click();
  await expect(card.locator("video.shot-card__video")).toBeVisible();
  await expect(viewer(page)).toHaveCount(0);
});

test("D0230: a clip's poster and an Overview thumbnail open large; going to the shot is its own action", async ({ page, request }) => {
  await post(request, "/api/storyboard/sample", { name: "Poster film" });
  await openProject(page, "Poster film", "Storyboard");
  const card = page.locator("article.shot-card").first();
  // The sample's shots have clips: a click anywhere on the poster opens the viewer, where the clip plays.
  await card.locator(".shot-card__media").click({ position: { x: 12, y: 40 } });
  await expect(viewer(page).locator("video.media-viewer__media[controls]")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(viewer(page)).toHaveCount(0);
  await expect(card.getByRole("button", { name: "Open shot 1 large" })).toBeFocused();
  // Play in the middle is still its own button.
  await expect(card.getByRole("button", { name: "Play clip" })).toBeVisible();

  await openProjectTab(page, "Overview");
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
  await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^(Drafts|Final|Storyboard)/ }).first()).toBeVisible();
  await expect(page.locator("article.shot-card").nth(1)).toBeVisible();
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
