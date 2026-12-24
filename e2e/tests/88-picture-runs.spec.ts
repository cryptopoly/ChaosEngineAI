import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, showExperimentalTabs } from "./helpers";
import { image, mockImageGallery, mockImageModels, picture } from "./libraryMocks";
import { WAN_SMALL, clip, mockVideoStudio } from "./videoMocks";

// Whose run is it: Cancel names the run the page started, a run found after a reload can be cancelled there, one that
// waits shows only its place in the queue, and the form is as it was left (IMG-02, IMG-04, IMG-14).
// The backend's answers are the test's own; nothing is loaded or made.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

const RUNTIME = {
  activeEngine: "diffusers", realGenerationAvailable: true, message: "ready", device: null, expectedDevice: "cuda", missingDependencies: [], deviceMemoryGb: 24,
};

/** The backend's side of the runs: what it is asked, and the progress it reports. */
class Backend {
  asked: Array<Record<string, unknown>> = [];
  cancels: Array<Record<string, unknown>> = [];
  /** What Cancel answers. */
  stops = true;
  /** Merged into an idle answer. */
  progress: Record<string, unknown> = {};
  held: Route[] = [];

  async serve(page: Page, area: "images" | "video") {
    await page.route(`**/api/${area}/generate`, (route) => {
      this.asked.push(route.request().postDataJSON() as Record<string, unknown>);
      this.held.push(route);
    });
    await page.route(`**/api/${area}/cancel`, (route) => {
      this.cancels.push(route.request().postDataJSON() as Record<string, unknown>);
      return route.fulfill({ json: { cancelled: this.stops } });
    });
    await page.route(`**/api/${area}/progress`, (route) => route.fulfill({
      json: {
        progress: {
          active: false, phase: "idle", message: "", step: 0, totalSteps: 0, startedAt: 0, updatedAt: 0, elapsedSeconds: 0, runLabel: null,
          queue: { waiting: false, position: 0, agentAhead: false }, ...this.progress,
        },
      },
    }));
  }
}

let backend: Backend;
test.beforeEach(() => {
  backend = new Backend();
});
test.afterEach(async () => {
  for (const route of backend.held) await route.abort().catch(() => undefined);
});

const now = () => Date.now() / 1000;
const atWork = (over: Record<string, unknown> = {}) => ({
  active: true, phase: "diffusing", message: "Making the picture", step: 3, totalSteps: 8, startedAt: now(), elapsedSeconds: 4, runLabel: "FLUX.2 Klein 4B", ...over,
});

async function openImageStudio(page: Page, pictures: () => unknown[] = () => []) {
  await mockImageGallery(page, []);
  await mockImageModels(page, 3);
  await page.route("**/api/images/outputs", (route) => route.fulfill({ json: { outputs: pictures() } }));
  await page.route("**/api/images/runtime", (route) => route.fulfill({ json: { runtime: RUNTIME } }));
  await backend.serve(page, "images");
  await goTo(page, "Images", "Studio");
  await expect(start(page)).toBeEnabled({ timeout: 30_000 });
}

const start = (page: Page) => page.locator(".run-estimate__action button.primary-button");
const dialog = (page: Page) => page.locator(".image-result-modal");
const found = (page: Page) => page.locator(".running-elsewhere");
const promptField = (page: Page) => page.getByRole("textbox", { name: "Prompt", exact: true });

test("a picture run found after a reload is the person's own: it has Cancel, and what it made shows when it ends", async ({ page }) => {
  let pictures: unknown[] = [];
  await openImageStudio(page, () => pictures);
  await promptField(page).fill("a lighthouse at dusk");
  await start(page).click();
  await expect(dialog(page)).toBeVisible();
  await expect.poll(() => backend.asked.length).toBe(1);
  const runId = backend.asked[0].runId as string;
  expect(runId).toMatch(/^[0-9a-f]{32}$/);

  backend.progress = atWork();
  await goTo(page, "Images", "Studio"); // loads the page again
  const cancel = found(page).getByRole("button", { name: "Cancel generation" });
  await expect(cancel).toBeVisible({ timeout: 30_000 });
  await expect(found(page)).toContainText("Started before this page was opened");
  await expect(promptField(page)).toHaveValue("a lighthouse at dusk");
  await cancel.click();
  await expect.poll(() => backend.cancels).toEqual([{ runId }]);
  await expect(found(page).getByRole("button", { name: "Cancelling..." })).toBeVisible();

  // It ends: the Studio reads what is there now and has no run any more.
  pictures = [{ ...image(0), prompt: "a lighthouse at dusk", previewUrl: picture(0) }];
  backend.progress = {};
  await expect(found(page)).toHaveCount(0);
  await expect(page.locator(".studio-result__caption")).toContainText("a lighthouse at dusk");

  // The next run on the backend is a film's: no Cancel for it.
  backend.progress = atWork({ startedAt: now() + 5 });
  await expect(found(page)).toBeVisible();
  await expect(found(page).getByRole("button")).toHaveCount(0);
  expect(await page.evaluate(() => localStorage.getItem("chaosengine.imageRun.v1"))).toBeNull();
});

test("a backend that names the run at work: another's run has no Cancel, and Cancel that finds nothing says where to stop it", async ({ page }) => {
  // Two runs were started here: this window's, and one of a second window since.
  await page.addInitScript(() => {
    if (!sessionStorage.getItem("seeded")) localStorage.setItem("chaosengine.imageRun.v1", JSON.stringify(["mine", "later"]));
    sessionStorage.setItem("seeded", "1");
  });
  backend.progress = atWork({ runId: "of-a-film" });
  await openImageStudio(page);
  await expect(found(page)).toContainText("step 3 of 8");
  await expect(found(page).getByRole("button")).toHaveCount(0);

  // The earlier one is at work: it is the person's own, and Cancel names it.
  backend.progress = atWork({ runId: "mine", startedAt: now() + 5, queue: { waiting: true, position: 1, agentAhead: false, runId: "later" } });
  await found(page).getByRole("button", { name: "Cancel generation" }).click();
  await expect.poll(() => backend.cancels).toEqual([{ runId: "mine" }]);

  // A backend that names none: only Cancel can tell, and it leaves a film's run alone.
  backend.progress = atWork({ startedAt: now() + 10 });
  backend.stops = false;
  await found(page).getByRole("button", { name: "Cancel generation" }).click();
  await expect(found(page)).toContainText("A film or an agent started this one: stop it there.");
  await expect(found(page).getByRole("button")).toHaveCount(0);
  expect(backend.cancels).toEqual([{ runId: "mine" }, { runId: "later" }]);
});

test("a run that waits for its turn shows its place in the queue and none of the other job's steps (IMG-14)", async ({ page }) => {
  await openImageStudio(page);
  await promptField(page).fill("a red kite");
  const waiting = { waiting: true, position: 2, agentAhead: false };
  backend.progress = atWork({ startedAt: now() - 30, queue: waiting });
  await start(page).click();
  await expect(dialog(page)).toContainText("Waiting for another job to finish (position 2)");
  await expect(dialog(page).locator(".live-progress__phase--pending")).toHaveCount(await dialog(page).locator(".live-progress__phase").count());
  await expect(dialog(page).getByRole("progressbar")).toHaveCount(0);
  await expect(dialog(page)).not.toContainText("3 / 8");

  // Its turn comes: now the steps are its own, also when another window's request waits behind it.
  backend.progress = atWork({ step: 5, queue: { ...waiting, position: 1 } });
  backend.progress.queue = { waiting: false, position: 0, agentAhead: false };
  await expect(dialog(page)).toContainText("step 5 / 8");
  backend.progress = { ...backend.progress, step: 6, queue: { ...waiting, position: 1 } };
  await expect(dialog(page)).toContainText("step 6 / 8");
  await expect(dialog(page)).not.toContainText("Waiting for another job");

  // Reloaded while it waits: the card has the place and Cancel, not the other job's steps.
  backend.progress = atWork({ startedAt: now() - 60, queue: waiting });
  await goTo(page, "Images", "Studio");
  await expect(found(page)).toContainText("Waiting for its turn", { timeout: 30_000 });
  await expect(found(page)).toContainText("Waiting for another job to finish (position 2)");
  await expect(found(page)).not.toContainText("step 3 of 8");
  await found(page).getByRole("button", { name: "Cancel generation" }).click();
  await expect.poll(() => backend.cancels).toEqual([{ runId: backend.asked[0].runId }]);
});

test("Image Studio's form is as it was left after a reload: prompt, model, shape and steps (IMG-04)", async ({ page }) => {
  await openImageStudio(page);
  const model = page.getByRole("combobox", { name: "Model" }).first();
  const options = await model.locator("option").evaluateAll((all) => all.map((option) => (option as HTMLOptionElement).value));
  expect(options.length).toBeGreaterThan(1);
  await model.selectOption(options[options.length - 1]);
  await promptField(page).fill("a paper boat");
  // Another shape and another number of steps than the model starts with.
  const shapes = page.getByRole("group", { name: "Aspect ratio" }).locator("button[aria-pressed=false]");
  await shapes.last().click();
  const shape = await page.getByRole("group", { name: "Aspect ratio" }).locator("button[aria-pressed=true]").textContent();
  await page.locator("#disclosure-expert > summary").click();
  const steps = page.locator("#disclosure-expert input[type=number]").first();
  await steps.fill("13");
  await goTo(page, "Images", "Studio");
  await expect(promptField(page)).toHaveValue("a paper boat", { timeout: 30_000 });
  await expect(model).toHaveValue(options[options.length - 1]);
  await expect(page.getByRole("group", { name: "Aspect ratio" }).locator("button[aria-pressed=true]")).toHaveText(shape!);
  await start(page).click();
  await expect.poll(() => backend.asked.length).toBe(1);
  expect(backend.asked[0]).toMatchObject({ prompt: "a paper boat", modelId: options[options.length - 1], steps: 13 });
});

test("Video Studio's form is as it was left after a reload, and a clip's run is found with Cancel (IMG-04)", async ({ page }) => {
  await mockVideoStudio(page, { host: "pc", installed: [WAN_SMALL], clips: 0 });
  let clips: unknown[] = [];
  await page.route("**/api/video/outputs", (route) => route.fulfill({ json: { outputs: clips } }));
  await backend.serve(page, "video");
  await showExperimentalTabs(page);
  await goTo(page, "Video", "Studio");
  const prompt = page.locator(".video-studio textarea").first();
  await prompt.fill("a red kite");
  const frames = page.evaluate(() => sessionStorage.getItem("chaosengine.videoForm.v1.numFrames"));
  expect(Number(await frames)).toBeGreaterThan(1);
  await start(page).click();
  await expect.poll(() => backend.asked.length).toBe(1);
  const asked = backend.asked[0];
  backend.progress = atWork({ runLabel: "Wan 2.1" });
  await goTo(page, "Video", "Studio");
  await expect(prompt).toHaveValue("a red kite", { timeout: 30_000 });
  await found(page).getByRole("button", { name: "Cancel generation" }).click();
  await expect.poll(() => backend.cancels).toEqual([{ runId: asked.runId }]);
  clips = [clip(1, { prompt: "a red kite, made" })];
  backend.progress = {};
  await expect(page.locator(".studio-result__caption")).toContainText("a red kite, made");
  // The same clip is asked for again, with a run id of its own.
  await start(page).click();
  await expect.poll(() => backend.asked.length).toBe(2);
  const { runId: again, ...settings } = backend.asked[1];
  const { runId, ...first } = asked;
  expect(settings).toEqual(first);
  expect(again).not.toBe(runId);
});
