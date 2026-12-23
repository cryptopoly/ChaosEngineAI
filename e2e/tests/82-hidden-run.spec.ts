import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openTab, showExperimentalTabs } from "./helpers";
import { LTX_PC, WAN_SMALL, clip, mockVideoStudio } from "./videoMocks";

// M9: the dialog of a picture or clip run can be put away with Hide or Escape. The run goes on, its progress shows in
// the Studio's result area with the way back and Cancel, and the finished picture or clip, or the failure, is found
// there. When a run ends its Hide and Cancel go, and the keyboard focus moves on instead of falling out of the page.
// The runs are held by the test and answered when it says so; nothing is loaded or rendered.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

const PIXEL = "data:image/svg+xml;utf8," + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="#557"/></svg>');
const RUNTIME = {
  activeEngine: "diffusers", realGenerationAvailable: true, message: "ready", device: null, expectedDevice: "cuda", missingDependencies: [], deviceMemoryGb: 24,
};

const held: Route[] = [];
// A test that fails must not let its run go on to the backend.
test.afterEach(async () => {
  for (const route of held.splice(0)) await route.abort().catch(() => undefined);
});

/** Holds every start of a run until `answer` is called; what each start asked for is in `asked`. */
async function holdRuns(page: Page, address: string) {
  const asked: Array<Record<string, unknown>> = [];
  await page.route(address, (route) => {
    asked.push(route.request().postDataJSON() as Record<string, unknown>);
    held.push(route);
  });
  return {
    asked,
    async answer(json: unknown, status = 200) {
      await expect.poll(() => held.length).toBeGreaterThan(0);
      await held.shift()!.fulfill({ status, json });
    },
  };
}

const picture = (prompt: string, modelId: unknown = "mock/model") => ({
  artifactId: `made-${prompt}`, modelId, modelName: "Mock image model", prompt, width: 1024, height: 1024, steps: 24, guidance: 6, seed: 7,
  createdAt: "2026-12-01T12:00:00Z", durationSeconds: 6.8, previewUrl: PIXEL, imagePath: null,
});

async function openImageStudio(page: Page) {
  await page.route("**/api/images/catalog", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const variant = body.families.flatMap((family: { variants: Record<string, unknown>[] }) => family.variants)
      .find((row: Record<string, unknown>) => row.engine !== "mflux" && row.engine !== "sdcpp" && !row.gated);
    Object.assign(variant, {
      availableLocally: true, hasLocalData: true, engineMissing: null, runtimeFootprintGb: 9, runtimeFootprintCudaGb: 9, runtimeFootprintMpsGb: 9, runtimeFootprintCpuGb: 9,
      fit: { status: "fits", needGb: 9, usableGb: 24, headroomPct: 62, reason: "", basis: "estimated" },
    });
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/images/runtime", (route) => route.fulfill({ json: { runtime: RUNTIME } }));
  await page.route("**/api/images/outputs", (route) => route.fulfill({ json: { outputs: [] } }));
  await goTo(page, "Images", "Studio");
  await expect(page.getByRole("button", { name: "Generate image" })).toBeEnabled({ timeout: 30_000 });
}

/** The form's main button, whose text changes while a run is on. */
const start = (page: Page) => page.locator(".run-estimate__action button.primary-button");
const dialog = (page: Page) => page.locator(".image-result-modal");
const card = (page: Page) => page.getByTestId("hidden-run");
/** What a screen reader is told, on any screen, when a hidden run ends well. */
const told = (page: Page, text: string) => page.locator('p[aria-live="polite"]').filter({ hasText: text });

test("a picture run: hidden with Escape it goes on, shows its progress in the result area, and ends there", async ({ page }) => {
  const runs = await holdRuns(page, "**/api/images/generate");
  await openImageStudio(page);
  const prompt = page.getByRole("textbox", { name: "Prompt", exact: true });
  const generate = start(page);
  await prompt.fill("a lighthouse");
  await generate.click();
  await expect(dialog(page)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(dialog(page)).toHaveCount(0);

  // The progress sits in the result area, the focus on the way back; a second run cannot start.
  await expect(page.locator(".studio-result").getByTestId("hidden-run")).toBeVisible();
  await expect(card(page).locator(".live-progress")).toBeVisible();
  await expect(card(page).getByRole("button", { name: "Show progress" })).toBeFocused();
  await expect(generate).toBeDisabled();

  // The rest of the app can be used, and the run is still there after it.
  await prompt.fill("the next idea");
  await openTab(page, "Images", "Gallery");
  await expect(card(page).getByRole("button", { name: "Cancel generation" })).toBeVisible();
  await openTab(page, "Images", "Models");
  await expect(card(page)).toHaveCount(0);
  await openTab(page, "Images", "Studio");
  await card(page).getByRole("button", { name: "Show progress" }).click();
  await expect(dialog(page).getByRole("button", { name: "Hide" })).toBeFocused();
  await expect(card(page)).toHaveCount(0);
  await dialog(page).getByRole("button", { name: "Hide" }).click();
  await expect(dialog(page)).toHaveCount(0);
  await expect(card(page).getByRole("button", { name: "Show progress" })).toBeFocused();
  expect(runs.asked).toHaveLength(1);

  await runs.answer({ artifacts: [picture("a lighthouse")], runtime: RUNTIME });
  await expect(page.locator(".studio-result__caption")).toContainText("a lighthouse");
  await expect(card(page)).toHaveCount(0);
  await expect(dialog(page)).toHaveCount(0);
  await expect(prompt).toHaveValue("the next idea");
  await expect(page.locator(".studio-result")).toBeFocused(); // it was on the card's Show progress
  await expect(told(page, "Image ready")).toHaveCount(1);

  // The next run opens its dialog, and in view it keeps it with the result, the focus on Done.
  await generate.click();
  await expect(dialog(page).getByRole("button", { name: "Hide" })).toBeFocused();
  await runs.answer({ artifacts: [picture("the next idea", runs.asked[1].modelId)], runtime: RUNTIME });
  await expect(dialog(page).getByRole("button", { name: "Done" })).toBeFocused();
  await expect(told(page, "Image ready")).toHaveCount(0);
  // Another one from there: Vary seed goes with the picture, so the focus is on Hide again, then on Done.
  await dialog(page).getByRole("button", { name: "Vary seed" }).click();
  await expect(dialog(page).getByRole("button", { name: "Hide" })).toBeFocused();
  await runs.answer({ artifacts: [picture("another")], runtime: RUNTIME });
  await expect(dialog(page).getByRole("button", { name: "Done" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(dialog(page)).toHaveCount(0);
});

test("a picture run that fails while hidden says so on any screen, in plain words, and can be tried again", async ({ page }) => {
  const runs = await holdRuns(page, "**/api/images/generate");
  await openImageStudio(page);
  const prompt = page.getByRole("textbox", { name: "Prompt", exact: true });
  await prompt.fill("a lighthouse");
  await page.getByRole("button", { name: "Generate image" }).click();
  await dialog(page).getByRole("button", { name: "Hide" }).click();
  await prompt.fill("something else");
  await openTab(page, "Images", "Models");
  await runs.answer({ detail: "RuntimeError: The model needs more memory than is free." }, 500);
  await expect(page.locator(".error-banner")).toContainText("The model needs more memory than is free.");
  await expect(page.locator(".error-banner")).not.toContainText("RuntimeError");

  await openTab(page, "Images", "Studio");
  await expect(card(page)).toContainText("Image generation failed");
  await expect(card(page).getByRole("alert")).toContainText("The model needs more memory than is free.");
  await expect(card(page)).not.toContainText("RuntimeError");
  // The same run, not what the form says now.
  await card(page).getByRole("button", { name: "Try again" }).click();
  await expect(dialog(page)).toBeVisible();
  await expect(page.locator(".error-banner")).toHaveCount(0);
  expect(runs.asked.map((run) => run.prompt)).toEqual(["a lighthouse", "a lighthouse"]);
  await runs.answer({ detail: "RuntimeError: Again." }, 500);
  await expect(dialog(page).getByRole("alert")).toContainText("Again.");
  await expect(dialog(page)).not.toContainText("RuntimeError");
  await expect(dialog(page).getByRole("button", { name: "Try again" })).toBeFocused();
  await dialog(page).getByRole("button", { name: "Close" }).click();
  await expect(dialog(page)).toHaveCount(0);
  await expect(card(page)).toHaveCount(0);
});

test("a clip run: cancelled from the page it says so there, and a finished one is the newest clip", async ({ page }) => {
  await mockVideoStudio(page, { host: "pc", installed: [LTX_PC, WAN_SMALL], clips: 1 });
  const runs = await holdRuns(page, "**/api/video/generate");
  let cancels = 0;
  await page.route("**/api/video/cancel", (route) => {
    cancels += 1;
    return route.fulfill({ json: { cancelled: true } });
  });
  await showExperimentalTabs(page);
  await goTo(page, "Video", "Studio");
  const generate = start(page);
  await page.locator(".video-studio textarea").first().fill("a red kite");
  await generate.click();
  await dialog(page).getByRole("button", { name: "Hide" }).click();
  await expect(page.locator(".studio-result").getByTestId("hidden-run")).toBeVisible();
  await expect(generate).toBeDisabled();
  await card(page).getByRole("button", { name: "Cancel generation" }).click();
  await expect.poll(() => cancels).toBe(1);
  await runs.answer({ detail: "cancelled" }, 409);
  await expect(card(page)).toContainText("Video generation cancelled");
  // Cancel was switched off while it worked and dropped the focus: it goes on to Close, as in the open dialog.
  await expect(card(page).getByRole("button", { name: "Close" })).toBeFocused();
  await card(page).getByRole("button", { name: "Close" }).click();
  await expect(card(page)).toHaveCount(0);
  await expect(page.locator(".studio-result")).toBeFocused();
  await expect(generate).toBeEnabled();

  // Cancelled in the open dialog, the focus still on Hide or on Cancel itself: it goes to Close.
  for (const pressed of ["Hide", "Cancel generation"]) {
    await generate.click();
    await expect(dialog(page).getByRole("button", { name: "Hide" })).toBeFocused();
    if (pressed === "Cancel generation") await dialog(page).getByRole("button", { name: pressed }).click();
    await runs.answer({ detail: "cancelled" }, 409);
    await expect(dialog(page).getByRole("button", { name: "Close" })).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(dialog(page)).toHaveCount(0);
  }

  await generate.click();
  await dialog(page).getByRole("button", { name: "Hide" }).click();
  const made = clip(9, { prompt: "a red kite, made now", createdAt: "2026-12-02T12:00:00Z" });
  await runs.answer({ artifact: made, outputs: [made, clip(1)], runtime: RUNTIME });
  await expect(page.locator(".studio-result__caption")).toContainText("a red kite, made now");
  await expect(card(page)).toHaveCount(0);
  await expect(dialog(page)).toHaveCount(0);
  await expect(told(page, "Video ready")).toHaveCount(1);

  // A failure on a screen without a place for it is said at the top of the page, and is in the Studio afterwards.
  await generate.click();
  await page.keyboard.press("Escape");
  await expect(dialog(page)).toHaveCount(0);
  await openTab(page, "Video", "Gallery");
  await runs.answer({ detail: "Video generation failed for LTX-2.3: RuntimeError: Invalid buffer size: 12 GB" }, 500);
  await expect(page.locator(".error-banner")).toContainText("Video generation failed for LTX-2.3: Invalid buffer size: 12 GB");
  await openTab(page, "Video", "Studio");
  await expect(card(page).getByRole("alert")).toContainText("Invalid buffer size: 12 GB");
  await expect(card(page).getByRole("button", { name: "Try again" })).toBeEnabled();
});

test("no clip plays by itself where less movement is asked for: the result area and the finished run", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await mockVideoStudio(page, { host: "pc", installed: [LTX_PC], clips: 1 });
  const runs = await holdRuns(page, "**/api/video/generate");
  await showExperimentalTabs(page);
  await goTo(page, "Video", "Studio");
  await expect(page.getByTestId("video-studio-latest")).toBeVisible();
  await expect(page.getByTestId("video-studio-latest")).not.toHaveAttribute("autoplay");
  await page.locator(".video-studio textarea").first().fill("a red kite");
  await page.getByRole("button", { name: "Generate video" }).click();
  await runs.answer({ artifact: clip(9), outputs: [clip(9), clip(1)], runtime: RUNTIME });
  await expect(dialog(page).locator("video")).toBeVisible();
  await expect(dialog(page).locator("video")).not.toHaveAttribute("autoplay");
  await expect(dialog(page).getByRole("button", { name: "Done" })).toBeFocused();
});
