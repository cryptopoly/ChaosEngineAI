import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, SHOTS_DIR } from "./helpers";

// UX declutter phase 2: Image Studio on the split layout (D0173 to D0175).
// The form is on the left with the cost strip and Generate pinned under it, the result on the right. At
// 1400 x 920 the prompt and Generate are in view without scrolling. Sizes the model or this computer cannot run
// are not offered on the first row. Closed groups show a summary; a changed group shows "N changed" and Reset
// puts its values back. Nothing is generated: the catalog, runtime and saved images are mocked.

const SHOTS = process.env.PHASE2_SHOTS ?? path.join(SHOTS_DIR, "image-studio-layout");
const PIXEL =
  "data:image/svg+xml;utf8," +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">' +
      '<stop offset="0" stop-color="#d9b8c9"/><stop offset="1" stop-color="#3a4a63"/></linearGradient></defs>' +
      '<rect width="1024" height="1024" fill="url(#g)"/></svg>',
  );

interface World {
  platform?: string;
  arch?: string;
  gpuVramTotalGb?: number | null;
  device?: string;
  deviceMemoryGb?: number;
  outputs?: number;
  /** Changes made to the installed row before it is served. */
  variant?: Record<string, unknown>;
}

/** What the backend says of the 9 GB row on the computer of the test; the one served is for the computer it runs on. */
function fitOn(world: World) {
  const usableGb = world.device === "mps" ? 51.8 : world.deviceMemoryGb ?? 24;
  const share = 9 / usableGb;
  const status = share <= 0.7 ? "fits" : share <= 0.92 ? "tight" : "wont-fit";
  return { status, needGb: 9, usableGb, headroomPct: Math.round((1 - share) * 100), reason: "About 9 GB while it runs", basis: "estimated" };
}

/** One installed image model, a working runtime and, when asked, saved images. */
async function mockImageWorld(page: Page, world: World = {}): Promise<void> {
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.system = {
      ...body.system,
      platform: world.platform ?? "Windows",
      arch: world.arch ?? "AMD64",
      gpuVramTotalGb: world.gpuVramTotalGb === undefined ? 24 : world.gpuVramTotalGb,
    };
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/images/catalog", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    let done = false;
    for (const family of body.families ?? []) {
      for (const variant of family.variants ?? []) {
        if (done || variant.engine === "mflux" || variant.engine === "sdcpp" || variant.gated) continue;
        Object.assign(variant, { availableLocally: true, hasLocalData: true, sizeGb: 6, coreWeightsGb: 6, onDiskGb: 6, repoSizeGb: 6, runtimeFootprintGb: 9, runtimeFootprintCudaGb: 9, runtimeFootprintMpsGb: 9, runtimeFootprintCpuGb: 9, maxSide: 4096, maxPixels: null, defaultSteps: null, stepPresets: null, cfgOverride: null, acceptsGuidance: true, acceptsNegativePrompt: true, recommendedSettings: null, fit: fitOn(world) }, world.variant ?? {});
        done = true;
      }
    }
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/images/runtime", (route) =>
    route.fulfill({
      json: {
        runtime: {
          activeEngine: "diffusers",
          realGenerationAvailable: true,
          message: "ready",
          device: null,
          expectedDevice: world.device ?? "cuda",
          missingDependencies: [],
          deviceMemoryGb: world.deviceMemoryGb ?? 24,
        },
      },
    }),
  );
  const outputs = Array.from({ length: world.outputs ?? 0 }, (_, index) => ({
    artifactId: `mock-${index}`,
    modelId: "mock/model",
    modelName: "Mock image model",
    prompt: `A lighthouse on dark rocks at dusk, take ${index + 1}`,
    width: 1024,
    height: 1024,
    steps: 24,
    guidance: 6,
    seed: 100 + index,
    createdAt: new Date(Date.now() - index * 60_000).toISOString(),
    durationSeconds: 6.8,
    previewUrl: PIXEL,
    imagePath: null,
  }));
  await page.route("**/api/images/outputs", (route) => route.fulfill({ json: { outputs } }));
}

async function openStudio(page: Page): Promise<void> {
  await goTo(page, "Images", "Studio");
  await expect(page.locator('.studio-shell--split[data-studio="image"]')).toBeVisible();
  await expect(page.locator(".studio-status__text")).toBeVisible({ timeout: 30_000 });
}

const shot = async (page: Page, name: string) => {
  mkdirSync(SHOTS, { recursive: true });
  // animations off: a group's chevron is caught mid-turn otherwise
  await page.screenshot({ path: path.join(SHOTS, `${name}.png`), animations: "disabled" });
};

const sizeIds = (page: Page, scope: string) =>
  page.locator(`${scope} [data-size]`).evaluateAll((buttons) => buttons.map((button) => button.getAttribute("data-size")));

test("at 1400 x 920 the prompt, Generate and the result are in view without scrolling", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 920 });
  await mockImageWorld(page, { outputs: 4 });
  await openStudio(page);

  const prompt = page.getByRole("textbox", { name: "Prompt", exact: true });
  const generate = page.getByRole("button", { name: "Generate image" });
  await expect(prompt).toBeInViewport({ ratio: 1 });
  await expect(generate).toBeInViewport({ ratio: 1 });
  await expect(generate).toBeEnabled();
  expect(await page.evaluate(() => document.scrollingElement!.scrollTop)).toBe(0);

  // one status line, the runtime facts behind Details
  await expect(page.locator(".studio-status__text")).toHaveText(/^Installed, loads on first run · 6 GB$/);
  await expect(page.getByText("Current Runtime")).toHaveCount(0);
  await page.getByRole("button", { name: "Details" }).click();
  const details = page.getByRole("dialog", { name: "Model and runtime details" });
  await expect(details).toContainText("Engine: diffusers");
  await page.keyboard.press("Escape");
  await expect(details).toHaveCount(0);

  // the result: newest image large, two buttons and a menu, recent strip, the way to the Gallery
  const result = page.locator(".studio-result");
  await expect(result.locator(".studio-result__media img")).toBeInViewport();
  await expect(result.locator(".studio-result__actions > button")).toHaveText(["Use same settings", "Vary seed"]);
  await expect(result.locator(".studio-result__strip button")).toHaveCount(5) // four images and the Gallery tile;
  await result.locator(".studio-result__strip button").nth(2).click();
  await expect(result.locator(".studio-result__caption")).toContainText("take 3");

  // the cost strip leaves out what it does not know
  await expect(page.locator(".studio-shell__estimate")).not.toContainText("not estimated");
  // page actions sit in the header
  await expect(page.locator(".workspace-header__actions").getByRole("button", { name: "Gallery" })).toBeVisible();
  await shot(page, "d-image-studio");

  // the strip stays in view while the form scrolls
  await page.locator("#disclosure-expert > summary").click();
  await page.locator(".studio-shell__form-body").evaluate((el) => el.scrollTo(0, el.scrollHeight));
  await expect(generate).toBeInViewport({ ratio: 1 });
  await shot(page, "d-image-studio-expert-open");
});

test("sizes that cannot fit are not offered on the first row", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 920 });
  // the model's own limit
  await mockImageWorld(page, { variant: { maxSide: 1536 } });
  await openStudio(page);
  expect(await sizeIds(page, ".image-studio__shape")).toEqual(["0.5", "1", "2"]);
  await expect(page.locator('[data-note="sizes-left-out"]')).toHaveText("Larger sizes are above this model's size limit.");
  await expect(page.locator(".image-studio__shape button:disabled")).toHaveCount(0);

  // six common shapes, the rest behind More; a shape with an everyday use names it in its tooltip
  const shapes = page.getByRole("group", { name: "Aspect ratio" });
  await expect(shapes.getByRole("button")).toHaveText(["1:1", "3:2", "2:3", "4:5", "16:9", "9:16", "More"]);
  await expect(shapes.getByRole("button", { name: "4:5" })).toHaveAttribute("title", "Portrait post · 896 x 1120");
  await shapes.getByRole("button", { name: "4:5" }).click();
  await expect(shapes.getByRole("button", { name: "4:5" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".image-studio__size-now")).toContainText("896 x 1120");
  await shapes.getByRole("button", { name: "More" }).click();
  await expect(shapes.getByRole("button", { name: "21:9" })).toBeVisible();
});

test("sizes this computer has no memory for move under More options", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 920 });
  await mockImageWorld(page, { deviceMemoryGb: 12, gpuVramTotalGb: 12 });
  await openStudio(page);
  const first = await sizeIds(page, ".image-studio__shape");
  expect(first.length).toBeGreaterThan(0);
  expect(first.length).toBeLessThan(5);
  await expect(page.locator('[data-note="sizes-left-out"]')).toContainText("Larger sizes need more memory than this computer has");

  await page.locator("#disclosure-options > summary").click();
  // the tick box sits beside its label, not above it (B1383)
  const seedBox = await page.getByRole("checkbox", { name: "Random seed" }).boundingBox();
  const seedText = await page.locator(".image-studio__seed-check span").boundingBox();
  expect(seedBox!.x + seedBox!.width).toBeLessThanOrEqual(seedText!.x);
  expect(Math.abs(seedBox!.y + seedBox!.height / 2 - (seedText!.y + seedText!.height / 2))).toBeLessThan(6);
  const larger = await sizeIds(page, '[data-group="larger-sizes"]');
  expect([...first, ...larger]).toEqual(["0.5", "1", "2", "4", "8"]); // in order: nothing smaller sits under "Larger"
  await shot(page, "d-image-studio-more-options");
  // picking one by hand is answered by the memory check: Generate waits for the tick box
  await page.locator('[data-group="larger-sizes"] [data-size]').last().click();
  await expect(page.getByRole("button", { name: "Generate image" })).toBeDisabled();
  await expect(page.getByText("Run anyway")).toBeVisible();
  await shot(page, "d-image-studio-low-memory");
});

test("when the model alone is over the memory the normal sizes stay on the first row", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 920 });
  await mockImageWorld(page, { deviceMemoryGb: 8, gpuVramTotalGb: 8 });
  await openStudio(page);
  expect(await sizeIds(page, ".image-studio__shape")).toEqual(["0.5", "1", "2", "4", "8"]);
  await expect(page.locator('[data-note="sizes-left-out"]')).toHaveCount(0);
  await expect(page.getByText("Run anyway")).toBeVisible();
  await page.locator("#disclosure-options > summary").click();
  await expect(page.locator('[data-group="larger-sizes"]')).toHaveCount(0);
  // a size typed by hand reads as the current size and is no button of its own
  await page.locator("#disclosure-options").getByRole("spinbutton", { name: "Width" }).fill("1000");
  await expect(page.locator(".image-studio__shape [data-size][aria-pressed='true']")).toHaveCount(0);
  await expect(page.locator(".image-studio__size-now")).toContainText("1000 x 1024");
  expect(await sizeIds(page, ".image-studio__shape")).toEqual(["0.5", "1", "2", "4", "8"]);
  await shot(page, "d-image-studio-none-fit");
});

test("closed groups show their summary; a changed group shows the mark and Reset puts values back", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 920 });
  await mockImageWorld(page);
  await openStudio(page);
  const options = page.locator("#disclosure-options");
  const expert = page.locator("#disclosure-expert");
  await expect(options).not.toHaveAttribute("open", "");
  await expect(options.locator(".disclosure__values")).toContainText("1024 × 1024");
  await expect(options.locator(".disclosure__values")).toContainText("Random seed");
  await expect(expert.locator(".disclosure__values")).not.toBeEmpty();
  await expect(page.locator(".disclosure__changed")).toHaveCount(0);
  await expect(page.locator(".disclosure__reset")).toHaveCount(0);

  await options.locator("summary").click();
  await options.getByRole("spinbutton", { name: "Images" }).fill("3");
  await options.getByRole("textbox", { name: "Negative prompt" }).fill("blurry");
  await options.locator("summary").click();
  await expect(options.locator(".disclosure__changed")).toHaveText("2 changed");
  await expect(options.locator(".disclosure__values")).toContainText("Images 3");
  await shot(page, "d-image-studio-changed");

  await page.getByRole("button", { name: /^Reset More options/ }).click();
  await expect(page.locator(".disclosure__changed")).toHaveCount(0);
  await expect(options.locator(".disclosure__values")).toContainText("Images 1");
  await options.locator("summary").click();
  await expect(options.getByRole("spinbutton", { name: "Images" })).toHaveValue("1");
  await expect(options.getByRole("textbox", { name: "Negative prompt" })).toHaveValue("");
});

test("the reminder to write a prompt goes away as soon as one is typed (M16)", async ({ page }) => {
  await mockImageWorld(page);
  await openStudio(page);
  const reminder = page.getByText("Write a prompt before generating.");
  await page.getByRole("button", { name: "Generate image" }).click();
  await expect(reminder).toBeVisible();
  await page.getByRole("textbox", { name: "Prompt", exact: true }).fill("A");
  await expect(reminder).toHaveCount(0);
});

for (const [key, size] of Object.entries({ s: { width: 1100, height: 760 }, m: { width: 375, height: 812 } })) {
  test(`size ${key}: the form and the result do not overlap and Generate is reachable`, async ({ page }) => {
    await page.setViewportSize(size);
    await mockImageWorld(page, { outputs: 4 });
    await openStudio(page);
    const generate = page.getByRole("button", { name: "Generate image" });
    // "nearest" on both axes: a centring scroll would also push the off-screen navigation drawer sideways
    await generate.evaluate((el) => el.scrollIntoView({ block: "nearest", inline: "nearest" }));
    await expect(generate).toBeInViewport({ ratio: 1 });
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.locator(".studio-shell--split").evaluate((el) => el.scrollTo(0, 0));
    await page.waitForTimeout(500); // the navigation drawer slides shut; the picture waits for it
    await shot(page, `${key}-image-studio`);
    if (key === "m") {
      mkdirSync(SHOTS, { recursive: true });
      await page.screenshot({ path: path.join(SHOTS, "m-image-studio-full.png"), fullPage: true });
    }
  });
}

test("on a Mac the page shows no CUDA switch and keeps the same layout", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 920 });
  await mockImageWorld(page, { platform: "Darwin", arch: "arm64", gpuVramTotalGb: null, device: "mps", deviceMemoryGb: 64 });
  await openStudio(page);
  await page.locator("#disclosure-expert > summary").click();
  await expect(page.locator("#disclosure-expert")).toContainText("Steps");
  await expect(page.locator("#disclosure-expert")).not.toContainText("FP8 layerwise");
  await expect(page.getByRole("button", { name: "Generate image" })).toBeInViewport({ ratio: 1 });
  await shot(page, "d-image-studio-mac-mock");
});
