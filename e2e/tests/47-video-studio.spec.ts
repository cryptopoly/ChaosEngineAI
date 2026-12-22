import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, showExperimentalTabs } from "./helpers";
import { LTX_MAC, LTX_PC, WAN_SMALL, mockVideoStudio } from "./videoMocks";

// UX declutter phase 3 (D0173 to D0175): Video Studio on the split Studio layout.
// The prompt and Generate are on screen without scrolling, the model has one status line, sizes this computer
// cannot run are not offered, the latest saved clip shows beside the form, and the closed groups say what is
// inside them and put changed values back. The catalogue is the backend's own with rows marked as downloaded;
// nothing is loaded, downloaded or rendered.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

async function openStudio(page: Page): Promise<void> {
  await showExperimentalTabs(page);
  await goTo(page, "Video", "Studio");
  await expect(page.locator(".video-studio__picker select")).toBeVisible({ timeout: 20_000 });
}

test("the prompt and Generate are on screen at 1400 x 920, with one status line and the latest clip", async ({ page }) => {
  const { fileRequests, fileRequestLog } = await mockVideoStudio(page, { host: "pc", installed: [LTX_PC, WAN_SMALL], clips: 3 });
  await openStudio(page);

  const prompt = page.locator(".video-studio textarea").first();
  const generate = page.getByRole("button", { name: "Generate video" });
  await expect(prompt).toBeInViewport({ ratio: 1 });
  await expect(generate).toBeInViewport({ ratio: 1 });
  expect(await page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight)).toBe(true);

  // One line says the model's state; the engine's chips are behind Details.
  await expect(page.locator(".video-studio .studio-status")).toHaveCount(1);
  await expect(page.locator(".video-studio .studio-status")).toContainText("Installed, loads on first run");
  await expect(page.getByText("Real engine ready")).toHaveCount(0);
  await page.locator(".video-studio .studio-status__details").click();
  await expect(page.locator(".studio-status__popover")).toContainText(/engine/i);
  await page.keyboard.press("Escape");

  // The result area plays the newest clip of the Video gallery's list, and lists the ones before it.
  const latest = page.getByTestId("video-studio-latest");
  await expect(latest).toBeVisible();
  await expect(latest).toBeInViewport();
  await expect(page.locator(".studio-result__caption")).toContainText("A beam sweeps over the sea at night");
  expect(fileRequests.has("studio-clip-1")).toBe(true);
  // The stage and its thumbnail share one fetch of the clip.
  await expect(page.locator(".studio-result__thumb video")).toHaveCount(3);
  expect(fileRequestLog.filter((id) => id === "studio-clip-1")).toHaveLength(1);
  await page.locator(".studio-result__thumb").nth(1).click();
  await expect(page.locator(".studio-result__caption")).toContainText("A red kite over a windy beach");
});

test("sizes this computer cannot run are not offered, and one line says why", async ({ page }) => {
  await mockVideoStudio(page, { host: "pc", installed: [WAN_SMALL], clips: 0, vramGb: 16 });
  await openStudio(page);

  const sizes = page.getByRole("group", { name: "Resolution" }).locator(".preset-pill");
  await expect(sizes.first()).toBeVisible();
  // At the model's own 4 s every size it makes fits; for 8 s the largest needs more than the card has.
  await expect(page.getByTestId("video-fit-note")).toHaveText("This model does not make larger sizes.");
  const short = await sizes.locator(".preset-pill-label").allTextContents();
  await page.getByRole("group", { name: "Length" }).getByRole("button", { name: /^8/ }).click();
  await expect(sizes).toHaveCount(short.length - 1);
  const labels = await sizes.locator(".preset-pill-label").allTextContents();
  expect(labels).toContain("SD");
  expect(labels).not.toContain("4K");
  expect(labels).not.toContain("2K");
  await expect(page.getByTestId("video-fit-note")).toHaveCount(1);
  await expect(page.getByTestId("video-fit-note")).toContainText("need more memory than this computer has");
  // No tile on offer ends in the danger warning.
  for (let i = 0; i < labels.length; i += 1) {
    await sizes.nth(i).click();
    await expect(page.getByText("Likely to crash the backend")).toHaveCount(0);
  }
  await expect(page.getByText("Your clips show here. Write a prompt and press Generate video.")).toBeVisible();
});

test("a model over the card's memory: the warning gives the figure Video Models shows", async ({ page }) => {
  await mockVideoStudio(page, { host: "pc", installed: [WAN_SMALL], clips: 0, vramGb: 12 });
  await openStudio(page);
  await expect(page.locator(".video-studio")).toContainText("This model needs about 14 GB at its recommended size, and a model can use about 12 GB here.");
});

test("closed groups show a summary, and Reset puts the values back", async ({ page }) => {
  await mockVideoStudio(page, { host: "pc", installed: [WAN_SMALL], clips: 1 });
  await openStudio(page);

  const options = page.locator("#disclosure-options");
  const expert = page.locator("#disclosure-expert");
  await expect(options).not.toHaveAttribute("open", "");
  await expect(options.locator(".disclosure__values")).toContainText("24 fps");
  await expect(options.locator(".disclosure__values")).toContainText("Random seed");
  await expect(expert.locator(".disclosure__values")).toContainText("Model defaults");
  await expect(page.locator(".disclosure__reset")).toHaveCount(0);

  // "Custom" under Length opens More options, where the exact numbers are typed.
  await page.getByRole("group", { name: "Length" }).getByRole("button", { name: "Custom" }).click();
  await expect(options).toHaveAttribute("open", "");
  const fps = options.getByRole("spinbutton").first();
  await fps.fill("30");
  await fps.blur();
  await options.locator("summary").click();
  await expect(options).not.toHaveAttribute("open", "");
  await expect(options.locator(".disclosure__values")).toContainText("30 fps");
  await expect(options.locator(".disclosure__changed")).toContainText("1 changed");

  await page.getByRole("button", { name: /Reset More options/ }).click();
  await expect(options.locator(".disclosure__values")).toContainText("24 fps");
  await expect(page.locator(".disclosure__reset")).toHaveCount(0);

  // Expert: a changed switch is named in the closed summary and Reset turns it back off.
  await expert.locator("summary").click();
  await expert.getByLabel(/Preview VAE/).check();
  await expert.locator("summary").click();
  await expect(expert.locator(".disclosure__values")).toContainText("Preview VAE On");
  await page.getByRole("button", { name: /Reset Expert/ }).click();
  await expect(expert.locator(".disclosure__values")).toContainText("Model defaults");
});

test("on a Mac the LTX-2.3 MLX row keeps its engine install on the page, and is ready once installed", async ({ page }) => {
  await mockVideoStudio(page, { host: "mac", installed: [LTX_MAC], clips: 0, ltx2Installed: false });
  await openStudio(page);
  await expect(page.getByRole("button", { name: "Install LTX-2.3 engine" })).toBeVisible();
  const status = page.locator(".video-studio .studio-status");
  await expect(status).toContainText("LTX-2.3 engine not installed");
  await expect(status).not.toContainText("loads on first run");
  await expect(status).toHaveClass(/studio-status--notInstalled/);
  await expect(status).toContainText("makes sound");
  await expect(page.getByRole("button", { name: "Generate video" })).toBeInViewport({ ratio: 1 });
});

test("on a Mac with the engine installed there is nothing to set up", async ({ page }) => {
  await mockVideoStudio(page, { host: "mac", installed: [LTX_MAC, WAN_SMALL], clips: 2 });
  await openStudio(page);
  await expect(page.getByRole("button", { name: "Install LTX-2.3 engine" })).toHaveCount(0);
  await expect(page.locator(".video-studio .studio-status")).toContainText("Installed, loads on first run");
  await expect(page.getByTestId("video-studio-latest")).toBeVisible();
  // The 4-bit switch is for NVIDIA cards, so the Mac has none.
  await page.locator("#disclosure-expert summary").click();
  await expect(page.getByText("4-bit (NF4)")).toHaveCount(0);
});

test("the fit note names the real reason: the model's limit here, not memory", async ({ page }) => {
  await mockVideoStudio(page, { host: "pc", installed: [LTX_PC], clips: 0 });
  await openStudio(page);
  await expect(page.getByTestId("video-fit-note")).toHaveText("This model does not make larger sizes.");
});

test("Use settings switches to the model that made the clip, and says so when that model is not installed", async ({ page }) => {
  // The newest clip was made by a model that is not on disk; the one before it by the installed LTX row.
  await mockVideoStudio(page, {
    host: "pc",
    installed: [LTX_PC, WAN_SMALL],
    clips: 2,
    clipOverrides: { 0: { modelId: "Wan-AI/Wan2.2-TI2V-5B-Diffusers", modelName: "Wan 2.2 TI2V 5B", width: 1280, height: 704 } },
  });
  await openStudio(page);
  const picker = page.locator(".video-studio__picker select");
  await picker.selectOption(WAN_SMALL);
  const prompt = page.locator(".video-studio textarea").first();
  await prompt.fill("my own prompt");

  await page.getByRole("button", { name: "Use settings" }).click();
  await expect(page.locator(".video-studio__result-note")).toContainText("Wan 2.2 TI2V 5B, which made this clip, is not installed");
  await expect(prompt).toHaveValue("my own prompt");
  await expect(picker).toHaveValue(WAN_SMALL);

  await page.locator(".studio-result__thumb").nth(1).click();
  await expect(page.locator(".video-studio__result-note")).toHaveCount(0);
  await page.getByRole("button", { name: "Use settings" }).click();
  await expect(picker).toHaveValue(LTX_PC);
  await expect(prompt).toHaveValue("A red kite over a windy beach");
  await page.locator("#disclosure-options summary").click();
  const fields = page.locator("#disclosure-options").getByRole("spinbutton");
  await expect(fields.nth(1)).toHaveValue("768");
  await expect(fields.nth(2)).toHaveValue("512");
  await expect(page.locator("#disclosure-options .disclosure__values")).toContainText("Seed 1002");
});
