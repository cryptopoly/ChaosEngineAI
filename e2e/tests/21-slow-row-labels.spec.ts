import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { goTo } from "./helpers";

// D-44: video rows that are slow on this kind of computer carry a note in the row's expanded detail: the
// reason and, where one runs here, a faster row. Since 626b7a3d the list row has no chip and the note shows no
// timing and no machine name. The note comes from the catalog row's per-platform slowOn list; the host is set
// by patching the workspace response, so the result does not depend on the machine running the test.

async function setHost(page: Page, platform: string, arch: string, gpuVramTotalGb: number | null) {
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.system = { ...body.system, platform, arch, gpuVramTotalGb };
    await route.fulfill({ response, json: body });
  });
}

async function openVideoModels(page: Page) {
  await goTo(page, "Video", "Models");
  await expect(page.getByRole("heading", { name: "Video Models" }).first()).toBeVisible();
  // Every catalog row, installed or not.
  const all = page.getByRole("button", { name: /^All\b/ }).first();
  if (await all.isVisible().catch(() => false)) await all.click();
}

const row = (page: Page, id: string) => page.locator(`[data-model-id="${id}"]`);

/** Opens the row's detail and returns its slow note locator. */
async function slowNote(page: Page, id: string) {
  const card = row(page, id);
  const toggle = card.locator(".models-card__toggle");
  if ((await toggle.getAttribute("aria-expanded")) !== "true") await toggle.click();
  await expect(card.locator(".models-card__detail")).toBeVisible();
  return card.getByTestId("slow-row-note");
}

test("slow rows are labelled on an Apple Silicon Mac", async ({ page }) => {
  // The backend lists the LTX-2.3 MLX rows (prince-canuma, dgrauet) only when it runs on a Mac
  // (helpers/platform_filter.py); patching the workspace's platform does not bring them back.
  test.skip(process.platform !== "darwin", "the Mac-only LTX MLX rows are served only by a backend on a Mac");
  await setHost(page, "Darwin", "arm64", null);
  await openVideoModels(page);

  const measured = row(page, "prince-canuma/LTX-2.3-distilled");
  const note = await slowNote(page, "prince-canuma/LTX-2.3-distilled");
  await expect(note).toContainText("full-size bf16 weights");
  await expect(note).toContainText("Faster here: LTX-2.3 · distilled q4 (ltx-2-mlx)");
  // No timing and no machine name in text people read.
  await expect(note).not.toContainText("Measured");
  await expect(note).not.toContainText("M4 Max");

  const wanNote = await slowNote(page, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
  await expect(wanNote).toContainText("Runs through PyTorch on the Apple GPU.");
  await expect(wanNote).not.toContainText("Measured");

  // The fast MLX row has no note, and every row is still listed.
  await expect(await slowNote(page, "dgrauet/ltx-2.3-mlx-q4")).toHaveCount(0);
  await expect(row(page, "Wan-AI/Wan2.2-T2V-A14B-Diffusers")).toBeVisible();
  // The list rows carry no slow chip.
  await expect(page.getByTestId("slow-row-chip")).toHaveCount(0);

  await measured.scrollIntoViewIfNeeded();
  await page.evaluate(() => window.scrollBy(0, 160));
  await page.screenshot({ path: "screenshots/slow-row-labels/video-models-slow-labels.png" });
});

test("a machine with no NVIDIA GPU: every diffusion row is expected to be slow, no number, no faster row", async ({ page }) => {
  await setHost(page, "Windows", "x86_64", null);
  await openVideoModels(page);

  for (const id of ["Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "THUDM/CogVideoX-5b", "Lightricks/LTX-Video"]) {
    const note = await slowNote(page, id);
    await expect(note).toContainText("No NVIDIA GPU found, so it runs on the CPU.");
    await expect(note).not.toContainText("Measured");
    await expect(note).not.toContainText("Faster here");
  }
});

test("nothing new shows on an NVIDIA CUDA machine", async ({ page }) => {
  await setHost(page, "Windows", "x86_64", 24);
  await openVideoModels(page);
  await expect(row(page, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")).toBeVisible();
  // Open a row that is slow elsewhere: its detail has no slow note here.
  await expect(await slowNote(page, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers")).toHaveCount(0);
  await expect(page.getByTestId("slow-row-note")).toHaveCount(0);
});
