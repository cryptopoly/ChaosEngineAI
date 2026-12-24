import path from "node:path";
import type { Locator, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openApp, openMenuIfCompact, SHOTS_DIR } from "./helpers";

// The Models pages say what a download really fetches, every part together, and not the weights in memory. The rows and
// their figures are the backend's own catalogue; nothing is downloaded.

test.setTimeout(120_000);

const row = (page: Page, id: string): Locator => page.locator(`[data-model-id="${id}"]`);

/** The figure of the detail list under ``label``. */
const detail = (card: Locator, label: string): Locator => card.locator("dt", { hasText: label }).locator("xpath=following-sibling::dd[1]");

test("a clip model names its whole download in the list and in its details", async ({ page }) => {
  await goTo(page, "Video", "Models");
  const ltx = row(page, "Lightricks/LTX-Video");
  await expect(ltx).toContainText("28.4 GB");
  await expect(ltx).not.toContainText("2.0 GB");
  // A quant is the small file and the base repository beside it.
  await expect(row(page, "Lightricks/LTX-Video-gguf-q4km")).toContainText("22.1 GB");
  await ltx.locator("button[aria-expanded]").first().click();
  await expect(detail(ltx, "Full download")).toHaveText("28.4 GB");
});

test("a picture model names its whole download in the list and in its details", async ({ page }) => {
  await goTo(page, "Images", "Models");
  const sdxl = row(page, "stabilityai/stable-diffusion-xl-base-1.0");
  await expect(sdxl).toContainText("13.9 GB");
  await sdxl.locator("button[aria-expanded]").first().click();
  await expect(detail(sdxl, "Full download")).toHaveText("13.9 GB");
});

for (const [locale, group, tab, label] of [
  ["en-US", "Video", "Models", "Full download"],
  ["de-DE", "Video", "Modelle", "Download insgesamt"],
] as const) {
  for (const [theme, width] of [["light", 1100], ["dark", 390], ["dark", 1100], ["light", 390]] as const) {
    test.describe(`${locale}, ${theme}, ${width} px`, () => {
      test.use({ locale, viewport: { width, height: 844 } });

      test("the size fits the page", async ({ page }) => {
        await page.addInitScript((value) => window.localStorage.setItem("chaosengine.theme.v1", value), theme);
        await page.route("**/api/workspace", async (route) => {
          const response = await route.fetch();
          const body = await response.json();
          await route.fulfill({ response, json: { ...body, settings: { ...body.settings, theme } } });
        });
        await openApp(page);
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        await openMenuIfCompact(page);
        const nav = page.locator("aside.sidebar");
        const header = nav.locator(".nav-group-header", { hasText: group });
        if ((await header.getAttribute("aria-expanded")) !== "true") await header.click();
        await nav.locator(".nav-child-button", { hasText: new RegExp(`^${tab}$`) }).click();
        const ltx = row(page, "Lightricks/LTX-Video");
        await ltx.locator("button[aria-expanded]").first().click();
        await expect(detail(ltx, label)).toHaveText(/^28[.,]4 GB$/);
        await detail(ltx, label).scrollIntoViewIfNeeded();
        expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
        await page.screenshot({ path: path.join(SHOTS_DIR, `94-download-size-${locale.slice(0, 2)}-${theme}-${width}.png`) });
      });
    });
  }
}
