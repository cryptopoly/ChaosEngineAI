import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { openApp, primaryNav } from "./helpers";

// The colour theme (Settings > General > Appearance, D0269): System, Dark, Light. Dark is the default. Light
// changes the page at once, is saved through the real backend and is on the page before the first paint after a
// reload; System follows the computer. The setting is put back to Dark at the end.

const DARK_BG = "rgb(15, 18, 21)";
const LIGHT_BG = "rgb(242, 244, 247)";

async function openSettings(page: Page) {
  await (await primaryNav(page)).getByRole("button", { name: "Settings", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Appearance" })).toBeVisible();
}

const pageBackground = (page: Page) => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
const panelBackground = (page: Page) => page.locator(".panel").first().evaluate((el) => getComputedStyle(el).backgroundColor);
const textColour = (page: Page) => page.evaluate(() => getComputedStyle(document.documentElement).color);
const choice = (page: Page, name: "System" | "Dark" | "Light") =>
  page.getByRole("radiogroup", { name: "Theme" }).getByRole("radio", { name, exact: true });
const saved = (page: Page, value: string) =>
  page.waitForResponse((r) => r.url().endsWith("/api/settings") && r.request().method() === "PATCH" && r.request().postData()?.includes(`"theme":"${value}"`) === true);

/** The luminance of an `rgb(r, g, b)` colour, 0 (black) to 1 (white). */
function luminance(colour: string): number {
  const [r, g, b] = (colour.match(/\d+(\.\d+)?/g) ?? []).slice(0, 3).map((v) => Number(v) / 255)
    .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

test("Light theme: the page turns light at once, stays light after a reload, and Dark comes back", async ({ page }) => {
  await page.emulateMedia({ colorScheme: "dark" });
  await openApp(page);
  await openSettings(page);

  // An install that never chose is dark.
  await expect(choice(page, "Dark")).toHaveAttribute("aria-checked", "true");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  expect(await pageBackground(page)).toBe(DARK_BG);

  try {
    const light = saved(page, "light");
    await choice(page, "Light").click();
    await light;
    await expect(choice(page, "Light")).toHaveAttribute("aria-checked", "true");
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    expect(await pageBackground(page)).toBe(LIGHT_BG);
    expect(luminance(await panelBackground(page))).toBeGreaterThan(0.85);
    expect(luminance(await textColour(page))).toBeLessThan(0.05);

    // After a reload the page is light before the app has drawn anything.
    await page.reload({ waitUntil: "commit" });
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    expect(await pageBackground(page)).toBe(LIGHT_BG);
    await expect(page.locator("aside.sidebar")).toBeVisible();
    await expect(page.locator(".loading-state")).toHaveCount(0, { timeout: 60_000 });
    await openSettings(page);
    await expect(choice(page, "Light")).toHaveAttribute("aria-checked", "true");
    expect(await pageBackground(page)).toBe(LIGHT_BG);

    // System follows the computer's setting, both ways.
    const system = saved(page, "system");
    await choice(page, "System").click();
    await system;
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    expect(await pageBackground(page)).toBe(DARK_BG);
    await page.emulateMedia({ colorScheme: "light" });
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    expect(await pageBackground(page)).toBe(LIGHT_BG);
  } finally {
    const dark = saved(page, "dark");
    await choice(page, "Dark").click();
    await dark;
  }
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  expect(await pageBackground(page)).toBe(DARK_BG);
});
