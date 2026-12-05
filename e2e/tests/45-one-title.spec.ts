import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { openApp, primaryNav } from "./helpers";

// UX declutter phase 1 (D0176).
// One title per page: the workspace header names the page, and no panel under it repeats that name as a heading.
// No platform chips in the header: the platform, the architecture and the cache strategy show in
// Settings > Diagnostics, each with its label.
// Page-level actions sit in the header's slot: the Server page's Overview / Activity switch is the first user.

test.setTimeout(180_000);

/** Sidebar in "tabs" mode with the experimental tabs listed, so every page is one click on a group and one on a tab. */
async function everyPageListed(page: Page): Promise<void> {
  await page.addInitScript(() => {
    window.localStorage.setItem("chaosengine.sidebar.prefs.v1", JSON.stringify({ mode: "tabs", showExperimentalTabs: true }));
  });
}

/** The header's title, and how many visible headings in the workspace carry that same text. */
async function titleCount(page: Page): Promise<{ title: string; count: number; chips: number }> {
  return page.locator("main.workspace").evaluate((workspace) => {
    const header = workspace.querySelector(".workspace-header");
    const title = header?.querySelector("h2")?.textContent?.trim() ?? "";
    const visible = (el: Element) => (el as HTMLElement).offsetParent !== null;
    const same = [...workspace.querySelectorAll("h1, h2, h3")].filter((el) => visible(el) && el.textContent?.trim() === title);
    return { title, count: same.length, chips: header?.querySelectorAll(".badge").length ?? 0 };
  });
}

test("every page has one title, in the header, and the header shows no platform chips", async ({ page }) => {
  await everyPageListed(page);
  await openApp(page);
  const nav = await primaryNav(page);
  const groups = nav.locator(".nav-button");
  const groupCount = await groups.count();
  expect(groupCount).toBeGreaterThanOrEqual(8);
  const seen: string[] = [];

  for (let g = 0; g < groupCount; g += 1) {
    await groups.nth(g).click();
    const tabs = page.locator(".subtab-bar:not(.settings-subtab-bar) [role=tab]");
    const tabCount = await tabs.count();
    for (let i = 0; i < Math.max(tabCount, 1); i += 1) {
      if (tabCount > 0) await tabs.nth(i).click();
      await expect(page.locator(".workspace-header h2")).toHaveCount(1);
      await expect(page.locator(".workspace-header h2")).toBeVisible();
      const found = await titleCount(page);
      expect(found.title, `page ${g}.${i} has a title`).not.toBe("");
      expect.soft(found.count, `"${found.title}" is a heading once`).toBe(1);
      expect.soft(found.chips, `"${found.title}": chips in the header`).toBe(0);
      seen.push(found.title);
    }
  }
  // the Voice pages used to leave the title to the page itself
  expect(seen).toEqual(expect.arrayContaining(["Dashboard", "Image Studio", "Video Studio", "Voice Studio", "Voice Library", "Server", "Settings"]));
});

test("Settings > Diagnostics shows the platform, the architecture and the cache strategy with labels", async ({ page }) => {
  await openApp(page);
  await (await primaryNav(page)).locator(".nav-button").last().click();
  await page.locator(".settings-subtab-bar [role=tab]").nth(5).click();
  const chips = page.locator(".diagnostics-chips");
  await expect(chips).toBeVisible({ timeout: 60_000 });
  for (const id of ["platform", "arch", "cache"]) {
    const item = chips.locator(`[data-chip="${id}"]`);
    await expect(item.locator("dt")).not.toBeEmpty();
    await expect(item.locator("dd")).not.toBeEmpty();
  }
  await expect(page.locator(".workspace-header .badge")).toHaveCount(0);
});

test("the Server page's view switch sits in the header", async ({ page }) => {
  await openApp(page);
  await (await primaryNav(page)).locator(".nav-button", { hasText: /^Server/ }).click();
  const tablist = page.locator(".workspace-header__actions").getByRole("tablist", { name: "Server views" });
  await expect(tablist).toBeVisible();
  await tablist.getByRole("tab", { name: "Activity" }).click();
  await expect(tablist.getByRole("tab", { name: "Activity" })).toHaveAttribute("aria-selected", "true");
  await expect(page.locator(".workspace-header h2")).toHaveText("Server");
});
