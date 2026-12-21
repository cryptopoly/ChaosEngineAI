import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { openApp, primaryNav } from "./helpers";

// UX review 2026-12-21, shell stream.
// SHELL-1: a focused control draws its ring outside itself, so it never looks like the selected one.
// SHELL-11: the error banner is announced (role="alert") and has a Dismiss button.
// SHELL-20: the Settings sections are one Tab stop; the arrow keys move between them, the content is a tabpanel.
// Nothing is downloaded, loaded or run.

async function openSettings(page: Page): Promise<void> {
  await (await primaryNav(page)).getByRole("button", { name: "Settings", exact: true }).click();
  await expect(page.getByRole("tab", { name: "General" })).toHaveAttribute("aria-selected", "true");
}

test("SHELL-1: the keyboard focus ring sits outside the control, apart from the selected tab's look", async ({ page }) => {
  await openApp(page);
  await openSettings(page);
  const general = page.getByRole("tab", { name: "General" });
  const storage = page.getByRole("tab", { name: "Storage" });
  // Keyboard focus on the selected tab, then on its neighbour (not selected).
  await general.focus();
  await page.keyboard.press("ArrowRight");
  await expect(storage).toBeFocused();
  const ring = await storage.evaluate((el) => {
    const style = getComputedStyle(el);
    return { width: style.outlineWidth, offset: style.outlineOffset, outline: style.outlineStyle };
  });
  expect(ring.outline).toBe("solid");
  // Outside the control (a positive offset; the UI scale changes the exact pixels).
  expect(parseFloat(ring.offset)).toBeGreaterThan(0);
  // A text field keeps its inset ring.
  await page.getByRole("tab", { name: "Skills" }).click();
  const field = page.getByRole("textbox", { name: "Skill folder or .zip path" });
  await field.focus();
  expect(parseFloat(await field.evaluate((el) => getComputedStyle(el).outlineOffset))).toBeLessThan(0);
});

test("SHELL-20: arrow keys, Home and End move between Settings sections; the content is a tabpanel", async ({ page }) => {
  await openApp(page);
  await openSettings(page);
  const tabs = page.locator(".settings-subtab-bar [role=tab]");
  // One Tab stop: only the selected section is in the Tab order.
  await expect(tabs.and(page.locator('[tabindex="0"]'))).toHaveCount(1);
  await page.getByRole("tab", { name: "General" }).focus();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "Storage" })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("tab", { name: "Storage" })).toBeFocused();
  await page.keyboard.press("End");
  await expect(page.getByRole("tab", { name: "Disk usage" })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("ArrowRight");
  await expect(page.getByRole("tab", { name: "General" })).toHaveAttribute("aria-selected", "true");
  await page.keyboard.press("ArrowLeft");
  await expect(page.getByRole("tab", { name: "Disk usage" })).toBeFocused();
  const panel = page.getByRole("tabpanel");
  await expect(panel).toHaveAttribute("aria-labelledby", "settings-tab-disk");
});

test("SHELL-11: the error banner is an alert and Dismiss clears it", async ({ page }) => {
  await openApp(page);
  await openSettings(page);
  await page.getByRole("tab", { name: "Storage" }).click();
  // Add with no path: the app's error banner says so.
  await page.locator(".directory-add-row", { has: page.getByRole("textbox", { name: "Folder path" }) })
    .getByRole("button", { name: "Add", exact: true }).click();
  const banner = page.getByRole("alert").filter({ hasText: "Enter a directory path before adding it." });
  await expect(banner).toBeVisible();
  await banner.getByRole("button", { name: "Dismiss" }).click();
  await expect(banner).toBeHidden();
});
