import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openTab, showExperimentalTabs } from "./helpers";
import { mockVoiceApi } from "./voiceMocks";
import {
  clip, image, mockImageGallery, mockImageModels, mockMusicLane, mockMusicLibrary, mockVideoGallery, mockVideoModels,
  mockVoiceLibrary, mockWorkspace, track, voiceItem, type Host,
} from "./libraryMocks";

// UX declutter phase 6 (D0179, D0180): the Models pages show search, Installed / Available and sort in one row
// with every other filter behind a Filters button, and a short row with one action and a menu; the four
// libraries share one toolbar and one card. Mock data only: nothing is downloaded, loaded or made.

const PROJECT = { id: "p-harbour", name: "Harbour Film" };

async function world(page: Page, host: Host = "pc") {
  await showExperimentalTabs(page);
  await mockWorkspace(page, { host, chatModels: true });
  await mockImageModels(page);
  await mockVideoModels(page);
  await mockMusicLane(page, host);
  await mockVoiceApi(page, { ready: true });
  await mockImageGallery(page, Array.from({ length: 7 }, (_, i) => image(i, i < 2 ? PROJECT : null)));
  const video = await mockVideoGallery(page, Array.from({ length: 5 }, (_, i) => clip(i, i === 1 ? PROJECT : null)));
  await mockMusicLibrary(page, [track(1, "track"), track(2, "sound", PROJECT), track(3, "track"), track(4, "sound")]);
  await mockVoiceLibrary(page, [voiceItem(1, "speech", PROJECT), voiceItem(2, "transcript"), voiceItem(3, "speech")]);
  return { video };
}

const MODELS: Array<[string, string]> = [
  ["Chat", "Models"],
  ["Images", "Models"],
  ["Video", "Models"],
  ["Music and Audio", "Models"],
];
const LIBRARIES: Array<[string, string]> = [
  ["Images", "Gallery"],
  ["Video", "Gallery"],
  ["Music and Audio", "Library"],
  ["Voice", "Library"],
];

test.describe("Models pages and libraries at 1400 x 920", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("Models pages: toolbar in one row and the first rows on screen without scrolling", async ({ page }) => {
    await world(page);
    await goTo(page, MODELS[0][0], MODELS[0][1]);
    for (const [group, child] of MODELS) {
      await openTab(page, group, child);
      const models = page.locator(".models-page").first();
      const toolbar = models.locator(".models-toolbar");
      await expect(toolbar, `${group}: toolbar`).toBeVisible();
      await expect(toolbar.getByRole("searchbox")).toBeVisible();
      await expect(toolbar.locator(".models-availability")).toBeVisible();
      await expect(toolbar.getByRole("combobox", { name: "Sort by" })).toBeVisible();
      await expect(toolbar.getByRole("button", { name: /^Filters/ })).toHaveAttribute("aria-expanded", "false");
      // No filter control is on the page until the button is pressed.
      await expect(models.locator(".models-filter-panel")).toBeHidden();

      const rows = models.locator(".models-card");
      await expect(rows.first(), `${group}: first row`).toBeVisible();
      const shown = Math.min(await rows.count(), 3);
      for (let i = 0; i < shown; i += 1) {
        const box = await rows.nth(i).locator(".models-card__row").boundingBox();
        expect(box, `${group}: row ${i + 1}`).not.toBeNull();
        expect(box!.y + box!.height, `${group}: row ${i + 1} ends above the fold`).toBeLessThanOrEqual(920);
      }
      // A row: one labelled action and one menu.
      const first = rows.first();
      await expect(first.locator(".model-row-action")).toHaveCount(1);
      expect(await first.locator(".model-action-menu").count(), `${group}: at most one menu`).toBeLessThanOrEqual(1);
      await expect(first.locator(".models-card__purpose")).toBeVisible();
    }
  });

  test("Chat Models: a filter set behind the button shows as a chip that removes it", async ({ page }) => {
    await world(page);
    await goTo(page, "Chat", "Models");
    const models = page.locator(".models-page").first();
    const filters = models.getByRole("button", { name: /^Filters/ });
    const panel = models.locator(".models-filter-panel");
    const rows = models.locator(".models-card");
    await expect(rows.first()).toBeVisible();
    const before = await rows.count();

    await filters.click();
    await expect(panel).toBeVisible();
    await panel.getByRole("group", { name: "Format" }).locator(".models-chip", { hasText: "GGUF" }).click();
    const chip = models.locator('.filter-chips .filter-chip[data-filter="format"]');
    await expect(chip).toContainText("Format: GGUF");
    await expect(filters).toContainText("1");

    // Escape in the panel closes it and the chip stays in view.
    await panel.locator(".models-chip").first().focus();
    await page.keyboard.press("Escape");
    await expect(panel).toBeHidden();
    await expect(filters).toBeFocused();
    await expect(chip).toBeVisible();

    await chip.click();
    await expect(models.locator(".filter-chips")).toHaveCount(0);
    await expect.poll(() => rows.count()).toBe(before);
  });

  test("Image Models: tags, provider and dates open with the row; the other actions open from its menu", async ({ page }) => {
    await world(page);
    await goTo(page, "Images", "Models");
    const row = page.locator(".models-card.downloaded").first();
    await expect(row).toBeVisible();
    await expect(row.locator(".models-card__detail")).toHaveCount(0);
    await row.locator(".models-card__toggle").click();
    const detail = row.locator(".models-card__detail");
    await expect(detail).toBeVisible();
    await expect(detail.locator(".models-card__moved dt").first()).toBeVisible();

    const menu = row.locator(".model-action-menu");
    await menu.locator("summary").click();
    await expect(menu.getByRole("menuitem", { name: "Delete model" })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(menu.getByRole("menuitem", { name: "Delete model" })).toBeHidden();

    // Two rows can share a repository (one file each): the delete says which row it is for.
    const id = await row.getAttribute("data-model-id");
    const asked = page.waitForRequest((request) => request.url().endsWith("/api/images/download/delete"));
    await page.route("**/api/images/download/delete", (route) => route.abort());
    await menu.locator("summary").click();
    await menu.getByRole("menuitem", { name: "Delete model" }).click();
    await page.getByRole("alertdialog").getByRole("button", { name: "Delete", exact: true }).click();
    expect((await asked).postDataJSON()).toMatchObject({ modelId: id, downloadOnly: false });
  });

  test("Music Models: platform chips name only the lane this computer has (B1382)", async ({ page }) => {
    for (const host of ["pc", "mac"] as const) {
      await page.unrouteAll({ behavior: "ignoreErrors" });
      await world(page, host);
      await goTo(page, "Music and Audio", "Models");
      const row = page.locator(".models-card").first();
      await row.locator(".models-card__toggle").click();
      const tags = row.locator(".models-card__badges");
      await expect(tags).toBeVisible();
      if (host === "pc") await expect(tags.getByText("Apple Silicon", { exact: true })).toHaveCount(0);
      else await expect(tags.getByText("CUDA", { exact: true })).toHaveCount(0);
    }
  });

  test("Libraries: the same toolbar and the same card on all four", async ({ page }) => {
    await world(page);
    await goTo(page, LIBRARIES[0][0], LIBRARIES[0][1]);
    for (const [group, child] of LIBRARIES) {
      await openTab(page, group, child);
      const toolbar = page.locator(".gallery-toolbar");
      await expect(toolbar, `${group}: one toolbar`).toHaveCount(1);
      await expect(toolbar.getByRole("searchbox")).toBeVisible();
      await expect(toolbar.getByRole("combobox", { name: "Sort" })).toBeVisible();
      await expect(toolbar.getByRole("button", { name: "Grid" })).toHaveAttribute("aria-pressed", "true");

      const cards = page.locator(".gallery-card");
      await expect(cards.first(), `${group}: first card`).toBeVisible();
      const all = await cards.count();
      for (let i = 0; i < all; i += 1) {
        expect(await cards.nth(i).locator(".gallery-card__actions > button").count(), `${group}: card ${i + 1} buttons`).toBeLessThanOrEqual(2);
        await expect(cards.nth(i).locator(".gallery-card__actions .action-menu")).toHaveCount(1);
      }

      // The Project filter is in the Filters menu; picking a project leaves a chip that removes it.
      const filters = toolbar.getByRole("button", { name: /^Filters/ });
      const panel = toolbar.locator(".gallery-toolbar__filters");
      await expect(panel).toBeHidden();
      await filters.click();
      await expect(panel).toBeVisible();
      await panel.getByRole("button", { name: /Project/ }).click();
      await page.getByRole("option", { name: /Harbour Film/ }).click();
      const chip = toolbar.locator(".filter-chips .filter-chip", { hasText: "Harbour Film" });
      await expect(chip, `${group}: project chip`).toBeVisible();
      await expect.poll(() => cards.count(), `${group}: project narrows the list`).toBeLessThan(all);
      await chip.click();
      await expect(toolbar.locator(".filter-chips")).toHaveCount(0);
      await expect.poll(() => cards.count()).toBe(all);
      if (await panel.isVisible()) await filters.click();

      await toolbar.getByRole("button", { name: "List" }).click();
      await expect(page.locator(".gallery-grid--list")).toHaveCount(1);
      // One card per line.
      await expect.poll(async () => {
        const [first, second] = [await cards.nth(0).boundingBox(), await cards.nth(1).boundingBox()];
        return first && second ? second.y - first.y - first.height : -1;
      }, `${group}: list is one column`).toBeGreaterThanOrEqual(0);
      await toolbar.getByRole("button", { name: "Grid" }).click();
      await expect(page.locator(".gallery-grid--list")).toHaveCount(0);
    }
  });

  test("Video Gallery: every card shows a poster frame, a small picture instead of the whole clip (B1391)", async ({ page }) => {
    const { video } = await world(page);
    await goTo(page, "Video", "Gallery");
    const cards = page.locator(".gallery-card");
    await expect(cards).toHaveCount(5);
    await expect.poll(() => new Set(video.posters).size).toBe(5);
    for (let i = 0; i < 5; i += 1) await expect(cards.nth(i).locator(".gallery-card__preview img, .gallery-card__preview video").first()).toBeVisible();
  });
});
