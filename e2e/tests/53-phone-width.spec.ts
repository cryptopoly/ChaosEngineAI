import type { Locator, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goToProjects, openApp, openProjectTab, openTab, primaryNav, showExperimentalTabs } from "./helpers";
import { deleteSeededProjects, seedProject } from "./seededProjects";
import { mockChat } from "./chatMocks";
import { mockImageModels } from "./libraryMocks";
import { mockVideoStudio } from "./videoMocks";
import { mockHost, mockMusic, mockUpscale } from "./audioUpscaleMocks";
import { mockVoiceApi } from "./voiceMocks";

// UX declutter phase 9: a phone (375 x 812).
// No page scrolls sideways: the document is never wider than the window, on every main page.
// A project's header (back, settings, Undo, Redo and the navigation row) stays under 160 px: on a phone the
// navigation row is one line that scrolls sideways, with the open tab scrolled into view.
// Select Model: a row's text (format, size, "32K detected") wraps instead of running under its badge.
// Each studio's main action (Generate, Make, Start upscaling, Generate audio) can be reached without scrolling
// sideways. Nothing is generated, downloaded or loaded: the studios' catalogues and runtimes are mocked.

test.use({ viewport: { width: 375, height: 812 } });
deleteSeededProjects();

async function openTop(page: Page, label: string): Promise<void> {
  const nav = await primaryNav(page);
  await nav.locator(".nav-button", { hasText: new RegExp(`^${label}`) }).click();
}

/** How far the document is wider than the window (0 or less: no sideways scroll). */
async function sideways(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
}

/** The control is on screen once scrolled to, and no part of it is past either side of the window. */
async function reachable(page: Page, control: Locator, name: string): Promise<void> {
  await expect(control, name).toBeVisible({ timeout: 20_000 });
  await control.scrollIntoViewIfNeeded();
  await expect(control, name).toBeInViewport();
  const box = await control.boundingBox();
  expect(box, name).not.toBeNull();
  expect(box!.x, `${name}: left edge`).toBeGreaterThanOrEqual(0);
  expect(box!.x + box!.width, `${name}: right edge`).toBeLessThanOrEqual(375);
  expect(await sideways(page), `${name}: page scrolls sideways`).toBeLessThanOrEqual(0);
}

const PAGES: Array<[string, string | null]> = [
  ["Dashboard", null],
  ["Chat", "Chat"],
  ["Chat", "Compare"],
  ["Chat", "Models"],
  ["Images", "Models"],
  ["Images", "Studio"],
  ["Images", "Gallery"],
  ["Video", "Models"],
  ["Video", "Studio"],
  ["Video", "Gallery"],
  ["Video", "Upscale"],
  ["Voice", "Models"],
  ["Voice", "Studio"],
  ["Voice", "Library"],
  ["Music and Audio", "Models"],
  ["Music and Audio", "Studio"],
  ["Music and Audio", "Library"],
  ["Studio Projects", null],
  ["Settings", null],
  ["Server", null],
  ["Benchmarks", "Run"],
  ["Benchmarks", "History"],
  ["Tools", "Fine-Tuning"],
  // Tools > Conversion shows only on a Mac (`sidebarModel.ts`); the run's backend is this computer.
];

test("no main page scrolls sideways at 375 px", async ({ page }) => {
  test.setTimeout(180_000);
  await showExperimentalTabs(page);
  await openApp(page);
  for (const [group, child] of PAGES) {
    const name = child ? `${group} > ${child}` : group;
    if (child) await openTab(page, group, child);
    else await openTop(page, group);
    await expect(page.locator(".workspace-header h2"), name).toBeVisible();
    await page.waitForTimeout(600);
    expect.soft(await sideways(page), `${name}: page scrolls sideways`).toBeLessThanOrEqual(0);
  }
});

test("a project's header stays under 160 px: the navigation row is one line with the open tab in view", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Phone Header", shots: 3, takes: 1 });
  await goToProjects(page);
  await page.getByRole("button", { name: `Open ${project.name}`, exact: true }).click();
  await expect(page.locator(".workspace-header").getByRole("heading", { name: project.name })).toBeVisible();
  const list = page.getByRole("tablist", { name: "Project" });
  for (const tab of ["Overview", "Board", "Export"] as const) {
    await openProjectTab(page, tab);
    const header = await page.locator(".project-shell__header").boundingBox();
    const row = await page.locator(".stage-rail__row").boundingBox();
    expect(header && row, tab).toBeTruthy();
    expect(row!.y + row!.height - header!.y, `${tab}: header height to the bottom of the navigation row`).toBeLessThan(160);
    // One line: every tab of the row sits at the row's top.
    const tops = await list.getByRole("tab").evaluateAll((els) => [...new Set(els.map((el) => Math.round(el.getBoundingClientRect().top)))]);
    expect(tops, `${tab}: the navigation row is one line`).toHaveLength(1);
    const selected = list.getByRole("tab", { selected: true });
    const box = await selected.boundingBox();
    const listBox = await list.boundingBox();
    expect(box!.x, `${tab}: the open tab starts inside the row`).toBeGreaterThanOrEqual(listBox!.x - 1);
    expect(box!.x + box!.width, `${tab}: the open tab ends inside the row`).toBeLessThanOrEqual(listBox!.x + listBox!.width + 1);
    expect(await sideways(page), `${tab}: page scrolls sideways`).toBeLessThanOrEqual(0);
  }
});

test("Select Model: a row's text wraps instead of running under its badge (B1396)", async ({ page }) => {
  await mockChat(page, { host: "pc", loaded: false, thread: false });
  await openApp(page);
  await openTab(page, "Chat", "Chat");
  await page.locator(".composer .composer-model__button").click();
  const dialog = page.getByRole("dialog", { name: "Select model" });
  await expect(dialog).toBeVisible();
  const change = dialog.getByRole("button", { name: "Change", exact: true });
  if (await change.isVisible().catch(() => false)) await change.click();
  const rows = dialog.locator(".model-select-item");
  await expect(rows.first()).toBeVisible();
  const clashes = await rows.evaluateAll((els) =>
    els.flatMap((row) => {
      const badge = row.querySelector(":scope > .badge")?.getBoundingClientRect();
      if (!badge) return [];
      return [...row.querySelectorAll(".model-select-item-meta span")]
        .map((span) => ({ text: span.textContent ?? "", r: span.getBoundingClientRect() }))
        .filter(({ r }) => r.right > badge.left + 1 && r.bottom > badge.top + 1 && r.top < badge.bottom - 1)
        .map(({ text }) => text);
    }),
  );
  expect(clashes).toEqual([]);
});

test("each studio's main action can be reached without scrolling sideways", async ({ page }) => {
  test.setTimeout(120_000);
  await mockHost(page, "pc");
  await mockImageModels(page, 1);
  await mockVideoStudio(page, {});
  await mockMusic(page, {});
  await mockUpscale(page, { quality: "offered", qualityInstalled: true });
  await mockVoiceApi(page, { ready: true });
  await openApp(page);
  const action = page.locator("main .run-estimate__action button.primary-button").first();

  await openTab(page, "Images", "Studio");
  await reachable(page, action, "Image Studio: Generate image");
  await openTab(page, "Video", "Studio");
  await reachable(page, action, "Video Studio: Generate video");
  await openTab(page, "Video", "Upscale");
  await reachable(page, page.getByRole("button", { name: "Start upscaling" }), "Upscale: Start upscaling");
  await openTab(page, "Music and Audio", "Studio");
  await reachable(page, action, "Music Studio: Make track");
  await openTab(page, "Voice", "Studio");
  await reachable(page, page.getByRole("button", { name: /^Generate audio/ }), "Voice Studio: Generate audio");
});
