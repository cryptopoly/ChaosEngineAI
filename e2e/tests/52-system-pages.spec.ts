import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { openApp, openTab, primaryNav } from "./helpers";

// UX declutter phase 8: the system pages.
// Run Benchmark: at 1400 x 920 the Run button is in view, pinned in the cost strip; the presets stay on the page
// and the sliders and switches sit under a closed Expert group with a summary, a changed mark and Reset.
// Server: the status, the address and the four actions on one row, the five tiles side by side, and the Connect
// panel closed with the address and its Copy button on its one line.
// Dashboard: on a fresh install the first thing on the page is Start here (its ranked chat pick is checked in
// 77-shell-decisions); the empty process table sits under a closed group.
// Settings: every section's panels have one width, so switching sections never changes it.
// The workspace answer is patched in the browser; nothing is downloaded, loaded or run.

const GGUF_ITEM = {
  name: "mock-org/Mock-Chat-8B-GGUF",
  path: "/mock/hub/models--mock-org--Mock-Chat-8B-GGUF",
  format: "GGUF",
  sourceKind: "HF cache",
  quantization: "Q4_K_M",
  backend: "llama.cpp",
  modelType: "text",
  sizeGb: 4.9,
  loadSizeGb: 4.9,
  lastModified: "2026-11-01 10:00",
  actions: ["Run Chat"],
  maxContext: 32768,
  broken: false,
  brokenReason: null,
};

async function patchWorkspace(page: Page, patch: (body: Record<string, any>) => void): Promise<void> {
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    patch(body);
    await route.fulfill({ response, json: body });
  });
}

async function openTop(page: Page, label: string): Promise<void> {
  const nav = await primaryNav(page);
  await nav.locator(".nav-button", { hasText: new RegExp(`^${label}`) }).click();
}

/** Vertical centres of the elements, to tell whether they sit on one row. */
async function centres(page: Page, selectors: string[]): Promise<number[]> {
  const out: number[] = [];
  for (const selector of selectors) {
    const box = await page.locator(selector).boundingBox();
    expect(box, selector).not.toBeNull();
    out.push(box!.y + box!.height / 2);
  }
  return out;
}

test.use({ viewport: { width: 1400, height: 920 } });

test("Run Benchmark: the Run button is in view at 1400 x 920; sliders under Expert with a summary and Reset", async ({ page }) => {
  await patchWorkspace(page, (body) => {
    body.library = [GGUF_ITEM];
  });
  await openApp(page);
  await openTab(page, "Benchmarks", "Run");

  const run = page.getByRole("button", { name: /Run benchmark/ });
  await expect(run).toBeInViewport({ ratio: 1 });
  await expect(run).toBeEnabled();
  // CHAT-17: one memory line on the page, the memory bar's "Needs ... GB", not a second peak figure by Run.
  await expect(page.locator(".studio-shell__estimate")).not.toContainText("Peak");
  await expect(page.locator(".memory-bar").first()).toContainText("Needs");
  expect(await page.evaluate(() => document.scrollingElement!.scrollTop)).toBe(0);

  // presets in view; sliders and switches behind a closed Expert group that says what is set
  await expect(page.getByRole("button", { name: /Max speed/ })).toBeVisible();
  const expert = page.locator("#disclosure-expert");
  await expect(expert).not.toHaveAttribute("open", "");
  await expect(expert.locator(".disclosure__values")).toHaveText(/^[\d.]+K context · [\d,.\s]+ tokens max$/);
  await expect(page.locator(".disclosure__changed")).toHaveCount(0);

  // a preset that lowers the token limit marks the group changed; Reset puts the values back
  await page.getByRole("button", { name: /Max speed/ }).click();
  await expect(expert.locator(".disclosure__changed")).toBeVisible();
  await expect(expert.locator(".disclosure__values")).toContainText("2,048 tokens max");
  await page.getByRole("button", { name: /^Reset Expert/ }).click();
  await expect(page.locator(".disclosure__changed")).toHaveCount(0);
  await expect(expert.locator(".disclosure__values")).toContainText("4,096 tokens max");

  // open, the sliders show and Run stays in view while the form scrolls
  await expert.locator("> summary").click();
  await expect(expert.locator(".slider-grid")).toBeVisible();
  await page.locator(".studio-shell__form-body").evaluate((el) => el.scrollTo(0, el.scrollHeight));
  await expect(run).toBeInViewport({ ratio: 1 });
});

test("Server: status, address and the actions on one row; four tiles side by side; Connect closed", async ({ page }) => {
  await openApp(page);
  await openTop(page, "Server");

  const rows = await centres(page, [
    ".server-status-heading .badge",
    ".server-status-heading h3",
    ".server-actions > button:nth-child(1)",
    ".server-actions > button:nth-child(2)",
    ".server-actions > button:nth-child(3)",
    ".server-actions > :nth-child(4) button",
  ]);
  expect(Math.max(...rows) - Math.min(...rows)).toBeLessThan(12);
  // CHAT-3: Stop shuts the whole engine down, so it sits in the More menu behind a confirm.
  await expect(page.locator(".server-actions > button")).toHaveText(["Load model", "Restart", "Test commands"]);
  await expect(page.getByRole("button", { name: "More server actions" })).toBeVisible();

  // CHAT-23: the port shows once, in the Network card, so four tiles.
  const tiles = page.locator(".server-stat-grid > *");
  await expect(tiles).toHaveCount(4);
  const tops = await tiles.evaluateAll((els) => els.map((el) => Math.round(el.getBoundingClientRect().top)));
  expect(new Set(tops).size).toBe(1);

  const connect = page.getByTestId("server-connect");
  await expect(connect).not.toHaveClass(/is-open/);
  await expect(connect.locator(".server-connect-toggle")).toHaveAttribute("aria-expanded", "false");
  await expect(connect.locator(".server-connect-url")).toBeVisible();
  await expect(connect.getByRole("button", { name: "Copy" })).toBeVisible();
});

test("Dashboard on a fresh install without a first model points at the Models pages; empty process table closed", async ({ page }) => {
  await patchWorkspace(page, (body) => {
    body.library = [];
    body.system = { ...body.system, runningLlmProcesses: [] };
    // No ranked chat advice and no best fit: Start here offers the Models pages only.
    body.recommendation = { ...body.recommendation, bestFit: null };
    for (const family of body.featuredModels ?? []) {
      for (const variant of family.variants ?? []) variant.advice = [];
    }
  });
  await openApp(page);
  await openTop(page, "Dashboard");

  const card = page.locator(".start-here-card");
  await expect(page.locator(".content-grid.dashboard-page > *").first()).toHaveClass(/start-here-card/);
  const links = page.getByTestId("start-here-links");
  await expect(links).toBeInViewport({ ratio: 1 });
  await expect(links.getByRole("button")).toHaveText(
    ["Chat models", "Image models", "Video models", "Voice models", "Music and audio models"],
  );
  await expect(card).not.toContainText(/best fit|recommended/i);
  await links.getByRole("button", { name: "Image models" }).click();
  await expect(page.locator(".workspace-header h2")).toHaveText("Image Models");
  await openTop(page, "Dashboard");

  const processes = page.locator("#disclosure-dashboard-processes");
  await expect(processes).toBeVisible();
  await expect(processes).not.toHaveAttribute("open", "");
  await expect(processes.locator(".disclosure__values")).toHaveText("None running");
});

test("Dashboard with a chat model on disk shows no Start here card", async ({ page }) => {
  await patchWorkspace(page, (body) => {
    body.library = [GGUF_ITEM];
  });
  await openApp(page);
  await openTop(page, "Dashboard");
  await expect(page.locator(".stat-grid").first()).toBeVisible();
  await expect(page.locator(".start-here-card")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Hardware fit" })).toBeVisible();
});

const SECTIONS = ["General", "Storage", "Providers", "Integrations", "Skills", "Diagnostics", "Accelerators", "Disk usage"];

test("Settings: every section's panels have one width", async ({ page }) => {
  await openApp(page);
  await openTop(page, "Settings");
  const widths: Record<string, number[]> = {};
  for (const section of SECTIONS) {
    await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: section, exact: true }).click();
    await expect(page.locator(".settings-content .panel").first()).toBeVisible();
    // the outermost panels of the section (a panel inside a panel is a part of it)
    widths[section] = await page.locator(".settings-content").evaluate((content) =>
      [...content.querySelectorAll<HTMLElement>(".panel")]
        .filter((el) => el.offsetParent !== null && !el.parentElement?.closest(".panel"))
        .map((el) => Math.round(el.getBoundingClientRect().width)),
    );
  }
  const all = Object.values(widths).flat();
  expect(all.length).toBeGreaterThanOrEqual(SECTIONS.length);
  expect(Math.max(...all) - Math.min(...all), JSON.stringify(widths)).toBeLessThanOrEqual(2);
});
