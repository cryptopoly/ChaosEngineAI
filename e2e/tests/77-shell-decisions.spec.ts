import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, openApp, primaryNav, RUN_HOME, SHOTS_DIR, TOKEN } from "./helpers";

// Owner decision D0291 (UX review 2026-12-21, shell stream).
// SHELL-5: Settings save each change at once with a "Saved" note beside it; no Save buttons, and "Save and restart"
// only where the backend must restart (the data folder, the model cache path). Text saves on leaving a field or
// on Enter; a refused save keeps its reason and marks the field.
// SHELL-16: on a fresh install Start here offers the catalogue's quality-ranked chat pick as the one primary
// button, the area links stay secondary, and the Hardware fit card is left out while it would be empty.
// The workspace answer and the download request are patched in the browser: nothing is downloaded or loaded.

test.use({ viewport: { width: 1400, height: 920 } });

const RANKED = {
  job: "film-lead", pick: "best", id: "mock-org/Ranked-Chat-GGUF", name: "Mock Ranked Chat 9B", reason: "Ranked first.",
  thin: false, tight: false, installed: false, gated: false, sizeGb: 5.5,
};

async function settings(page: Page) {
  const response = await page.request.get(`${API_BASE}/api/settings`, { headers: { Authorization: `Bearer ${TOKEN}` } });
  return (await response.json()).settings;
}

async function shot(page: Page, name: string): Promise<void> {
  mkdirSync(SHOTS_DIR, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS_DIR, `shell-decisions-${name}.png`) });
}

async function openTop(page: Page, label: string): Promise<void> {
  await (await primaryNav(page)).locator(".nav-button", { hasText: new RegExp(`^${label}`) }).click();
}

async function openSection(page: Page, name: string): Promise<void> {
  await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name, exact: true }).click();
}

/** The app in this colour theme, for the screenshots only (the saved setting is not changed). */
async function themed(page: Page, theme: "dark" | "light"): Promise<void> {
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.settings = { ...body.settings, theme };
    await route.fulfill({ response, json: body });
  });
}

/** A fresh install: no models on disk, and the ranked chat advice on one catalogue row only. */
async function freshInstall(page: Page, ranked: boolean, theme: "dark" | "light" = "dark"): Promise<void> {
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.settings = { ...body.settings, theme };
    body.library = [];
    body.system = { ...body.system, runningLlmProcesses: [] };
    body.featuredModels = body.featuredModels?.map((family: { variants?: Record<string, unknown>[] }) => ({
      ...family,
      variants: (family.variants ?? []).map((variant) => ({ ...variant, advice: [] })),
    }));
    // The best fit of this computer stands in for a missing ranked pick (e2e 93); here it has none.
    body.recommendation = { ...body.recommendation, bestFit: null };
    if (ranked && body.featuredModels?.[0]?.variants?.[0]) {
      const variant = body.featuredModels[0].variants[0];
      variant.repo = RANKED.id;
      variant.advice = [RANKED];
    }
    await route.fulfill({ response, json: body });
  });
}

for (const scheme of ["dark", "light"] as const) {
  test(`SHELL-16 (${scheme}): Start here's one primary button gets the ranked chat pick; Hardware fit is left out`, async ({ page }) => {
    await freshInstall(page, true, scheme);
    const asked: string[] = [];
    await page.route("**/api/models/download", async (route) => {
      asked.push(JSON.parse(route.request().postData() ?? "{}").repo);
      await route.fulfill({
        json: { download: { repo: RANKED.id, state: "downloading", progress: 0, downloadedGb: 0, totalGb: 5.5, error: null } },
      });
    });
    await openApp(page);
    await openTop(page, "Dashboard");

    const card = page.locator(".start-here-card");
    await expect(page.locator(".content-grid.dashboard-page > *").first()).toHaveClass(/start-here-card/);
    const pick = page.getByTestId("first-model");
    await expect(pick.getByRole("button")).toHaveText("Get Mock Ranked Chat 9B");
    await expect(pick).toContainText("About 5.5 GB to download. Fits this computer.");
    await expect(card.locator(".primary-button")).toHaveCount(1);
    await expect(page.getByTestId("start-here-links").locator(".secondary-button")).toHaveCount(5);
    await expect(page.getByRole("heading", { name: "Hardware fit" })).toHaveCount(0);
    await expect(page.locator("html")).toHaveAttribute("data-theme", scheme);
    await shot(page, `dashboard-first-run-${scheme}`);

    await pick.getByRole("button").click();
    await expect.poll(() => asked).toEqual([RANKED.id]);
    await expect(page.locator(".workspace-header h2")).toHaveText("Chat Models");
  });
}

test("SHELL-16: with neither a ranked pick nor a best fit Start here offers only the Models pages", async ({ page }) => {
  await freshInstall(page, false);
  await openApp(page);
  await openTop(page, "Dashboard");
  await expect(page.locator(".start-here-card")).toBeVisible();
  await expect(page.getByTestId("first-model")).toHaveCount(0);
  await expect(page.locator(".start-here-card .primary-button")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Hardware fit" })).toHaveCount(0);
});

test("SHELL-5: no Save buttons in Settings; Save and restart only for the model cache path", async ({ page }) => {
  await openApp(page);
  await openTop(page, "Settings");
  for (const section of ["General", "Storage", "Providers", "Integrations", "Skills"]) {
    await openSection(page, section);
    await expect(page.locator(".settings-content .panel").first()).toBeVisible();
    await expect(page.locator(".settings-content").getByRole("button", { name: /^Save( settings| path| folder)?$/ })).toHaveCount(0);
  }
  await openSection(page, "Storage");
  // The model cache path needs a restart, so it waits for its button; typing does not save it.
  const cachePath = page.getByLabel("Override path (requires restart)");
  const saveAndRestart = page.locator(".settings-content").getByRole("button", { name: "Save and restart" });
  await expect(saveAndRestart).toBeDisabled();
  await cachePath.fill(path.join(RUN_HOME, "hf-elsewhere"));
  await expect(saveAndRestart).toBeEnabled();
  await cachePath.fill("");
  // The data folder shows its Save and restart only once a folder is picked.
  await expect(page.getByTestId("data-directory-pending")).toHaveCount(0);
});

for (const scheme of ["dark", "light"] as const) test(`SHELL-5 (${scheme}): providers save on leaving a field and on Add and Remove, each with a Saved note`, async ({ page }) => {
  await themed(page, scheme);
  await openApp(page);
  await openTop(page, "Settings");
  await openSection(page, "Providers");

  await page.getByRole("button", { name: "+ Add provider" }).click();
  const card = page.locator(".remote-provider-card").first();
  await expect(card.getByTestId("provider-note")).toHaveText("Saved");
  await expect.poll(async () => (await settings(page)).remoteProviders.length).toBe(1);

  const label = card.getByLabel("Label");
  await label.fill("Shell decisions provider");
  // Typing alone saves nothing ...
  expect((await settings(page)).remoteProviders[0].label).toBe("New provider");
  // ... leaving the field does.
  await label.press("Tab");
  await expect.poll(async () => (await settings(page)).remoteProviders[0].label).toBe("Shell decisions provider");
  await expect(card.getByTestId("provider-note")).toHaveText("Saved");
  await shot(page, `settings-providers-saved-${scheme}`);

  await card.getByRole("button", { name: "Remove" }).click();
  await expect(page.getByTestId("providers-note")).toHaveText("Saved");
  await expect.poll(async () => (await settings(page)).remoteProviders).toEqual([]);
});

for (const scheme of ["dark", "light"] as const) test(`SHELL-5 (${scheme}): model folders, the shared folder and the clock save at once`, async ({ page }) => {
  await themed(page, scheme);
  await openApp(page);
  await openTop(page, "Settings");
  await openSection(page, "Storage");

  const folder = path.join(RUN_HOME, "shell-decisions-models");
  await page.getByLabel("Label (e.g. Shared models)").fill("Shell decisions");
  await page.getByLabel("Folder path").fill(folder);
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await expect(page.getByTestId("model-directories-note")).toHaveText("Saved");
  const saved = async () => ((await settings(page)).modelDirectories as { path: string; enabled: boolean }[]).find((d) => d.path === folder);
  await expect.poll(async () => (await saved())?.enabled).toBe(true);

  const row = page.locator(".directory-row", { hasText: "Shell decisions" });
  await row.getByRole("button", { name: "Disable" }).click();
  await expect.poll(async () => (await saved())?.enabled).toBe(false);
  await expect(row.getByRole("button", { name: "Enable" })).toBeVisible();
  await row.getByRole("button", { name: "Remove" }).click();
  await expect.poll(saved).toBeUndefined();

  const shared = page.getByLabel("Shared models folder");
  await shared.fill(path.join(RUN_HOME, `shell-decisions-shared-${scheme}`));
  await shared.press("Enter");
  await expect(page.getByTestId("shared-dir-note")).toHaveText("Saved");
  await shot(page, `settings-storage-saved-${scheme}`);

  await openSection(page, "General");
  const clock = page.getByRole("radiogroup", { name: "Clock format" });
  await clock.getByRole("radio", { name: "24-hour" }).click();
  await expect(page.getByTestId("clock-note")).toHaveText("Saved");
  await expect.poll(async () => (await settings(page)).clockFormat).toBe("24h");
  await clock.getByRole("radio", { name: "System" }).click();
  await expect.poll(async () => (await settings(page)).clockFormat).toBe("system");
});
