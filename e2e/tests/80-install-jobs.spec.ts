import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { SHOTS_DIR, goTo, openApp, openTab, showExperimentalTabs } from "./helpers";
import { LTX_MAC, mockVideoStudio } from "./videoMocks";

// FE-4: one status request that failed during an engine install stopped its progress and turned the Install button
// back on while the install went on, and a page opened again did not show an install that was running. The install is
// a stand-in: nothing is downloaded.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

const IDLE = {
  id: "", phase: "idle", message: "", packageCurrent: null, packageIndex: 0, packageTotal: 5, percent: 0,
  targetDir: null, error: null, startedAt: 0, finishedAt: 0, attempts: [], done: false,
};

/** The LTX-2.3 engine install as the backend tells it. `answers = false` drops every status request. */
async function mockInstall(page: Page) {
  const install = { job: { ...IDLE } as Record<string, unknown>, answers: true, asked: 0 };
  await page.route("**/api/setup/install-ltx2", (route: Route) => {
    install.job = {
      ...IDLE, id: "ltx2-1", phase: "installing", packageCurrent: "Install packages", percent: 20,
      attempts: [{ phase: "creating-venv", package: "Create environment", ok: true, output: "Created" }],
    };
    return route.fulfill({ json: install.job });
  });
  await page.route("**/api/setup/install-ltx2/status", (route: Route) => {
    install.asked += 1;
    return install.answers ? route.fulfill({ json: install.job }) : route.abort("connectionrefused");
  });
  return install;
}

test("an engine install goes on through a failed status request, a change of page and a lost backend", async ({ page }) => {
  await mockVideoStudio(page, { host: "mac", installed: [LTX_MAC], clips: 0, ltx2Installed: false });
  const install = await mockInstall(page);
  await showExperimentalTabs(page);
  await goTo(page, "Video", "Studio");
  await page.getByRole("button", { name: "Install LTX-2.3 engine" }).click();
  const running = page.getByRole("button", { name: "Installing…" });
  await expect(running).toBeDisabled();

  // One request fails: the button stays off and the progress goes on.
  install.answers = false;
  const before = install.asked;
  await expect.poll(() => install.asked).toBeGreaterThan(before);
  install.answers = true;
  install.job = { ...install.job, phase: "verifying", percent: 80 };
  await expect(page.locator(".install-log-panel summary")).toContainText("Verifying install");
  await expect(running).toBeDisabled();

  // Leave the page and come back: nothing is asked meanwhile, and the install shows again.
  await openTab(page, "Video", "Gallery");
  await expect(running).toHaveCount(0);
  await page.waitForTimeout(300); // a request already on its way may still land
  const left = install.asked;
  await page.waitForTimeout(3500);
  expect(install.asked).toBe(left);
  await openTab(page, "Video", "Studio");
  await expect(running).toBeDisabled();
  await expect(page.getByRole("button", { name: "Install LTX-2.3 engine" })).toHaveCount(0);

  // Five in a row without an answer: the reason shows and the button comes back.
  install.answers = false;
  const reason = page.locator(".error-text", { hasText: "The backend did not answer." });
  await expect(reason).toBeVisible({ timeout: 15_000 });
  await expect(page.getByRole("button", { name: "Retry install" })).toBeEnabled();
  mkdirSync(SHOTS_DIR, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS_DIR, "install-backend-gone.png") });

  // The next press joins the install; a backend that restarted no longer knows it.
  install.answers = true;
  await page.getByRole("button", { name: "Retry install" }).click();
  await expect(running).toBeDisabled();
  await expect(reason).toHaveCount(0);
  install.job = { ...IDLE };
  await expect(page.locator(".error-text", { hasText: "Interrupted (the app restarted)" })).toBeVisible();
  await page.screenshot({ path: path.join(SHOTS_DIR, "install-backend-restarted.png") });
});

test("a finished install is not offered again when the request for what is installed fails", async ({ page }) => {
  await mockVideoStudio(page, { host: "mac", installed: [LTX_MAC], clips: 0, ltx2Installed: false });
  const install = await mockInstall(page);
  let installed = false;
  let drops = 0;
  await page.route("**/api/setup/ltx2-status", (route: Route) => {
    if (installed && drops < 2) {
      drops += 1;
      return route.abort("connectionrefused");
    }
    return route.fulfill({ json: { supported: true, installed, version: null, installedAt: null, pinned: null, venvPath: null, repos: [LTX_MAC] } });
  });
  let starts = 0;
  page.on("request", (request) => {
    if (request.method() === "POST" && request.url().endsWith("/api/setup/install-ltx2")) starts += 1;
  });
  await showExperimentalTabs(page);
  await goTo(page, "Video", "Studio");
  await page.getByRole("button", { name: "Install LTX-2.3 engine" }).click();
  const running = page.getByRole("button", { name: "Installing…" });
  await expect(running).toBeDisabled();

  // Every state the banner's button takes from here on, also for a moment.
  await page.evaluate(() => {
    const seen = new Set<string>();
    (window as unknown as { offered: Set<string> }).offered = seen;
    const look = () => document.querySelectorAll<HTMLButtonElement>(".image-callout button:not(:disabled)").forEach((button) => seen.add(button.textContent ?? ""));
    new MutationObserver(look).observe(document.body, { subtree: true, childList: true, attributes: true, characterData: true });
  });
  installed = true;
  install.job = { ...install.job, phase: "done", done: true, percent: 100, message: "Ready" };
  await expect.poll(() => drops, { timeout: 15_000 }).toBe(2);
  await expect(running).toBeDisabled();
  await expect(running).toHaveCount(0, { timeout: 15_000 });
  await expect(page.getByRole("button", { name: /LTX-2.3 engine|Retry install/ })).toHaveCount(0);
  const offered = await page.evaluate(() => [...(window as unknown as { offered: Set<string> }).offered]);
  expect(offered.filter((text) => /install/i.test(text))).toEqual([]);
  expect(starts).toBe(1);
});

test("the app asks about no engine install when it starts", async ({ page }) => {
  const asked: string[] = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (/^\/api\/setup\/(install-)?(mflux|ltx2|mtplx|tensorfold|vllm|llama-cuda)(-status|\/status)$/.test(url.pathname)) asked.push(url.pathname);
  });
  await openApp(page);
  await page.waitForTimeout(4000);
  expect(asked).toEqual([]);
});
