import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { answerAppConfirm, openApp, openMenuIfCompact } from "./helpers";

// Settings > Diagnostics installs the GPU runtime again when it runs but lacks a package or has a broken one: the
// Studios offer the install only while the engine cannot run at all. The install is a stand-in: nothing is downloaded.

const FOLDER = "/home/someone/.chaosengine/extras/site-packages";
const IDLE = {
  id: "", phase: "idle", message: "", packageCurrent: null as string | null, packageIndex: 0, packageTotal: 20, percent: 0, targetDir: null as string | null,
  indexUrlUsed: null, pythonVersion: null, noWheelForPython: false, cudaVerified: null, requiresRestart: false, error: null as string | null,
  startedAt: 0, finishedAt: 0, attempts: [] as unknown[], done: false,
};

async function openDiagnostics(page: Page, targetDir: string | null) {
  const runtime = { job: { ...IDLE }, starts: 0, restarts: 0 };
  await page.route("**/api/setup/gpu-bundle-info", (route) => route.fulfill({ json: {
    targetDir, approxDownloadBytes: 2_500_000_000, requiredFreeBytes: 6_000_000_000, freeBytes: 90_000_000_000, packages: [],
  } }));
  await page.route("**/api/setup/install-gpu-bundle", (route) => {
    runtime.starts += 1;
    runtime.job = { ...IDLE, id: "gpu-1", phase: "downloading", message: "Installing diffusers", packageCurrent: "diffusers", packageIndex: 3, percent: 15, targetDir, startedAt: 1 };
    return route.fulfill({ json: runtime.job });
  });
  await page.route("**/api/setup/install-gpu-bundle/status", (route) => route.fulfill({ json: runtime.job }));
  await page.route("**/api/server/shutdown", (route) => {
    runtime.restarts += 1;
    runtime.job = { ...IDLE }; // the new backend knows of no install
    return route.fulfill({ json: { status: "shutting_down" } });
  });
  await openApp(page);
  await openMenuIfCompact(page);
  await page.locator("aside.sidebar nav .nav-button").last().click();
  await page.locator(".settings-subtab-bar [role=tab]", { hasText: "Diagnostics" }).click();
  await expect(page.getByRole("button", { name: "Restart backend" })).toBeEnabled();
  return runtime;
}

const again = (page: Page) => page.getByRole("button", { name: "Install GPU runtime again" });

test("Install GPU runtime again asks first, shows its progress and says what to do when it is done", async ({ page }) => {
  const runtime = await openDiagnostics(page, FOLDER);
  await again(page).click();
  const question = await answerAppConfirm(page, false);
  expect(question).toContain("about 2.5 GB");
  expect(question).toContain(FOLDER);
  expect(runtime.starts).toBe(0);

  await again(page).click();
  await answerAppConfirm(page, true);
  await expect(page.getByRole("button", { name: "Installing GPU runtime..." })).toBeDisabled();
  await expect(page.locator(".install-log-panel")).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("running.png") });
  expect(runtime.starts).toBe(1);

  runtime.job = { ...runtime.job, phase: "done", percent: 100, requiresRestart: true, done: true, finishedAt: 2,
    attempts: [{ phase: "install", package: "torch", ok: false, output: "first address" }, { phase: "install", package: "torch", ok: true, output: "second address" }] };
  const installed = page.getByText("GPU runtime installed. Click Restart backend to use it.");
  await expect(installed).toBeVisible();
  await expect(again(page)).toBeEnabled();
  await page.screenshot({ path: test.info().outputPath("done.png") });

  await page.getByRole("button", { name: "Restart backend" }).click();
  await expect.poll(() => runtime.restarts).toBe(1);
  await expect(installed).toHaveCount(0);
  await expect(again(page)).toBeEnabled({ timeout: 30_000 });
  await expect(installed).toHaveCount(0);
});

test("an install that failed names the reason and can be started again", async ({ page }) => {
  const runtime = await openDiagnostics(page, FOLDER);
  await again(page).click();
  await answerAppConfirm(page, true);
  await expect(page.getByRole("button", { name: "Installing GPU runtime..." })).toBeDisabled();
  runtime.job = { ...runtime.job, phase: "error", error: "No space left on device", message: "No space left on device", done: true, finishedAt: 2 };
  await expect(page.getByRole("alert").filter({ hasText: "No space left on device" })).toBeVisible();
  await expect(page.locator(".install-log-panel")).toContainText("No space left on device");
  await page.screenshot({ path: test.info().outputPath("failed.png") });
  await expect(again(page)).toBeEnabled();
});

test("an install that ended without one of its packages says which, and not that all is well", async ({ page }) => {
  const runtime = await openDiagnostics(page, FOLDER);
  await again(page).click();
  await answerAppConfirm(page, true);
  await expect(page.getByRole("button", { name: "Installing GPU runtime..." })).toBeDisabled();
  runtime.job = {
    ...runtime.job, phase: "done", message: "1 optional package(s) failed: bitsandbytes.", requiresRestart: true, done: true, finishedAt: 2,
    attempts: [
      { phase: "install", package: "torch", ok: false, output: "first address" }, { phase: "install", package: "torch", ok: true, output: "second address" },
      { phase: "install", package: "bitsandbytes", ok: false, output: "no wheel" },
    ],
  };
  await expect(page.getByRole("status").filter({ hasText: "failed: bitsandbytes" })).toBeVisible();
  await expect(page.getByText("GPU runtime installed.")).toHaveCount(0);
});

test("where the app has no folder for the GPU runtime, the button is not there", async ({ page }) => {
  await openDiagnostics(page, null);
  await expect(page.getByRole("button", { name: "Copy diagnostics" })).toBeEnabled({ timeout: 60_000 }); // the snapshot is in
  await expect(again(page)).toHaveCount(0);
});
