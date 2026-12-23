import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { answerAppConfirm, goTo, openApp, openMenuIfCompact, openTab, showExperimentalTabs } from "./helpers";
import { WAN_SMALL, mockVideoStudio } from "./videoMocks";

// After an install of the GPU runtime and the restart that follows it, a clip goes out. The restarted backend no longer
// knows the install, but the page may have read it as finished and kept that. The install and the restart are stand-ins.

test.setTimeout(120_000);

const IDLE = {
  id: "", phase: "idle", message: "", packageCurrent: null as string | null, packageIndex: 0, packageTotal: 20, percent: 0, targetDir: null as string | null,
  indexUrlUsed: null, pythonVersion: null, noWheelForPython: false, cudaVerified: null, requiresRestart: false, error: null as string | null,
  startedAt: 0, finishedAt: 0, attempts: [] as unknown[], done: false,
};
const FOLDER = "/home/someone/.chaosengine/extras/site-packages";

/** `ready`: the engine runs already, before the install. */
async function mockInstall(page: Page, ready: boolean) {
  await mockVideoStudio(page, { host: "pc", installed: [WAN_SMALL], clips: 0 });
  const runtime = { job: { ...IDLE }, ready, restarts: 0, clips: 0 };
  await page.route("**/api/video/runtime", (route) => route.fulfill({ json: { runtime: {
    activeEngine: runtime.ready ? "diffusers" : "placeholder", realGenerationAvailable: runtime.ready, device: null, expectedDevice: "cuda",
    deviceMemoryGb: 24, missingDependencies: runtime.ready ? [] : ["torch"], loadedModelRepo: null, message: "",
  } } }));
  await page.route("**/api/setup/gpu-bundle-info", (route) => route.fulfill({ json: {
    targetDir: FOLDER, approxDownloadBytes: 2_500_000_000, requiredFreeBytes: 6_000_000_000, freeBytes: 90_000_000_000, packages: [],
  } }));
  await page.route("**/api/setup/install-gpu-bundle", (route) => {
    runtime.job = { ...IDLE, id: "gpu-1", phase: "downloading", message: "Installing diffusers", packageCurrent: "diffusers", packageIndex: 3, percent: 15, targetDir: FOLDER, startedAt: 1 };
    return route.fulfill({ json: runtime.job });
  });
  await page.route("**/api/setup/install-gpu-bundle/status", (route) => route.fulfill({ json: runtime.job }));
  await page.route("**/api/server/shutdown", (route) => {
    runtime.restarts += 1;
    runtime.job = { ...IDLE };
    runtime.ready = true;
    return route.fulfill({ json: { status: "shutting_down" } });
  });
  await page.route("**/api/video/generate", (route) => {
    runtime.clips += 1;
    return route.fulfill({ status: 500, json: { detail: "A stand-in makes no clip." } });
  });
  await showExperimentalTabs(page);
  return runtime;
}

const finish = (job: typeof IDLE) => ({ ...job, phase: "done", message: "GPU support installed.", percent: 100, requiresRestart: true, done: true, finishedAt: 2 });

/** Fills the prompt and waits for the button: by then the page has read the engine and the install. */
async function readyForAClip(page: Page) {
  await page.locator(".video-studio textarea").first().fill("a red kite");
  const generate = page.getByRole("button", { name: "Generate video" });
  await expect(generate).toBeEnabled({ timeout: 40_000 });
  return generate;
}

async function openDiagnostics(page: Page) {
  await openMenuIfCompact(page);
  await page.locator("aside.sidebar nav .nav-button").last().click();
  await page.locator(".settings-subtab-bar [role=tab]", { hasText: "Diagnostics" }).click();
}

test("Install GPU runtime again, the window loaded again, a restart: the clip goes out", async ({ page }) => {
  const runtime = await mockInstall(page, true);
  await openApp(page);
  await openDiagnostics(page);
  await page.getByRole("button", { name: "Install GPU runtime again" }).click();
  await answerAppConfirm(page, true);
  await expect(page.getByRole("button", { name: "Installing GPU runtime..." })).toBeDisabled();
  runtime.job = finish(runtime.job);
  const installed = page.getByText("GPU runtime installed. Click Restart backend to use it.");
  await expect(installed).toBeVisible();
  await goTo(page, "Video", "Studio");
  await readyForAClip(page);
  await openDiagnostics(page);
  await expect(installed).toBeVisible();
  await page.getByRole("button", { name: "Restart backend" }).click();
  await expect.poll(() => runtime.restarts).toBe(1);
  await expect(page.getByRole("button", { name: "Restart backend" })).toBeEnabled({ timeout: 40_000 });
  await openTab(page, "Video", "Studio");
  await (await readyForAClip(page)).click();
  await expect.poll(() => runtime.clips).toBe(1);
});

test("the first install from Video Studio restarts the backend by itself: the clip goes out", async ({ page }) => {
  const runtime = await mockInstall(page, false);
  await goTo(page, "Video", "Studio");
  await page.getByRole("button", { name: "Install GPU runtime", exact: true }).click();
  await expect.poll(() => runtime.job.phase).toBe("downloading");
  runtime.job = finish(runtime.job);
  await expect.poll(() => runtime.restarts, { timeout: 30_000 }).toBe(1);
  await (await readyForAClip(page)).click();
  await expect.poll(() => runtime.clips).toBe(1);
});
