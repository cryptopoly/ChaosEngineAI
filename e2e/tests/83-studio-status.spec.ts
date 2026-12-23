import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, showExperimentalTabs } from "./helpers";
import { LTX_PC, WAN_SMALL, mockVideoStudio } from "./videoMocks";

// What Image and Video Studio say of their engine: nothing is offered to install before the status is read or when it
// cannot be read (M14), and an install asks before the restart that would end running work (D). Every status, install
// and restart is a stand-in: nothing is installed and the test's own backend goes on.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

const READY = { activeEngine: "diffusers", realGenerationAvailable: true, message: "ready", device: null, expectedDevice: "cuda", missingDependencies: [], deviceMemoryGb: 24 };
const NO_ENGINE = { ...READY, activeEngine: "placeholder", realGenerationAvailable: false, message: "torch is not installed." };

const INSTALL = "Install GPU runtime";

const STUDIOS = {
  image: {
    runtime: "**/api/images/runtime",
    async open(page: Page) {
      await page.route("**/api/images/catalog", async (route) => {
        const response = await route.fetch();
        const body = await response.json();
        const variant = body.families.flatMap((family: { variants: Record<string, unknown>[] }) => family.variants)
          .find((row: Record<string, unknown>) => row.engine !== "mflux" && row.engine !== "sdcpp" && !row.gated);
        Object.assign(variant, { availableLocally: true, hasLocalData: true, engineMissing: null });
        await route.fulfill({ response, json: body });
      });
      await goTo(page, "Images", "Studio");
    },
  },
  video: {
    runtime: "**/api/video/runtime",
    async open(page: Page) {
      await showExperimentalTabs(page);
      await goTo(page, "Video", "Studio");
    },
  },
} as const;

for (const [kind, studio] of Object.entries(STUDIOS)) {
  test(`${kind}: no install is offered while the engine's status is not read, or cannot be`, async ({ page }) => {
    await mockVideoStudio(page, { host: "pc", installed: [LTX_PC], clips: 1 });
    const held: Route[] = [];
    let answer: ((route: Route) => Promise<void>) | null = null;
    await page.route(studio.runtime, (route) => (answer ? answer(route) : void held.push(route)));
    await studio.open(page);
    const main = page.getByRole("main");
    const install = main.getByRole("button", { name: INSTALL });
    await expect.poll(() => held.length).toBeGreaterThan(0);
    await expect(main.locator(".studio-result")).toBeVisible();
    await expect(install).toHaveCount(0);

    answer = (route) => route.fulfill({ status: 500, json: { detail: "The status could not be read." } });
    for (const route of held.splice(0)) await answer(route);
    await expect(main.locator(".image-runtime-actions")).toContainText("The status could not be read.");
    await expect(main.getByRole("button", { name: "Restart backend" })).toBeEnabled();
    await expect(main.getByText("Runtime unavailable").first()).toBeVisible();
    await expect(main.getByText("Video engine not installed")).toHaveCount(0);
    await expect(install).toHaveCount(0);

    // Known to be missing: now it is offered.
    answer = (route) => route.fulfill({ json: { runtime: NO_ENGINE } });
    await studio.open(page);
    await expect(install).toBeEnabled({ timeout: 60_000 });
  });

  test(`${kind}: an installed GPU runtime asks before the restart over running work, and stays offered after a no`, async ({ page }) => {
    await mockVideoStudio(page, { host: "pc", installed: [LTX_PC], clips: 1 });
    await page.route(studio.runtime, (route) => route.fulfill({ json: { runtime: NO_ENGINE } }));
    const job = {
      id: "job", phase: "done", message: "GPU runtime installed.", packageCurrent: null, packageIndex: 1, packageTotal: 1, percent: 100, targetDir: "/extras",
      indexUrlUsed: null, pythonVersion: "3.11", noWheelForPython: false, cudaVerified: true, requiresRestart: true, error: null, startedAt: 1, finishedAt: 2,
      attempts: [], done: true,
    };
    let started = false;
    await page.route("**/api/setup/install-gpu-bundle", (route) => {
      started = true;
      return route.fulfill({ json: job });
    });
    await page.route("**/api/setup/install-gpu-bundle/status", (route) =>
      route.fulfill({ json: started ? job : { ...job, phase: "idle", done: false, requiresRestart: false } }));
    await page.route("**/api/running-work", (route) =>
      route.fulfill({ json: { replies: 0, jobs: [{ kind: "image", label: "FLUX picture", step: 3, totalSteps: 8 }], waiting: 0, downloads: [], installs: [], unchecked: [] } }));
    let restarts = 0;
    await page.route("**/api/server/shutdown", (route) => {
      restarts += 1;
      return route.fulfill({ json: { status: "shutting_down" } });
    });
    await studio.open(page);
    const question = page.getByRole("alertdialog");

    await page.getByRole("main").getByRole("button", { name: INSTALL }).click({ timeout: 60_000 });
    await expect(question).toContainText("Image: FLUX picture, step 3 of 8");
    await question.getByRole("button", { name: "Cancel" }).click();
    await expect(question).toHaveCount(0);
    expect(restarts).toBe(0);

    await page.getByRole("main").getByRole("button", { name: "Restart backend to activate" }).click();
    await expect(question).toContainText("Image: FLUX picture, step 3 of 8");
    expect(restarts).toBe(0);
    await question.getByRole("button", { name: "Restart", exact: true }).click();
    await expect.poll(() => restarts).toBe(1);
    await expect(question).toHaveCount(0);
  });
}

test("a downloaded model larger than all the memory is offered no engine on either Models page (E)", async ({ page }) => {
  const job = { phase: "idle", running: false, cancelling: false, bytesDone: 0, bytesTotal: 0, errorCode: null, error: null, startedAt: 0, finishedAt: 0 };
  await page.route("**/api/setup/sdcpp**", (route) => route.fulfill({ json: {
    source: null, path: null, installed: false, removable: false, unusedBuild: false, installedBuild: null, pinnedBuild: 1278, updateAvailable: false, ownBuildOutdated: null,
    brokenOwnBuild: null, canInstall: true, reasonCode: null, reason: null, kind: "metal", downloadBytes: 48_775_825, diskBytes: 243_879_125, buildScript: "", job,
  } }));
  let overTotal = false;
  for (const address of ["**/api/images/catalog", "**/api/video/catalog"]) {
    await page.route(address, async (route) => {
      const response = await route.fetch();
      const body = await response.json();
      const [family] = body.families;
      const row = {
        ...family.variants[0], id: "test/large", repo: "test/large", name: "A large model", availableLocally: true, hasLocalData: true, localStatusReason: null, engine: "sdcpp",
        engineMissing: { engine: "sdcpp", name: "stable-diffusion.cpp", installable: true, reasonCode: null, downloadGb: 0.05, diskGb: 0.24, message: "" },
        fit: { status: "wont-fit", needGb: 90, usableGb: 48, headroomPct: -88, reason: "", basis: "estimated", overTotal },
        licence: null, territoryGate: null, gated: false,
      };
      await route.fulfill({ response, json: { ...body, families: [{ ...family, variants: [row] }], latest: [] } });
    });
  }
  await showExperimentalTabs(page);
  for (const large of [false, true]) {
    overTotal = large;
    for (const group of ["Images", "Video"]) {
      await goTo(page, group, "Models");
      const row = page.locator('[data-model-id="test/large"]');
      await row.locator("[aria-expanded]").first().click();
      await expect(row).toContainText("test/large");
      // The engine's note comes with the button, which waits for the engine's own status: its absence is the proof.
      if (large) await expect(row).not.toContainText("stable-diffusion.cpp");
      await expect(row.getByRole("button", { name: "Install (48.8 MB)" })).toHaveCount(large ? 0 : 1);
      await expect(row.locator("[data-engine-missing]")).toHaveCount(large ? 0 : 1);
    }
  }
});

test("the tick boxes of both Expert groups sit beside their labels (M15)", async ({ page }) => {
  await mockVideoStudio(page, { host: "pc", installed: [WAN_SMALL], clips: 1 });
  await page.route(STUDIOS.image.runtime, (route) => route.fulfill({ json: { runtime: READY } }));
  for (const studio of [STUDIOS.image, STUDIOS.video]) {
    await studio.open(page);
    await page.locator("#disclosure-expert > summary").click();
    const rows = page.locator("label.checkbox-row");
    await expect(rows.first()).toBeVisible();
    const off = await rows.evaluateAll((labels) => labels.filter((label) => {
      const box = label.querySelector("input")!.getBoundingClientRect();
      const text = label.querySelector("span")!.getBoundingClientRect();
      return box.right > text.left || box.bottom < text.top || box.top > text.bottom;
    }).map((label) => label.textContent));
    expect(off).toEqual([]);
  }
});
