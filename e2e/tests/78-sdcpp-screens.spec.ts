import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Locator, Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, goToProjects, openApp, openNewProjectDialog, openProject, openProjectTab, openTab, seedProject, SHOTS_DIR, showExperimentalTabs } from "./helpers";
import { mockChat } from "./chatMocks";
import { mockVideoStudio } from "./videoMocks";

// Install for stable-diffusion.cpp where a model needs it (D0297): Image and Video Studio, both Models pages, the
// upscaler and a film's models. Each names the download and the free space before the click; one install is followed
// on all of them; and the screens go on without a restart. The backend's answers are scripted: nothing is downloaded.

const SHOTS = process.env.SDCPP_SHOTS ?? path.join(SHOTS_DIR, "sdcpp-screens");
const SIZE = 48_775_825;
const SPACE = 243_879_125;
const OFFER = "Downloads 48.8 MB and needs 244 MB of free disk space.";
const REASON = "The ready-made build needs macOS 26 or newer.";
const PIXEL = "data:image/svg+xml;utf8," + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="#7a5c8c"/></svg>');

type Row = Record<string, unknown>;
type Theme = "dark" | "light";
const cors = { "access-control-allow-origin": "*" };
const FITS = { status: "fits", needGb: 9, usableGb: 48, headroomPct: 80, reason: "About 9 GB while it runs", basis: "measured" };
const idle = { phase: "idle", running: false, cancelling: false, bytesDone: 0, bytesTotal: 0, errorCode: null, error: null, startedAt: 0, finishedAt: 0 };

/** The one state every mocked answer follows: the program is there, or why it is not. */
function world(buildFor: boolean) {
  const none = {
    source: null, path: null, installed: false, removable: false, unusedBuild: false, installedBuild: null, pinnedBuild: 1278, updateAvailable: false,
    ownBuildOutdated: null, brokenOwnBuild: null, canInstall: buildFor, reasonCode: buildFor ? null : "macTooOld", reason: buildFor ? null : "It needs macOS 26.",
    kind: buildFor ? "metal" : null, downloadBytes: buildFor ? SIZE : null, diskBytes: buildFor ? SPACE : null, buildScript: "scripts/build-sdcpp.sh", job: idle,
  };
  const states = {
    none,
    downloading: { ...none, job: { ...idle, phase: "downloading", running: true, bytesDone: 12_000_000, bytesTotal: SIZE } },
    installed: { ...none, source: "installed", path: "/x/sd-cli", installed: true, removable: true, installedBuild: 1278, job: { ...idle, phase: "done" } },
  };
  return {
    states,
    now: states.none as typeof states.none | typeof states.installed,
    asked: [] as string[],
    /** An AMD or Intel card on Linux: it runs on Vulkan, and nothing reports the card's own memory. */
    amd: false,
    /** The lists and the ready check still miss the engine after the install. */
    lists: "now" as "now" | "still",
    /** The recommended picture model and the clip model run without this engine. */
    otherRecommended: false,
    gap() {
      return this.now.installed && this.lists !== "still" ? null : {
        engine: "sdcpp", name: "stable-diffusion.cpp", installable: buildFor, reasonCode: none.reasonCode,
        downloadGb: buildFor ? SIZE / 1e9 : null, diskGb: buildFor ? SPACE / 1e9 : null, message: "",
      };
    },
  };
}
type World = ReturnType<typeof world>;

function rows(template: Row, w: World, kind: "image" | "video"): Row[] {
  const gap = w.gap();
  const make = (id: string, name: string, onDisk: boolean, extra: Row): Row => {
    const row: Row = {
      ...template, id, repo: id, name, availableLocally: onDisk, hasLocalData: onDisk, localStatusReason: null, gated: false, territoryGate: null, engine: "sdcpp",
      engineDevice: w.amd ? "vulkan" : "mps", engineMissing: gap, fit: FITS, advice: [], slowOn: [], licence: null, sizeGb: 8, coreWeightsGb: 8, onDiskGb: 8, repoSizeGb: 8,
      runtimeFootprintGb: 9, runtimeFootprintMpsGb: 9, runtimeFootprintCudaGb: 9, runtimeFootprintCpuGb: 9, ...extra,
    };
    if (extra.jobs && !(gap && !gap.installable)) {
      row.advice = (extra.jobs as string[]).map((job) => ({
        job, pick: "best", id, name, reason: "The best open model for this.", thin: false, tight: false, installed: onDisk, sizeGb: 8, gated: false, seconds: 30, licence: null, engineMissing: gap,
      }));
    }
    return row;
  };
  if (kind === "image") {
    const takes = { pictureInput: { use: "look", count: 4, endFrame: false, soundGuide: false }, maxReferenceImages: 4, maxSide: 4096, maxPixels: null, defaultSteps: null, recommendedSettings: null };
    const jobs = ["pictures", "pictures-look"];
    if (w.otherRecommended) {
      const plain = make("sd/plain", "Plain", true, { ...takes, jobs });
      const advice = (plain.advice as Row[]).map((pick) => ({ ...pick, engineMissing: null }));
      return [make("sd/klein", "Klein GGUF", true, takes), { ...plain, engine: "diffusers", engineMissing: null, advice }];
    }
    return [make("sd/klein", "Klein GGUF", true, { ...takes, jobs }), make("sd/qwen", "Qwen GGUF", false, takes)];
  }
  const starts = { pictureInput: { use: "start", count: 1, endFrame: false, soundGuide: false }, acceptsImageInput: true };
  const clips = make("sd/clips", "Clips GGUF", true, { ...starts, jobs: ["clip-from-picture", "clip-from-words"] });
  if (!w.otherRecommended) return [clips];
  return [{ ...clips, engine: null, engineMissing: null, advice: (clips.advice as Row[]).map((pick) => ({ ...pick, engineMissing: null })) }];
}

async function mockScreens(page: Page, w: World, theme: Theme): Promise<void> {
  await page.addInitScript((value) => window.localStorage.setItem("chaosengine.theme.v1", value), theme);
  await showExperimentalTabs(page);
  await mockVideoStudio(page, { host: "mac", installed: [], clips: 0 });
  await page.route("**/api/workspace", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.settings = { ...body.settings, theme };
    body.system = { ...body.system, platform: w.amd ? "Linux" : "Darwin", arch: w.amd ? "x86_64" : "arm64", gpuVramTotalGb: null, totalMemoryGb: 64 };
    await route.fulfill({ response, json: body });
  });
  for (const [kind, address, id] of [["image", "**/api/images/catalog", "sd/klein"], ["video", "**/api/video/catalog", "sd/clips"]] as const) {
    await page.route(address, async (route: Route) => {
      const response = await route.fetch();
      const body = await response.json();
      const all = body.families.flatMap((family: { variants: Row[] }) => family.variants) as Row[];
      const template = all.find((row) => (kind === "image" ? !row.engine && !row.gated : row.id === "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"))!;
      body.families = [{ ...body.families[0], id: "sd", name: "GGUF models", variants: rows(template, w, kind), defaultVariantId: id }];
      if (kind === "image") body.latest = [];
      await route.fulfill({ response, json: body });
    });
  }
  const ready = {
    realGenerationAvailable: true, message: "ready", device: null, expectedDevice: w.amd ? "cpu" : "mps", missingDependencies: [], deviceMemoryGb: w.amd ? null : 48,
  };
  if (w.amd) await page.route("**/api/video/runtime", (route) => route.fulfill({ json: { runtime: { activeEngine: "diffusers", ...ready } } }));
  await page.route("**/api/images/runtime", (route) => route.fulfill({ json: { runtime: { activeEngine: "diffusers", ...ready } } }));
  await page.route("**/api/images/outputs", (route) => route.fulfill({ json: { outputs: [{
    artifactId: "one", modelId: "sd/klein", modelName: "Klein GGUF", prompt: "A lighthouse at dusk", width: 1024, height: 1024, steps: 8, guidance: 1, seed: 7,
    createdAt: new Date(Date.UTC(2026, 11, 1)).toISOString(), durationSeconds: 6, previewUrl: PIXEL, imagePath: "/pictures/one.png",
  }] } }));
  await page.route("**/api/images/upscale", (route) => route.fulfill({ json: {
    model: { id: "k/sr", name: "Kandinsky ImageSR 2.0", provider: "Kandinsky Lab", repo: "k/sr", link: "https://huggingface.co/k/sr", licence: null, scales: [2, 4], sizeGb: 5 },
    installed: true, engineAvailable: w.now.installed, engineReason: null, engineMissing: w.gap(), maxOutputPixels: 67_108_864, maxOutputSide: 8192,
  }, headers: cors }));
  await page.route("**/api/setup/sdcpp**", async (route) => {
    if (route.request().method() === "OPTIONS") return route.continue();
    if (route.request().method() === "POST") {
      w.asked.push(new URL(route.request().url()).pathname);
      w.now = w.states.downloading;
    }
    await route.fulfill({ json: w.now, headers: cors });
  });
}

const install = (inside: Page | Locator) => inside.getByRole("button", { name: "Install (48.8 MB)" });

/** The button that had the keyboard is gone: the heading above it has it, or the card where that has only a label. */
const headed = (inside: Page | Locator, name: string, role: "heading" | "region" = "heading") =>
  expect(inside.getByRole(role, { name, exact: true }), `the keyboard is on "${name}"`).toBeFocused();

/** The screen offers the install, or gives the reason; nothing sticks out to the right; and a picture of it. */
async function expectNotice(page: Page, inside: Page | Locator, offers: boolean, name: string): Promise<void> {
  await expectOffer(page, inside.locator(".engine-missing").first(), offers, name);
}
async function expectOffer(page: Page, notice: Locator, offers: boolean, name: string): Promise<void> {
  await expect(notice, name).toBeVisible({ timeout: 20_000 });
  if (offers) {
    await expect(notice, name).toContainText(OFFER);
    await expect(install(notice), name).toBeVisible();
    // A screen reader is not told the whole box again with every figure of the download.
    await expect(install(notice).locator('xpath=ancestor::*[@role="alert" or @role="status" or @aria-live]'), name).toHaveCount(0);
  } else {
    await expect(notice, name).toContainText(REASON);
    await expect(install(notice), name).toHaveCount(0);
  }
  await notice.scrollIntoViewIfNeeded();
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), name).toBeLessThanOrEqual(0);
  const box = (await notice.boundingBox())!;
  expect(box.x + box.width, name).toBeLessThanOrEqual(page.viewportSize()!.width);
  mkdirSync(SHOTS, { recursive: true });
  await page.mouse.move(0, 0);
  await page.screenshot({ path: path.join(SHOTS, `${name}.png`), animations: "disabled" });
}

async function openDetails(page: Page, id: string): Promise<Locator> {
  const row = page.locator(`[data-model-id="${id}"]`);
  await expect(row).toBeVisible({ timeout: 20_000 });
  const toggle = row.locator("[aria-expanded]").first();
  if ((await toggle.getAttribute("aria-expanded")) !== "true") await toggle.click();
  return row;
}

/** Every screen in turn, from the page that is open. */
async function eachScreen(page: Page, offers: boolean, tag: string): Promise<void> {
  await openTab(page, "Images", "Models");
  await expectOffer(page, await openDetails(page, "sd/klein"), offers, `image-models-${tag}`);
  await openTab(page, "Video", "Studio");
  await expectNotice(page, page.locator(".video-studio"), offers, `video-studio-${tag}`);
  if (!offers) await expect(page.locator(".video-studio .callout").getByText(REASON)).toHaveCount(1); // beside "No clip model here fits"
  await openTab(page, "Video", "Models");
  await expectOffer(page, await openDetails(page, "sd/clips"), offers, `video-models-${tag}`);
  await openTab(page, "Images", "Studio");
  await expectNotice(page, page.locator(".image-studio__model"), offers, `image-studio-${tag}`);
  if (!offers) await expect(page.locator(".image-studio__model").getByText(REASON)).toHaveCount(1);
  await page.locator(".studio-result").getByRole("button", { name: "Upscale this" }).click();
  const upscaler = page.getByRole("dialog", { name: "Upscale an image" });
  await expectNotice(page, upscaler, offers, `upscaler-${tag}`);
  await upscaler.getByRole("button", { name: "Close" }).click();
}

const SIZES = [{ width: 1400, height: 920 }, { width: 1100, height: 760 }, { width: 375, height: 812 }];
for (const viewport of SIZES) {
  for (const theme of ["dark", "light"] as const) {
    test.describe(`stable-diffusion.cpp at ${viewport.width} px, ${theme}`, () => {
      test.use({ viewport });
      test.setTimeout(180_000);
      const tag = `${viewport.width}-${theme}`;

      test("each screen offers the install, one click counts for all, and they go on without a restart", async ({ page }) => {
        const w = world(true);
        await mockScreens(page, w, theme);
        await openApp(page);
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        await eachScreen(page, true, tag);

        // Image Studio is open. One click there, and the others follow the same install.
        const generate = page.getByRole("button", { name: "Generate image" });
        await page.locator(".studio-shell textarea").first().fill("A lighthouse at dusk");
        await expect(generate).toBeDisabled();
        await install(page.locator(".image-studio__model")).click();
        const progress = page.getByText("Downloading: 12 MB of 48.8 MB").first();
        await expect(progress).toBeVisible();
        await openTab(page, "Video", "Studio");
        await expect(progress).toBeVisible();
        w.now = w.states.installed;
        await expect(page.locator(".video-studio .engine-missing")).toHaveCount(0, { timeout: 20_000 });
        await expect(page.locator(".video-studio")).not.toContainText("engine not installed");
        await openTab(page, "Images", "Studio");
        await expect(page.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });
        await expect(generate).toBeEnabled();
        await page.locator(".studio-result").getByRole("button", { name: "Upscale this" }).click();
        await expect(page.getByRole("dialog", { name: "Upscale an image" }).locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });
        expect(w.asked).toEqual(["/api/setup/sdcpp/install"]);
      });

      test("a film's models offer it too, chosen or on Automatic", async ({ page, request }) => {
        const w = world(true);
        const project = await seedProject(request, { name: `Engine Film ${tag}` });
        await mockScreens(page, w, theme);
        await goToProjects(page);
        const dialog = await openNewProjectDialog(page);
        await dialog.getByText("Models", { exact: true }).click();
        // Pictures and clips wait for the same program: said once, with one button, on Automatic and with a choice.
        const BOTH = "Klein GGUF and Clips GGUF run on the stable-diffusion.cpp engine, which is not installed yet.";
        await expect(dialog).toContainText(BOTH);
        await expectNotice(page, dialog, true, `new-project-automatic-${tag}`);
        await dialog.locator("label", { hasText: "Pictures" }).locator("select").selectOption("sd/klein");
        await expect(dialog).toContainText(BOTH);
        await expect(install(dialog)).toHaveCount(1);
        await expect(dialog.locator(".engine-missing")).toHaveCount(1);
        await page.keyboard.press("Escape");

        await openProject(page, project.name, "Overview");
        const models = page.getByRole("region", { name: "Models" });
        await expect(models).toContainText(BOTH, { timeout: 20_000 });
        await expectNotice(page, models, true, `film-models-${tag}`);
        await expect(install(models)).toHaveCount(1);
        await install(models).click();
        await expect(models.getByText("Downloading: 12 MB of 48.8 MB").first()).toBeVisible();
        w.now = w.states.installed;
        await expect(models.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });
      });

      test("Do the rest for me names the engine it waits for, has its button once, and goes on after the install", async ({ page, request }) => {
        const w = world(true);
        const project = await seedProject(request, { name: `Engine Film rest ${tag}`, shots: 2, prompt: "A lighthouse at dusk" });
        await mockScreens(page, w, theme);
        await mockChat(page, { host: "mac", thread: false });
        await page.route(`**/api/storyboard/projects/${project.id}/lead/ready`, (route) => {
          const line = (id: string, modelId: string, name: string) => ({
            id, model: name, modelId,
            ...(w.gap() ? { level: "stop", code: "engine-missing", waiting: { id: modelId, name, engineMissing: w.gap() } } : { level: "ok", code: "safe" }),
          });
          return route.fulfill({ json: {
            lines: [line("pictures", "sd/klein", "Klein GGUF"), line("clips", "sd/clips", "Clips GGUF"), { id: "music", level: "ok", code: "ok", model: "ACE-Step 1.5" }],
            resolutions: {}, roomGb: 24, lookModels: [], canStart: !w.gap(),
          } });
        });
        // Asked once here, not by every screen: the backend may be slow.
        const asked = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/estimate`, { headers: { Authorization: `Bearer ${TOKEN}` }, data: { what: "both" } });
        expect(asked.ok(), await asked.text()).toBeTruthy();
        const estimate = await asked.json();
        await page.route(`**/api/storyboard/projects/${project.id}/estimate`, (route) => {
          if (route.request().method() === "OPTIONS") return route.continue();
          const seconds = w.gap() ? null : 40;
          return route.fulfill({ json: { ...estimate, seconds, stillSeconds: seconds, clipSeconds: seconds, basis: "estimated" }, headers: cors });
        });
        await openProject(page, project.name, "Overview");
        await page.locator(".project-shell__actions").getByRole("button", { name: /Do the rest for me/ }).click();
        const dialog = page.getByTestId("rest-dialog");
        const problems = dialog.locator(".flow-rest-dialog__problems");
        await expect(problems).toBeVisible({ timeout: 20_000 });
        await page.evaluate((value) => document.documentElement.setAttribute("data-theme", value), theme); // the mocked chat brings its own settings
        await expectOffer(page, problems, true, `do-the-rest-${tag}`);
        await expect(problems).toContainText("Klein GGUF and Clips GGUF run on the stable-diffusion.cpp engine, which is not installed yet.");
        await expect(problems.getByText(/not installed yet/)).toHaveCount(1);
        await expect(dialog).not.toContainText(/No (picture|clip) model is installed/);
        await expect(problems.getByRole("button")).toHaveCount(1);
        const start = dialog.getByRole("button", { name: "Start", exact: true });
        await expect(start).toBeDisabled();
        const pictures = dialog.locator('[data-step="pictures"]');
        await expect(pictures).toContainText("time not known");
        await install(problems).focus();
        await page.keyboard.press("Enter");
        await expect(problems.getByText("Downloading: 12 MB of 48.8 MB")).toBeVisible();
        await expect(problems.getByRole("button", { name: "Cancel" })).toBeFocused();
        await page.screenshot({ path: path.join(SHOTS, `do-the-rest-running-${tag}.png`), animations: "disabled" });
        w.now = w.states.installed;
        await expect(problems).toHaveCount(0, { timeout: 20_000 });
        await expect(start).toBeEnabled();
        await expect(start).toBeFocused(); // the button that had the keyboard is gone
        await expect(pictures).toContainText("about 40 s, estimated"); // the times are worked out again too
      });
    });
  }

  test(`a graphics card whose memory is not known, at ${viewport.width} px: both Studios say so, with no total and no green`, async ({ page }) => {
    test.setTimeout(180_000);
    await page.setViewportSize(viewport);
    const w = Object.assign(world(true), { amd: true });
    w.now = w.states.installed;
    await mockScreens(page, w, "dark");
    await openApp(page);
    for (const [area, shot] of [["Images", "image"], ["Video", "video"]] as const) {
      await openTab(page, area, "Studio");
      const strip = page.locator(".run-estimate");
      await expect(strip).toContainText("The app cannot read how much memory your graphics card has, so this may not fit.", { timeout: 20_000 });
      const memory = strip.locator(".run-estimate__item--memory");
      await expect(memory).toHaveText(/^Peak \d+(\.\d)? GB$/);
      const colours = await memory.evaluate((element) => [getComputedStyle(element).color, getComputedStyle(element.parentElement!).color]);
      expect(colours[0]).toBe(colours[1]);
      await strip.scrollIntoViewIfNeeded();
      await page.screenshot({ path: path.join(SHOTS, `card-memory-${shot}-${viewport.width}.png`), animations: "disabled" });
    }
  });

  test(`Automatic at ${viewport.width} px: a downloaded model that waits is named quietly though another one is recommended`, async ({ page }) => {
    await page.setViewportSize(viewport);
    await mockScreens(page, Object.assign(world(true), { otherRecommended: true }), "dark");
    await goToProjects(page);
    const dialog = await openNewProjectDialog(page);
    await dialog.getByText("Models", { exact: true }).click();
    const line = dialog.locator(".engine-missing", { hasText: "Klein GGUF" });
    await expectOffer(page, line, true, `new-project-quiet-${viewport.width}`);
    await expect(line).toHaveClass("muted-text engine-missing");
    await expect(install(line)).toHaveClass("secondary-button");
    await expect(line).toContainText("Klein GGUF: This model runs on the stable-diffusion.cpp engine, which is not installed yet.");
  });

  test(`with no build for the computer at ${viewport.width} px: the reason on each screen, no button, no recommendation`, async ({ page }) => {
    test.setTimeout(180_000);
    await page.setViewportSize(viewport);
    await mockScreens(page, world(false), "dark");
    await openApp(page);
    await eachScreen(page, false, `no-build-${viewport.width}`);
    await openTab(page, "Images", "Models");
    await expect(page.locator('[data-model-id="sd/qwen"]').getByRole("button", { name: "Download model" })).toBeDisabled();
    await expect(page.locator("main")).not.toContainText("Recommended");
  });
}

test("a second window follows an install that the first one started, and asks for nothing itself", async ({ page }) => {
  const w = world(true);
  await mockScreens(page, w, "dark");
  await openApp(page);
  await openTab(page, "Images", "Studio");
  const notice = page.locator(".image-studio__model .engine-missing");
  await expect(install(notice)).toBeVisible({ timeout: 20_000 });
  const toFront = () => page.evaluate(() => window.dispatchEvent(new Event("focus")));
  w.now = w.states.downloading; // in the first window
  await toFront();
  await expect(notice).toContainText("Downloading: 12 MB of 48.8 MB");
  w.now = w.states.installed;
  await expect(page.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });
  // The same for one that was not looked at until the install had ended, and for a removal.
  w.now = w.states.none;
  await toFront();
  await expect(install(notice)).toBeVisible({ timeout: 20_000 });
  w.now = w.states.installed;
  await toFront();
  await expect(page.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });
  expect(w.asked).toEqual([]);
});

test("between the install and the new lists each screen says that the engine is checked, with no button; then the reason", async ({ page, request }) => {
  test.setTimeout(180_000);
  const w = world(true);
  const project = await seedProject(request, { name: "Engine Film waits", shots: 2, prompt: "A lighthouse at dusk" });
  await mockScreens(page, w, "dark");
  // The lists take as long as the test wants; the status of the install is at once there.
  let answer = () => undefined as void;
  let hold: Promise<void> | null = null;
  const held = async (route: Route) => {
    if (route.request().method() !== "OPTIONS") await hold;
    await route.fallback();
  };
  for (const address of ["**/api/images/catalog", "**/api/video/catalog"]) await page.route(address, held);
  await page.route(`**/api/storyboard/projects/${project.id}/lead/ready`, async (route) => {
    await hold;
    const waiting = (id: string, name: string) => w.gap() ? { level: "stop", code: "engine-missing", waiting: { id, name, engineMissing: w.gap() } } : { level: "ok", code: "safe" };
    await route.fulfill({ json: {
      lines: [
        { id: "pictures", model: "Klein GGUF", modelId: "sd/klein", ...waiting("sd/klein", "Klein GGUF") },
        { id: "clips", model: "Clips GGUF", modelId: "sd/clips", ...waiting("sd/clips", "Clips GGUF") },
        { id: "music", level: "ok", code: "ok", model: "ACE-Step 1.5" },
      ],
      resolutions: {}, roomGb: 24, lookModels: [], canStart: !w.gap(),
    } });
  });
  const CHECKED = "The stable-diffusion.cpp engine is installed. The app is checking it now…";
  const expectChecked = async (place: Locator, shot: string) => {
    await expect(place).toContainText(CHECKED, { timeout: 20_000 });
    await expect(place).not.toContainText(/not installed|Downloads 48/);
    await expect(place.getByRole("button", { name: /Install|Cancel|Update|again/ })).toHaveCount(0);
    await page.screenshot({ path: path.join(SHOTS, `checking-${shot}.png`), animations: "disabled" });
  };
  const installAt = async (place: Locator) => {
    w.now = w.states.none;
    w.lists = "now";
    await page.evaluate(() => window.dispatchEvent(new Event("focus")));
    await expect(install(place).first()).toBeVisible({ timeout: 20_000 });
    await install(place).first().focus();
    await page.keyboard.press("Enter");
    await expect(place.getByText("Downloading: 12 MB of 48.8 MB").first()).toBeVisible();
    hold = new Promise((resolve) => { answer = resolve; });
    w.now = w.states.installed;
  };

  await openApp(page);
  await openTab(page, "Images", "Studio");
  const picker = page.locator(".image-studio__model");
  await installAt(picker);
  await expectChecked(picker, "image-studio");
  await headed(page, "Image Studio");
  answer();
  await expect(picker.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });

  // The lists say the same after the install: the reason, and a way to check again.
  await installAt(picker);
  await expectChecked(picker, "image-studio-again");
  w.lists = "still";
  answer();
  await expect(picker).toContainText("The stable-diffusion.cpp engine is installed, but the app still does not find it for this model. Check again, or restart the app.", { timeout: 20_000 });
  await page.screenshot({ path: path.join(SHOTS, "checked-still-missing.png"), animations: "disabled" });
  w.lists = "now";
  await picker.getByRole("button", { name: "Check again" }).focus();
  await page.keyboard.press("Enter");
  await expect(picker.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });
  await headed(page, "Image Studio");

  // The keyboard is somewhere else by then: it stays there.
  await installAt(picker);
  const prompt = page.locator(".studio-shell textarea").first();
  await prompt.focus();
  answer();
  await expect(picker.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });
  await expect(prompt).toBeFocused();

  hold = null;
  await openTab(page, "Video", "Studio");
  await installAt(page.locator(".video-studio"));
  await expectChecked(page.locator(".video-studio"), "video-studio");
  await headed(page, "Video Studio");
  answer();
  await expect(page.locator(".video-studio .engine-missing")).toHaveCount(0, { timeout: 20_000 });

  hold = null;
  w.now = w.states.none;
  await goToProjects(page);
  const dialog = await openNewProjectDialog(page);
  await dialog.getByText("Models", { exact: true }).click();
  await installAt(dialog.locator(".engine-missing"));
  await expectChecked(dialog.locator(".engine-missing"), "new-project");
  await headed(dialog, "New project");
  answer();
  await expect(dialog.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });
  await page.keyboard.press("Escape");

  hold = null;
  w.now = w.states.none;
  await openProject(page, project.name, "Overview");
  const models = page.getByRole("region", { name: "Models" });
  await installAt(models);
  await expectChecked(models, "film-models");
  await headed(models, "Models");
  answer();
  await expect(models.locator(".engine-missing")).toHaveCount(0, { timeout: 20_000 });

  await page.locator(".project-shell__actions").getByRole("button", { name: /Do the rest for me/ }).click();
  const problems = page.getByTestId("rest-dialog").locator(".flow-rest-dialog__problems");
  hold = null;
  await installAt(problems);
  await expectChecked(problems, "do-the-rest");
  // The button that had the keyboard is gone and Start is not possible yet: the dialog's heading.
  await expect(page.getByTestId("rest-dialog").getByRole("heading", { name: "Do the rest for me" })).toBeFocused();
  w.lists = "still";
  answer();
  await expect(problems).toContainText("but the app still does not find it for this model.", { timeout: 20_000 });
  w.lists = "now";
  await problems.getByRole("button", { name: "Check again" }).click();
  await expect(problems.getByText(/stable-diffusion/)).toHaveCount(0, { timeout: 20_000 });

  // The keyboard stays where the person put it meanwhile.
  await installAt(problems);
  const close = page.getByTestId("rest-dialog").locator(".modal-footer").getByRole("button", { name: "Cancel" });
  await close.focus();
  answer();
  await expect(problems.getByText(/stable-diffusion/)).toHaveCount(0, { timeout: 20_000 });
  await expect(close).toBeFocused();
});

for (const [viewport, theme] of [[SIZES[0], "dark"], [SIZES[2], "light"]] as const) {
  test(`each step of a film at ${viewport.width} px gives the reason and the button once, and follows the install`, async ({ page, request }) => {
    test.setTimeout(180_000);
    await page.setViewportSize(viewport);
    const w = world(true);
    const project = await seedProject(request, { name: `Engine Film steps ${viewport.width}`, shots: 2, takes: 1, prompt: "A lighthouse at dusk" });
    const headers = { Authorization: `Bearer ${TOKEN}` };
    const url = `${API_BASE}/api/storyboard/projects/${project.id}`;
    const { revision } = (await (await request.get(url, { headers })).json()).project;
    const cast = [{ name: "Mara", description: "a young woman" }, { name: "Tom", description: "an old man" }];
    expect((await request.post(`${url}/ops`, { headers, data: { revision, op: "add_characters", args: { characters: cast } } })).ok()).toBeTruthy();
    const estimate = await (await request.post(`${url}/estimate`, { headers, data: { what: "both" } })).json();
    const waits = (id: string, name: string) => ({ id, name, engineMissing: w.gap() });
    await mockScreens(page, w, theme);
    let hold: Promise<void> | null = null;
    await page.route(`**/api/storyboard/projects/${project.id}/estimate`, async (route) => {
      if (route.request().method() === "OPTIONS") return route.continue();
      await hold;
      const gap = w.gap();
      return route.fulfill({ headers: cors, json: {
        ...estimate, fit: null, seconds: null, stillSeconds: gap ? null : 40, clipSeconds: gap ? null : 40, basis: "estimated",
        waiting: gap ? { image: waits("sd/klein", "Klein GGUF"), video: waits("sd/clips", "Clips GGUF") } : {},
        missing: gap ? ["The project's image model, Klein GGUF, cannot run yet.", "The project's video model, Clips GGUF, cannot run yet."]
          .filter((_line, i) => !String(route.request().postDataJSON().what).includes(i ? "still" : "clip")) : [],
      } });
    });
    await page.route(`**/api/storyboard/projects/${project.id}/candidates/estimate**`, async (route) => {
      await hold;
      const gap = w.gap();
      await route.fulfill({ headers: cors, json: {
        count: 4, model: gap ? null : "sd/klein", modelName: gap ? null : "Klein GGUF", width: 1024, height: 1024, references: [], note: null, estimate: null,
        missing: gap ? ["Klein GGUF is downloaded."] : [], waiting: gap ? waits("sd/klein", "Klein GGUF") : null,
      } });
    });
    await openProject(page, project.name);
    const step = page.locator(".project-shell");
    for (const [tab, name] of [["Style", "Klein GGUF"], ["Cast", "Klein GGUF"], ["Pictures", "Klein GGUF"], ["Clips", "Clips GGUF"]] as const) {
      await openProjectTab(page, tab);
      if (tab === "Style") { // priced once the style has words
        await step.getByLabel("The style in words").fill("Clay figures, warm lamp light");
        await step.getByLabel("The style in words").blur();
      }
      const card = step.locator(".flow-callout--warn, .callout.warning").filter({ has: install(page) });
      await expectOffer(page, card, true, `step-${tab.toLowerCase()}-${viewport.width}`);
      await expect(card).toContainText(`${name}: This model runs on the stable-diffusion.cpp engine, which is not installed yet.`);
      await expect(install(step)).toHaveCount(1);
      await expect(step.getByText(/not installed yet/)).toHaveCount(1);
      if (tab === "Cast") await expect(step.locator("[data-ref]").nth(1)).toContainText("stable-diffusion.cpp engine not installed");
    }
    // Clips is open: the install from there, then the check, then the times.
    await install(step).click();
    await expect(step.getByText("Downloading: 12 MB of 48.8 MB")).toBeVisible();
    let answer = () => undefined as void;
    hold = new Promise((resolve) => { answer = resolve; });
    w.now = w.states.installed;
    await expect(step).toContainText("The stable-diffusion.cpp engine is installed. The app is checking it now…", { timeout: 20_000 });
    await expect(step.getByText(/not installed yet/)).toHaveCount(0);
    await expect(step.getByRole("button", { name: /^Install|Check again/ })).toHaveCount(0);
    await page.screenshot({ path: path.join(SHOTS, `step-clips-checking-${viewport.width}.png`), animations: "disabled" });
    answer();
    for (const tab of ["Clips", "Cast", "Style", "Pictures"] as const) {
      await openProjectTab(page, tab);
      await expect(step.getByText(/stable-diffusion/)).toHaveCount(0, { timeout: 20_000 });
    }
    // The same by keyboard on each step: the button that had it goes away.
    for (const [tab, name, role] of [["Style", "Style", "heading"], ["Cast", "Mara", "region"], ["Pictures", "Pictures", "region"], ["Clips", "Clips", "region"]] as const) {
      w.now = w.states.none;
      await page.evaluate(() => window.dispatchEvent(new Event("focus")));
      await openProjectTab(page, tab);
      await install(step).focus();
      await page.keyboard.press("Enter");
      await expect(step.getByText("Downloading: 12 MB of 48.8 MB")).toBeVisible();
      w.now = w.states.installed;
      await expect(step.getByText(/stable-diffusion/)).toHaveCount(0, { timeout: 20_000 });
      await headed(step, name, role);
      await page.screenshot({ path: path.join(SHOTS, `step-${tab.toLowerCase()}-keyboard-${viewport.width}.png`), animations: "disabled" });
    }
  });
}

test("Download of a model that needs it starts both", async ({ page }) => {
  const w = world(true);
  await mockScreens(page, w, "dark");
  const downloads: string[] = [];
  await page.route("**/api/images/download", (route) => {
    if (route.request().method() === "OPTIONS") return route.continue();
    downloads.push(route.request().postDataJSON().repo);
    return route.fulfill({ json: { download: { repo: "sd/qwen", state: "downloading", progress: 0, downloadedGb: 0, totalGb: 8, error: null } }, headers: cors });
  });
  await openApp(page);
  await openTab(page, "Images", "Models");
  const row = page.locator('[data-model-id="sd/qwen"]');
  await expect(row).toContainText("Also installs stable-diffusion.cpp");
  await row.getByRole("button", { name: "Download model" }).click();
  await expect.poll(() => w.asked).toEqual(["/api/setup/sdcpp/install"]);
  expect(downloads).toEqual(["sd/qwen"]);
});

test.afterAll(async ({ request }) => {
  const headers = { Authorization: `Bearer ${TOKEN}` };
  const { projects } = await (await request.get(`${API_BASE}/api/storyboard/projects`, { headers })).json();
  for (const project of projects.filter((p: { name: string }) => p.name.startsWith("Engine Film"))) {
    await request.delete(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers });
  }
});
