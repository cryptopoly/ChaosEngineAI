import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { mockMusic } from "./audioUpscaleMocks";
import { API_BASE, TOKEN, goTo, goToProjects, openNewProjectDialog, openProject, seedProject, SHOTS_DIR, showExperimentalTabs } from "./helpers";
import { mockVideoStudio } from "./videoMocks";
import { mockVoiceApi } from "./voiceMocks";

// Model advice: each picker says what pictures the chosen model takes and marks the recommended model for the job.
// A model that works from words alone, chosen with a picture in play, gets a notice that names the recommended
// model with one button to switch to it, or to get it when it is not installed. The rows are built from the
// backend's own first row, so the result does not depend on the computer running the test. Nothing is loaded,
// downloaded or made.

const SHOTS = process.env.ADVICE_SHOTS ?? path.join(SHOTS_DIR, "model-advice");
const PIXEL =
  "data:image/svg+xml;utf8," +
  encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="#7a5c8c"/></svg>');

type Row = Record<string, unknown>;
const takes = (use: string, count: number, endFrame = false) => ({ use, count, endFrame, soundGuide: false });
const FITS = { status: "fits", needGb: 9, usableGb: 48, headroomPct: 80, reason: "About 9 GB while it runs", basis: "measured" };

function pick(job: string, which: "best" | "faster", row: Row, reason: string, licence: Row | null = null) {
  return {
    job, pick: which, id: row.id, name: row.name, reason, thin: false, tight: false,
    installed: Boolean(row.availableLocally), sizeGb: row.sizeGb, gated: false, seconds: 30, licence,
  };
}

/** A copy of a catalogue row under another id and name. */
function clone(template: Row, id: string, name: string, installed: boolean, extra: Row = {}): Row {
  return {
    ...template, id, repo: id, name, availableLocally: installed, hasLocalData: installed, localStatusReason: null, gated: false,
    territoryGate: null, fit: FITS, advice: [], slowOn: [], licence: null, ...extra,
  };
}

const NON_COMMERCIAL = { name: "Qwen Research licence", commercial: "no" };
const KEEPS = "Keeps a character's look from up to 4 pictures, and close to the best open model for pictures from words.";
const BEST = "The best open model for pictures from words on the public boards, strong at text in the picture.";

function imageRows(template: Row, world: { kleinInstalled: boolean }) {
  const base = { sizeGb: 6, coreWeightsGb: 6, onDiskGb: 6, repoSizeGb: 6, runtimeFootprintGb: 9, runtimeFootprintCudaGb: 9, runtimeFootprintMpsGb: 9, runtimeFootprintCpuGb: 9, maxSide: 4096, maxPixels: null, defaultSteps: null, recommendedSettings: null };
  const iris = clone(template, "advice/iris", "Iris-3B Turbo", true, { ...base, maxReferenceImages: 0, pictureInput: takes("none", 0) });
  const klein = clone(template, "advice/klein", "FLUX 3 Image Klein", world.kleinInstalled, { ...base, sizeGb: 8.1, maxReferenceImages: 4, pictureInput: takes("look", 4) });
  const qwen = clone(template, "advice/qwen", "Qwen-Image-2.1", false, { ...base, sizeGb: 23, maxReferenceImages: 1, pictureInput: takes("redraw", 1), licence: NON_COMMERCIAL });
  klein.advice = [pick("pictures-look", "best", klein, KEEPS), pick("pictures", "faster", klein, KEEPS)];
  qwen.advice = [pick("pictures", "best", qwen, BEST, NON_COMMERCIAL)];
  return [iris, klein, qwen];
}

async function mockImages(page: Page, world: { kleinInstalled: boolean } = { kleinInstalled: true }): Promise<void> {
  await page.route("**/api/images/catalog", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    const template = body.families.flatMap((family: { variants: Row[] }) => family.variants).find((row: Row) => !row.engine && !row.gated);
    body.families = [{ ...body.families[0], id: "advice", name: "Image models", variants: imageRows(template, world), defaultVariantId: "advice/iris" }];
    body.latest = [];
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/images/runtime", (route: Route) =>
    route.fulfill({ json: { runtime: { activeEngine: "diffusers", realGenerationAvailable: true, message: "ready", device: null, expectedDevice: "cuda", missingDependencies: [], deviceMemoryGb: 24 } } }),
  );
  const outputs = [{
    artifactId: "advice-1", modelId: "advice/klein", modelName: "FLUX 3 Image Klein", prompt: "Ada, a lighthouse keeper in a yellow coat",
    width: 1024, height: 1024, steps: 4, guidance: 1, seed: 7, createdAt: new Date(Date.UTC(2026, 11, 1)).toISOString(), durationSeconds: 6,
    previewUrl: PIXEL, imagePath: "/pictures/ada.png",
  }];
  await page.route("**/api/images/outputs", (route: Route) => route.fulfill({ json: { outputs } }));
}

const START = "The best open model for clips on the public boards that this app runs, and it starts from your picture.";

async function mockVideos(page: Page): Promise<void> {
  await mockVideoStudio(page, { host: "pc", installed: [], clips: 0 });
  // Registered after the shared mock, so this catalogue is the one served.
  await page.route("**/api/video/catalog", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    const template = body.families.flatMap((family: { variants: Row[] }) => family.variants).find((row: Row) => row.id === "Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
    const wan = clone(template, "advice/wan", "Wan 2.1 T2V 1.3B", true, { acceptsImageInput: false, acceptsEndImage: false, pictureInput: takes("none", 0) });
    const ltx = clone(template, "advice/ltx", "LTX-2.5 · distilled 4-bit", true, { acceptsImageInput: true, acceptsEndImage: true, pictureInput: takes("start", 2, true) });
    ltx.advice = [pick("clip-from-picture", "best", ltx, START), pick("clip-from-words", "best", ltx, START)];
    body.families = [{ ...body.families[0], id: "advice", name: "Video models", variants: [wan, ltx], defaultVariantId: "advice/wan" }];
    await route.fulfill({ response, json: body });
  });
}

async function shot(page: Page, name: string): Promise<void> {
  mkdirSync(SHOTS, { recursive: true });
  const { width } = page.viewportSize()!;
  await page.mouse.move(0, 0); // no hover outline from the last click in the picture
  await page.screenshot({ path: path.join(SHOTS, `${name}-${width}.png`) });
}

for (const viewport of [{ width: 1400, height: 920 }, { width: 375, height: 812 }]) {
  test.describe(`model advice at ${viewport.width} x ${viewport.height}`, () => {
    test.use({ viewport });
    test.setTimeout(120_000);

    test("Image Studio: the picture line, the recommended mark, and the notice for a words-only model", async ({ page }) => {
      await mockImages(page);
      await goTo(page, "Images", "Studio");
      const model = page.locator(".image-studio__model select").first();
      await expect(model).toBeVisible({ timeout: 20_000 });

      // With no picture the job is pictures from words: the faster pick is first, and the best one is named with
      // its licence and a button that opens the Models page.
      await expect(model.locator("option").first()).toHaveText("FLUX 3 Image Klein (faster)");
      await model.selectOption("advice/iris");
      const advice = page.locator(".image-studio__model .model-advice").first();
      await expect(advice).toContainText("Words only: cannot use your pictures");
      await expect(advice).toContainText("Qwen-Image-2.1, not installed.");
      await expect(advice).toContainText("Qwen Research licence: no commercial use.");
      await expect(advice.getByRole("button", { name: "Get Qwen-Image-2.1 (23 GB)" })).toBeVisible();
      await shot(page, "image-studio-words-only");

      // A model that keeps a look takes the picture.
      await model.selectOption("advice/klein");
      await expect(advice).toContainText("Takes pictures: keeps a character's look (up to 4)");
      await page.getByRole("button", { name: "From gallery" }).click();
      await page.locator(".input-image-choice").first().click();
      await expect(page.locator(".input-image-item")).toHaveCount(1);
      await expect(model.locator("option").first()).toHaveText("FLUX 3 Image Klein (recommended)");
      await expect(advice.locator(".badge.accent")).toHaveText("Recommended");
      await shot(page, "image-studio-recommended");

      // Back on the words-only model the picture cannot be used: the notice says so and switches in one click.
      await model.selectOption("advice/iris");
      const notice = page.locator(".model-advice-notice");
      await expect(notice).toContainText("Iris-3B Turbo cannot use your pictures");
      await expect(notice).toContainText("Recommended: FLUX 3 Image Klein.");
      await notice.scrollIntoViewIfNeeded();
      await shot(page, "image-studio-notice");
      await notice.getByRole("button", { name: "Switch to FLUX 3 Image Klein" }).click();
      await expect(model).toHaveValue("advice/klein");
      await expect(notice).toHaveCount(0);
      await expect(page.locator(".input-image-item")).toHaveCount(1);
    });

    test("Image Studio: a recommended model that is not installed is offered, never downloaded", async ({ page }) => {
      const downloads: string[] = [];
      page.on("request", (request) => {
        if (request.method() === "POST" && /download/.test(request.url())) downloads.push(request.url());
      });
      await mockImages(page, { kleinInstalled: false });
      await goTo(page, "Images", "Studio");
      const advice = page.locator(".image-studio__model .model-advice").first();
      await expect(advice).toContainText("Words only: cannot use your pictures", { timeout: 20_000 });
      await shot(page, "image-studio-not-installed");
      await advice.getByRole("button", { name: /^Get / }).first().click();
      await expect(page.getByRole("heading", { name: "Image Models" }).first()).toBeVisible();
      expect(downloads).toEqual([]);
    });

    test("Video Studio: starts from a picture or words only, and the recommended model first", async ({ page }) => {
      await mockVideos(page);
      await showExperimentalTabs(page);
      await goTo(page, "Video", "Studio");
      const model = page.locator(".video-studio__picker select");
      await expect(model).toBeVisible({ timeout: 20_000 });
      await expect(model.locator("option").first()).toContainText("LTX-2.5 · distilled 4-bit (recommended)");
      await model.selectOption("advice/ltx");
      const advice = page.locator(".video-studio .model-advice").first();
      await expect(advice).toContainText("Starts from a picture, and can end on one");
      await expect(advice.locator(".badge.accent")).toHaveText("Recommended");
      await shot(page, "video-studio-recommended");
      await model.selectOption("advice/wan");
      await expect(advice).toContainText("Words only: cannot use your pictures");
      await expect(advice.locator(".badge.accent")).toHaveCount(0);
      await shot(page, "video-studio-words-only");
    });

    test("Music: the recommended model for the job is marked with its reason", async ({ page }) => {
      await mockMusic(page, { host: "pc" });
      await page.route("**/api/music/catalog", async (route: Route) => {
        const response = await route.fetch();
        const body = await response.json();
        let first = true;
        for (const family of body.families) {
          for (const row of family.variants as Row[]) {
            Object.assign(row, { availableLocally: true, weightsSource: "checkpoints", packInstalled: true, ready: true, textEncoderReady: true, licenceAccepted: true, advice: [] });
            if (row.kind !== "sound" && first) {
              first = false;
              row.advice = [pick("song", "best", row, "Full songs with sung vocals at 48 kHz, the newest of the open song models here."), pick("instrumental", "best", row, "Full songs with sung vocals at 48 kHz, the newest of the open song models here.")];
            }
          }
        }
        await route.fulfill({ response, json: body });
      });
      await goTo(page, "Music and Audio", "Studio");
      const advice = page.locator(".music-studio__model-bar .model-advice").first();
      await expect(advice.locator(".badge.accent")).toHaveText("Recommended", { timeout: 20_000 });
      await expect(advice).toContainText("Full songs with sung vocals");
      await expect(advice).not.toContainText("Words only");
      await shot(page, "music-studio-recommended");
    });

    test("Voice Studio: the speech to text pick is marked with its reason, and named with one button under another model", async ({ page }) => {
      await showExperimentalTabs(page);
      await mockVoiceApi(page, { ready: true });
      await goTo(page, "Voice", "Studio");
      await page.locator('main [role="tab"]', { hasText: /^Transcribe/ }).click({ timeout: 20_000 });
      const select = page.locator(".voice-studio__model-field select");
      const options = await select.locator("option").allTextContents();
      const recommended = options.find((text) => text.includes("(recommended)"));
      expect(recommended, "one model is the pick on any computer").toBeTruthy();
      await select.selectOption({ label: recommended! });
      const advice = page.locator(".voice-studio__model-field + .model-advice");
      await expect(advice.locator(".badge.accent")).toHaveText("Recommended");
      await expect(advice).toContainText(/No ranking was checked/);
      await shot(page, "voice-transcribe-recommended");
      await select.selectOption({ label: options.find((text) => !text.includes("(recommended)"))! });
      await expect(advice.getByRole("button", { name: /^Switch to / })).toBeVisible();
      await shot(page, "voice-transcribe-other");
      await advice.getByRole("button", { name: /^Switch to / }).click();
      await expect(advice.locator(".badge.accent")).toHaveText("Recommended");
    });

    test("Chat Models: the chat model recommended to lead a film is marked on its row, with its reason", async ({ page, request }) => {
      const catalogue = await (await request.get(`${API_BASE}/api/models/search?q=`, { headers: { Authorization: `Bearer ${TOKEN}` } })).json();
      const row = (catalogue.results as Array<{ variants: Array<{ name: string; advice?: Array<{ job: string; reason: string }> }> }>)
        .flatMap((family) => family.variants).find((variant) => variant.advice?.some((pick) => pick.job === "film-lead"));
      test.skip(!row, "no chat model that uses tools fits this computer");
      await goTo(page, "Chat", "Models");
      const marks = page.locator("[data-film-lead]");
      await expect(marks).toHaveCount(1);
      await expect(marks).toHaveText("Recommended to lead a film");
      await expect(marks).toHaveAttribute("title", row!.advice!.find((pick) => pick.job === "film-lead")!.reason);
      await expect(page.locator("[data-model-id]").filter({ has: marks })).toContainText(row!.name);
      await marks.scrollIntoViewIfNeeded();
      await shot(page, "chat-models-film-lead");
    });

    test("New project dialog: each model says what pictures it takes, and Automatic says how it chooses", async ({ page }) => {
      await mockImages(page);
      await mockVideos(page);
      await goToProjects(page);
      const dialog = await openNewProjectDialog(page);
      await dialog.getByText("Models", { exact: true }).click();
      await expect(dialog).toContainText("Automatic uses the best installed model that keeps a character's look, or the quickest one when none is installed.");
      await expect(dialog).toContainText("Automatic uses the best installed model that starts a clip from its picture.");
      const imageModel = dialog.locator("label", { hasText: "Image model" }).locator("select");
      const videoModel = dialog.locator("label", { hasText: "Video model" }).locator("select");
      await expect(imageModel.locator("option").nth(1)).toHaveText("FLUX 3 Image Klein (recommended)");
      await imageModel.selectOption("advice/iris");
      // A film's pictures job is the one that keeps a look: the notice names that model, never the best model
      // for single pictures from words.
      const look = dialog.locator(".model-advice-notice").filter({ hasText: "Iris-3B Turbo" });
      await expect(look).toContainText("Iris-3B Turbo cannot keep a character's look");
      await expect(look).toContainText("so the characters may look different in each shot");
      await expect(look).toContainText("Recommended: FLUX 3 Image Klein.");
      await expect(dialog).not.toContainText("Qwen-Image-2.1");
      await videoModel.selectOption("advice/wan");
      const notice = dialog.locator(".model-advice-notice").filter({ hasText: "Wan 2.1" });
      await expect(notice).toContainText("Wan 2.1 T2V 1.3B cannot start a clip from a picture");
      await notice.scrollIntoViewIfNeeded();
      await shot(page, "new-project-models");
      await notice.getByRole("button", { name: "Switch to LTX-2.5 · distilled 4-bit" }).click();
      await expect(videoModel).toHaveValue("advice/ltx");
      await expect(notice).toHaveCount(0);
      await look.getByRole("button", { name: "Switch to FLUX 3 Image Klein" }).click();
      await expect(imageModel).toHaveValue("advice/klein");
      await expect(dialog.locator(".model-advice-notice")).toHaveCount(0);
    });
  });
}

// A film's own screens: the lead's "Before we start" list has the notice (what falls short, the recommended model,
// one button), and the Models card beside it carries the line and the same button without saying it twice.
const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
const klein = { id: "advice/klein", name: "FLUX 3 Image Klein", availableLocally: true, sizeGb: 8.1 };
const ltx = { id: "advice/ltx", name: "LTX-2.5 · distilled 4-bit", availableLocally: true, sizeGb: 16 };
const score = { id: "advice/score", name: "ACE Music V1 Flash", availableLocally: false, sizeGb: 10 };
const READY = {
  lines: [
    { id: "pictures", level: "warn", code: "words-only", model: "Iris-3B Turbo", modelId: "advice/iris", recommended: pick("pictures-look", "best", klein, KEEPS) },
    { id: "clips", level: "warn", code: "safe", model: "Wan 2.1 T2V 1.3B", modelId: "advice/wan", wordsOnly: true, recommended: pick("clip-from-picture", "best", ltx, START) },
    { id: "music", level: "warn", code: "missing", recommended: pick("instrumental", "best", score, "Makes music without vocals too. No ranking for that: it is the best song model that runs here.") },
  ],
  resolutions: { "480p": { level: "safe", needGb: 8 }, "720p": { level: "safe", needGb: 12 }, "1080p": { level: "tight", needGb: 21 }, "1440p": { level: "wontfit", needGb: 40 }, "2160p": { level: "wontfit", needGb: 70 } },
  roomGb: 24, lookModels: [{ id: "advice/klein", name: "FLUX 3 Image Klein" }], canStart: true,
};

for (const viewport of [{ width: 1400, height: 920 }, { width: 1100, height: 760 }, { width: 375, height: 812 }]) {
  test.describe(`a film's model advice at ${viewport.width} x ${viewport.height}`, () => {
    test.use({ viewport });
    test.setTimeout(120_000);

    test("the lead's list names the recommended model with one button; the Models card does not repeat the notice", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Advice Film ${viewport.width}` });
      const loaded = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
      const saved = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, {
        headers, data: { revision: loaded.project.revision, op: "edit_project", args: { defaults: { imageModel: "advice/iris", finalImageModel: "advice/iris", videoModel: "advice/wan" } } },
      });
      expect(saved.ok()).toBeTruthy();
      await mockImages(page);
      await mockVideos(page);
      await page.route(`**/api/storyboard/projects/${project.id}/lead/ready`, (route: Route) => route.fulfill({ json: READY }));
      const edits: Record<string, unknown>[] = [];
      page.on("request", (sent) => {
        if (sent.method() === "POST" && sent.url().endsWith(`/projects/${project.id}/ops`)) edits.push(sent.postDataJSON().args?.defaults ?? {});
      });
      await openProject(page, project.name, "Overview");

      const list = page.locator(".lead-panel .lead-ready");
      const pictures = list.locator('[data-row="pictures"]');
      await expect(pictures).toContainText("may look different from shot to shot");
      await expect(pictures).toContainText("Recommended: FLUX 3 Image Klein.");
      await expect(pictures.getByRole("button")).toHaveCount(1);
      const clips = list.locator('[data-row="clips"]');
      await expect(clips).toContainText("Wan 2.1 T2V 1.3B makes clips from words only, so a clip cannot start from its shot's picture.");
      await expect(clips.getByRole("button", { name: "Switch to LTX-2.5 · distilled 4-bit" })).toBeVisible();
      const music = list.locator('[data-row="music"]');
      await expect(music).toContainText("Recommended: ACE Music V1 Flash. Makes music without vocals too.");
      await expect(music.getByRole("button", { name: "Get ACE Music V1 Flash (10 GB)" })).toBeVisible();
      await pictures.scrollIntoViewIfNeeded();
      await shot(page, "lead-setup-advice");

      // The Models card: the line and the button, and no second notice while the lead's list has it.
      const setup = page.getByRole("region", { name: "Models" });
      await expect(setup).toContainText("Words only: cannot use your pictures");
      await expect(setup.getByRole("button", { name: "Switch to FLUX 3 Image Klein" }).first()).toBeVisible();
      await expect(page.locator(".model-advice-notice")).toHaveCount(0);
      await setup.locator(".model-advice").first().scrollIntoViewIfNeeded();
      await shot(page, "film-setup-advice");
      expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);

      await pictures.getByRole("button", { name: "Switch to FLUX 3 Image Klein" }).click();
      await expect.poll(() => edits.some((d) => d.imageModel === "advice/klein")).toBe(true);
    });
  });
}
