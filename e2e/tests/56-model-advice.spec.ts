import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { mockMusic } from "./audioUpscaleMocks";
import { API_BASE, TOKEN, goTo, goToProjects, openNewProjectDialog, openProject, openProjectTab, seedProject, SHOTS_DIR, showExperimentalTabs } from "./helpers";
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
    territoryGate: null, engineMissing: null, fit: FITS, advice: [], slowOn: [], licence: null, ...extra,
  };
}

const NON_COMMERCIAL = { name: "Qwen Research licence", commercial: "no" };
const KEEPS = "Keeps a character's look from up to 4 pictures, and close to the best open model for pictures from words.";
const BEST = "The best open model for pictures from words on the public boards, strong at text in the picture.";

function imageRows(template: Row, world: { kleinInstalled: boolean }) {
  const base = { sizeGb: 6, downloadGb: null, coreWeightsGb: 6, onDiskGb: 6, repoSizeGb: 6, runtimeFootprintGb: 9, runtimeFootprintCudaGb: 9, runtimeFootprintMpsGb: 9, runtimeFootprintCpuGb: 9, maxSide: 4096, maxPixels: null, defaultSteps: null, recommendedSettings: null };
  const iris = clone(template, "advice/iris", "Iris-3B Turbo", true, { ...base, maxReferenceImages: 0, pictureInput: takes("none", 0) });
  const klein = clone(template, "advice/klein", "FLUX 3 Image Klein", world.kleinInstalled, { ...base, sizeGb: 8.1, maxReferenceImages: 4, pictureInput: takes("look", 4) });
  const qwen = clone(template, "advice/qwen", "Qwen-Image-2.1", false, { ...base, sizeGb: 23, maxReferenceImages: 1, pictureInput: takes("redraw", 1), licence: NON_COMMERCIAL });
  klein.advice = [pick("pictures-look", "best", klein, KEEPS), pick("pictures", "faster", klein, KEEPS)];
  qwen.advice = [pick("pictures", "best", qwen, BEST, NON_COMMERCIAL)];
  return [iris, klein, qwen];
}

async function mockImages(page: Page, world: { kleinInstalled: boolean } = { kleinInstalled: true }, change?: (rows: Row[]) => void): Promise<void> {
  await page.route("**/api/images/catalog", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    const template = body.families.flatMap((family: { variants: Row[] }) => family.variants).find((row: Row) => !row.engine && !row.gated);
    const rows = imageRows(template, world);
    change?.(rows);
    body.families = [{ ...body.families[0], id: "advice", name: "Image models", variants: rows, defaultVariantId: "advice/iris" }];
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

async function mockVideos(page: Page, change?: (rows: Row[]) => void): Promise<void> {
  await mockVideoStudio(page, { host: "pc", installed: [], clips: 0 });
  // Registered after the shared mock, so this catalogue is the one served.
  await page.route("**/api/video/catalog", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    const template = body.families.flatMap((family: { variants: Row[] }) => family.variants).find((row: Row) => row.id === "Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
    const wan = clone(template, "advice/wan", "Wan 2.1 T2V 1.3B", true, { acceptsImageInput: false, acceptsEndImage: false, pictureInput: takes("none", 0) });
    const ltx = clone(template, "advice/ltx", "LTX-2.5 · distilled 4-bit", true, { acceptsImageInput: true, acceptsEndImage: true, pictureInput: takes("start", 2, true) });
    ltx.advice = [pick("clip-from-picture", "best", ltx, START), pick("clip-from-words", "best", ltx, START)];
    change?.([wan, ltx]);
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

    test("the Studios open on the recommended model, not the first in the list (M7)", async ({ page }) => {
      await mockImages(page);
      await mockVideos(page);
      await showExperimentalTabs(page);
      await goTo(page, "Images", "Studio");
      // Iris-3B is installed and listed first; FLUX 3 Klein is the recommended one that is installed.
      await expect(page.locator(".image-studio__model select").first()).toHaveValue("advice/klein", { timeout: 20_000 });
      await goTo(page, "Video", "Studio");
      await expect(page.locator(".video-studio__picker select")).toHaveValue("advice/ltx", { timeout: 20_000 });
    });

    test("Image Studio offers the recommended model when nothing is installed (M7)", async ({ page }) => {
      await mockImages(page, { kleinInstalled: false }, (rows) => rows.forEach((row) => Object.assign(row, { availableLocally: false, hasLocalData: false })));
      await goTo(page, "Images", "Studio");
      const offer = page.getByTestId("first-model");
      await expect(offer).toContainText("Your first image model: Qwen-Image-2.1 · 23 GB", { timeout: 20_000 });
      await expect(offer).toContainText("Recommended for this computer. Qwen Research licence: no commercial use.");
      await expect(offer.getByRole("button", { name: "Download model" })).toBeEnabled();
      await shot(page, "image-studio-nothing-installed");
    });

    test("a computer no model fits well: both Studios say so, what comes closest, and the way to the models (M7)", async ({ page }) => {
      const tooBig = (needGb: number) => ({ availableLocally: false, hasLocalData: false, advice: [], fit: { ...FITS, status: "wont-fit", needGb, usableGb: 8, headroomPct: 0 } });
      await mockImages(page, { kleinInstalled: false }, (rows) => rows.forEach((row, i) => Object.assign(row, tooBig(18 - 4 * i))));
      await mockVideos(page, (rows) => rows.forEach((row, i) => Object.assign(row, tooBig(10 + 9 * i))));
      await showExperimentalTabs(page);
      await goTo(page, "Images", "Studio");
      const note = page.getByTestId("empty-pick");
      await expect(note).toContainText("No picture model here fits this computer well. Qwen-Image-2.1 asks for the least memory of those you can use here: about 10 GB, and a model can use about 8 GB on this computer.", { timeout: 20_000 });
      await expect(page.getByRole("button", { name: "Download model" })).toHaveCount(0);
      await note.scrollIntoViewIfNeeded();
      await shot(page, "image-studio-nothing-fits");
      // One button: nothing is installed.
      await page.getByRole("button", { name: "Open Image Models" }).click();
      await expect(page.getByRole("heading", { name: "Image Models" }).first()).toBeVisible();
      await goTo(page, "Video", "Studio");
      await expect(note).toContainText("No clip model here fits this computer well. Wan 2.1 T2V 1.3B asks for the least memory of those you can use here: about 10 GB, and a model can use about 8 GB on this computer.", { timeout: 20_000 });
      await note.scrollIntoViewIfNeeded();
      await shot(page, "video-studio-nothing-fits");
    });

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
      // The advice is one quiet line until it is opened (MEDIA-15).
      await expect(advice.locator("summary")).toHaveText(/^Better options: \d$/);
      await advice.locator("summary").click();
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
      await advice.locator("summary").click();
      await shot(page, "image-studio-not-installed");
      await advice.getByRole("button", { name: /^Get / }).first().click();
      await expect(page.getByRole("heading", { name: "Image Models" }).first()).toBeVisible();
      expect(downloads).toEqual([]);
    });

    test("a model whose engine is missing: no Generate, no download it could not use, and a reason; it can still be deleted (M1)", async ({ page }) => {
      const gap = { engine: "sdcpp", name: "stable-diffusion.cpp", installable: false, downloadGb: null, message: "" };
      const comes = { engine: "mflux", name: "mflux", installable: true, downloadGb: 1.3, message: "" };
      await mockImages(page, { kleinInstalled: false }, (rows) => {
        Object.assign(rows[0], { engine: "sdcpp", engineMissing: gap });
        Object.assign(rows[1], { engine: "sdcpp", engineMissing: gap, advice: [] });
        Object.assign(rows[2], { engineMissing: comes, advice: [{ ...pick("pictures", "best", rows[2], BEST, NON_COMMERCIAL), engineMissing: comes }] });
      });
      await goTo(page, "Images", "Studio");
      await expect(page.locator(".engine-missing")).toContainText("This model runs on stable-diffusion.cpp", { timeout: 20_000 });
      await expect(page.locator(".image-studio__model .studio-status")).toContainText("stable-diffusion.cpp engine not installed");
      const generate = page.getByRole("button", { name: "Generate image" });
      await page.locator(".image-studio textarea, .studio-shell textarea").first().fill("A red cube on a table");
      await expect(generate).toBeDisabled();
      const advice = page.locator(".image-studio__model .model-advice").first();
      await advice.locator("summary").click();
      await expect(advice).toContainText("The download also installs its mflux engine (about 1.3 GB).");
      await expect(page.locator("body")).not.toContainText(/reinstall/i);
      await shot(page, "image-studio-engine-missing");

      await goTo(page, "Images", "Models");
      const row = (id: string) => page.locator(`[data-model-id="${id}"]`);
      await expect(row("advice/klein").getByRole("button", { name: "Download model" })).toBeDisabled();
      await expect(row("advice/klein")).toContainText("Needs stable-diffusion.cpp");
      await expect(row("advice/iris").getByRole("button", { name: "Generate" })).toBeDisabled();
      await row("advice/iris").locator('summary[aria-label^="More actions"]').click();
      await expect(row("advice/iris").getByRole("menuitem", { name: /^Delete model/ })).toBeEnabled();
      await expect(row("advice/qwen")).toContainText("Also installs mflux");
      await shot(page, "image-models-engine-missing");
    });

    test("Run anyway: the box unlocks Generate and goes with that request; a model above all the memory has no box (M3)", async ({ page }) => {
      const tooBig = (needGb: number, extra: Row = {}) => ({ ...FITS, status: "wont-fit", needGb, usableGb: 48, headroomPct: 0, ...extra });
      await mockImages(page, { kleinInstalled: true }, (rows) => {
        Object.assign(rows[0], { fit: tooBig(200, { overTotal: true }) });
        Object.assign(rows[1], { fit: tooBig(60) });
      });
      await mockVideos(page, (rows) => Object.assign(rows[1], { fit: tooBig(60) }));
      const sent: Row[] = [];
      for (const kind of ["images", "video"]) {
        await page.route(`**/api/${kind}/generate`, (route: Route) => {
          sent.push(route.request().postDataJSON());
          return route.fulfill({ status: 503, json: { detail: "Stopped by the test." } });
        });
      }
      await showExperimentalTabs(page);
      const yes = page.getByLabel("Run anyway. I accept that the backend may crash.");
      for (const [tab, button, picker, id] of [
        ["Images", "Generate image", ".image-studio__model select", "advice/klein"],
        ["Video", "Generate video", ".video-studio__picker select", "advice/ltx"],
      ] as const) {
        await goTo(page, tab, "Studio");
        await page.locator(picker).first().selectOption(id);
        await page.locator(".studio-shell textarea").first().fill("A red cube on a table");
        const generate = page.getByRole("button", { name: button });
        await expect(generate).toBeDisabled({ timeout: 20_000 });
        await yes.check();
        await shot(page, `${tab.toLowerCase()}-run-anyway`);
        const before = sent.length;
        await generate.click();
        await expect.poll(() => sent.length).toBe(before + 1);
        expect(sent[before]).toMatchObject({ modelId: id, runAnyway: true });
      }
      await goTo(page, "Images", "Studio");
      await page.locator(".image-studio__model select").first().selectOption("advice/iris");
      await expect(page.locator(".studio-shell")).toContainText("This model needs about 200 GB, more than all the memory of this computer, so it cannot run here.");
      await expect(yes).toHaveCount(0);
      await expect(page.getByRole("button", { name: "Generate image" })).toBeDisabled();
      await shot(page, "images-cannot-run");
    });

    test("a computer without a graphics card: both Studios say that it will be slow, and no time (M3)", async ({ page }) => {
      const slow = (rows: Row[]) => rows.forEach((row) => Object.assign(row, { estimatedGenerationSeconds: null, estimatedGenerationSecondsCuda: null, fit: { ...FITS, onProcessor: true } }));
      await mockImages(page, { kleinInstalled: true }, slow);
      await mockVideos(page, slow);
      await showExperimentalTabs(page);
      for (const [tab, picker, id] of [["Images", ".image-studio__model select", "advice/klein"], ["Video", ".video-studio__picker select", "advice/ltx"]] as const) {
        await goTo(page, tab, "Studio");
        await page.locator(picker).first().selectOption(id);
        const strip = page.locator(".run-estimate");
        await expect(strip).toContainText("Slow without a graphics card; the time is not known", { timeout: 20_000 });
        await expect(strip).not.toContainText(/About \d+ (s|min)/i);
        await strip.scrollIntoViewIfNeeded();
        await shot(page, `${tab.toLowerCase()}-no-card`);
      }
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
        // Every song row carries the pick, so the one the studio selects (ACE Music when ready, D0284) shows it.
        for (const family of body.families) {
          for (const row of family.variants as Row[]) {
            Object.assign(row, { availableLocally: true, weightsSource: "checkpoints", packInstalled: true, ready: true, textEncoderReady: true, licenceAccepted: true, advice: [] });
            if (row.kind !== "sound") {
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
      const imageModel = dialog.locator("label", { hasText: "Pictures" }).locator("select");
      const videoModel = dialog.locator("label", { hasText: "Clips" }).locator("select");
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

    test("the Models card names the recommended model with one button, and its notice: the lead's list is gone (B2)", async ({ page, request }) => {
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

      await expect(page.locator(".lead-panel, .lead-ready")).toHaveCount(0);
      // The Models card: the line, the button and, with the lead's list gone, the notice.
      const setup = page.getByRole("region", { name: "Models" });
      await expect(setup).toContainText("Words only: cannot use your pictures");
      const switchPictures = setup.getByRole("button", { name: "Switch to FLUX 3 Image Klein" }).first();
      await expect(switchPictures).toBeVisible();
      await expect(page.locator(".model-advice-notice").first()).toBeVisible();
      await setup.locator(".model-advice").first().scrollIntoViewIfNeeded();
      await shot(page, "film-setup-advice");
      expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);

      await switchPictures.click();
      await expect.poll(() => edits.some((d) => d.imageModel === "advice/klein")).toBe(true);
    });
  });
}

// M1: the film's models are on the disk and their engines are not. Every screen of the film says that, in the engine
// check's words, and never that no model is installed; the button leads to what helps. The backend here has none of
// these models, so its answers are given what a computer that has them adds.
const MFLUX_GAP = { engine: "mflux", name: "mflux", installable: true, noBuild: false, downloadGb: 1.3, message: "" };
const MLX_GAP = { engine: "ltx2-mlx", name: "LTX-2.3 MLX", installable: true, noBuild: false, downloadGb: 1, message: "" };
const KLEIN_WAITS = { id: "advice/klein", name: "FLUX 3 Image Klein", engineMissing: MFLUX_GAP };
const LTX_WAITS = { id: "advice/ltx", name: "LTX-2.5 · distilled 4-bit", engineMissing: MLX_GAP };
// Each wait ends when the text is there; on a very busy computer that takes longer than the usual 5 s.
const eventually = expect.configure({ timeout: 60_000 });
const KLEIN_SENTENCE = "FLUX 3 Image Klein: This model runs on the mflux engine, which is not installed yet.";
const LTX_SENTENCE = "LTX-2.5 · distilled 4-bit: This model runs on the LTX-2.3 MLX engine, which is not installed yet.";

for (const viewport of [{ width: 1100, height: 760 }, { width: 375, height: 812 }]) {
  for (const theme of ["dark", "light"] as const) {
    test.describe(`a film whose models wait for their engines, ${theme}, ${viewport.width} x ${viewport.height}`, () => {
      test.use({ viewport });
      test.setTimeout(300_000);

      test("Overview, Style and Do the rest give the reason and the way to the engine (M1)", async ({ page, request }) => {
        const project = await seedProject(request, { name: `Waiting Film ${theme} ${viewport.width}`, shots: 2, prompt: "a lighthouse at dawn" });
        const op = async (name: string, args: Record<string, unknown>) => {
          const loaded = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
          const saved = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, { headers, data: { revision: loaded.project.revision, op: name, args } });
          expect(saved.ok(), await saved.text()).toBeTruthy();
        };
        await op("add_reference", { kind: "style", name: "", description: "foggy blue dawn, soft light" });
        await op("add_reference", { kind: "character", name: "Ada", description: "a keeper in a yellow coat" });
        await op("edit_project", { defaults: { imageModel: "advice/klein", finalImageModel: "advice/klein", videoModel: "advice/ltx" } });
        // The second shot needs no picture, so Clips has one to make.
        const made = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
        await op("edit_shot", { shotId: made.project.shots[1].id, startFrom: "text" });
        await mockImages(page, { kleinInstalled: true }, (rows) => Object.assign(rows[1], { engine: "mflux", engineMissing: MFLUX_GAP }));
        await mockVideos(page);
        await page.route("**/api/video/catalog", async (route: Route) => {
          const response = await route.fetch();
          const body = await response.json();
          const template = body.families.flatMap((family: { variants: Row[] }) => family.variants).find((row: Row) => row.id === "Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
          const row = clone(template, "advice/ltx", "LTX-2.5 · distilled 4-bit", true, { acceptsImageInput: true, pictureInput: takes("start", 2, true), engineMissing: MLX_GAP });
          row.advice = [pick("clip-from-picture", "best", row, START)];
          body.families = [{ ...body.families[0], id: "advice", name: "Video models", variants: [row], defaultVariantId: "advice/ltx" }];
          await route.fulfill({ response, json: body });
        });
        const film = `**/api/storyboard/projects/${project.id}`;
        await page.route(`${film}/lead/ready`, (route: Route) => route.fulfill({ json: { ...READY, canStart: false, lines: [
          { id: "pictures", level: "stop", code: "engine-missing", model: KLEIN_WAITS.name, modelId: KLEIN_WAITS.id, waiting: KLEIN_WAITS },
          { id: "clips", level: "stop", code: "engine-missing", model: LTX_WAITS.name, modelId: LTX_WAITS.id, waiting: LTX_WAITS },
          READY.lines[2],
        ] } }));
        // Asked once here, not by every screen: the answer is the same and the backend may be slow.
        const asked = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/estimate`, { headers, data: { what: "both" } });
        expect(asked.ok(), await asked.text()).toBeTruthy();
        const estimate = await asked.json();
        await page.route(`${film}/estimate`, async (route: Route) => {
          const what = String(route.request().postDataJSON()?.what);
          await route.fulfill({ json: { ...estimate, seconds: null, stillSeconds: null, clipSeconds: null, waiting: { image: KLEIN_WAITS, video: LTX_WAITS },
            missing: [
              ...(what.includes("clip") ? [] : ["The project's image model, FLUX 3 Image Klein, cannot run yet. It needs the mflux engine, which is not installed. Install it from Image Studio."]),
              ...(what.includes("still") ? [] : ["The project's video model, LTX-2.5 · distilled 4-bit, cannot run yet. It needs the LTX-2.3 MLX engine, which is not installed. Install it from Video Studio."]),
            ] } });
        });
        await page.route(`${film}/candidates/estimate**`, (route: Route) =>
          route.fulfill({ json: { estimate: null, missing: [`${KLEIN_WAITS.name} is downloaded.`], waiting: KLEIN_WAITS } }));

        const screen = async (name: string) => {
          // The page as the Light setting draws it, without changing the setting the other specs share.
          await page.evaluate((value) => { document.documentElement.dataset.theme = value; }, theme);
          await shot(page, `film-engine-${name}-${theme}`);
          expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), name).toBeLessThanOrEqual(0);
          await expect(page.locator("body")).not.toContainText(/no (picture|clip|image|video|picture or clip) model (is installed|can run)/i);
        };

        await openProject(page, project.name, "Overview");
        const models = page.getByRole("region", { name: "Models" });
        await eventually(page.getByTestId("waiting-pictures")).toContainText(KLEIN_SENTENCE);
        await eventually(page.getByTestId("waiting-clips")).toContainText(LTX_SENTENCE);
        await eventually(models.locator("option", { hasText: "FLUX 3 Image Klein" }).first()).toHaveText("FLUX 3 Image Klein (recommended) · Needs mflux");
        await eventually(models.locator("option", { hasText: "LTX-2.5" }).first()).toHaveText("LTX-2.5 · distilled 4-bit (recommended) · Needs LTX-2.3 MLX");
        await page.getByTestId("waiting-pictures").scrollIntoViewIfNeeded();
        await screen("models");
        const times = page.getByRole("region", { name: "What it takes" });
        await times.scrollIntoViewIfNeeded();
        await eventually(times).toContainText(`${KLEIN_SENTENCE} ${LTX_SENTENCE}`);
        await screen("times");

        await openProjectTab(page, "Style");
        await eventually(page.locator("[data-flow-step=style]")).toContainText(KLEIN_SENTENCE);
        await page.getByText(KLEIN_SENTENCE).first().scrollIntoViewIfNeeded();
        await screen("style");

        await openProjectTab(page, "Cast");
        await eventually(page.locator("[data-flow-step=cast]")).toContainText(KLEIN_SENTENCE);
        await page.getByText(KLEIN_SENTENCE).first().scrollIntoViewIfNeeded();
        await screen("cast");
        for (const [step, sentence, studio] of [["Shots"], ["Pictures", KLEIN_SENTENCE, "Open Image Studio"], ["Clips", LTX_SENTENCE, "Open Video Studio"], ["Timeline"]] as const) {
          await openProjectTab(page, step);
          if (sentence) {
            // Once, in the app's own words, with the button beside it; the buttons that are off have it as their tooltip.
            await eventually(page.getByText(sentence)).toHaveCount(1);
            await eventually(page.getByRole("button", { name: studio })).toHaveCount(1);
            await page.getByText(sentence).scrollIntoViewIfNeeded();
          }
          await expect(page.locator("body")).not.toContainText("cannot run yet");
          await screen(step.toLowerCase());
        }

        await page.locator(".project-shell__actions").getByRole("button", { name: /Do the rest for me/ }).click();
        const dialog = page.getByTestId("rest-dialog");
        await eventually(dialog).toContainText(KLEIN_SENTENCE);
        await eventually(dialog).toContainText(LTX_SENTENCE);
        await eventually(dialog.getByRole("button", { name: /^Get a (picture|clip) model$/ })).toHaveCount(0);
        await eventually(dialog.getByRole("button", { name: "Start", exact: true })).toBeDisabled();
        await dialog.getByText(KLEIN_SENTENCE).scrollIntoViewIfNeeded();
        await screen("do-the-rest");
        // The button opens the Studio on that model, where its engine is installed.
        await dialog.getByRole("button", { name: "Open Image Studio" }).click();
        await eventually(page.locator(".image-studio__model select").first()).toHaveValue("advice/klein");
      });
    });
  }
}

// The model on the disk is probably too large here: Automatic leaves it out and every screen says so; the clip model was
// chosen for the film, so it is used with the Studios' warning.
const FIGURES = { needGb: 60.2, usableGb: 48 };
const KLEIN_LEFT_OUT = { id: "advice/klein", name: "FLUX 3 Image Klein", tooLarge: FIGURES };
const LEFT_OUT = "FLUX 3 Image Klein is downloaded, but it is probably too large for this computer: it takes about 60.2 GB, and a model can use about 48 GB here.";
const WARNED = "This model needs about 60.2 GB at its recommended size, and a model can use about 48 GB here.";

for (const viewport of [{ width: 1100, height: 760 }, { width: 375, height: 812 }]) {
  test.describe(`a film with models that are probably too large, ${viewport.width} x ${viewport.height}`, () => {
    test.use({ viewport });
    test.setTimeout(300_000);

    test("says that one is downloaded and can be chosen, and warns about the one that was", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Large Film ${viewport.width}`, shots: 2, prompt: "a lighthouse at dawn" });
      const made = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
      const chosen = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, { headers, data: { revision: made.project.revision, op: "edit_project", args: { defaults: { videoModel: "advice/ltx" } } } });
      expect(chosen.ok(), await chosen.text()).toBeTruthy();
      made.project.revision += 1;
      const words = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, { headers, data: { revision: made.project.revision, op: "edit_shot", args: { shotId: made.project.shots[1].id, startFrom: "text" } } });
      expect(words.ok(), await words.text()).toBeTruthy();
      made.project.revision += 1;
      const style = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, { headers, data: { revision: made.project.revision, op: "add_reference", args: { kind: "style", name: "", description: "foggy blue dawn, soft light" } } });
      expect(style.ok(), await style.text()).toBeTruthy();
      await mockImages(page, { kleinInstalled: true }, (rows) => Object.assign(rows[1], { fit: { ...(rows[1].fit as object), status: "wont-fit", ...FIGURES } }));
      await mockVideos(page);
      const film = `**/api/storyboard/projects/${project.id}`;
      await page.route(`${film}/lead/ready`, (route: Route) => route.fulfill({ json: { ...READY, canStart: false, lines: [
        { id: "pictures", level: "stop", code: "too-large", model: KLEIN_LEFT_OUT.name, modelId: KLEIN_LEFT_OUT.id, waiting: KLEIN_LEFT_OUT },
        { id: "clips", level: "warn", code: "safe", model: "LTX-Video", modelId: "advice/ltx", tooLarge: FIGURES },
        READY.lines[2],
      ] } }));
      const asked = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/estimate`, { headers, data: { what: "both" } });
      expect(asked.ok(), await asked.text()).toBeTruthy();
      const estimate = await asked.json();
      await page.route(`${film}/estimate`, async (route: Route) => {
        const clips = String(route.request().postDataJSON()?.what).includes("clip");
        await route.fulfill({ json: { ...estimate, seconds: null, stillSeconds: null, clipSeconds: clips ? 80 : null, tooLong: null,
          waiting: { image: KLEIN_LEFT_OUT }, tooLarge: { video: FIGURES },
          missing: clips ? [] : ["No image model here fits this computer well. FLUX 3 Image Klein is downloaded."] } });
      });
      await openProject(page, project.name, "Overview");
      await eventually(page.getByTestId("waiting-pictures")).toContainText(LEFT_OUT);
      await eventually(page.getByTestId("too-large-clips")).toContainText(WARNED);
      await eventually(page.getByRole("region", { name: "Models" }).locator("option", { hasText: "FLUX 3 Image Klein" }).first()).toContainText("Probably too large here");
      await page.getByTestId("waiting-pictures").scrollIntoViewIfNeeded();
      await shot(page, "film-large-models");
      for (const [step, sentence] of [["Pictures", LEFT_OUT], ["Clips", WARNED]] as const) {
        await openProjectTab(page, step);
        await eventually(page.getByText(sentence)).toHaveCount(1);
        await page.getByText(sentence).scrollIntoViewIfNeeded();
        const make = page.getByRole("button", { name: /^Make a (picture|clip) for the 1 shot/ });
        await eventually(make).toBeEnabled({ enabled: step === "Clips" });
        await shot(page, `film-large-${step.toLowerCase()}`);
        expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), step).toBeLessThanOrEqual(0);
        await expect(page.locator("body")).not.toContainText(/model is installed|not installed/i);
      }
      // Clips is open: the person's yes goes with the run it starts.
      const started: Row[] = [];
      await page.route(`${film}/batches`, (route: Route) => {
        started.push(route.request().postDataJSON());
        return route.fulfill({ status: 503, json: { detail: "Stopped by the test." } });
      });
      const dialog = page.getByTestId("rest-dialog");
      const yes = page.getByLabel("Run anyway. I accept that the backend may crash.");
      await page.getByRole("button", { name: /^Make a clip for the 1 shot/ }).click();
      await expect.poll(() => started.length).toBe(1);
      expect(started[0]).not.toHaveProperty("runAnyway");
      await yes.check();
      await page.getByRole("button", { name: /^Make a clip for the 1 shot/ }).click();
      await expect.poll(() => started.length).toBe(2);
      const { width, height } = made.project.defaults;
      expect(started[1]).toMatchObject({ what: "clip", runAnyway: [{ kind: "video", model: "advice/ltx", width, height, seconds: made.project.shots[0].seconds }] });
      await page.locator(".project-shell__actions").getByRole("button", { name: /Do the rest for me/ }).click();
      await eventually(dialog).toContainText(LEFT_OUT);
      await eventually(dialog).toContainText(`LTX-Video: ${WARNED}`);
      await dialog.getByText(LEFT_OUT).scrollIntoViewIfNeeded();
      await shot(page, "film-large-do-the-rest");
      await page.keyboard.press("Escape");
      // Style and Cast make pictures with the film's model too: the same box, for the model and size of these pictures.
      const pictures: Row[] = [];
      await page.route(`${film}/candidates/estimate?**`, (route: Route) => route.fulfill({ json: {
        count: 4, model: "advice/klein", modelName: "FLUX 3 Image Klein", width: 1024, height: 576, references: [], note: null, estimate: null, missing: [], tooLarge: FIGURES,
      } }));
      await page.route(`${film}/candidates`, (route: Route) => {
        if (route.request().method() !== "POST") return route.fulfill({ json: { jobs: [] } });
        pictures.push(route.request().postDataJSON());
        return route.fulfill({ status: 503, json: { detail: "Stopped by the test." } });
      });
      await openProjectTab(page, "Style");
      const step = page.locator("[data-flow-step=style]");
      await eventually(step).toContainText(`FLUX 3 Image Klein: ${WARNED}`);
      await step.getByRole("button", { name: /^Make 4 pictures/ }).click();
      await expect.poll(() => pictures.length).toBe(1);
      expect(pictures[0]).not.toHaveProperty("runAnyway");
      await yes.check();
      await yes.scrollIntoViewIfNeeded();
      await shot(page, "film-large-style");
      expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), "Style").toBeLessThanOrEqual(0);
      await step.getByRole("button", { name: /^Make 4 pictures/ }).click();
      await expect.poll(() => pictures.length).toBe(2);
      expect(pictures[1].runAnyway).toEqual({ kind: "image", model: "advice/klein", width: 1024, height: 576 });
    });
  });
}

// The backend's own answers: the film names a picture model that is not in the catalogue any more and a clip model that
// is not on the disk, while others are.
const GONE = "This film uses Old-Picture-1, which is no longer offered on this computer. Choose another model for the film, under Models on Overview.";
const NOT_HERE = "This film uses LTX-Video, which is not installed. Install it, or choose another model for the film, under Models on Overview.";

for (const viewport of [{ width: 1100, height: 760 }, { width: 375, height: 812 }]) {
  test.describe(`a film whose model left the catalogue, ${viewport.width} x ${viewport.height}`, () => {
    test.use({ viewport });
    test.setTimeout(300_000);

    test("every screen says so by the model's name, and none that no model is installed (M1)", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Old Film ${viewport.width}`, shots: 2, prompt: "a lighthouse at dawn" });
      const op = async (name: string, args: Record<string, unknown>) => {
        const loaded = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
        const saved = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, { headers, data: { revision: loaded.project.revision, op: name, args } });
        expect(saved.ok(), await saved.text()).toBeTruthy();
        return (await saved.json()).project;
      };
      const made = await op("edit_project", { defaults: { imageModel: "some-maker/Old-Picture-1", finalImageModel: "some-maker/Old-Picture-1", videoModel: "Lightricks/LTX-Video" } });
      await op("edit_shot", { shotId: made.shots[1].id, startFrom: "text" });
      await op("add_reference", { kind: "style", name: "", description: "foggy blue dawn, soft light" });
      await mockImages(page);
      await mockVideos(page, (rows) => Object.assign(rows[0], { id: "Lightricks/LTX-Video", name: "LTX-Video", availableLocally: false, hasLocalData: false }));
      const screen = async (name: string) => {
        await shot(page, `film-gone-${name}`);
        expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), name).toBeLessThanOrEqual(0);
        await expect(page.locator("body")).not.toContainText(/no (picture|clip|image|video|picture or clip) model (is installed|can run)|some-maker|Lightricks\//i);
      };
      await openProject(page, project.name, "Overview");
      const models = page.getByRole("region", { name: "Models" });
      await eventually(page.getByTestId("waiting-pictures")).toContainText(GONE);
      await eventually(page.getByTestId("waiting-clips")).toContainText(NOT_HERE);
      const picker = models.getByLabel("Pictures");
      await expect(picker).toBeEnabled();
      await expect(picker.locator("option:checked")).toHaveText("Old-Picture-1 (no longer offered)");
      await expect(picker.locator("option", { hasText: "Iris-3B Turbo" })).toHaveCount(1); // another to pick
      await expect(models.getByLabel("Clips").locator("option:checked")).toHaveText("LTX-Video (not installed)");
      await page.getByTestId("waiting-pictures").scrollIntoViewIfNeeded();
      await screen("models");
      await eventually(page.getByRole("region", { name: "What it takes" })).toContainText(GONE);
      await openProjectTab(page, "Style");
      await eventually(page.locator("[data-flow-step=style]")).toContainText(GONE);
      await screen("style");
      for (const [step, sentence] of [["Pictures", GONE], ["Clips", NOT_HERE]] as const) {
        await openProjectTab(page, step);
        await eventually(page.getByText(sentence)).toHaveCount(1);
        await page.getByText(sentence).scrollIntoViewIfNeeded();
        await screen(step.toLowerCase());
      }
      await page.locator(".project-shell__actions").getByRole("button", { name: /Do the rest for me/ }).click();
      const dialog = page.getByTestId("rest-dialog");
      await eventually(dialog).toContainText(GONE);
      await eventually(dialog).toContainText(NOT_HERE);
      await dialog.getByText(GONE).scrollIntoViewIfNeeded();
      await screen("do-the-rest");
      // Another one is chosen on Overview: the button closes the dialog and opens the models there.
      await dialog.getByRole("button", { name: "Go to Overview" }).click();
      await expect(dialog).toHaveCount(0);
      await eventually(page.getByRole("region", { name: "Models" })).toBeVisible();
    });
  });
}
