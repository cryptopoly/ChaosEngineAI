import { writeFileSync } from "node:fs";
import path from "node:path";
import { deflateSync } from "node:zlib";
import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, showExperimentalTabs } from "./helpers";
import { LTX_PC, WAN_SMALL, clip, mockVideoStudio, type VideoWorld } from "./videoMocks";

// Video Studio says before, during and after a clip what is true, and Use settings brings back all of it: the vocal
// and its settings (VID-07), Run anyway (VID-09), a sentence before the log (VID-12), the progress and the time left
// (VID-16, VID-19), the picture's shape (VID-11), rounded fields (VID-17) and the vocal's length (VID-08).
// The answers to runs are the test's own; the picture and the vocal are real files the backend reads. Nothing is loaded or made.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

/** Requests to generate wait here until the test answers them. */
let runs: Route[] = [];
let progress: Record<string, unknown> = {};
test.beforeEach(() => {
  runs = [];
  progress = {};
});
test.afterEach(async () => {
  for (const route of runs) await route.abort().catch(() => undefined);
});

/** A plain RGB picture of this size, as the PNG format wants it. */
function writePicture(file: string, width: number, height: number): string {
  const crc = (data: Buffer) => {
    let value = ~0;
    for (const byte of data) {
      value ^= byte;
      for (let bit = 0; bit < 8; bit += 1) value = value & 1 ? (value >>> 1) ^ 0xedb88320 : value >>> 1;
    }
    return ~value >>> 0;
  };
  const chunk = (name: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(name), data]);
    const [length, sum] = [Buffer.alloc(4), Buffer.alloc(4)];
    length.writeUInt32BE(data.length);
    sum.writeUInt32BE(crc(body));
    return Buffer.concat([length, body, sum]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 2, 0, 0, 0], 8);
  const row = Buffer.alloc(1 + width * 3, 120);
  row[0] = 0;
  const rows = Buffer.concat(Array.from({ length: height }, () => row));
  writeFileSync(file, Buffer.concat([Buffer.from("\x89PNG\r\n\x1a\n", "latin1"), chunk("IHDR", header), chunk("IDAT", deflateSync(rows)), chunk("IEND", Buffer.alloc(0))]));
  return file;
}

/** Silence of this length, as 8 kHz 16-bit WAV. */
function writeVocal(file: string, seconds: number): string {
  const data = Buffer.alloc(8000 * 2 * seconds);
  const head = Buffer.alloc(44);
  head.write("RIFF", 0);
  head.writeUInt32LE(36 + data.length, 4);
  head.write("WAVEfmt ", 8);
  head.writeUInt32LE(16, 16);
  head.writeUInt16LE(1, 20);
  head.writeUInt16LE(1, 22);
  head.writeUInt32LE(8000, 24);
  head.writeUInt32LE(16000, 28);
  head.writeUInt16LE(2, 32);
  head.writeUInt16LE(16, 34);
  head.write("data", 36);
  head.writeUInt32LE(data.length, 40);
  writeFileSync(file, Buffer.concat([head, data]));
  return file;
}

async function openStudio(page: Page, world: VideoWorld = {}, missing: () => string[] = () => []) {
  await mockVideoStudio(page, { host: "pc", installed: [LTX_PC], clips: 1, ...world });
  await page.route("**/api/video/generate", (route) => void runs.push(route));
  await page.route("**/api/video/progress", (route) => route.fulfill({
    json: {
      progress: {
        active: false, phase: "idle", message: "", step: 0, totalSteps: 0, startedAt: 0, updatedAt: 0, elapsedSeconds: 0, runLabel: null,
        queue: { waiting: false, position: 0, agentAhead: false }, ...progress,
      },
    },
  }));
  await page.route("**/api/video/outputs/studio-clip-*", (route) => (
    /outputs\/[^/]+$/.test(route.request().url()) ? route.fulfill({ json: { artifact: clip(1), missingPictures: missing() } }) : route.fallback()
  ));
  await showExperimentalTabs(page);
  await goTo(page, "Video", "Studio");
  // The list of models is there and one is chosen.
  await expect(page.locator(".run-estimate")).toContainText("Peak", { timeout: 60_000 });
}

const prompt = (page: Page) => page.locator(".video-studio textarea").first();
const start = (page: Page) => page.locator(".run-estimate__action button.primary-button");
const dialog = (page: Page) => page.locator(".image-result-modal");
const busyLine = (page: Page) => page.locator(".video-studio .busy-indicator");
const options = (page: Page) => page.locator("#disclosure-options");

test("Use settings brings the picture, the vocal and its settings back; one that is gone is named (VID-07, VID-11, VID-08)", async ({ page }, info) => {
  const picture = writePicture(info.outputPath("tall.png"), 768, 1344);
  const vocal = writeVocal(info.outputPath("vocal.wav"), 6);
  let gone: string[] = [];
  await openStudio(page, {
    clipOverrides: { 0: { startImagePath: picture, audioPath: vocal, audioStartSeconds: 1.5, lipSyncSinging: true, lipSyncTakesAsked: 2, negativePrompt: "" } },
  }, () => gone);
  await page.getByRole("button", { name: "Use settings" }).click();
  await expect(options(page)).toHaveAttribute("open", ""); // it opens itself for a vocal
  const picker = page.locator(".lip-sync-picker");
  await expect(picker.locator("code")).toHaveText(vocal);
  const from = picker.getByRole("spinbutton");
  await expect(from).toHaveValue("1.5");
  await expect(picker.getByRole("checkbox")).toBeChecked();
  await expect(picker.getByRole("combobox").first()).toHaveValue("2");

  // The vocal is 6 s long: a start behind that is refused at its field, before a run.
  await expect(picker).toContainText("of 6.0 s");
  await expect(start(page)).toBeEnabled();
  await from.fill("9");
  await expect(picker.getByRole("alert")).toContainText("The vocal is only 6.0 s long");
  await expect(start(page)).toBeDisabled();
  await from.fill("1.5");
  await expect(start(page)).toBeEnabled();

  // The tall picture beside its name, and the clip in its shape at a click: nothing changes by itself.
  const startRow = page.locator(".video-studio__start");
  await expect(startRow.locator("img.input-image-thumb")).toBeVisible();
  await expect(startRow.getByRole("note")).toContainText("768 × 1344");
  await expect(page.getByTestId("clip-size")).toHaveText("768 × 512");
  await startRow.getByRole("button", { name: "Use the picture's shape (512 × 896)" }).click();
  await expect(startRow.getByRole("note")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "9:16" })).toHaveAttribute("aria-pressed", "true");

  // The vocal is deleted: the note names it, and the form does not keep the old one.
  gone = [vocal];
  await page.getByRole("button", { name: "Use settings" }).click();
  await expect(page.locator(".video-studio")).toContainText("Made with vocal.wav, which can no longer be found");
  await expect(picker.locator("code")).toHaveCount(0);
});

test("a clip without a vocal clears one left in the form", async ({ page }, info) => {
  const vocal = writeVocal(info.outputPath("left.wav"), 6);
  await openStudio(page, { clips: 2, clipOverrides: { 0: { audioPath: vocal, audioStartSeconds: 0 } } });
  await page.getByRole("button", { name: "Use settings" }).click();
  const picker = page.locator(".lip-sync-picker");
  await expect(picker.locator("code")).toHaveText(vocal);
  await page.locator(".studio-result__strip button").nth(1).click();
  await page.getByRole("button", { name: "Use settings" }).click();
  await expect(picker.locator("code")).toHaveCount(0);
});

test("an older clip's vocal is to be checked, also when its picture is gone; a shape the model cannot make has no button (VID-07, VID-11)", async ({ page }, info) => {
  const wide = writePicture(info.outputPath("wide.png"), 6000, 300);
  const vocal = writeVocal(info.outputPath("old.wav"), 6);
  let gone: string[] = [];
  await openStudio(page, { clipOverrides: { 0: { startImagePath: wide, audioPath: vocal } } }, () => gone);
  const result = page.locator(".video-studio__result-note");
  await page.getByRole("button", { name: "Use settings" }).click();
  await expect(result).toContainText("saved before the app kept where in the vocal it starts");
  await expect(result).not.toContainText("can no longer be found");
  const startRow = page.locator(".video-studio__start");
  await expect(startRow.getByRole("note")).toContainText("The picture (6000 × 300) has another shape than the clip (768 × 512)");
  await expect(startRow.getByRole("button", { name: /Use the picture's shape/ })).toHaveCount(0);

  gone = [wide];
  await page.getByRole("button", { name: "Use settings" }).click();
  await expect(result).toContainText("Made with wide.png, which can no longer be found");
  await expect(result).toContainText("saved before the app kept where in the vocal it starts");
  await expect(startRow.getByRole("note")).toHaveCount(0);
});

test("Use settings leaves the negative prompt empty for a clip made without one", async ({ page }) => {
  await openStudio(page, {
    installed: [WAN_SMALL], clips: 2,
    clipOverrides: { 0: { modelId: WAN_SMALL, negativePrompt: null }, 1: { modelId: WAN_SMALL, negativePrompt: "blurry" } },
  });
  await options(page).locator("summary").click();
  const negative = options(page).locator("label").filter({ hasText: "Negative prompt" }).getByRole("textbox");
  await expect(negative).not.toHaveValue(""); // the model's default
  const useClip = async (n: number) => {
    await page.locator(".studio-result__strip button").nth(n).click();
    await page.getByRole("button", { name: "Use settings" }).click();
  };
  await useClip(0);
  await expect(negative).toHaveValue("");
  await useClip(1);
  await expect(negative).toHaveValue("blurry");
  await useClip(0);
  await expect(negative).toHaveValue("");
});

test("a run says its step and the time left, and a refusal for free memory offers Run anyway (VID-16, VID-19, VID-09)", async ({ page }) => {
  await openStudio(page);
  await prompt(page).fill("a red kite");
  await start(page).click();
  await expect.poll(() => runs.length).toBe(1);
  const began = Date.now() / 1000;
  const { runId } = runs[0].request().postDataJSON() as { runId: string };
  const step = (n: number, at: number) => ({
    active: true, runId, phase: "diffusing", message: "Denoising", step: n, totalSteps: 8, startedAt: began, updatedAt: began + at, elapsedSeconds: at, runLabel: "LTX",
  });
  progress = step(1, 1200);
  await expect(busyLine(page)).toContainText("step 1 of 8", { timeout: 15_000 });
  await expect(busyLine(page)).not.toContainText("left");
  progress = step(2, 2200);
  await expect(busyLine(page)).toContainText("step 2 of 8 · about 1 h 40 min left", { timeout: 15_000 });
  await expect(dialog(page)).toContainText("about 1 h 40 min left");

  progress = {};
  const refuse = (key: string) => runs[runs.length - 1].fulfill({
    status: 409, json: { detail: { message: "Not enough memory.", localized: "Not enough memory.", say: { key, name: "LTX-2.3", need: 26, free: 12, total: 24 } } },
  });
  await refuse("modelFree");
  const note = dialog(page).locator(".clip-failure");
  await expect(note).toContainText("only 12 GB is free");
  await expect(note).toContainText("You can run it anyway");
  await expect(note).not.toContainText("Adjust the prompt");
  await dialog(page).getByRole("button", { name: "Run anyway" }).click();
  await expect.poll(() => runs.length).toBe(2);
  expect((runs[0].request().postDataJSON() as { runAnyway?: boolean }).runAnyway ?? false).toBe(false);
  expect(runs[1].request().postDataJSON()).toMatchObject({ runAnyway: true, prompt: "a red kite" });
  await refuse("modelTotal");
  await expect(note).toContainText("24 GB in all");
  await expect(dialog(page).getByRole("button", { name: "Run anyway" })).toHaveCount(0);

  // An engine's log stays behind Technical details, and its long words do not widen the dialog.
  await dialog(page).getByRole("button", { name: "Try again" }).click();
  await expect.poll(() => runs.length).toBe(3);
  await runs[2].fulfill({ status: 500, json: { detail: `Video generation failed for Some/Repo: Error(s) in loading\n${"transformer_blocks.0.attn1.".repeat(60)}` } });
  await expect(note).toContainText("The engine stopped with an error before the clip was finished.");
  await expect(note.locator("pre")).toBeHidden();
  await note.getByText("Technical details").click();
  await expect(note.locator("pre")).toBeVisible();
  expect(await dialog(page).evaluate((box) => box.scrollWidth - box.clientWidth)).toBeLessThanOrEqual(1);
});

test("a number is limited and rounded when its field is left, with the model's own step (VID-17)", async ({ page }) => {
  await openStudio(page);
  await options(page).locator("summary").click();
  const field = (name: string) => page.locator(".image-field-grid label").filter({ hasText: name }).getByRole("spinbutton");
  const type = async (name: string, value: string, kept: string) => {
    await field(name).fill(value);
    await expect(field(name)).toHaveValue(value); // while it is typed, nothing moves
    await field(name).blur();
    await expect(field(name)).toHaveValue(kept);
  };
  await type("FPS", "240", "60");
  await type("Width", "777", "768");
  await type("Height", "20000", "1280");
  await expect(field("Width")).toHaveValue("768"); // the other side stays
  await type("Height", "501", "512");
  await type("Frames", "100", "97");
  await expect(page.getByTestId("clip-size")).toHaveText("768 × 512");
  await expect(page.getByRole("group", { name: "Resolution" }).locator('[aria-pressed="true"]')).toHaveCount(0);
});

test.describe("beside a graphics card the line names its memory (VID-23)", () => {
  let asked: string[] = [];
  test.beforeEach(async ({ page }) => {
    asked = [];
    await page.route("**/api/busy-advice*", (route) => {
      asked.push(new URL(route.request().url()).searchParams.get("footprintGb") ?? "");
      return route.fulfill({ json: { advice: null } });
    });
  });

  test("the RAM is asked about only for what the model keeps there", async ({ page }) => {
    await openStudio(page, { vramGb: 24, installed: [LTX_PC] });
    await expect(page.locator(".run-estimate")).toContainText("Peak 22.5 GB of 24 GB graphics memory");
    await expect.poll(() => asked).toContain("26");
    expect(asked).not.toContain("22.5");
  });

  test("where the card alone rules the model out there is no second figure", async ({ page }) => {
    await openStudio(page, { vramGb: 12, installed: [WAN_SMALL], clips: 0 });
    await expect(page.locator(".run-estimate")).toContainText(/Peak [\d.]+ GB of 12 GB graphics memory/);
    expect(asked).not.toContain("15"); // what this model keeps in RAM; another row can be asked about before this one is chosen
    expect(asked).not.toContain("16.7");
  });
});
