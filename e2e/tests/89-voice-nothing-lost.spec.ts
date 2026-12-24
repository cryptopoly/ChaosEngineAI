import { test, expect } from "./fixtures";
import type { Page, Route } from "@playwright/test";
import { goTo, openTab } from "./helpers";
import { mockVoiceApi, speakAnswer } from "./voiceMocks";

// The microphone is on only while the page shows it, and nothing a person spoke, typed or queued is lost by a click
// (SND-01, SND-02, SND-05, SND-08). The microphone is Chromium's fake one, every engine answer is mocked here: no
// model runs, nothing is downloaded and no real microphone is opened.

test.use({
  launchOptions: { args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"] },
  permissions: ["microphone"],
});

interface MicWatch {
  asked: number;
  hold: boolean;
  waiting: Array<() => void>;
  streams: MediaStream[];
}

/** Count what the page asks of the microphone; with ``hold`` it answers when the test lets it. */
async function watchMic(page: Page, hold = false) {
  await page.addInitScript((slow) => {
    const mic: MicWatch = { asked: 0, hold: slow, waiting: [], streams: [] };
    (window as unknown as { __mic: MicWatch }).__mic = mic;
    const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      mic.asked += 1;
      if (mic.hold) await new Promise<void>((resolve) => mic.waiting.push(resolve));
      const stream = await real(constraints);
      mic.streams.push(stream);
      return stream;
    };
  }, hold);
}
const mic = (page: Page) =>
  page.evaluate(() => {
    const { asked, streams } = (window as unknown as { __mic: MicWatch }).__mic;
    return { asked, opened: streams.length, on: streams.filter((s) => s.getTracks().some((track) => track.readyState === "live")).length };
  });
const letMicAnswer = (page: Page) =>
  page.evaluate(() => {
    const watch = (window as unknown as { __mic: MicWatch }).__mic;
    watch.hold = false;
    watch.waiting.splice(0).forEach((answer) => answer());
  });

const transcript = { language: "en", segments: [{ start: 0, end: 1, text: "Hello from the microphone." }], durationS: 1, model: "m", seconds: 0.4 };

/** Answer transcriptions; ``fail`` turns the next ones into errors. Library items are kept as the backend keeps them. */
async function mockTranscribe(page: Page) {
  const seen = { sent: [] as string[], fail: 0, failSaves: 0, patches: [] as unknown[] };
  const items: Record<string, Record<string, unknown>> = {};
  await page.route("**/api/voice/transcribe", (route: Route) => {
    seen.sent.push(route.request().postDataBuffer()?.toString("latin1") ?? "");
    if (seen.fail > 0) {
      seen.fail -= 1;
      return route.abort("connectionrefused");
    }
    const id = `1790000000_0000000${seen.sent.length}`;
    items[id] = { id, kind: "transcript", title: "Recording", text: "Hello from the microphone.", createdAt: 1, updatedAt: 1, audio: null, speakers: {}, ...transcript };
    return route.fulfill({ json: { text: "Hello from the microphone.", ...transcript, libraryId: id } });
  });
  await page.route(/\/api\/voice\/library\/1790000000_\w+$/, (route) => {
    const id = route.request().url().split("/").pop() ?? "";
    if (route.request().method() === "GET") return route.fulfill({ json: items[id] });
    if (seen.failSaves > 0) {
      seen.failSaves -= 1;
      return route.fulfill({ status: 507, json: { detail: "No space left on device", code: "disk_full", message: "", action: "none", extra: null } });
    }
    const patch = route.request().postDataJSON() as Record<string, unknown>;
    seen.patches.push(patch);
    items[id] = { ...items[id], ...patch };
    return route.fulfill({ json: items[id] });
  });
  return seen;
}

async function openStudio(page: Page, tab: "Speak" | "Transcribe" | "Voices") {
  await page.getByRole("tab", { name: tab, exact: true }).click();
}

const record = (page: Page) => page.getByRole("button", { name: "Record", exact: true });
const stop = (page: Page) => page.getByRole("button", { name: "Stop recording" });
const row = (page: Page) => page.locator(".voice-queue__item");

test("a microphone that answers after the page was left is closed at once; a second click asks for no second one", async ({ page }) => {
  await watchMic(page, true);
  await mockVoiceApi(page, { ready: true });
  const seen = await mockTranscribe(page);
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Transcribe");
  await record(page).click();
  const waiting = page.locator(".voice-drop").getByRole("status");
  await expect(waiting).toContainText("Waiting for the microphone…");
  await page.getByRole("button", { name: "Waiting for the microphone…" }).click();
  expect(await mic(page)).toEqual({ asked: 1, opened: 0, on: 0 });

  await openTab(page, "Voice", "Library");
  await letMicAnswer(page);
  await expect.poll(() => mic(page)).toEqual({ asked: 1, opened: 1, on: 0 });
  expect(seen.sent).toHaveLength(0);

  // Back on the page nothing runs, and Record works.
  await openTab(page, "Voice", "Studio");
  await openStudio(page, "Transcribe");
  await record(page).click();
  await expect(stop(page)).toBeVisible();
  expect((await mic(page)).on).toBe(1);
  await stop(page).click();
  await expect.poll(async () => (await mic(page)).on).toBe(0);
  await expect(row(page)).toContainText("Done");
});

test("leaving Transcribe while it records finishes the recording, and it is transcribed on another page", async ({ page }) => {
  await watchMic(page);
  await mockVoiceApi(page, { ready: true });
  const seen = await mockTranscribe(page);
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Transcribe");
  await record(page).click();
  await expect(page.locator(".voice-drop").getByRole("timer")).toHaveText("0:01");
  await openTab(page, "Voice", "Library");
  await expect.poll(async () => (await mic(page)).on).toBe(0);
  await expect.poll(() => seen.sent.length).toBe(1);
  expect(seen.sent[0]).toContain("RIFF");

  await openTab(page, "Voice", "Studio");
  await openStudio(page, "Transcribe");
  await expect(row(page)).toContainText("The recording ended when this page was left.");
  await expect(page.locator(".voice-editor")).toContainText("Hello from the microphone.");
});

test("another task of Voice Studio ends a recording of the clone form too; what was filled in and spoken is there again", async ({ page }) => {
  await watchMic(page);
  await mockVoiceApi(page, { ready: true });
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Voices");
  await page.getByRole("button", { name: "New cloned voice" }).click();
  await page.getByLabel("Speaker's name").fill("Ada Example");
  await expect(page.locator(".voice-clone__save")).toContainText("Still missing: whose voice it is, the tick under Permission, a sample of 3 to 30 seconds.");
  await record(page).click();
  await expect(page.locator(".voice-drop").getByRole("timer")).toHaveText("0:04 / 0:30", { timeout: 15_000 });
  await openStudio(page, "Speak");
  await expect.poll(async () => (await mic(page)).on).toBe(0);

  await openStudio(page, "Voices");
  await expect(page.getByLabel("Speaker's name")).toHaveValue("Ada Example");
  await expect(page.getByLabel("Your recording")).toBeVisible();
  await expect(page.locator(".voice-clone__save")).toContainText("Still missing: whose voice it is, the tick under Permission.");
});

test("a dictation in Chat that failed is kept with the reason, and Try again brings its text", async ({ page }) => {
  await watchMic(page);
  await mockVoiceApi(page, { ready: true });
  const seen = await mockTranscribe(page);
  seen.fail = 1;
  await goTo(page, "Chat", "Chat");
  const button = page.locator(".composer-mic__button");
  await button.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator(".composer-mic__time")).toHaveText("0:01");
  await page.keyboard.press("Enter");
  const kept = page.locator(".composer-mic__kept");
  await expect(kept).toContainText("The backend is not answering. Try again when the app has reconnected. Your recording is kept.");
  expect((await mic(page)).on).toBe(0);
  await kept.getByRole("button", { name: "Try again" }).click();
  await expect(kept).toHaveCount(0);
  await expect(page.locator(".composer textarea")).toHaveValue("Hello from the microphone.");
  expect(seen.sent).toHaveLength(2);
});

test("the text of Speak is there after another page and after a reload", async ({ page }) => {
  await mockVoiceApi(page);
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Speak");
  const text = page.getByLabel("Text to speak");
  await text.fill("A long story that took an hour to write.");
  await openTab(page, "Voice", "Library");
  await openTab(page, "Voice", "Studio");
  await openStudio(page, "Speak");
  await expect(text).toHaveValue("A long story that took an hour to write.");
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Speak");
  await expect(text).toHaveValue("A long story that took an hour to write.");
});

test("a long text that stopped in the middle goes on from the failed part, on another page too, with one seed", async ({ page }) => {
  await mockVoiceApi(page, { speakVoice: "qwen3:Ryan" });
  const bodies: Array<{ text: string; seed: number; runId: string }> = [];
  let failNext = false;
  let answer: () => Promise<void> = async () => {};
  await page.route("**/api/voice/speak", async (route) => {
    const body = route.request().postDataJSON() as (typeof bodies)[number];
    bodies.push(body);
    if (failNext) {
      failNext = false;
      return route.fulfill({ status: 500, json: { detail: "worker died", code: "worker_stopped", message: "", action: "retry", extra: null } });
    }
    const done = () => route.fulfill({ json: speakAnswer({ kind: "preset", voice: "qwen3:Ryan" }) });
    if (!body.text.startsWith("Three")) return done();
    answer = done;
  });
  await page.route("**/api/voice/library/speech", (route) => route.fulfill({ json: { id: "speech-1" } }));
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Speak");
  await page.getByLabel("Text to speak").fill("One. ".repeat(150) + "\n\n" + "Two. ".repeat(150) + "\n\n" + "Three. ".repeat(100));
  const generate = page.getByRole("button", { name: /^Generate audio/ });
  await expect(generate).toHaveText("Generate audio (3 parts)");
  await page.route("**/api/voice/speak/queue", (route) => route.fulfill({ json: { waiting: false, position: null, agentAhead: false, runningKind: null } }));
  await page.route("**/api/voice/speak/cancel", (route) => route.fulfill({ json: { cancelled: true } }));
  await generate.click();
  await expect.poll(() => bodies.length).toBe(3);
  await expect(page.getByRole("button", { name: "Cancel" })).toBeVisible();
  await page.getByRole("button", { name: "Cancel" }).click();
  const kept = page.locator(".voice-speak__kept");
  await expect(kept).toContainText("2 of 3 parts are finished and kept.");
  await expect(kept.getByRole("button", { name: "Save what is done" })).toBeVisible();

  failNext = true;
  await kept.getByRole("button", { name: "Continue from part 3" }).click();
  await expect(kept).toContainText("The voice worker stopped unexpectedly.");
  await kept.getByRole("button", { name: "Continue from part 3" }).click();
  await expect.poll(() => bodies.length).toBe(5);
  await openTab(page, "Voice", "Library");
  await answer();
  await openTab(page, "Voice", "Studio");
  await openStudio(page, "Speak");
  const clip = page.locator(".voice-studio__result");
  await expect(clip).toHaveCount(1);
  await expect(clip).toContainText(`Seed ${bodies[0].seed}`);
  expect(bodies.map((body) => body.text.slice(0, 3))).toEqual(["One", "Two", "Thr", "Thr", "Thr"]);
  expect(new Set(bodies.map((body) => body.seed)).size).toBe(1);
  expect(new Set(bodies.map((body) => body.runId)).size).toBe(3);
  await clip.getByRole("button", { name: "Use this seed" }).click();
  await expect(page.getByLabel(/^Seed/)).toHaveValue(String(bodies[0].seed));
});

test("a correction that could not be saved stays, with the reason, and is saved on Try again", async ({ page }) => {
  await watchMic(page);
  await mockVoiceApi(page, { ready: true });
  const seen = await mockTranscribe(page);
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Transcribe");
  await record(page).click();
  await expect(page.locator(".voice-drop").getByRole("timer")).toHaveText("0:01");
  await stop(page).click();
  const title = page.locator(".voice-editor__title");
  seen.failSaves = 100;
  await title.fill("Interview");
  const box = page.locator(".voice-editor__not-saved");
  await expect(box).toContainText("Your changes are not in the Library yet.");
  await expect(box).toContainText("The disk is full, so this could not be saved.");
  await openTab(page, "Voice", "Library");
  await openTab(page, "Voice", "Studio");
  await openStudio(page, "Transcribe");
  await expect(title).toHaveValue("Interview");
  seen.failSaves = 0;
  await box.getByRole("button", { name: "Try again" }).click();
  await expect(box).toHaveCount(0);
  await expect(page.locator(".voice-editor__save")).toHaveText("Saved to Library");
  expect(seen.patches).toEqual([{ title: "Interview" }]);
});
