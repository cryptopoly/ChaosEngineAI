import { test, expect } from "./fixtures";
import type { Page, Route } from "@playwright/test";
import { CHAT_MODEL, mockChat, savedThread, scriptStream, sentBodies } from "./chatMocks";
import { answerAppConfirm, goTo, openChatSettings, openTab } from "./helpers";
import { mockVoiceApi, speakAnswer } from "./voiceMocks";

// The microphone is on only while the page shows it, and nothing a person spoke, typed or queued is lost by a click
// (SND-01, SND-02, SND-05, SND-07, SND-08, SND-19). The microphone is Chromium's fake one, every engine answer is mocked here: no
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
  const items: Record<string, Record<string, unknown>> = {};
  const seen = { sent: [] as string[], fail: 0, failSaves: 0, patches: [] as unknown[], items };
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
    if (!items[id]) return route.fulfill({ status: 404, json: { detail: "Item not found." } });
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

/** Start or stop the dictation of Chat from the keyboard. */
async function pressMic(page: Page) {
  await page.locator(".composer-mic__button").focus();
  await page.keyboard.press("Enter");
}

test("a dictation is not sent by itself into another chat that was opened before its text came", async ({ page }) => {
  await watchMic(page);
  await scriptStream(page);
  await mockVoiceApi(page, { ready: true, autoSend: true });
  await mockChat(page, { sameSettings: true, otherThreads: [savedThread("pc", { id: "session-boats", title: "Boat hire" })] });
  let bringText = async () => {};
  await page.route("**/api/voice/transcribe", (route) => {
    bringText = () => route.fulfill({ json: { text: "Only for the trip.", ...transcript } });
  });
  await goTo(page, "Chat", "Chat");
  const title = page.locator(".thread-title");
  await expect(title).toContainText("Trip plan");
  await expect(page.getByText(CHAT_MODEL).first()).toBeVisible();
  await pressMic(page);
  await expect(page.locator(".composer-mic__time")).toHaveText("0:01");
  const asked = page.waitForRequest("**/api/voice/transcribe");
  await pressMic(page);
  await asked;
  await page.getByRole("button", { name: /Boat hire/ }).first().click();
  await expect(title).toContainText("Boat hire");
  await bringText();

  // The text is there to be looked at; it goes when Send is pressed, once.
  await expect(page.locator(".composer textarea")).toHaveValue("Only for the trip.");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
  expect((await sentBodies(page))[0]).toMatchObject({ prompt: "Only for the trip.", sessionId: "session-boats" });
});

test("a dictation is sent by itself into the chat it was spoken in", async ({ page }) => {
  await watchMic(page);
  await scriptStream(page);
  await mockVoiceApi(page, { ready: true, autoSend: true });
  await mockChat(page, { sameSettings: true });
  await mockTranscribe(page);
  await goTo(page, "Chat", "Chat");
  await expect(page.getByText(CHAT_MODEL).first()).toBeVisible();
  await pressMic(page);
  await expect(page.locator(".composer-mic__time")).toHaveText("0:01");
  await pressMic(page);
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
  expect((await sentBodies(page))[0]).toMatchObject({ sessionId: "session-phase5" });
});

test("Escape that closes a menu in Chat leaves a dictation running, and the next one drops it", async ({ page }) => {
  await watchMic(page);
  await mockVoiceApi(page, { ready: true });
  const seen = await mockTranscribe(page);
  await goTo(page, "Chat", "Chat");
  await pressMic(page);
  const clock = page.locator(".composer-mic__time");
  await expect(clock).toHaveText("0:01");
  const settings = page.getByRole("dialog", { name: "Chat settings" });
  await openChatSettings(page);
  await page.keyboard.press("Escape");
  await expect(settings).toHaveCount(0);
  await page.locator(".voice-popover").getByRole("button").first().click();
  const voice = page.locator(".voice-popover__panel");
  await expect(voice).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(voice).toHaveCount(0);
  await expect(clock).toBeVisible();
  expect((await mic(page)).on).toBe(1);
  await page.keyboard.press("Escape");
  await expect(clock).toHaveCount(0);
  await expect.poll(async () => (await mic(page)).on).toBe(0);
  expect(seen.sent).toHaveLength(0);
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

for (const width of [1280, 390]) {
  test(`a clip that is done takes the focus, is said and is in view at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 740 });
    await mockVoiceApi(page, { speakVoice: "qwen3:Ryan" });
    let answer = async () => {};
    await page.route("**/api/voice/speak", (route) => {
      answer = () => route.fulfill({ json: speakAnswer({ kind: "preset", voice: "qwen3:Ryan" }) });
    });
    let saved = 0;
    await page.route("**/api/voice/library/speech", (route) => route.fulfill({ json: { id: `speech-${++saved}` } }));
    await goTo(page, "Voice", "Studio");
    await openStudio(page, "Speak");
    await page.getByLabel("Text to speak").fill("First part.\n\nSecond part.");
    const generate = page.getByRole("button", { name: /^Generate audio/ });
    const said = page.locator(".voice-speak__generate").getByRole("status");
    const clip = page.locator(".voice-studio__result");
    for (const clips of [1, 2]) {
      await generate.focus();
      for (const part of [1, 2]) {
        const asked = page.waitForRequest("**/api/voice/speak");
        if (part === 1) await page.keyboard.press("Enter");
        else await answer();
        await asked;
        await expect(page.getByRole("button", { name: "Cancel" })).toBeFocused();
        await expect(said).toHaveText("");
      }
      await answer();
      await expect(clip).toHaveCount(clips);
      await expect(said).toHaveText("Audio ready");
      await expect(clip.first()).toBeFocused();
      await expect(clip.first()).toBeInViewport({ ratio: 1 });
    }
  });
}

test("Continue says that it speaks the old text when a finished part was changed as well", async ({ page }) => {
  await mockVoiceApi(page, { speakVoice: "qwen3:Ryan" });
  const texts: string[] = [];
  await page.route("**/api/voice/speak", (route) => {
    texts.push((route.request().postDataJSON() as { text: string }).text);
    return texts.length === 2
      ? route.fulfill({ status: 500, json: { detail: "worker died", code: "worker_stopped", message: "", action: "retry", extra: null } })
      : route.fulfill({ json: speakAnswer({ kind: "preset", voice: "qwen3:Ryan" }) });
  });
  await page.route("**/api/voice/library/speech", (route) => route.fulfill({ json: { id: "speech-1" } }));
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Speak");
  const text = page.getByLabel("Text to speak");
  await text.fill("One.\n\nTwo.");
  await page.getByRole("button", { name: /^Generate audio/ }).click();
  const kept = page.locator(".voice-speak__kept");
  await expect(kept).toContainText("1 of 2 parts are finished and kept.");
  const old = kept.getByText("so Continue speaks the text as it was when you started");
  await expect(old).toHaveCount(0);
  await text.fill("One.\n\nTwo, mended.");
  await expect(old).toHaveCount(0);
  await text.fill("One, mended.\n\nTwo, mended.");
  await expect(old).toBeVisible();
  await kept.getByRole("button", { name: "Continue from part 2" }).click();
  await expect(page.locator(".voice-studio__result")).toHaveCount(1);
  expect(texts).toEqual(["One.", "Two.", "Two."]);
});

/** Record one transcript in Transcribe; it opens in the editor. */
async function recordTranscript(page: Page) {
  await goTo(page, "Voice", "Studio");
  await openStudio(page, "Transcribe");
  await record(page).click();
  await expect(page.locator(".voice-drop").getByRole("timer")).toHaveText("0:01");
  await stop(page).click();
  await expect(row(page)).toContainText("Done");
}

test("a transcript that was deleted elsewhere says so when it is changed, and Discard lets it go", async ({ page }) => {
  await watchMic(page);
  await mockVoiceApi(page, { ready: true });
  const seen = await mockTranscribe(page);
  await recordTranscript(page);
  for (const id of Object.keys(seen.items)) delete seen.items[id];
  const title = page.locator(".voice-editor__title");
  await title.fill("Interview");
  const box = page.locator(".voice-editor__not-saved");
  await expect(box).toContainText("This transcript was deleted from the Library, so your changes cannot be saved.");
  await expect(box.getByRole("button", { name: "Try again" })).toHaveCount(0);
  await expect(title).toHaveValue("Interview");
  await box.getByRole("button", { name: "Discard" }).click();
  await expect(page.locator(".voice-editor")).toHaveCount(0);
  await expect(row(page)).toHaveCount(0);
});

const film = (id: string, projectId: string | null) => ({
  id, kind: "speech", title: `Clip ${id}`, preview: "", createdAt: 1_790_000_000, updatedAt: 1_790_000_000, audio: ".wav",
  speakers: {}, speakerCount: 0, durationS: 1, projectId, projectName: projectId && "Harbour film",
});

test("Delete selected in the Voice Library deletes only what the project filter shows", async ({ page }) => {
  await mockVoiceApi(page);
  let items = [film("a", "p1"), film("b", "p1"), film("c", null)];
  await page.route(/\/api\/voice\/library(\?.*)?$/, (route) => route.fulfill({ json: { items } }));
  const asked: string[][] = [];
  await page.route("**/api/voice/library/delete", (route) => {
    const { ids } = route.request().postDataJSON() as { ids: string[] };
    asked.push(ids);
    items = items.filter((item) => !ids.includes(item.id));
    return route.fulfill({ json: { deleted: ids } });
  });
  await goTo(page, "Voice", "Library");
  for (const { title } of items) await page.getByRole("checkbox", { name: `Select ${title}` }).check();
  await expect(page.getByRole("button", { name: "Delete selected (3)" })).toBeVisible();
  await page.locator(".gallery-toolbar").getByRole("button", { name: /^Filters/ }).click();
  await page.locator(".project-filter__button").click();
  await page.getByRole("listbox", { name: "Project" }).getByRole("option", { name: /Harbour film/ }).click();
  await page.getByRole("button", { name: "Delete selected (2)" }).click();
  expect(await answerAppConfirm(page, true)).toContain("Delete 2 items");
  await expect.poll(() => asked.map((ids) => [...ids].sort())).toEqual([["a", "b"]]);
});

test("a transcript that is deleted in the Library is not left open in Transcribe", async ({ page }) => {
  await watchMic(page);
  await mockVoiceApi(page, { ready: true });
  const seen = await mockTranscribe(page);
  await recordTranscript(page);
  await expect(page.locator(".voice-editor")).toBeVisible();
  const listed = () => Object.values(seen.items).map((item) => ({ ...film(String(item.id), null), kind: "transcript", title: "Recording" }));
  await page.route(/\/api\/voice\/library(\?.*)?$/, (route) => route.fulfill({ json: { items: listed() } }));
  await page.route("**/api/voice/library/delete", (route) => {
    const { ids } = route.request().postDataJSON() as { ids: string[] };
    for (const id of ids) delete seen.items[id];
    return route.fulfill({ json: { deleted: ids } });
  });
  await openTab(page, "Voice", "Library");
  await page.getByRole("checkbox", { name: "Select Recording" }).check();
  await page.getByRole("button", { name: "Delete selected (1)" }).click();
  await answerAppConfirm(page, true);
  await expect(page.getByRole("checkbox", { name: "Select Recording" })).toHaveCount(0);
  await openTab(page, "Voice", "Studio");
  await openStudio(page, "Transcribe");
  await expect(page.getByText("Finished transcripts open here and are kept in the Library.")).toBeVisible();
  await expect(row(page)).toHaveCount(0);
});
