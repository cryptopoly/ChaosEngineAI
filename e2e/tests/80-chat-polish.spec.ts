import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { CHAT_MODEL, PC_LIBRARY, loadedModel, mockChat, push, savedThread, scriptStream, sentBodies, type ChatWorld } from "./chatMocks";
import { API_BASE, goTo } from "./helpers";
import { mockVoiceApi } from "./voiceMocks";

// Chat review 2026-12-22: which model answers, Cancel load, Undo for a message, and two chats at once. No model runs:
// the chat stream is a scripted one and the workspace is mocked (as in spec 78).

type Message = { id?: string; role: string; text: string; metrics?: null };

const said = (id: string, text: string): Message => ({ id, role: "user", text, metrics: null });
const answer = (id: string, text: string): Message => ({ id: `${id}-reply`, role: "assistant", text, metrics: null });
const chat = (id: string, title: string, messages: Message[], over: Record<string, unknown> = {}) => ({ ...savedThread("pc"), id, title, messages, ...over });

const BOATS = chat("session-boats", "Boat hire", [said("b1", "What does a boat cost?"), answer("b1", "About ninety a day.")]);

const bubbles = (page: Page) => page.locator(".message-bubble");
const banner = (page: Page) => page.locator(".error-banner");
const modelButton = (page: Page) => page.locator(".composer-model__button");
const draft = (page: Page) => page.locator(".composer-input-wrap textarea");
const sendButton = (page: Page) => page.getByRole("button", { name: "Send", exact: true });
const stopButton = (page: Page) => page.getByRole("button", { name: "Stop", exact: true });
const notice = (page: Page) => page.locator(".chat-undo-toast");
const row = (page: Page, title: string) => page.locator(".session-row").filter({ hasText: title });

/** Open Chat. Returns the ids of the chats whose reply was cancelled. */
async function openChat(page: Page, world: ChatWorld = {}) {
  const cancelled: string[] = [];
  await scriptStream(page);
  world.sameSettings ??= true;
  await mockChat(page, world); // the same object: a test changes what is saved by changing it
  await page.route("**/api/chat/generate/*/cancel", (route) => {
    cancelled.push(route.request().url().split("/generate/")[1].split("/")[0]);
    return route.fulfill({ json: { cancelled: true, wasActive: true } });
  });
  await page.route("**/api/chat/studio/sessions/*/turn", (route) => route.fulfill({ json: { running: false, plans: [] } }));
  await goTo(page, "Chat", "Chat");
  return cancelled;
}

async function send(page: Page, text: string, nth = 1) {
  await draft(page).fill(text);
  await sendButton(page).click();
  await expect.poll(async () => (await sentBodies(page)).length).toBe(nth);
}

test.describe("wide window", () => {
  test.use({ viewport: { width: 1400, height: 900 } });

  test("SC-16: a new thread takes the loaded model, so its first message loads nothing", async ({ page }) => {
    const other = PC_LIBRARY[1].name;
    await openChat(page, { thread: false, otherThreads: [{ ...BOATS, model: "Mock Coder 14B", modelRef: other, canonicalRepo: other }] });
    const loads: unknown[] = [];
    await page.route("**/api/models/load", (route) => {
      loads.push(route.request().postDataJSON());
      return route.fulfill({ json: { runtime: loadedModel("pc") } });
    });
    await expect(modelButton(page)).toContainText("Mock Coder 14B");
    await page.getByRole("button", { name: "New thread", exact: true }).click();
    await expect(modelButton(page)).toContainText(CHAT_MODEL);
    await expect(modelButton(page).locator(".composer-model__dot--ready")).toBeVisible();
    await send(page, "Hello");
    expect((await sentBodies(page))[0]).toMatchObject({ prompt: "Hello", modelRef: PC_LIBRARY[0].name });
    expect(loads).toEqual([]);
  });

  test("SC-10, SC-15: with no thread the page names the model that loads; Cancel load is in view and is not an error", async ({ page }) => {
    const world: ChatWorld = { loaded: false, thread: false };
    await openChat(page, world);
    let answerLoad: (answer: { status?: number; json: unknown }) => void = () => undefined;
    await page.route("**/api/models/load", async (route) => {
      const answered = await new Promise<{ status?: number; json: unknown }>((resolve) => { answerLoad = resolve; });
      await route.fulfill(answered);
    });
    let unloads = 0;
    await page.route("**/api/models/unload", async (route) => {
      unloads += 1;
      await route.fulfill({ json: { runtime: { state: "idle", loadedModel: null, serverReady: false, activeRequests: 0, requestsServed: 0 } } });
      answerLoad({ status: 500, json: { detail: "Model load cancelled." } });
    });
    const load = async () => {
      await modelButton(page).click();
      const dialog = page.getByRole("dialog", { name: "Select model" });
      await dialog.getByText("mock/tiny-2b-GGUF").first().click();
      await dialog.locator(".modal-footer .primary-button").click();
      await expect(dialog).toBeHidden();
    };
    const thread = page.locator(".chat-thread");
    const cancel = page.getByRole("button", { name: "Cancel load" });

    await expect(thread).toContainText("Choose a model to start chatting");
    await expect(cancel).toHaveCount(0);
    await load();
    await expect(modelButton(page)).toContainText(/tiny-2b/i);
    await expect(thread).toContainText(/Loading .*tiny-2b.*\.\.\./i);
    await expect(thread).not.toContainText("Choose a model");
    await expect(cancel).toBeInViewport();
    await cancel.click();
    await expect(cancel).toHaveCount(0);
    expect(unloads).toBe(1);
    await expect(thread).toContainText("Choose a model to start chatting");
    await expect(banner(page)).toHaveCount(0);

    // And once a load went through, the composer names what is loaded.
    await load();
    await expect(cancel).toBeVisible();
    world.loaded = true;
    answerLoad({ json: { runtime: { ...loadedModel("pc"), serverReady: true, activeRequests: 0, requestsServed: 0 } } });
    await expect(modelButton(page)).toContainText(CHAT_MODEL);
    await expect(modelButton(page).locator(".composer-model__dot--ready")).toBeVisible();
    await expect(thread).toContainText("Send a message to start the conversation.");
  });

  test("SC-15: one cancel ends the load, however often Cancel load and Stop are clicked", async ({ page }) => {
    // The thread's model is not the loaded one, so its message loads it first.
    const other = PC_LIBRARY[1].name;
    await openChat(page, { thread: false, otherThreads: [{ ...BOATS, model: "Mock Coder 14B", modelRef: other, canonicalRepo: other }] });
    const asked: string[] = [];
    let endLoad = () => undefined as void;
    await page.route("**/api/models/load", async (route) => {
      await new Promise<void>((resolve) => { endLoad = resolve; });
      await route.fulfill({ status: 500, json: { detail: "Model load cancelled." } });
    });
    await page.route("**/api/models/load/cancel", async (route) => {
      asked.push("cancel");
      await route.fulfill({ json: { cancelled: true } });
    });
    let loadEnded = Promise.resolve();
    await page.route("**/api/models/unload", async (route) => {
      asked.push("unload");
      await loadEnded; // as the backend does
      await route.fulfill({ json: { runtime: loadedModel("pc") } });
    });
    const cancel = page.getByRole("button", { name: "Cancel load" });
    const cancelling = page.getByRole("button", { name: "Cancelling..." });
    const loading = async () => {
      loadEnded = page.waitForResponse("**/api/models/load").then(() => undefined);
      await draft(page).fill("And two days?");
      await sendButton(page).click();
      await expect(cancel).toBeEnabled();
    };
    const ended = async () => {
      endLoad();
      await expect(cancel.or(cancelling)).toHaveCount(0);
      await expect(draft(page)).toHaveValue("And two days?");
      await expect(banner(page)).toHaveCount(0);
    };

    await loading();
    await cancel.dblclick();
    await expect(cancelling).toBeDisabled();
    await stopButton(page).click();
    await expect(stopButton(page)).toHaveCount(0);
    await ended();
    expect(asked).toEqual(["unload"]);

    await loading();
    await stopButton(page).click();
    await expect(cancelling).toBeDisabled();
    await ended();
    expect(asked).toEqual(["unload", "cancel"]);

    await loading(); // the next load can be cancelled again
    await cancel.click();
    await ended();
    expect(asked).toEqual(["unload", "cancel", "unload"]);
    expect(await sentBodies(page)).toEqual([]);
  });

  /** A saved thread of two questions, changed as the backend does it (tests/test_chat_sessions_kept.py). */
  async function openTrip(page: Page) {
    let saved = [said("m0", "Where do we park?"), answer("m0", "Behind the net loft."), said("m2", "And the boats?"), answer("m2", "At nine.")];
    const world: ChatWorld = { thread: false, otherThreads: [chat("session-1", "Trip", saved)] };
    const asked: unknown[] = [];
    await page.clock.install();
    await openChat(page, world);
    await page.clock.pauseAt(Date.now() + 60_000); // the notice goes when a test says so, not when the computer is slow
    const keep = (change: (messages: Message[]) => Message[]) => {
      saved = change(saved);
      world.otherThreads = [chat("session-1", "Trip", saved)];
      return world.otherThreads[0];
    };
    await page.route("**/api/chat/sessions/session-1", async (route) => {
      const body = route.request().postDataJSON() as { deleteMessage?: string; restoreMessage?: { message: Message; before: string[] } };
      asked.push(body);
      const back = body.restoreMessage;
      await route.fulfill({ json: { session: keep((messages) => {
        if (!back) return messages.filter((m) => m.id !== body.deleteMessage);
        const at = messages.findIndex((m) => m.id === back.before.at(-1)) + 1;
        return [...messages.slice(0, at), back.message, ...messages.slice(at)];
      }) } });
    });
    const remove = (n: number) => bubbles(page).nth(n).getByRole("button", { name: "Delete message" }).click();
    const retry = (n: number) => bubbles(page).nth(n).getByRole("button", { name: "Retry response" }).click();
    return { keep, asked, remove, retry };
  }

  test("SC-18: a deleted message has Undo, which puts it back at its place after a new message too", async ({ page }) => {
    const { keep, asked, remove } = await openTrip(page);

    await remove(1);
    await expect(notice(page)).toContainText("Message deleted");
    await expect(bubbles(page)).toHaveCount(3);
    await send(page, "Any food?");
    await push(page, [{ token: "Chips " }]);
    await expect(bubbles(page).last()).toContainText("Chips");
    await notice(page).getByRole("button", { name: "Undo" }).click();
    await expect(notice(page)).toHaveCount(0);
    await expect(draft(page)).toBeFocused();
    await expect(bubbles(page)).toHaveCount(6); // while the reply is written
    await expect(bubbles(page).nth(1)).toContainText("Behind the net loft.");
    await push(page, [{ token: "and tea." }]);
    await expect(bubbles(page).last()).toContainText("Chips and tea.");
    expect(asked).toMatchObject([{ deleteMessage: "m0-reply" }, { restoreMessage: { message: { id: "m0-reply" }, before: ["m0"] } }]);
    await push(page, [{ done: true, assistant: {}, runtime: loadedModel("pc"),
      session: keep((messages) => [...messages, said("m4", "Any food?"), answer("m4", "Chips and tea.")]) }], true);
    await expect(stopButton(page)).toHaveCount(0);
    await expect(bubbles(page)).toHaveCount(6);

    // Left alone, the notice goes and the message stays deleted, also after a reload.
    await remove(3);
    await expect(notice(page)).toBeVisible();
    await page.clock.fastForward(9000);
    await expect(notice(page)).toHaveCount(0);
    await goTo(page, "Chat", "Chat");
    await expect(bubbles(page).last()).toContainText("Chips and tea.");
    await expect(bubbles(page)).toHaveCount(5);
    await expect(page.getByText("At nine.")).toHaveCount(0);
  });

  test("SC-18: a Retry that takes the message before it away takes Undo too, and one after it does not", async ({ page }) => {
    const { keep, remove, retry } = await openTrip(page);
    const done = (change: (messages: Message[]) => Message[]) => push(page, [{ done: true, assistant: {}, runtime: loadedModel("pc"), session: keep(change) }], true);
    const words = async (text: string) => {
      await push(page, [{ token: text }]);
      await expect(bubbles(page).last()).toContainText(text);
    };

    // The last reply is deleted and its question asked again. Without a word, all is as it was, Undo too.
    await remove(3);
    await expect(notice(page)).toBeVisible();
    await retry(2);
    await expect(stopButton(page)).toBeVisible();
    await expect(notice(page)).toHaveCount(0);
    await push(page, [{ done: true, cancelled: true, assistant: {}, runtime: loadedModel("pc"), session: keep((messages) => messages) }], true);
    await expect(stopButton(page)).toHaveCount(0);
    await expect(notice(page)).toBeVisible();
    await retry(2);
    await words("At ten.");
    await expect(notice(page)).toHaveCount(0);
    await done((messages) => [...messages.slice(0, 2), said("m3", "And the boats?"), answer("m3", "At ten.")]);
    await expect(stopButton(page)).toHaveCount(0);
    await expect(notice(page)).toHaveCount(0);

    // A reply before the question that is asked again keeps its place.
    await remove(1);
    await retry(2);
    await words("At noon.");
    await expect(notice(page)).toBeVisible();
    await done((messages) => [messages[0], said("m4", "And the boats?"), answer("m4", "At noon.")]);
    await expect(stopButton(page)).toHaveCount(0);
    await notice(page).getByRole("button", { name: "Undo" }).click();
    await expect(bubbles(page)).toHaveCount(4);
    await expect(bubbles(page).nth(1)).toContainText("Behind the net loft.");

    // The last reply is deleted, and an earlier one written again in the place of all that follows.
    await remove(3);
    await expect(notice(page)).toBeVisible();
    await retry(1);
    await page.getByRole("alertdialog").getByRole("button", { name: "Retry", exact: true }).click();
    await words("In the yard.");
    await expect(notice(page)).toHaveCount(0);
    await done(() => [said("m5", "Where do we park?"), answer("m5", "In the yard.")]);
    await expect(stopButton(page)).toHaveCount(0);
    await expect(bubbles(page)).toHaveCount(2);
    await expect(notice(page)).toHaveCount(0);
  });

  test("while another chat's reply is written, this one says so, leads there and has no Stop for it", async ({ page }) => {
    const cancelled = await openChat(page, { otherThreads: [BOATS] });
    await send(page, "And where do we park?");
    await push(page, [{ token: "Behind the " }]);
    await expect(stopButton(page)).toBeVisible();

    await row(page, "Boat hire").locator(".session-button").click();
    await expect(bubbles(page).last()).toContainText("About ninety a day.");
    const line = page.locator(".composer-other-chat");
    await expect(line).toContainText('"Trip plan for the harbour shoot" is writing a reply. You can send here when it is done.');
    await expect(stopButton(page)).toHaveCount(0);
    await page.keyboard.press("Escape");
    await draft(page).fill("And two days?");
    await expect(sendButton(page)).toBeDisabled();
    await draft(page).press("Enter");
    expect(await sentBodies(page)).toHaveLength(1);
    expect(cancelled).toEqual([]);

    await line.getByRole("button", { name: "Go to that chat" }).click();
    await expect(bubbles(page).last()).toContainText("Behind the");
    await expect(draft(page)).toBeFocused();
    await expect(line).toHaveCount(0);
    await stopButton(page).click();
    await expect.poll(() => cancelled).toEqual(["session-phase5"]);
    await row(page, "Boat hire").locator(".session-button").click();
    await expect(sendButton(page)).toBeEnabled();
  });

  test("a chat deleted while it writes stays gone when its reply ends and another chat still writes", async ({ page }) => {
    await page.clock.install();
    const world: ChatWorld = { thread: false, otherThreads: [chat("session-1", "Trip", [said("m0", "Where?"), answer("m0", "Here.")]), BOATS] };
    const cancelled = await openChat(page, world);
    await page.route("**/api/chat/sessions/session-1", async (route) => {
      world.otherThreads = [BOATS];
      await route.fulfill({ status: 204, body: "" });
    });
    // A retried reply: Stop waits for its last event, so it still comes.
    const again = async (nth: number) => {
      await bubbles(page).last().getByRole("button", { name: "Retry response" }).click();
      await expect.poll(async () => (await sentBodies(page)).length).toBe(nth);
    };
    await row(page, "Trip").locator(".session-button").click();
    await again(1);
    await push(page, [{ token: "There" }]);
    await row(page, "Boat hire").locator(".session-button").click();
    await again(2);
    await push(page, [{ token: "Eighty" }]);
    await row(page, "Trip").hover();
    await page.getByRole("button", { name: 'Delete "Trip"' }).click();
    await page.clock.fastForward(9000);
    await expect.poll(() => cancelled).toEqual(["session-1"]);
    await push(page, [{ done: true, cancelled: true, assistant: {}, runtime: loadedModel("pc"),
      session: chat("session-1", "Trip", [said("n", "Where?"), answer("n", "There")]) }], true, 0);
    await push(page, [{ token: " a day." }]);
    await expect(bubbles(page).last()).toContainText("Eighty a day.");
    await expect(row(page, "Trip")).toHaveCount(0);
    await expect(row(page, "Boat hire")).toHaveCount(1);
  });

  test("a Retry that cannot be used is reached with Tab and says why", async ({ page }) => {
    await openChat(page, { thread: false, otherThreads: [chat("session-1", "Trip", [answer("m0", "Behind the net loft.")])] });
    const retry = bubbles(page).last().getByRole("button", { name: "Retry response" });
    await expect(bubbles(page).last().locator(".message-action-reason")).toBeHidden();
    await bubbles(page).last().getByRole("button", { name: "Copy message" }).focus();
    for (let n = 0; n < 3 && !(await retry.evaluate((el) => el === document.activeElement)); n += 1) await page.keyboard.press("Tab");
    await expect(retry).toBeFocused();
    await expect(retry).toBeDisabled();
    await expect(retry).toHaveAccessibleDescription(/The question for this reply was deleted/);
    await expect(bubbles(page).last().locator(".message-action-reason")).toBeVisible();
    await page.keyboard.press("Enter");
    await page.keyboard.press("Space");
    expect(await sentBodies(page)).toEqual([]);
  });

  test("Stop before the message has gone out: it is not sent, and is back in the composer", async ({ page }) => {
    await openChat(page);
    // The page takes the backend for gone, and asks once more before it sends.
    let health: "down" | "held" = "down";
    const held: Array<() => void> = [];
    await page.route("**/api/health", async (route) => {
      if (health === "held") await new Promise<void>((resolve) => held.push(resolve));
      await (health === "down" ? route.abort() : route.fallback());
    });
    for (const path of ["**/api/workspace", "**/api/auth/session"]) {
      await page.route(path, (route) => (health === "down" ? route.abort() : route.fallback()));
    }
    await expect(page.locator(".sidebar").getByText("Offline", { exact: true })).toBeVisible({ timeout: 20_000 });
    health = "held";
    await draft(page).fill("And where do we park?");
    await sendButton(page).click();
    await stopButton(page).click();
    await expect.poll(() => held.length).toBeGreaterThan(0);
    const letGo = setInterval(() => held.splice(0).forEach((answerNow) => answerNow()), 100);
    await expect(draft(page)).toHaveValue("And where do we park?");
    await expect(bubbles(page)).toHaveCount(2);
    clearInterval(letGo);
    held.splice(0).forEach((answerNow) => answerNow());
    expect(await sentBodies(page)).toEqual([]);
  });

  test("a reply is read aloud when it ends, also while another chat still writes", async ({ page }) => {
    await mockVoiceApi(page, { ready: true });
    await page.route("**/api/voice/runtime", async (route) => {
      const response = await route.fetch({ url: `${API_BASE}/api/voice/runtime` });
      const body = await response.json();
      const runtime = body.runtime ?? body;
      Object.assign(runtime, { installed: true, ttsAvailable: true, sttAvailable: true, vadAvailable: true, ttsModelInstalled: true });
      runtime.settings = { ...(runtime.settings ?? {}), autoRead: true };
      await route.fulfill({ response, json: body });
    });
    const read: string[] = [];
    await page.route("**/api/voice/speak/stream", (route) => {
      read.push((route.request().postDataJSON() as { text: string }).text);
      return route.fulfill({ body: "" });
    });
    await openChat(page, { otherThreads: [BOATS] });
    const done = (thread: ReturnType<typeof chat>) => [{ done: true, assistant: {}, runtime: loadedModel("pc"), session: thread }];
    await send(page, "And where do we park?");
    await push(page, [{ token: "Behind " }]);
    await row(page, "Boat hire").locator(".session-button").click();
    await bubbles(page).last().getByRole("button", { name: "Retry response" }).click();
    await expect.poll(async () => (await sentBodies(page)).length).toBe(2);
    await push(page, [{ token: "Eighty" }]);
    await push(page, done(chat("session-boats", "Boat hire", [said("n", "What does a boat cost?"), answer("n", "Eighty a day.")])), true);
    await expect.poll(() => read).toEqual(["Eighty a day."]);
    // The other chat's reply ends unseen: it is not read.
    await push(page, done({ ...savedThread("pc"), messages: [said("p", "And where do we park?"), answer("p", "Behind the net loft.")] }), true, 0);
    await expect(page.locator(".composer-other-chat")).toHaveCount(0);
    await expect(sendButton(page)).toBeVisible();
    expect(read).toEqual(["Eighty a day."]);
  });
});
