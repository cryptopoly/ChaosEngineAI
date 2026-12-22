import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { CHAT_MODEL, loadedModel, mockChat, savedThread, type ChatWorld } from "./chatMocks";
import { goTo } from "./helpers";

// SC-5, BC-01 to BC-03: a reply that is stopped, cut off or refused. No model runs: the chat stream is a scripted one
// (as in spec 74) and the saved thread is answered here.

const QUESTION = "And where do we park?";
const SAVED = savedThread("pc").messages;

/** Script the chat stream; each sent message opens a new one. ``refuse``: at once, or when ``__refuse`` is called. */
async function scriptStream(page: Page, refuse: boolean | "later" = false) {
  await page.addInitScript((refused) => {
    const original = window.fetch.bind(window);
    const encoder = new TextEncoder();
    const w = window as unknown as Record<string, unknown>;
    w.__sent = [];
    const streams: Array<(events: unknown[], close: boolean) => void> = [];
    w.__push = (events: unknown[], close: boolean, stream: number) => streams.at(stream)?.(events, close);
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (!url.includes("/api/chat/generate/stream")) return original(input, init);
      (w.__sent as unknown[]).push(JSON.parse(String(init?.body)));
      const refusal = () => new Response(JSON.stringify({ detail: "A render is using the graphics memory." }), { status: 409 });
      if (refused === "later") return new Promise((resolve) => { w.__refuse = () => resolve(refusal()); });
      if (refused) return Promise.resolve(refusal());
      let controller: ReadableStreamDefaultController<Uint8Array>;
      const body = new ReadableStream<Uint8Array>({ start: (c) => { controller = c; } });
      init?.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
      streams.push((events, close) => {
        for (const event of events) controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
        if (close) controller.close();
      });
      return Promise.resolve(new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
    };
  }, refuse);
}

/** ``stream``: which reply, the newest one by default. */
const push = (page: Page, events: unknown[], close = false, stream = -1) =>
  page.evaluate(([list, end, n]) => (window as unknown as { __push: (e: unknown[], c: boolean, n: number) => void })
    .__push(list as unknown[], end as boolean, n as number), [events, close, stream] as const);
const sentBodies = (page: Page) => page.evaluate(() => (window as unknown as { __sent: Array<{ prompt: string; replaces?: string[]; messageId?: string }> }).__sent);
const sent = async (page: Page) => (await sentBodies(page)).map((body) => body.prompt);

/** Open Chat with a loaded model and a saved thread. Returns the message lists the page saved, oldest first. */
async function openChat(page: Page, world: ChatWorld = {}, { refuse = false, turnRuns = false }: { refuse?: boolean | "later"; turnRuns?: boolean } = {}) {
  const saves: unknown[][] = [];
  await scriptStream(page, refuse);
  world.sameSettings = true;
  await mockChat(page, world);
  await page.route("**/api/chat/sessions/session-phase5", async (route) => {
    const patch = route.request().postDataJSON() as { messages?: unknown[] };
    if (patch.messages) saves.push(patch.messages);
    await route.fulfill({ json: { session: savedThread("pc", patch.messages ? { messages: patch.messages } : {}) } });
  });
  await page.route("**/api/chat/generate/*/cancel", (route) => route.fulfill({ json: { sessionId: "session-phase5", cancelled: true, wasActive: true } }));
  await page.route("**/api/chat/studio/sessions/*/turn", (route) => route.fulfill({ json: { running: turnRuns, plans: [] } }));
  await goTo(page, "Chat", "Chat");
  await expect(page.getByText("Day 1").first()).toBeVisible();
  return saves;
}

async function send(page: Page) {
  await page.locator(".composer-input-wrap textarea").fill(QUESTION);
  await page.getByRole("button", { name: "Send", exact: true }).click();
}

const bubbles = (page: Page) => page.locator(".message-bubble");
const banner = (page: Page) => page.locator(".error-banner");

test("a model that dies in the middle of a reply is no longer Ready, and loads again from the notice", async ({ page }) => {
  const world: ChatWorld = {};
  await openChat(page, world);
  await expect(page.getByText("Ready", { exact: true }).first()).toBeVisible();
  await send(page);
  await expect.poll(() => sent(page)).toEqual([QUESTION]);
  await push(page, [{ phase: "generating" }, { token: "Behind the " }]);
  await expect(bubbles(page).last()).toContainText("Behind the");
  world.loaded = false;
  await push(page, [{
    error: `${CHAT_MODEL} stopped working and is no longer loaded. Load it again to continue.`,
    modelStopped: CHAT_MODEL,
    session: savedThread("pc", { messages: [...SAVED, { role: "user", text: QUESTION },
      { role: "assistant", text: "Behind the ", metrics: null, cut: { reason: "failed" } }] }),
    runtime: { state: "idle", loadedModel: null, serverReady: false, activeRequests: 0, requestsServed: 1 },
  }], true);

  await expect(bubbles(page).last()).toContainText("Cut off: the model stopped responding");
  await expect(banner(page)).toHaveCount(1);
  await expect(banner(page)).toContainText(`${CHAT_MODEL} stopped working and is no longer loaded.`);
  await expect(page.getByText("Ready", { exact: true })).toHaveCount(0);

  let asked: Record<string, unknown> | null = null;
  await page.route("**/api/models/load", async (route) => {
    asked = route.request().postDataJSON() as Record<string, unknown>;
    world.loaded = true;
    await route.fulfill({ json: { runtime: { ...loadedModel("pc"), serverReady: true, activeRequests: 0, requestsServed: 1 } } });
  });
  await banner(page).getByRole("button", { name: "Load again" }).click();
  await expect(banner(page)).toHaveCount(0);
  expect(asked).toMatchObject({ modelRef: savedThread("pc").modelRef });
  await expect(page.getByText("Ready", { exact: true }).first()).toBeVisible();
});

test("a message whose reply failed before a word stays, and Retry sends it once more, not twice", async ({ page }) => {
  const saves = await openChat(page);
  await send(page);
  await expect.poll(() => sent(page)).toEqual([QUESTION]);
  const messages = [...SAVED, { id: "u1", role: "user", text: QUESTION, metrics: null }];
  await push(page, [{ error: "Compute error.", session: savedThread("pc", { messages }) }], true);
  await expect(banner(page)).toContainText("Compute error.");
  await expect(bubbles(page)).toHaveCount(3);
  await expect(bubbles(page).last()).toContainText(QUESTION);

  await bubbles(page).last().getByRole("button", { name: "Retry response" }).click();
  await expect.poll(() => sent(page)).toEqual([QUESTION, QUESTION]);
  expect((await sentBodies(page)).map((body) => body.replaces)).toEqual([undefined, ["u1"]]);
  expect(saves).toEqual([]); // the backend puts the new one in its place, when there is a reply to it
  await expect(bubbles(page)).toHaveCount(4); // the message once, and the reply being made
});

test("Stop marks the reply as stopped, and a stop before the first word is not shown as still running", async ({ page }) => {
  await openChat(page, {}, { turnRuns: true });
  await send(page);
  await expect.poll(() => sent(page)).toHaveLength(1);
  await push(page, [{ phase: "prompt_eval" }, { phase: "finishing_stopped" }]); // another chat's reply, stopped just now
  await expect(bubbles(page).last()).toContainText("Finishing the stopped reply");
  await push(page, [{ phase: "prompt_eval" }]);
  await expect(bubbles(page).last()).toContainText("Processing prompt");
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(bubbles(page)).toHaveCount(3);
  await page.waitForTimeout(500); // the look for a turn elsewhere, answered "running" above, would show by now
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);

  await send(page);
  await expect.poll(() => sent(page)).toHaveLength(2);
  await push(page, [{ phase: "generating" }, { token: "Behind the " }]);
  await expect(bubbles(page).last()).toContainText("Behind the");
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(bubbles(page).last().locator(".message-meta", { hasText: "Stopped" })).toBeVisible();
  await expect(banner(page)).toHaveCount(0);
});

test("a message the backend does not take goes back to the composer, and a retried reply back to its thread", async ({ page }) => {
  const saves = await openChat(page, {}, { refuse: true });
  await send(page);
  await expect(banner(page)).toContainText("A render is using the graphics memory.");
  await expect(page.locator(".composer-input-wrap textarea")).toHaveValue(QUESTION);
  await expect(bubbles(page)).toHaveCount(2);

  await bubbles(page).last().getByRole("button", { name: "Retry response" }).click();
  await expect.poll(() => sent(page)).toHaveLength(2);
  await expect(bubbles(page)).toHaveCount(2);
  await expect(bubbles(page).last()).toContainText("Day 1");
  expect(saves).toEqual([]);
});

test("a refused message does not write over what was typed meanwhile", async ({ page }) => {
  await openChat(page, {}, { refuse: "later" });
  await send(page);
  await expect.poll(() => sent(page)).toHaveLength(1);
  const composer = page.locator(".composer-input-wrap textarea");
  await composer.fill("Is there a crane?");
  await page.evaluate(() => (window as unknown as { __refuse: () => void }).__refuse());
  await expect(banner(page)).toContainText("A render is using the graphics memory.");
  await expect(composer).toHaveValue(`${QUESTION}\n\nIs there a crane?`);
});

const LONG = [...SAVED, ...[1, 2, 3].flatMap((day) => [
  { id: `u${day}`, role: "user", text: `What about day ${day + 2}?`, metrics: null },
  { id: `u${day}-reply`, role: "assistant", text: `Rest on day ${day + 2}.`, metrics: null },
])];
const retry = (page: Page, index: number) => bubbles(page).nth(index).getByRole("button", { name: "Retry response" }).click();
const dialog = (page: Page) => page.getByRole("alertdialog");

test("Retry on an earlier reply says how many messages go, and a stop before its first word brings them all back", async ({ page }) => {
  const saves = await openChat(page, { threadOverrides: { messages: LONG } });
  await expect(bubbles(page)).toHaveCount(8);
  const composer = page.locator(".composer-input-wrap textarea");
  await composer.fill("a note for later");
  await retry(page, 1);
  await expect(dialog(page)).toContainText("6 messages");
  await dialog(page).getByRole("button", { name: "Cancel" }).click();
  await expect(dialog(page)).toHaveCount(0);
  expect(await sent(page)).toEqual([]);

  // The backend's last event has the thread as it is saved.
  await retry(page, 1);
  await dialog(page).getByRole("button", { name: "Retry", exact: true }).click();
  await expect.poll(async () => (await sentBodies(page)).map((body) => body.replaces)).toEqual([LONG.map((message) => message.id)]);
  await expect(bubbles(page)).toHaveCount(2);
  await push(page, [{ phase: "prompt_eval" }]);
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await push(page, [{ cancelled: true }, { done: true, cancelled: true, assistant: { role: "assistant", text: "" },
    session: savedThread("pc", { messages: LONG }), runtime: loadedModel("pc") }], true);
  await expect(bubbles(page)).toHaveCount(8);
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);

  // Or it says nothing for a while: the engine still reads the prompt.
  await retry(page, 1);
  await dialog(page).getByRole("button", { name: "Retry", exact: true }).click();
  await expect.poll(() => sent(page)).toHaveLength(2);
  await expect(bubbles(page)).toHaveCount(2);
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(bubbles(page)).toHaveCount(8);
  await expect(bubbles(page).nth(1)).toContainText("Day 1");
  await expect(banner(page)).toHaveCount(0);
  await expect(composer).toHaveValue("a note for later");
  expect(saves).toEqual([]);
});

test("a retried reply that breaks before a word leaves the old one, and one stopped after its first words stays", async ({ page }) => {
  await openChat(page, { threadOverrides: { messages: LONG } });
  await retry(page, 7);
  await expect(dialog(page)).toHaveCount(0); // nothing comes after it
  await expect.poll(async () => (await sentBodies(page)).map((body) => body.replaces)).toEqual([["u3", "u3-reply"]]);
  await push(page, [{ phase: "prompt_eval" }], true); // the connection closed
  await expect(banner(page)).toContainText("closed before the reply was finished");
  await expect(bubbles(page)).toHaveCount(8);
  await expect(bubbles(page).last()).toContainText("Rest on day 5.");

  await retry(page, 7);
  await expect.poll(() => sent(page)).toHaveLength(2);
  await push(page, [{ phase: "generating" }, { token: "Sail out" }]);
  await expect(bubbles(page).last()).toContainText("Sail out");
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(bubbles(page).last().locator(".message-meta", { hasText: "Stopped" })).toBeVisible();
  await expect(bubbles(page)).toHaveCount(8);
  await expect(bubbles(page).last()).not.toContainText("Rest on day 5.");
});

test("deleting a message asks for that one only, and the page then shows the thread as it is saved", async ({ page }) => {
  await openChat(page, { threadOverrides: { messages: LONG } });
  // The backend has more than this page shows: another window wrote in the thread.
  let saved = [{ id: "older", role: "user", text: "Which harbour is it?", metrics: null }, ...LONG];
  const patches: Array<Record<string, unknown>> = [];
  let fails = false;
  await page.route("**/api/chat/sessions/session-phase5", async (route) => {
    const patch = route.request().postDataJSON() as Record<string, unknown>;
    patches.push(patch);
    if (fails) return route.fulfill({ status: 500, json: { detail: "The disk is full." } });
    saved = saved.filter((message) => message.id !== patch.deleteMessage);
    await route.fulfill({ json: { session: savedThread("pc", { messages: saved }) } });
  });
  const remove = (index: number) => bubbles(page).nth(index).getByRole("button", { name: "Delete message" }).click();
  await remove(1);
  await expect(bubbles(page)).toHaveCount(8); // one less, and the one it did not know of
  await expect(bubbles(page).first()).toContainText("Which harbour is it?");
  await expect(page.getByText("Day 1")).toHaveCount(0);
  expect(patches).toEqual([{ deleteMessage: "m1" }]);

  fails = true;
  await remove(7);
  await expect(banner(page)).toContainText("The disk is full.");
  await expect(bubbles(page).last()).toContainText("Rest on day 5.");
});

test("another answer, a review and a fork name the message they are for", async ({ page }) => {
  const engine = "llama.cpp";
  await openChat(page, { threadOverrides: { messages: LONG }, warmModels: [
    { ref: "acme/first", name: "First model", engine }, { ref: "acme/second", name: "Second model", engine }] });
  const asked: Array<[string, unknown]> = [];
  await page.route(/\/api\/chat\/sessions\/session-phase5\/(variants|delve\/\d+|fork)$/, async (route) => {
    const body = route.request().postDataJSON() as { messageId?: string };
    asked.push([route.request().url().split("session-phase5/")[1], body.messageId]);
    await route.fulfill({ status: 409, json: { detail: "That message is no longer in this chat." } });
  });
  const reply = bubbles(page).nth(3);
  await reply.getByRole("button", { name: /^Fork from here/ }).click();
  await expect(banner(page)).toContainText("That message is no longer in this chat.");
  await reply.getByRole("button", { name: /^Delve/ }).click();
  await expect.poll(() => asked.length).toBe(2);
  await reply.getByRole("button", { name: "Compare with another warm model" }).click();
  await page.getByText("Second model").last().click();
  await expect.poll(() => asked).toEqual([["fork", "u1-reply"], ["delve/3", "u1-reply"], ["variants", "u1-reply"]]);
});

test("no Retry and no Delete in a thread while a reply is written in it", async ({ page }) => {
  await openChat(page, { threadOverrides: { messages: LONG } });
  const buttons = () => ["Retry response", "Delete message"].map((name) => bubbles(page).nth(1).getByRole("button", { name }));
  for (const button of buttons()) await expect(button).toBeEnabled();
  await send(page);
  await expect.poll(() => sent(page)).toHaveLength(1);
  for (const button of buttons()) {
    await expect(button).toBeDisabled();
    await expect(button).toHaveAttribute("title", /being written/);
  }
  await expect(bubbles(page).nth(1).getByRole("button", { name: "Copy message" })).toBeEnabled();
  await push(page, [{ token: "Behind." }, { done: true, assistant: {}, runtime: loadedModel("pc"), session: savedThread("pc", { messages: [
    ...LONG, { id: "x", role: "user", text: QUESTION }, { id: "x-reply", role: "assistant", text: "Behind.", metrics: null }] }) }], true);
  for (const button of buttons()) await expect(button).toBeEnabled();
});

test("a cut reply still says so after a reload; a finished one says nothing", async ({ page }) => {
  await openChat(page, { threadOverrides: { messages: [...SAVED, { role: "user", text: QUESTION },
    { role: "assistant", text: "Behind the", metrics: null, cut: { reason: "stopped" } }] } });
  await expect(bubbles(page).last().locator(".message-meta", { hasText: "Stopped" })).toBeVisible();
  await expect(bubbles(page).nth(1)).not.toContainText("Stopped");
});

test("a Retry in one chat keeps its Stop when the reply in another chat ends, and that chat stays open", async ({ page }) => {
  const other = { ...savedThread("pc"), id: "session-other", title: "Boat hire", messages: [
    { id: "b1", role: "user", text: "What does a boat cost?", metrics: null },
    { id: "b1-reply", role: "assistant", text: "About ninety a day.", metrics: null }] };
  await openChat(page, { otherThreads: [other] });
  const cancelled: string[] = [];
  await page.route("**/api/chat/generate/*/cancel", (route) => {
    cancelled.push(route.request().url().split("/generate/")[1].split("/")[0]);
    return route.fulfill({ json: { cancelled: true, wasActive: true } });
  });
  const stop = page.getByRole("button", { name: "Stop", exact: true });
  await send(page);
  await expect.poll(() => sent(page)).toHaveLength(1);
  await push(page, [{ token: "Behind the " }]);

  await page.getByRole("button", { name: /^Boat hire/ }).click();
  await bubbles(page).last().getByRole("button", { name: "Retry response" }).click();
  await expect.poll(async () => (await sentBodies(page)).map((body) => body.replaces)).toEqual([undefined, ["b1", "b1-reply"]]);
  await push(page, [{ token: "Eighty " }]);
  await expect(bubbles(page).last()).toContainText("Eighty");

  await push(page, [{ done: true, assistant: {}, runtime: loadedModel("pc"), session: savedThread("pc", { messages: [
    ...SAVED, { id: "x", role: "user", text: QUESTION }, { id: "x-reply", role: "assistant", text: "Behind the net loft.", metrics: null }] }) }], true, 0);
  await push(page, [{ token: "a day." }]);
  await expect(bubbles(page).last()).toContainText("Eighty a day.");
  await stop.click();
  await expect(bubbles(page).last().locator(".message-meta", { hasText: "Stopped" })).toBeVisible();
  await expect(stop).toHaveCount(0);
  expect(cancelled).toEqual(["session-other"]);

  await page.getByRole("button", { name: /^Trip plan/ }).click();
  await expect(bubbles(page).last()).toContainText("Behind the net loft.");
});
