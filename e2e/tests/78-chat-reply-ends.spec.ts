import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { CHAT_MODEL, loadedModel, mockChat, savedThread, type ChatWorld } from "./chatMocks";
import { goTo } from "./helpers";

// SC-5, BC-01 to BC-03: a reply that is stopped, cut off or refused. No model runs: the chat stream is a scripted one
// (as in spec 74) and the saved thread is answered here.

const QUESTION = "And where do we park?";
const SAVED = savedThread("pc").messages;

/** Script the chat stream; each sent message opens a new one. */
async function scriptStream(page: Page, refuse = false) {
  await page.addInitScript((refused) => {
    const original = window.fetch.bind(window);
    const encoder = new TextEncoder();
    const w = window as unknown as Record<string, unknown>;
    w.__sent = [];
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (!url.includes("/api/chat/generate/stream")) return original(input, init);
      (w.__sent as unknown[]).push(JSON.parse(String(init?.body)));
      if (refused) return Promise.resolve(new Response(JSON.stringify({ detail: "A render is using the graphics memory." }), { status: 409 }));
      let controller: ReadableStreamDefaultController<Uint8Array>;
      const body = new ReadableStream<Uint8Array>({ start: (c) => { controller = c; } });
      init?.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
      w.__push = (events: unknown[], close: boolean) => {
        for (const event of events) controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
        if (close) controller.close();
      };
      return Promise.resolve(new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
    };
  }, refuse);
}

const push = (page: Page, events: unknown[], close = false) =>
  page.evaluate(([list, end]) => (window as unknown as { __push: (e: unknown[], c: boolean) => void }).__push(list as unknown[], end as boolean), [events, close] as const);
const sent = (page: Page) => page.evaluate(() => (window as unknown as { __sent: Array<{ prompt: string }> }).__sent.map((body) => body.prompt));

/** Open Chat with a loaded model and a saved thread. Returns the message lists the page saved, oldest first. */
async function openChat(page: Page, world: ChatWorld = {}, { refuse = false, turnRuns = false } = {}) {
  const saves: unknown[][] = [];
  await scriptStream(page, refuse);
  await mockChat(page, world);
  await page.route("**/api/chat/sessions/session-phase5", async (route) => {
    const patch = route.request().postDataJSON() as { messages?: unknown[] };
    if (patch.messages) saves.push(patch.messages);
    await route.fulfill({ json: { session: savedThread("pc", patch.messages ? { messages: patch.messages } : {}) } });
  });
  await page.route("**/api/chat/generate/*/cancel", (route) => route.fulfill({ json: { sessionId: "session-phase5", cancelled: true, wasActive: true } }));
  await page.route("**/api/chat/studio/sessions/*/turn", (route) => route.fulfill({ json: { running: turnRuns, plans: [] } }));
  await page.goto("/");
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
  const messages = [...SAVED, { role: "user", text: QUESTION, metrics: null }];
  await push(page, [{ error: "Compute error.", session: savedThread("pc", { messages }) }], true);
  await expect(banner(page)).toContainText("Compute error.");
  await expect(bubbles(page)).toHaveCount(3);
  await expect(bubbles(page).last()).toContainText(QUESTION);

  await bubbles(page).last().getByRole("button", { name: "Retry response" }).click();
  await expect.poll(() => sent(page)).toEqual([QUESTION, QUESTION]);
  expect(saves).toHaveLength(1);
  expect(saves[0]).toHaveLength(2);
  await expect(bubbles(page)).toHaveCount(4); // the message once, and the reply being made
});

test("Stop marks the reply as stopped, and a stop before the first word is not shown as still running", async ({ page }) => {
  await openChat(page, {}, { turnRuns: true });
  await send(page);
  await expect.poll(() => sent(page)).toHaveLength(1);
  await push(page, [{ phase: "prompt_eval" }]);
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
  await expect.poll(() => saves.map((list) => list.length)).toEqual([0, 2]);
});

test("a cut reply still says so after a reload; a finished one says nothing", async ({ page }) => {
  await openChat(page, { threadOverrides: { messages: [...SAVED, { role: "user", text: QUESTION },
    { role: "assistant", text: "Behind the", metrics: null, cut: { reason: "stopped" } }] } });
  await expect(bubbles(page).last().locator(".message-meta", { hasText: "Stopped" })).toBeVisible();
  await expect(bubbles(page).nth(1)).not.toContainText("Stopped");
});
