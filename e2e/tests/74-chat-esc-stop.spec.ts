import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { goTo } from "./helpers";

// D0276: Esc stops the streaming reply, like Stop, only while a reply streams and the composer is empty, and never
// when a dialog takes Esc. No model runs: the workspace says a model is loaded and the chat stream is a scripted
// stream that stays open until the test ends (as in spec 18). The cancel request is answered here.

type Workspace = { runtime: Record<string, unknown> };

async function scriptChatStream(page: Page) {
  await page.addInitScript(() => {
    const original = window.fetch.bind(window);
    const encoder = new TextEncoder();
    const w = window as unknown as Record<string, unknown>;
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (!url.includes("/api/chat/generate/stream")) return original(input, init);
      let controller: ReadableStreamDefaultController<Uint8Array> | null = null;
      const body = new ReadableStream<Uint8Array>({ start: (c) => { controller = c; } });
      w.__push = (event: unknown) => controller?.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
      return Promise.resolve(new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
    };
  });
}

async function mockLoadedModel(page: Page) {
  let runtime: Record<string, unknown> = {};
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = (await response.json()) as Workspace;
    body.runtime = {
      ...body.runtime,
      state: "loaded",
      loadedModel: {
        ref: "mock/chat-8b", name: "Mock Chat 8B", canonicalRepo: "mock/chat-8b", backend: "mlx", source: "library",
        engine: "mlx", cacheStrategy: "native", cacheBits: 0, fp16Layers: 0, fusedAttention: false, fitModelInMemory: true,
        contextTokens: 8192, loadedAt: "2026-12-21 10:00:00", path: "/mock/chat-8b", runtimeTarget: "/mock/chat-8b",
        speculativeDecoding: false, treeBudget: 0,
        capabilities: { supportsTools: false, supportsVision: false, supportsReasoning: false },
      },
    };
    runtime = body.runtime;
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/models/load", (route) => route.fulfill({ json: { runtime } }));
}

async function startReply(page: Page) {
  await page.locator(".composer-input-wrap textarea").fill("Tell me a long story");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await page.waitForFunction(() => Boolean((window as unknown as { __push?: unknown }).__push));
  await page.evaluate(() => {
    const push = (window as unknown as { __push: (x: unknown) => void }).__push;
    push({ phase: "prompt_eval" });
    push({ phase: "generating", ttftSeconds: 0.4 });
    push({ token: "Once upon a time" });
  });
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
}

test("Esc stops a streaming reply when the composer is empty, and leaves it running while a draft is typed", async ({ page }) => {
  await scriptChatStream(page);
  await mockLoadedModel(page);
  const cancels: string[] = [];
  await page.route("**/api/chat/generate/*/cancel", (route) => {
    cancels.push(route.request().url());
    return route.fulfill({ json: { sessionId: "s", cancelled: true, wasActive: true } });
  });
  await goTo(page, "Chat", "Chat");
  await startReply(page);
  const stop = page.getByRole("button", { name: "Stop", exact: true });
  await expect(stop).toHaveAttribute("title", "Stop the reply (Esc)");

  // A draft in the composer: Esc does not stop the reply.
  const textarea = page.locator(".composer-input-wrap textarea");
  await textarea.fill("a follow-up");
  await textarea.press("Escape");
  await expect(stop).toBeVisible();
  expect(cancels).toHaveLength(0);

  // Empty composer, focus anywhere (here the page body): Esc stops it, as Stop does.
  await textarea.fill("");
  await page.locator("body").click({ position: { x: 5, y: 5 } });
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Send", exact: true })).toBeVisible();
  await expect(stop).toHaveCount(0);
  await expect.poll(() => cancels.length).toBe(1);
});

test("Esc closes an open dialog and leaves the streaming reply running", async ({ page }) => {
  await scriptChatStream(page);
  await mockLoadedModel(page);
  const cancels: string[] = [];
  await page.route("**/api/chat/generate/*/cancel", (route) => {
    cancels.push(route.request().url());
    return route.fulfill({ json: { sessionId: "s", cancelled: true, wasActive: true } });
  });
  await goTo(page, "Chat", "Chat");
  await startReply(page);
  await page.locator(".composer").getByRole("button", { name: "Model details" }).click();
  const dialog = page.getByRole("dialog", { name: "Model details" });
  await expect(dialog).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  expect(cancels).toHaveLength(0);
});
