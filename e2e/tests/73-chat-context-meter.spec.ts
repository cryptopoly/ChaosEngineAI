import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo } from "./helpers";

// How full the context window is, on each finished reply: prompt plus reply tokens against the window the
// model was loaded with, in the reply's strip of chips. Amber from 80 %, red from 95 %. No model runs: one
// thread with two finished replies is added to the real workspace answer.

function reply(text: string, promptTokens: number, completionTokens: number) {
  return {
    role: "assistant",
    text,
    metrics: {
      finishReason: "stop",
      promptTokens,
      completionTokens,
      totalTokens: promptTokens + completionTokens,
      tokS: 40,
      runtimeNote: null,
      contextTokens: 8192,
      backend: "mlx",
      model: "mock/chat-8b",
      modelRef: "mock/chat-8b",
    },
  };
}

const THREAD = {
  id: "context-meter-thread",
  title: "Context meter",
  updatedAt: "2026-12-20 10:00:00",
  pinned: true,
  model: "mock/chat-8b",
  modelRef: "mock/chat-8b",
  canonicalRepo: "mock/chat-8b",
  modelSource: "library",
  modelPath: "/mock/chat-8b",
  modelBackend: "mlx",
  cacheLabel: "Native f16",
  cacheStrategy: "native",
  cacheBits: 0,
  fp16Layers: 0,
  fusedAttention: false,
  fitModelInMemory: true,
  contextTokens: 8192,
  speculativeDecoding: false,
  dflashDraftModel: null,
  treeBudget: 0,
  messages: [
    { role: "user", text: "A first question", metrics: null },
    reply("A first answer", 1000, 1048),
    { role: "user", text: "A much longer question", metrics: null },
    reply("A second answer", 6500, 600),
  ],
};

async function withThread(page: Page): Promise<void> {
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.chatSessions = [THREAD];
    await route.fulfill({ response, json: body });
  });
}

test("Model details show how full the context window is; nearly full it is amber and shows without opening them", async ({ page }) => {
  await withThread(page);
  await goTo(page, "Chat", "Chat");

  const replies = page.locator(".message-bubble.assistant");
  await expect(replies).toHaveCount(2);

  const first = replies.nth(0).locator(".perf-chip", { hasText: "Context" });
  await expect(first).toHaveText("Context 25%");
  await expect(first).toBeHidden(); // until the details are opened
  await expect(first).toHaveClass(/perf-chip--default/);
  await expect(first).toHaveAttribute("title", /2,048 of 8,192 context tokens/);
  await replies.nth(0).locator(".message-details > summary").click();
  await expect(first).toBeVisible();

  const second = replies.nth(1).locator(".message-details > summary .perf-chip");
  await expect(second).toHaveText("Context 87%");
  await expect(second).toHaveClass(/perf-chip--warn/);
  await expect(second).toBeVisible();
});
