import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openTab } from "./helpers";
import { mockChat } from "./chatMocks";

// CHAT-11 and "missed" 4 of the fresh review 2026-12-22: Compare keeps its models, its prompt, the answers that are
// being written and the results while another page is open, and its prompt takes several lines. No model runs: the
// answers are a scripted stream.

const promptBox = (page: Page) => page.getByRole("textbox", { name: "Prompt to compare" });
const slot = (page: Page, nth: number) => page.locator(".compare-view__slots > div").nth(nth);
const answers = (page: Page) => page.locator(".compare-view__results");

async function pick(page: Page, nth: number, name: string) {
  await slot(page, nth).getByRole("button", { name: "Select", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: /^Select Model/ });
  await dialog.locator(".model-select-item", { hasText: name }).click();
  await dialog.locator(".modal-footer .primary-button").click();
  await expect(slot(page, nth)).toContainText(name);
}

const say = (page: Page, events: unknown[], close = false) => page.evaluate(([list, end]) =>
  (window as unknown as { __say: (events: unknown[], close: boolean) => void }).__say(list as unknown[], end as boolean), [events, close] as const);
const asked = (page: Page) => page.evaluate(() => (window as unknown as { __asked: Array<{ prompt: string; models: Array<{ modelRef: string }> }> }).__asked);

test.use({ viewport: { width: 1400, height: 900 } });

test("a comparison goes on while another page is open, and all of it is there on the way back", async ({ page }) => {
  await page.addInitScript(() => {
    const original = window.fetch.bind(window);
    const w = window as unknown as Record<string, unknown>;
    const bodies: unknown[] = [];
    w.__asked = bodies;
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (!url.includes("/api/chat/compare")) return original(input, init);
      bodies.push(JSON.parse(String(init?.body)));
      const stream = new ReadableStream<Uint8Array>({
        start: (controller) => {
          init?.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
          w.__say = (events: unknown[], close: boolean) => {
            for (const event of events) controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
            if (close) controller.close();
          };
        },
      });
      return Promise.resolve(new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
    };
  });
  await mockChat(page, { host: "pc" });
  await goTo(page, "Chat", "Compare");
  await pick(page, 0, "mock/tiny-2b-GGUF");
  await pick(page, 1, "mock/coder-14b-GGUF");
  await promptBox(page).fill("def f(x):");
  await promptBox(page).press("Shift+Enter");
  await promptBox(page).pressSequentially("    return x + 1");

  await openTab(page, "Chat", "Chat");
  await openTab(page, "Chat", "Compare");
  await expect(promptBox(page)).toHaveValue("def f(x):\n    return x + 1");
  await expect(slot(page, 1)).toContainText("mock/coder-14b-GGUF");

  await promptBox(page).press("Enter");
  await expect.poll(async () => (await asked(page)).map((body) => [body.prompt, body.models.length])).toEqual([["def f(x):\n    return x + 1", 2]]);
  await say(page, [{ model: "a", loaded: true }, { model: "a", token: "It adds one." }, { model: "a", done: true, tokS: 40 }, { model: "b", loaded: true }, { model: "b", token: "It returns " }]);
  await expect(answers(page)).toContainText("It returns");

  await openTab(page, "Chat", "Chat");
  await say(page, [{ model: "b", token: "x plus one." }]);
  await openTab(page, "Chat", "Compare");
  await expect(answers(page)).toContainText("It adds one.");
  await expect(answers(page)).toContainText("It returns x plus one.");
  await expect(page.getByRole("button", { name: "Cancel", exact: true })).toBeVisible();

  await openTab(page, "Chat", "Chat");
  await say(page, [{ model: "b", done: true, tokS: 20 }, { allDone: true }], true);
  await openTab(page, "Chat", "Compare");
  await expect(answers(page)).toContainText("It returns x plus one.");
  await expect(page.getByRole("button", { name: "Compare", exact: true }).last()).toBeEnabled();
  expect(await asked(page)).toHaveLength(1);

  // Cancel still ends a run that was started before the page was left.
  await promptBox(page).press("Enter");
  await expect.poll(async () => (await asked(page)).length).toBe(2);
  await openTab(page, "Chat", "Chat");
  await openTab(page, "Chat", "Compare");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await expect(promptBox(page)).toBeEnabled();
});
