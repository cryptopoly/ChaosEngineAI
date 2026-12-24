import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, goTo } from "./helpers";
import { mockChat, push, savedThread, scriptStream, sentBodies } from "./chatMocks";

// What a chat gives the model and keeps (fresh review 2026-12-24): a picture stays in its message after a restart, opens
// large and goes with a Retry (CHAT-01); a reply says what no longer fitted the context (CHAT-06, CHAT-07) and that it
// ended at the limit (CHAT-08); the saved reply takes the place of what was streamed (CHAT-09). No model runs.

const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");
const BOAT = `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800" viewBox="0 0 12 8"><rect width="12" height="8" fill="#8fb7c9"/>
  <rect y="5" width="12" height="3" fill="#33627a"/><path d="M3 5h6l-1 1.4H4z" fill="#c4532f"/><path d="M6 1v4H4z" fill="#f4efe4"/></svg>`;
const [FIRST, SECOND, THIRD] = ["a", "b", "c"].map((letter) => `picture-${letter.repeat(32)}.png`);

const metrics = (more: Record<string, unknown> = {}) => ({
  finishReason: "stop", promptTokens: 700, completionTokens: 60, totalTokens: 760, tokS: 40, responseSeconds: 2, runtimeNote: null,
  contextTokens: 8192, engineLabel: "llama.cpp", ...more,
});
const user = (id: string, text: string, images?: string[]) => ({ id, role: "user", text, metrics: null, ...(images && { images }) });
const reply = (id: string, text: string, more: Record<string, unknown> = {}, over: Record<string, unknown> = {}) =>
  ({ id: `${id}-reply`, role: "assistant", text, metrics: metrics(more), ...over });

const PICTURES = [
  user("p1", "What kind of boat is this?", [FIRST]), reply("p1", "A small sailing boat with one mast."),
  user("p2", "And which of these two is faster?", [SECOND, THIRD]), reply("p2", "The second one: it has the larger sail."),
];
const LIMITS = [
  user("l1", "Tell the story of the harbour."), reply("l1", "Long ago the boats came in at dawn, and in the end", { finishReason: "length", completionTokens: 4096 }),
  user("l2", "How many tides are there?"), reply("l2", "", { finishReason: "length", completionTokens: 4096 }, { reasoning: "The person asks about tides. There are two." }),
  user("l3", "What was my first question?"), reply("l3", "You asked about the tides.", { leftOutMessages: 4 }),
  user("l4", "Here is the whole logbook."), reply("l4", "It covers two years.", { promptTokens: 17608 }),
  user("l5", "Compare it with the photo."), reply("l5", "The logbook does not say.", { leftOutPictures: 2, documentsCut: true }),
];

const bubble = (page: Page, n: number) => page.locator(".message-bubble").nth(n);
const pictures = (page: Page, n: number) => bubble(page, n).locator(".message-pictures__one");
const notes = (page: Page, n: number) => bubble(page, n).locator(".reply-note");

/** Open a chat with these messages. Returns the addresses of the pictures that were asked for. */
async function openChat(page: Page, messages: unknown[]) {
  const asked: string[] = [];
  await scriptStream(page);
  await mockChat(page, { sameSettings: true, threadOverrides: { messages } });
  await page.route("**/api/chat/sessions/*/images/*", (route) => {
    expect(route.request().headers().authorization).toBe(`Bearer ${TOKEN}`);
    asked.push(new URL(route.request().url()).pathname + new URL(route.request().url()).search);
    return route.fulfill({ contentType: "image/svg+xml", body: BOAT });
  });
  await goTo(page, "Chat", "Chat");
  await expect(page.locator(".message-bubble")).toHaveCount(messages.length);
  return asked;
}

/** Everything of the thread and the dialog inside the window. */
const sticksOut = (page: Page) => page.evaluate(() => {
  const wide = [...document.querySelectorAll(".message-bubble *, .message-picture-large, .message-picture-large *")]
    .filter((el) => el.getBoundingClientRect().right > innerWidth + 1).map((el) => el.className || el.tagName);
  return { page: document.documentElement.scrollWidth - innerWidth, wide };
});

for (const [name, viewport] of [["wide", { width: 1400, height: 900 }], ["narrow", { width: 390, height: 844 }]] as const) {
  test.describe(`${name} window`, () => {
    test.use({ viewport });

    test("a saved picture shows in its message and opens large", async ({ page }) => {
      const asked = await openChat(page, PICTURES);
      await expect(pictures(page, 0).locator("img")).toHaveCount(1);
      await expect(pictures(page, 2).locator("img")).toHaveCount(2);
      expect([...asked].sort()).toEqual([FIRST, SECOND, THIRD].map((file) => `/api/chat/sessions/session-phase5/images/${file}?size=640`));
      // Only the first one is no longer seen: the next question goes with the last ones.
      await expect(bubble(page, 0)).toContainText("The model no longer sees this picture.");
      await expect(bubble(page, 2)).not.toContainText("no longer sees");
      expect(await sticksOut(page)).toEqual({ page: 0, wide: [] });

      const second = page.getByRole("button", { name: "Show picture 2 large" });
      await second.click();
      const large = page.getByRole("dialog", { name: "Picture 2" });
      await expect(large.locator("img")).toBeVisible();
      expect(asked.at(-1)).toBe(`/api/chat/sessions/session-phase5/images/${THIRD}?size=2048`);
      expect(await sticksOut(page)).toEqual({ page: 0, wide: [] });
      await page.keyboard.press("Escape");
      await expect(large).toHaveCount(0);
      await expect(second).toBeFocused();
      await second.click();
      await large.getByRole("button", { name: "Close" }).click();
      await expect(large).toHaveCount(0);
      await second.click();
      await page.mouse.click(4, 4);
      await expect(large).toHaveCount(0);
    });

    test("a reply says what the limits did to it", async ({ page }) => {
      await openChat(page, LIMITS);
      await expect(notes(page, 1)).toHaveText("Cut off at the limit of 4,096 tokens. Raise Max tokens for longer replies.");
      await expect(notes(page, 3)).toHaveText("No answer: the thinking used up the limit of 4,096 tokens. Raise Max tokens or turn Thinking off.");
      await expect(notes(page, 5)).toHaveText("The context is full, so the model did not get 4 earlier messages. A larger context or a new chat helps.");
      await expect(bubble(page, 5).locator("summary .perf-chip")).toHaveText("Context full");
      await expect(notes(page, 7)).toContainText("This was longer than the loaded context (17,608 of 8,192 tokens).");
      await expect(notes(page, 9)).toHaveText([
        "The model did not get 2 earlier pictures: they do not fit the context, or this model cannot see pictures.",
        "The documents do not fit the context whole, so the model got only a part of them. A larger context helps.",
      ]);
      expect(await sticksOut(page)).toEqual({ page: 0, wide: [] });
    });
  });
}

test("a picture is in its message as soon as it is sent, and stays the same when the saved reply arrives", async ({ page }) => {
  const asked = await openChat(page, PICTURES.slice(0, 2));
  await page.locator('.composer-attach-btn input[type="file"]').setInputFiles([{ name: "pier.png", mimeType: "image/png", buffer: png }]);
  await page.locator(".composer-input-wrap textarea").fill("What is 5 + 7?");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect(pictures(page, 2).locator("img")).toHaveAttribute("src", /^data:image/);
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
  const [sent] = await sentBodies(page) as Array<{ messageId: string; images?: string[] }>;
  expect(sent.images).toEqual([png.toString("base64")]);

  await push(page, [{ token: "12</think>" }, { token: "It is 12." }]);
  await expect(bubble(page, 3)).toContainText("It is 12.");
  const messages = [...PICTURES.slice(0, 2), user(sent.messageId, "What is 5 + 7?", [SECOND]), reply(sent.messageId, "It is 12.")];
  const runtime = (await (await fetch(`${API_BASE}/api/workspace`, { headers: { Authorization: `Bearer ${TOKEN}` } })).json()).runtime;
  await push(page, [{ done: true, session: savedThread("pc", { messages }), assistant: messages[3], runtime }], true);
  await expect(bubble(page, 3).locator(".markdown-content")).toHaveText("It is 12.");
  await expect(pictures(page, 2).locator("img")).toHaveAttribute("src", /^data:image/);
  expect(asked.filter((address) => address.includes(SECOND))).toEqual([]);
});

test("Retry keeps the picture in its message, and names what it replaces", async ({ page }) => {
  await openChat(page, PICTURES.slice(0, 2));
  await bubble(page, 1).getByRole("button", { name: "Retry response" }).click();
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
  const [sent] = await sentBodies(page) as Array<{ replaces: string[]; images?: string[] }>;
  expect([sent.replaces, sent.images]).toEqual([["p1", "p1-reply"], undefined]); // the backend has it
  await expect(pictures(page, 0).locator("img")).toHaveCount(1);
});
