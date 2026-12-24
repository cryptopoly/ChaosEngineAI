import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openTab } from "./helpers";
import { loadedModel, mockChat, push, savedThread, scriptStream, sentBodies, type ChatWorld } from "./chatMocks";

// Fresh review 2026-12-22 (CHAT-12, 14, 18, 19, 20, 22, 25): what is typed or attached in Chat stays with its chat,
// a slash command goes once it ran, a chat opens at its end, and the keyboard goes on from the message box. No model
// runs: the chat stream is scripted and the workspace is mocked.

type Message = { id: string; role: string; text: string; metrics: null };
const talk = (id: string, turns: number, lines = 1): Message[] => Array.from({ length: turns * 2 }, (_, n) => ({
  id: `${id}-${n}`, role: n % 2 ? "assistant" : "user", metrics: null,
  text: Array.from({ length: n % 2 ? lines : 1 }, (_line, l) => `${id} message ${n}, line ${l}`).join("\n\n"),
}));
const chat = (id: string, title: string, messages: Message[]) => ({ ...savedThread("pc"), id, title, messages });
const BOATS = chat("session-boats", "Boat hire", talk("boats", 1));
const TIDES = chat("session-tides", "Tide tables", talk("tides", 1));

const box = (page: Page) => page.locator(".composer-input-wrap textarea");
const sendButton = (page: Page) => page.getByRole("button", { name: "Send", exact: true });
const banner = (page: Page) => page.locator(".error-banner");
const pictures = (page: Page) => page.locator(".composer-image-previews img");
const attach = (page: Page) => page.locator('.composer-attach-btn input[type="file"]');
const newThread = (page: Page) => page.getByRole("button", { name: "New thread", exact: true });
const open = (page: Page, title: string) => page.locator(".session-button", { hasText: title }).click();

const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");
const picture = { name: "pier.png", mimeType: "image/png", buffer: PNG };

async function openChat(page: Page, world: ChatWorld = {}) {
  await scriptStream(page);
  await mockChat(page, { sameSettings: true, thread: false, otherThreads: [BOATS, TIDES], ...world });
  await page.route("**/api/chat/studio/sessions/*/turn", (route) => route.fulfill({ json: { running: false, plans: [] } }));
  await goTo(page, "Chat", "Chat");
}

test.use({ viewport: { width: 1400, height: 900 } });

test("CHAT-20: each chat keeps its own text and pictures, also over a reload, until it is sent", async ({ page }) => {
  await openChat(page);
  await open(page, "Boat hire");
  await box(page).fill("for the boats");
  await attach(page).setInputFiles(picture);
  await expect(pictures(page)).toHaveCount(1);
  await open(page, "Tide tables");
  await expect(box(page)).toHaveValue("");
  await expect(pictures(page)).toHaveCount(0);
  await box(page).fill("for the tides");
  await newThread(page).click();
  await expect(box(page)).toHaveValue("");
  await box(page).fill("a new idea");
  await open(page, "Boat hire");
  await expect(box(page)).toHaveValue("for the boats");
  await expect(pictures(page)).toHaveCount(1);

  await page.reload();
  await goTo(page, "Chat", "Chat");
  await open(page, "Tide tables");
  await expect(box(page)).toHaveValue("for the tides");
  await box(page).press("Enter");
  await expect.poll(async () => (await sentBodies(page)).map((body) => body.prompt)).toEqual(["for the tides"]);
  await expect(box(page)).toHaveValue("");
  await push(page, [{ token: "At noon." }, { done: true, assistant: {}, runtime: loadedModel("pc"), session: { ...TIDES, messages: [...TIDES.messages, ...talk("tides-2", 1)] } }], true);
  await newThread(page).click();
  await expect(box(page)).toHaveValue("a new idea");
  await open(page, "Tide tables");
  await expect(box(page)).toHaveValue("");
});

test("CHAT-12: a slash command empties the box, by Enter and by click", async ({ page }) => {
  await openChat(page);
  const menu = page.locator(".slash-command-menu");
  await box(page).fill("/tools on");
  await box(page).press("Enter");
  await expect(box(page)).toHaveValue("");
  await expect(menu).toHaveCount(0);
  await box(page).fill("/tools");
  await menu.getByRole("option", { name: /\/tools off/ }).click();
  await expect(box(page)).toHaveValue("");
  await expect(menu).toHaveCount(0);
  expect(await sentBodies(page)).toEqual([]);
});

test("CHAT-14: Send is on only when there is something it would send", async ({ page }) => {
  await openChat(page);
  await expect(sendButton(page)).toBeDisabled();
  await expect(sendButton(page)).toHaveAttribute("title", "Write a message first");
  await attach(page).setInputFiles(picture);
  await expect(pictures(page)).toHaveCount(1);
  await expect(sendButton(page)).toBeDisabled();
  await box(page).fill("  ");
  await expect(sendButton(page)).toBeDisabled();
  await box(page).fill("What is this?");
  await expect(sendButton(page)).toBeEnabled();
  await expect(sendButton(page)).not.toHaveAttribute("title", /.+/);
});

test("CHAT-19: a picture is pasted into the message, and copied cells stay text", async ({ page }) => {
  await openChat(page);
  const paste = async (texts: Record<string, string>) => {
    const data = await page.evaluateHandle(([b64, given]) => {
      const transfer = new DataTransfer();
      const bytes = Uint8Array.from(atob(b64 as string), (char) => char.charCodeAt(0));
      transfer.items.add(new File([bytes], "image.png", { type: "image/png" }));
      for (const [type, text] of Object.entries(given as Record<string, string>)) transfer.setData(type, text);
      return transfer;
    }, [PNG.toString("base64"), texts] as const);
    return box(page).evaluate((target, clipboardData) =>
      target.dispatchEvent(new ClipboardEvent("paste", { clipboardData, bubbles: true, cancelable: true })), data);
  };
  expect(await paste({ "text/plain": "a\tb", "text/html": "<table><tr><td>a</td><td>b</td></tr></table>" })).toBe(true); // left to the browser
  expect(await paste({})).toBe(false);
  await expect(pictures(page)).toHaveCount(1);
});

test("CHAT-25: a damaged picture is refused at once, and a refused file names what is taken", async ({ page }) => {
  await openChat(page);
  await attach(page).setInputFiles([{ ...picture, name: "broken.png", buffer: PNG.subarray(0, 50) }, picture]);
  await expect(banner(page)).toContainText("broken.png cannot be opened as a picture.");
  await expect(pictures(page)).toHaveCount(1);
  await attach(page).setInputFiles({ name: "letter.docx", mimeType: "application/vnd.openxmlformats-officedocument.wordprocessingml.document", buffer: PNG });
  await expect(banner(page)).toContainText("letter.docx is not a file this chat can read. It takes PDF, text files");
  await attach(page).setInputFiles(picture); // one that is taken puts the refusal away
  await expect(pictures(page)).toHaveCount(2);
  await expect(banner(page)).toHaveCount(0);
});

test("CHAT-20: a deleted chat takes along what was typed in it", async ({ page }) => {
  await openChat(page);
  await page.route("**/api/chat/sessions/*", (route) =>
    route.request().method() === "DELETE" ? route.fulfill({ json: {} }) : route.fallback());
  await open(page, "Boat hire");
  await box(page).fill("my private question");
  const kept = () => page.evaluate(() => Object.entries(localStorage).filter(([key]) => key.startsWith("chat.draft.")));
  expect(await kept()).toEqual([[`chat.draft.${BOATS.id}`, "my private question"]]);
  const deleted = page.waitForRequest((request) => request.method() === "DELETE");
  await page.getByRole("button", { name: 'Delete "Boat hire"' }).click();
  await openTab(page, "Chat", "Models"); // leaving Chat ends the time for Undo
  await deleted;
  await expect.poll(kept).toEqual([]);
});

test("CHAT-18: a chat opens at its end, also when the one before stood further down", async ({ page }) => {
  const long = chat("session-log", "Harbour log", talk("log", 200, 6));
  const short = chat("session-week", "This week", talk("week", 30, 6));
  await openChat(page, { otherThreads: [short, long] });
  const list = page.locator(".message-list");
  const fromEnd = () => list.evaluate((el) => Math.round(el.scrollHeight - el.scrollTop - el.clientHeight));
  await open(page, "This week");
  await expect(page.getByText("week message 59, line 5")).toBeInViewport();
  await expect.poll(() => list.evaluate((el) => el.scrollTop)).toBeGreaterThan(800);
  // While a long chat is still read, the list is short and the browser moves it up: that says nothing of the person.
  await page.evaluate(() => {
    const row = [...document.querySelectorAll<HTMLElement>(".session-button")].find((button) => button.textContent?.includes("Harbour log"));
    row!.click();
    document.querySelector(".message-list")!.scrollTop = 700;
  });
  await expect(page.getByText("log message 399, line 5")).toBeInViewport();
  await expect.poll(fromEnd).toBeLessThan(32);
});

test("CHAT-22: New thread, an opened chat and Retry put the keyboard in the message box", async ({ page }) => {
  await openChat(page);
  await newThread(page).focus();
  await page.keyboard.press("Enter");
  await expect(box(page)).toBeFocused();
  await page.locator(".session-button", { hasText: "Boat hire" }).focus();
  await page.keyboard.press("Enter");
  await expect(box(page)).toBeFocused();
  await expect(page.locator(".message-bubble")).toHaveCount(2);

  await page.getByRole("button", { name: /^Retry/ }).last().focus();
  await page.keyboard.press("Enter");
  await expect(box(page)).toBeFocused();
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
});

test("CHAT-22: Select model has the keyboard when it opens and after a model is picked", async ({ page }) => {
  await openChat(page);
  await open(page, "Boat hire");
  await page.locator(".composer-model__button").click();
  const dialog = page.getByRole("dialog", { name: "Select model" });
  await expect(dialog.getByRole("button", { name: "Change" })).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(dialog.getByRole("searchbox")).toBeFocused();
  await dialog.locator(".model-select-item").nth(1).focus();
  await page.keyboard.press("Enter");
  await expect(dialog.locator(".modal-footer .primary-button")).toBeFocused(); // the next step (AA-25)
});

test.describe("narrow window", () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test("CHAT-22: a chat opened from the Chats drawer puts the keyboard in the message box", async ({ page }) => {
    await openChat(page);
    await page.locator(".thread-list-open").click();
    await open(page, "Tide tables");
    await expect(page.locator(".chat-threads-drawer")).toHaveCount(0);
    await expect(box(page)).toBeFocused();
  });
});

test("CHAT-20: a message that was not taken goes back to its own chat, also while another one is open", async ({ page }) => {
  await scriptStream(page, "later");
  await mockChat(page, { sameSettings: true, thread: false, otherThreads: [BOATS, TIDES] });
  await goTo(page, "Chat", "Chat");
  await open(page, "Boat hire");
  await attach(page).setInputFiles(picture);
  await expect(pictures(page)).toHaveCount(1);
  await box(page).fill("What does it cost?");
  await box(page).press("Enter");
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
  await open(page, "Tide tables");
  await box(page).fill("for the tides");
  await page.evaluate(() => (window as unknown as { __refuse: () => void }).__refuse());
  await expect(banner(page)).toBeVisible();
  await expect(box(page)).toHaveValue("for the tides");
  await expect(pictures(page)).toHaveCount(0);
  await open(page, "Boat hire");
  await expect(box(page)).toHaveValue("What does it cost?");
  await expect(pictures(page)).toHaveCount(1);
});

test("CHAT-20: the first message of a new thread that was not taken goes before what is typed in the next one", async ({ page }) => {
  await scriptStream(page, "later");
  await mockChat(page, { sameSettings: true, thread: false, otherThreads: [BOATS, TIDES] });
  await goTo(page, "Chat", "Chat");
  await newThread(page).click();
  await attach(page).setInputFiles(picture);
  await expect(pictures(page)).toHaveCount(1);
  await box(page).fill("first idea");
  await box(page).press("Enter");
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
  await newThread(page).click();
  await expect(pictures(page)).toHaveCount(0);
  await box(page).fill("second idea");
  await page.evaluate(() => (window as unknown as { __refuse: () => void }).__refuse());
  await expect(box(page)).toHaveValue("first idea\n\nsecond idea");
  await expect(pictures(page)).toHaveCount(1);
  await box(page).press("End");
  await box(page).pressSequentially("!");
  await open(page, "Boat hire");
  await newThread(page).click();
  await expect(box(page)).toHaveValue(/first idea[^]*second idea/);
  await expect(pictures(page)).toHaveCount(1);
});

test("CHAT-20: what is typed after a first message goes along when that one was not taken and another chat is open", async ({ page }) => {
  await scriptStream(page, "later");
  await mockChat(page, { sameSettings: true, thread: false, otherThreads: [BOATS, TIDES] });
  await goTo(page, "Chat", "Chat");
  await newThread(page).click();
  await box(page).fill("first question");
  await box(page).press("Enter");
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
  await box(page).fill("typed while it waits");
  await attach(page).setInputFiles(picture);
  await expect(pictures(page)).toHaveCount(1);
  await open(page, "Boat hire");
  await expect(box(page)).toHaveValue("");
  await page.evaluate(() => (window as unknown as { __refuse: () => void }).__refuse());
  await expect(banner(page)).toBeVisible();
  await expect(box(page)).toHaveValue("");
  await expect(pictures(page)).toHaveCount(0);
  await newThread(page).click(); // the thread of the first message is empty again and in no list
  await expect(box(page)).toHaveValue("first question\n\ntyped while it waits");
  await expect(pictures(page)).toHaveCount(1);
  await page.reload();
  await goTo(page, "Chat", "Chat");
  await newThread(page).click();
  await expect(box(page)).toHaveValue("first question\n\ntyped while it waits");
});

test("CHAT-20: a message that was not taken is not kept once its chat was deleted", async ({ page }) => {
  await scriptStream(page, "later");
  await mockChat(page, { sameSettings: true, thread: false, otherThreads: [BOATS, TIDES] });
  await page.route("**/api/chat/sessions/*", (route) =>
    route.request().method() === "DELETE" ? route.fulfill({ json: {} }) : route.fallback());
  await goTo(page, "Chat", "Chat");
  await open(page, "Boat hire");
  await box(page).fill("my private question");
  await box(page).press("Enter");
  await expect.poll(async () => (await sentBodies(page)).length).toBe(1);
  await page.getByRole("button", { name: 'Delete "Boat hire"' }).click();
  await openTab(page, "Chat", "Models"); // leaving Chat ends the time for Undo
  await openTab(page, "Chat", "Chat");
  await expect(page.locator(".session-button", { hasText: "Tide tables" })).toBeVisible();
  await expect(page.locator(".session-button", { hasText: "Boat hire" })).toHaveCount(0);
  await page.evaluate(() => (window as unknown as { __refuse: () => void }).__refuse());
  await expect(banner(page)).toBeVisible();
  await expect(box(page)).toHaveValue("");
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.startsWith("chat.draft.")))).toEqual([]);
});
