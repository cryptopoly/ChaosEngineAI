import { test, expect } from "./fixtures";
import type { APIRequestContext, Page } from "@playwright/test";
import { mockChat, push, scriptStream } from "./chatMocks";
import { API_BASE, TOKEN, goTo, openApp, openTab } from "./helpers";

// PF-5 and PF-12: the poll lists the chats without their messages, which are read when a chat opens; nothing is asked
// twice at the start or in one poll. The chats are real ones, saved by the run's own backend. PF-7: a key press and a
// new word of a reply render what they change, not the whole thread.

const headers = { Authorization: `Bearer ${TOKEN}` };
const ids: string[] = [];

async function saveChat(request: APIRequestContext, title: string, texts: string[]) {
  const { session } = await (await request.post(`${API_BASE}/api/chat/sessions`, { headers, data: { title } })).json();
  const messages = texts.map((text, n) => ({ id: `${session.id}-${n}`, role: n % 2 ? "assistant" : "user", text, metrics: null }));
  const saved = await request.patch(`${API_BASE}/api/chat/sessions/${session.id}`, { headers, data: { title, messages } });
  expect(saved.ok()).toBe(true);
  ids.push(session.id);
  return { id: session.id as string, messages };
}

function countRequests(page: Page) {
  const asked: string[] = [];
  page.on("request", (request) => {
    if (request.url().startsWith(API_BASE)) asked.push(`${request.method()} ${new URL(request.url()).pathname}`);
  });
  return (what: string) => asked.filter((entry) => entry === what).length;
}

const row = (page: Page, title: string) => page.locator(".session-row").filter({ hasText: title });
const bubbles = (page: Page) => page.locator(".message-bubble");

test.use({ viewport: { width: 1400, height: 900 } });

test.afterEach(async ({ request }) => {
  for (const id of ids.splice(0)) await request.delete(`${API_BASE}/api/chat/sessions/${id}`, { headers });
});

test("a chat's messages are read when it opens, found before that, and read again when they change", async ({ page, request }) => {
  await saveChat(request, "Night market", ["Which lantern is brightest?", "The paper one, by the gate."]);
  const boats = await saveChat(request, "Boat hire", ["What does a boat cost?", "About ninety a day."]);
  const asked = countRequests(page);
  const answers: string[] = [];
  page.on("response", async (response) => {
    if (response.url().endsWith("/api/workspace") && response.ok()) answers.push(await response.text().catch(() => ""));
  });

  await goTo(page, "Chat", "Chat");
  await expect(bubbles(page)).toHaveCount(2);
  await expect(bubbles(page).last()).toContainText("About ninety a day.");
  expect(answers.join("")).not.toContain("ninety");
  expect(answers.join("")).not.toContain("lantern");

  const search = page.getByRole("searchbox", { name: "Search threads" });
  await search.fill("PAPER ONE");
  await expect(page.locator(".session-row")).toHaveCount(1);
  await expect(row(page, "Night market")).toBeVisible();
  await search.fill("submarine");
  await expect(page.getByText("No threads match")).toBeVisible();
  await search.fill("");

  await row(page, "Night market").locator(".session-button").click();
  await expect(bubbles(page).first()).toContainText("Which lantern is brightest?");
  await row(page, "Boat hire").locator(".session-button").click();
  await expect(bubbles(page).last()).toContainText("About ninety a day.");
  const reads = asked(`GET /api/chat/sessions/${boats.id}`);

  // Another window of the app writes into the open chat.
  const polls = answers.length;
  await expect.poll(() => answers.length, { timeout: 20_000 }).toBeGreaterThan(polls + 1);
  expect(asked(`GET /api/chat/sessions/${boats.id}`), "not read again while it is the same").toBe(reads);
  expect(answers.at(-1)!.length).toBeLessThan(100_000);
  await request.patch(`${API_BASE}/api/chat/sessions/${boats.id}`, {
    headers, data: { messages: [...boats.messages, { id: "late", role: "user", text: "And for a week?", metrics: null }] },
  });
  await expect(bubbles(page)).toHaveCount(3, { timeout: 20_000 });
  await expect(bubbles(page).last()).toContainText("And for a week?");
});

test("nothing is asked twice at the start, nor the health in a poll", async ({ page }) => {
  const asked = countRequests(page);
  await page.route("**/api/video/runtime", async (route) => { // one that is not ready yet is asked for again
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), activeEngine: "diffusers" } });
  });
  await openApp(page);
  await expect.poll(() => asked("GET /api/workspace"), { timeout: 30_000 }).toBeGreaterThan(2);
  for (const path of ["runtime", "catalog", "outputs", "download/status", "mlx-runtime"]) {
    expect(asked(`GET /api/video/${path}`), path).toBe(1);
  }
  // One each at the start and in every poll; a poll may be under way.
  expect(asked("GET /api/health") - asked("GET /api/workspace")).toBeLessThanOrEqual(1);
});

test("a draft stays while another page is open", async ({ page }) => {
  await goTo(page, "Chat", "Chat");
  const box = page.locator(".composer textarea");
  await box.fill("Half a thought");
  await openTab(page, "Chat", "Compare");
  await openTab(page, "Chat", "Chat");
  await expect(box).toHaveValue("Half a thought");
});

/** Counts which components render, the way React's own developer tools learn of it. `__rendered()` gives the counts
 * since the last call. */
async function countRenders(page: Page) {
  await page.addInitScript(() => {
    type Fiber = { tag: number; flags: number; type: { name?: string; type?: { name?: string } }; child: Fiber | null; sibling: Fiber | null; alternate: Fiber | null };
    const COMPONENTS = [0, 11, 14, 15]; // function, forward ref and the two kinds of memo
    let counts: Record<string, number> = {};
    const visit = (now: Fiber, before: Fiber | null) => {
      if (now === before) return;
      if (COMPONENTS.includes(now.tag) && now.flags & 1) {
        const name = (now.type?.name ?? now.type?.type?.name ?? "?").replace(/\d+$/, ""); // the bundler adds a number
        counts[name] = (counts[name] ?? 0) + 1;
      }
      if (before && now.child === before.child) return;
      for (let child = now.child; child; child = child.sibling) visit(child, child.alternate);
    };
    const w = window as unknown as Record<string, unknown>;
    w.__rendered = () => { const seen = counts; counts = {}; return seen; };
    w.__REACT_DEVTOOLS_GLOBAL_HOOK__ = {
      supportsFiber: true, renderers: new Map(), inject: () => 1, onCommitFiberUnmount: () => undefined,
      onCommitFiberRoot: (_id: number, root: { current: Fiber }) => visit(root.current, root.current.alternate),
    };
  });
}
type Counts = Record<string, number | undefined>;
const rendered = (page: Page) => page.evaluate(() => (window as unknown as { __rendered: () => Record<string, number> }).__rendered()) as Promise<Counts>;

test("a key press renders the composer, a new word one message", async ({ page }) => {
  await countRenders(page);
  await scriptStream(page);
  const messages = Array.from({ length: 30 }, (_, n) => ({ id: `long-${n}`, role: n % 2 ? "assistant" : "user", text: `Message ${n}`, metrics: null }));
  await mockChat(page, { sameSettings: true, threadOverrides: { messages } });
  await page.route("**/api/chat/studio/sessions/*/turn", (route) => route.fulfill({ json: { running: false, plans: [] } }));
  await goTo(page, "Chat", "Chat");
  await expect(bubbles(page)).toHaveCount(30);

  // The key goes in and the counts are read in one step, so no poll comes between.
  const perKey = await page.evaluate(() => {
    const w = window as unknown as { __rendered: () => Record<string, number> };
    const box = document.querySelector<HTMLTextAreaElement>(".composer textarea")!;
    w.__rendered();
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(box, "H");
    box.dispatchEvent(new Event("input", { bubbles: true }));
    return w.__rendered();
  }) as Counts;
  expect(perKey.ChatComposer).toBe(1);
  expect([perKey.App, perKey.ChatTab, perKey.ChatMessageBubble, perKey.ChatRow]).toEqual([undefined, undefined, undefined, undefined]);

  await page.locator(".composer textarea").fill("Hello");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect(bubbles(page)).toHaveCount(32);
  await push(page, [{ phase: "generating" }, { token: "One " }]);
  await expect(bubbles(page).last()).toContainText("One");
  expect((await rendered(page)).ChatRow, "the counter knows the names").toBeGreaterThan(0);
  await push(page, [{ token: "two" }]); // no poll runs while a reply is written
  await expect(bubbles(page).last()).toContainText("One two");
  const perWord = await rendered(page);
  expect([perWord.ChatMessageBubble, perWord.ChatRow]).toEqual([1, undefined]);
});
