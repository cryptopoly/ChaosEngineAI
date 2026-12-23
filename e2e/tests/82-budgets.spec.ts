import type { Page } from "@playwright/test";
import { tabs } from "../../src/constants/tabs";
import { test, expect } from "./fixtures";
import { mockChat, push, savedThread, scriptStream } from "./chatMocks";
import { API_BASE, goTo, openApp, openProject, primaryNav, seedProject, showExperimentalTabs } from "./helpers";

// PF-16: what the page may cost, as counts that a busy computer does not change. The page's clock is the test's own,
// so nothing here waits for time to pass. The other budgets are listed in docs/agents/code-quality.md.

test.use({ viewport: { width: 1400, height: 900 } });

/** Counts every component that renders, the way React's own developer tools learn of it. */
async function countRenders(page: Page) {
  await page.addInitScript(() => {
    type Fiber = { tag: number; flags: number; type: { name?: string; type?: { name?: string } }; child: Fiber | null; sibling: Fiber | null; alternate: Fiber | null };
    let counts: Record<string, number> = {};
    const visit = (now: Fiber, before: Fiber | null) => {
      if (now === before) return;
      if ([0, 11, 14, 15].includes(now.tag) && now.flags & 1) { // a function, a forward ref or a memo that did render
        const name = now.type?.name ?? now.type?.type?.name ?? "?";
        counts[name] = (counts[name] ?? 0) + 1;
      }
      if (before && now.child === before.child) return;
      for (let child = now.child; child; child = child.sibling) visit(child, child.alternate);
    };
    Object.assign(window, {
      __rendered: () => { const seen = counts; counts = {}; return seen; },
      __REACT_DEVTOOLS_GLOBAL_HOOK__: {
        supportsFiber: true, renderers: new Map(), inject: () => 1, onCommitFiberUnmount: () => undefined,
        onCommitFiberRoot: (_id: number, root: { current: Fiber }) => visit(root.current, root.current.alternate),
      },
    });
  });
  /** How many since the last call, and which. */
  return async () => {
    const seen = await page.evaluate(() => (window as unknown as { __rendered: () => Record<string, number> }).__rendered());
    return { count: Object.values(seen).reduce((sum, n) => sum + n, 0), which: JSON.stringify(seen) };
  };
}

// 81-chats-on-demand names the components that must stay still; this one counts all of them, in a long chat.
test("with 200 messages and 200 chats a key press and a new word render only what they change (PF-7)", async ({ page }) => {
  test.setTimeout(90_000);
  const rendered = await countRenders(page);
  await scriptStream(page);
  await page.clock.install();
  await mockChat(page, {
    sameSettings: true,
    threadOverrides: { messages: Array.from({ length: 200 }, (_, n) => ({ id: `long-${n}`, role: n % 2 ? "assistant" : "user", text: `Message ${n}`, metrics: null })) },
    otherThreads: Array.from({ length: 199 }, (_, n) => savedThread("pc", { id: `other-${n}`, title: `Other chat ${n}` })),
  });
  await page.route("**/api/chat/studio/sessions/*/turn", (route) => route.fulfill({ json: { running: false, plans: [] } }));
  await goTo(page, "Chat", "Chat");
  const bubbles = page.locator(".message-bubble");
  await expect(bubbles).toHaveCount(200);
  await expect(page.locator(".session-row")).toHaveCount(200);

  // From here on no poll and no timer comes between. An answer that was still under way can add its own renders to one
  // key or word, so the least of a few counts.
  await page.clock.pauseAt(await page.evaluate(() => Date.now() + 1_000));
  type Seen = Awaited<ReturnType<typeof rendered>>;
  const leastOf = async (inputs: string[], enter: (input: string) => Promise<void>) => {
    const seen: Seen[] = [];
    await rendered();
    for (const input of inputs) {
      await enter(input);
      seen.push(await rendered());
    }
    return seen.reduce((least, next) => (next.count < least.count ? next : least));
  };
  const key = await leastOf(["a", "b", "c", "d", "e"], async (letter) => {
    await page.locator(".composer textarea").press(letter);
    await page.clock.runFor(100);
  });
  // 8, all in the composer; it was 656. The Chat page without its messages and chats is 13 more, the app 60.
  expect(key.count, key.which).toBeGreaterThan(0);
  expect(key.count, key.which).toBeLessThanOrEqual(14);

  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect(bubbles).toHaveCount(202);
  await push(page, [{ phase: "generating" }]);
  const word = await leastOf(["one ", "two ", "three ", "four "], async (text) => {
    await push(page, [{ token: text }]);
    await expect(async () => {
      await page.clock.runFor(50);
      expect(await bubbles.last().innerText()).toContain(text.trim());
    }).toPass({ timeout: 20_000 });
  });
  // 61: the message, and the app around it. The other messages or the chats would be 200 more.
  expect(word.count, word.which).toBeGreaterThan(0);
  expect(word.count, word.which).toBeLessThanOrEqual(100);
});

const showWindow = (page: Page, state: "hidden" | "visible") =>
  page.evaluate((value) => {
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => value });
    Object.defineProperty(document, "hidden", { configurable: true, get: () => value === "hidden" });
    document.dispatchEvent(new Event("visibilitychange"));
  }, state);

/** Asked of the backend by a hidden window all the same. Take a line out when its poll learns to rest. */
const ASKED_WHILE_HIDDEN = [
  /^GET \/api\/system\/gpu-status$/, // useGpuStatus: every 10 s after the start until torch is there, 30 times at most
  /^GET \/api\/hf-stats$/, // useHubStatsItems: 15 s apart while the Hub has not answered the backend (no internet), 3 times more at most
  /^GET \/api\/storyboard\/projects\/[^/]+\/lead$/, // useLead: every 10 s while a film is open, every 2 s while its lead works
];

// 75-hidden-window-polling holds that three of these polls come back when the window shows again.
test("on every tab and every step of a film a hidden window asks the backend for nothing (D0277, PF-11)", async ({ page, request }) => {
  test.setTimeout(180_000);
  const film = await seedProject(request, { name: `Hidden window ${Date.now()}`, shots: 2, takes: 1 });
  await showExperimentalTabs(page);
  await page.clock.install();
  let asked: string[] = [];
  const underWay = new Map<unknown, string>();
  page.on("request", (sent) => {
    if (!sent.url().startsWith(API_BASE)) return;
    const what = `${sent.method()} ${new URL(sent.url()).pathname}`;
    asked.push(what);
    underWay.set(sent, what);
  });
  page.on("requestfinished", (sent) => underWay.delete(sent));
  page.on("requestfailed", (sent) => underWay.delete(sent));
  page.on("response", (answer) => { // the Server page's live log stays open
    if (answer.headers()["content-type"]?.includes("event-stream")) underWay.delete(answer.request());
  });
  const answered = () => expect.poll(() => [...underWay.values()], { timeout: 30_000 }).toEqual([]);
  /** What is asked while the page's clock goes on by so much. */
  const askedIn = async (ms: number) => {
    await answered();
    asked = [];
    await page.clock.runFor(ms);
    await page.evaluate(() => fetch("/").then((answer) => answer.text())); // the ones before it are known once this is
    await answered();
    return [...new Set(asked)].filter((what) => !ASKED_WHILE_HIDDEN.some((known) => known.test(what)));
  };

  await openApp(page);
  expect(await askedIn(5_500), "a window that shows does ask").not.toEqual([]);

  const found: Record<string, string[]> = {};
  const looked: string[] = [];
  const hide = async (where: string) => {
    looked.push(where);
    // What the page opens with is asked for first; its polls leave a second free between them.
    for (let second = 0; second < 20 && (await askedIn(1_000)).length > 0; second += 1);
    await showWindow(page, "hidden");
    // A straggler of the opening asks once; a poll asks in the next minute too.
    if ((await askedIn(61_000)).length > 0) {
      const again = await askedIn(61_000);
      if (again.length > 0) found[where] = again;
    }
    await showWindow(page, "visible");
  };
  const nav = await primaryNav(page);
  for (const button of await nav.locator(".nav-button").all()) {
    await button.click();
    await hide(await button.locator("strong").innerText());
  }
  for (const header of await nav.locator(".nav-group-header").all()) {
    if ((await header.getAttribute("aria-expanded")) !== "true") await header.click();
    for (const child of await nav.locator(".nav-group.open .nav-child-button").all()) {
      await child.click();
      await hide(`${await header.innerText()} > ${await child.innerText()}`);
    }
  }
  expect(looked.length, looked.join(", ")).toBeGreaterThanOrEqual(tabs.length - 1); // Conversion is for Macs only
  await openProject(page, film.name);
  for (const step of await page.getByRole("tablist", { name: "Project" }).getByRole("tab").all()) {
    await step.click();
    await hide(`film > ${(await step.innerText()).replace(/\s+/g, " ")}`);
  }
  expect(looked.length, looked.join(", ")).toBeGreaterThan(tabs.length + 5);
  expect(found).toEqual({});
});
