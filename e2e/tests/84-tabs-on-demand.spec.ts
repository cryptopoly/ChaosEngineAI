import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { mockChat, push, savedThread, scriptStream } from "./chatMocks";
import { openApp, openTab, primaryNav } from "./helpers";

// PF-10: the tabs are files of their own, fetched when a tab is first opened or when the app is idle after its
// start. A slow file leaves a quiet line, a failed one offers Try again, and a chat still opens at its end.

const place = (page: Page) => page.locator("#main-content");
const voiceLibrary = (page: Page) => place(page).getByPlaceholder("Search titles and text");

/** As openTab, without waiting for the tab. */
async function choose(page: Page, group: string, child: string): Promise<void> {
  const nav = await primaryNav(page);
  const header = nav.locator(".nav-group-header", { hasText: group });
  if ((await header.getAttribute("aria-expanded")) !== "true") await header.click();
  await nav.locator(".nav-child-button", { hasText: new RegExp(`^${child}$`) }).click();
}

/** Holds a tab's file back until the returned function is called. */
async function hold(page: Page, file: string): Promise<() => void> {
  let release = () => {};
  const held = new Promise<void>((resolve) => { release = resolve; });
  await page.route(`**/src/app/${file}*`, async (route) => {
    await held;
    await route.fallback();
  });
  return release;
}

test("a tab whose file is slow: a quiet line, then its page, with the focus where it was", async ({ page }) => {
  const release = await hold(page, "VoiceTabs.tsx");
  await openApp(page);
  await choose(page, "Voice", "Library");
  await expect(place(page).getByRole("status")).toHaveText("Loading…");
  await expect(page.locator(".workspace-header h1, .workspace-header h2").first()).toContainText("Library");
  await page.screenshot({ path: test.info().outputPath("loading.png") });
  release();
  await expect(place(page).getByRole("status").filter({ hasText: "Loading…" })).toHaveCount(0);
  await expect(voiceLibrary(page)).toBeVisible();
  await expect(page.locator(".nav-child-button", { hasText: /^Library$/ }).and(page.locator(":focus"))).toHaveCount(1);
});

test("a tab whose file did not come says so, and Try again brings it", async ({ page }) => {
  let broken = true;
  await page.route("**/src/app/VoiceTabs.tsx*", (route) => (broken ? route.abort() : route.fallback()));
  await openApp(page);
  await openTab(page, "Voice", "Library");
  const failure = place(page).getByRole("alert");
  await expect(failure).toContainText("This page could not be loaded.");
  await page.screenshot({ path: test.info().outputPath("failed.png") });
  // The other tabs are not touched by it.
  await openTab(page, "Voice", "Models");
  await expect(failure).toContainText("This page could not be loaded.");
  await (await primaryNav(page)).locator(".nav-button", { hasText: /^Dashboard/ }).click();
  await expect(failure).toHaveCount(0);
  // Still broken, but the page itself can be reached: loading the window again may help (some browsers keep the failed
  // import). It ends a reply under way, so the page says so and waits for the person.
  await openTab(page, "Voice", "Library");
  await page.evaluate(() => { (window as unknown as { __same: boolean }).__same = true; });
  const tryAgain = failure.getByRole("button", { name: "Try again" });
  const reload = failure.getByRole("button", { name: "Load the window again" });
  const box = (await tryAgain.boundingBox())!;
  const samePlace = () => page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
  await samePlace();
  await expect(failure).toContainText("it stops a reply under way, and text you have not sent or saved is lost");
  await expect(reload).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("reload.png") });
  // The second click of a double click lands where the first one did: that must not load the window before the line is read.
  let documents = 0;
  page.on("request", (request) => { if (request.isNavigationRequest() && request.frame() === page.mainFrame()) documents += 1; });
  await samePlace();
  await expect(reload).toBeVisible();
  expect(documents).toBe(0);
  expect(await page.evaluate(() => (window as unknown as { __same?: boolean }).__same)).toBe(true);
  const loadedAgain = page.waitForEvent("load");
  await reload.click();
  await loadedAgain;
  await expect(page.locator(".loading-state")).toHaveCount(0);
  await openTab(page, "Voice", "Library");
  await expect(failure).toBeVisible();
  broken = false;
  await failure.getByRole("button", { name: "Try again" }).click();
  await expect(voiceLibrary(page)).toBeVisible();
  await expect(failure).toHaveCount(0);
});

test("once the app was idle, every tab opens with nothing left to fetch from", async ({ page }) => {
  const wanted = new Set(["ModelsTabs", "ImageTabs", "VideoTabs", "VoiceTabs", "MusicTabs", "StoryboardView", "ChatTabs", "BenchmarkTabs", "SystemTabs"]);
  page.on("requestfinished", (request) => {
    wanted.delete(/\/src\/app\/(\w+)\.tsx/.exec(request.url())?.[1] ?? "");
  });
  await openApp(page);
  await expect.poll(() => [...wanted], { timeout: 60_000 }).toEqual([]);
  await page.waitForLoadState("networkidle");
  await page.route("**/src/**", (route) => route.abort());
  for (const [group, child] of [["Chat", "Chat"], ["Images", "Studio"], ["Video", "Gallery"], ["Voice", "Library"], ["Music and Audio", "Studio"]]) {
    await openTab(page, group, child);
    await expect(place(page).locator("button").first(), `${group} ${child}`).toBeVisible();
    await expect(place(page).getByText("This page could not be loaded.")).toHaveCount(0);
  }
});

test("a long chat opens at its end and follows the reply, also when its page came late", async ({ page }) => {
  const release = await hold(page, "ChatTabs.tsx");
  const messages = Array.from({ length: 30 }, (_, n) => ({
    id: `m${n}`, role: n % 2 ? "assistant" : "user", text: `Line ${n}. `.repeat(40), metrics: null,
  }));
  await scriptStream(page);
  await mockChat(page, { sameSettings: true, threadOverrides: { messages: savedThread("pc").messages.concat(messages as never) } });
  await openApp(page);
  await choose(page, "Chat", "Chat");
  await expect(place(page).getByRole("status")).toHaveText("Loading…");
  release();
  const list = page.locator(".message-list");
  const below = () => list.evaluate((el) => Math.round(el.scrollHeight - el.clientHeight - el.scrollTop));
  await expect(list).toBeVisible();
  await expect.poll(() => list.evaluate((el) => el.scrollTop)).toBeGreaterThan(500);
  await expect.poll(below).toBeLessThan(5);
  // Scrolling up is still noticed: the reply that comes in does not pull the view down.
  await page.locator(".composer-input-wrap textarea").fill("Go on");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(() => page.evaluate(() => (window as unknown as { __sent: unknown[] }).__sent.length)).toBe(1);
  await push(page, [{ token: "More words. ".repeat(200) }]);
  await expect(list).toContainText("More words.");
  await expect.poll(below).toBeLessThan(5);
  await list.hover();
  await page.mouse.wheel(0, -900);
  await expect.poll(below).toBeGreaterThan(300);
  await push(page, [{ token: "Even more words. ".repeat(200) }]);
  await expect(list).toContainText("Even more words.");
  expect(await below()).toBeGreaterThan(300);
});
