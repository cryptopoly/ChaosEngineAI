import { test, expect } from "./fixtures";
import type { Page } from "@playwright/test";
import { openApp, openTab } from "./helpers";

// D0277: the app's background poll (backend health and the workspace, every 5 s) rests while the window is hidden
// and looks at once when it shows again. The page is marked hidden by overriding `document.visibilityState` and
// sending `visibilitychange`, as a minimised window does.

async function setHidden(page: Page, hidden: boolean) {
  await page.evaluate((isHidden) => {
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => (isHidden ? "hidden" : "visible") });
    document.dispatchEvent(new Event("visibilitychange"));
  }, hidden);
}

test("the background poll rests while the window is hidden and catches up at once when it shows", async ({ page }) => {
  const polls: number[] = [];
  page.on("request", (request) => {
    const url = request.url();
    if (url.includes("/api/health") || url.includes("/api/workspace")) polls.push(Date.now());
  });
  await openApp(page);
  // Visible: the poll runs (every 5 s once the backend is up).
  await expect.poll(() => polls.length, { timeout: 12_000 }).toBeGreaterThan(0);

  await setHidden(page, true);
  await page.waitForTimeout(500); // a request already on its way may still land
  const hiddenFrom = polls.length;
  await page.waitForTimeout(11_000); // two poll periods
  expect(polls.length, "no poll while hidden").toBe(hiddenFrom);

  const shownAt = Date.now();
  await setHidden(page, false);
  await expect.poll(() => polls.filter((at) => at >= shownAt).length, { timeout: 2_000 }).toBeGreaterThan(0);
});

// PF-11: both Studios look every 2 s for a run started elsewhere. That look rests in a hidden window too.
for (const [group, tab, path] of [["Images", "Studio", "/api/images/progress"], ["Video", "Studio", "/api/video/progress"]] as const) {
  test(`${group} Studio stops looking for a run elsewhere while the window is hidden`, async ({ page }) => {
    const looks: number[] = [];
    page.on("request", (request) => {
      if (new URL(request.url()).pathname === path) looks.push(Date.now());
    });
    await openApp(page);
    await openTab(page, group, tab);
    await expect.poll(() => looks.length, { timeout: 10_000 }).toBeGreaterThan(1);

    await setHidden(page, true);
    await page.waitForTimeout(500); // a request already on its way may still land
    const hiddenFrom = looks.length;
    await page.waitForTimeout(6_000); // three look periods
    expect(looks.length, "no look while hidden").toBe(hiddenFrom);

    const shownAt = Date.now();
    await setHidden(page, false);
    await expect.poll(() => looks.filter((at) => at >= shownAt).length, { timeout: 1_500 }).toBeGreaterThan(0);
  });
}
