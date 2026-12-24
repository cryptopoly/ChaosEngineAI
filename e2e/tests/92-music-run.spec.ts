import { test, expect } from "./fixtures";
import type { Page, Route } from "@playwright/test";
import { mockMusic, track } from "./audioUpscaleMocks";
import { goTo, openTab } from "./helpers";

// A track in the making is the person's own: Cancel names it (IMG-02 for music), and the page finds it again after a
// reload, with its progress, Cancel and the form (SND-11). The run, the progress and the Library are answered here.

const IDLE = {
  kind: "music", active: false, phase: "idle", message: "", step: 0, totalSteps: 0, startedAt: 0, updatedAt: 0, elapsedSeconds: 0, runLabel: null,
  runId: null as string | null, queue: { waiting: false, position: 0, agentAhead: false, runId: null as string | null },
};

/** The backend's side of one run: it goes on whatever the page does. */
async function mockRun(page: Page, kind: "track" | "sound") {
  let waiting: Route | null = null;
  const seen = { progress: { ...IDLE }, asked: [] as string[], cancelled: [] as unknown[], items: [] as unknown[] };
  await page.route("**/api/music/progress", (route: Route) => route.fulfill({ json: { progress: seen.progress } }));
  await page.route(kind === "sound" ? "**/api/music/sound/generate" : "**/api/music/generate", (route: Route) => {
    const { runId } = route.request().postDataJSON() as { runId: string };
    seen.asked.push(runId);
    const now = Date.now() / 1000;
    seen.progress = { ...IDLE, active: true, phase: "compose", step: 3, totalSteps: 8, startedAt: now, updatedAt: now, elapsedSeconds: 4, runId };
    waiting = route; // answered by ``answer``, or never: a page that is loaded again does not get it
  });
  await page.route("**/api/music/cancel", (route: Route) => {
    seen.cancelled.push(route.request().postDataJSON());
    seen.progress = { ...IDLE };
    return route.fulfill({ json: { cancelled: true } });
  });
  await page.route("**/api/music/library", (route: Route) =>
    route.fulfill({ json: { items: seen.items, unsaved: [], count: seen.items.length, diskBytes: 1 } }),
  );
  return {
    seen,
    answer: (status: number, json: unknown) => void waiting?.fulfill({ status, json }),
    finish() {
      const now = Math.ceil(Date.now() / 1000) + 1;
      seen.items = [track(1, kind, { createdAt: now, updatedAt: now, jobSeconds: 1, source: "ui" }), track(2, kind, { source: "ui" })];
      seen.progress = { ...IDLE };
    },
  };
}

test("a track goes on over a reload: form, progress, Cancel, then the result", async ({ page }) => {
  await mockMusic(page);
  const run = await mockRun(page, "track");
  await goTo(page, "Music and Audio", "Studio");
  await page.getByRole("button", { name: "Instrumental", exact: true }).click();
  await page.getByPlaceholder(/warm lo-fi hip hop/).fill("harbour at night, slow piano");
  await page.getByRole("button", { name: "Make track", exact: true }).click();
  await expect(page.locator(".music-studio__running")).toBeVisible();

  await page.reload();
  await openTab(page, "Music and Audio", "Studio");
  await expect(page.getByPlaceholder(/warm lo-fi hip hop/)).toHaveValue("harbour at night, slow piano");
  await expect(page.getByRole("button", { name: "Instrumental", exact: true })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".music-studio__running")).toBeVisible();
  await expect(page.locator(".music-studio__running")).toContainText("3 / 8");
  await expect(page.locator(".music-studio__running").getByRole("button", { name: "Cancel" })).toBeEnabled();

  run.finish();
  await expect(page.locator(".music-studio__running")).toHaveCount(0);
  await expect(page.getByRole("region", { name: "Latest track" })).toContainText("Harbour lights 1");
  expect(run.seen.asked).toHaveLength(1);
});

test("two windows: each finds its own track after a reload, and Cancel in one leaves the other's alone", async ({ page: windowA }) => {
  const windowB = await windowA.context().newPage();
  const queue = [] as string[];
  const cancelled = [] as unknown[];
  // One backend for both: the first run asked for is at work, the second waits.
  for (const page of [windowA, windowB]) {
    await mockMusic(page);
    await page.route("**/api/music/progress", (route: Route) => {
      const [at, next] = [queue[0] ?? null, queue[1] ?? null];
      const progress = { ...IDLE, active: at !== null, phase: "compose", step: 3, totalSteps: 8, startedAt: at ? Date.now() / 1000 : 0, runId: at,
        queue: { waiting: next !== null, position: next ? 1 : 0, agentAhead: false, runId: next } };
      return route.fulfill({ json: { progress } });
    });
    await page.route("**/api/music/generate", (route: Route) => void queue.push((route.request().postDataJSON() as { runId: string }).runId));
    await page.route("**/api/music/cancel", (route: Route) => {
      const { runId } = route.request().postDataJSON() as { runId: string };
      cancelled.push(runId);
      queue.splice(queue.indexOf(runId), 1);
      return route.fulfill({ json: { cancelled: true } });
    });
    await page.route("**/api/music/library", (route: Route) => route.fulfill({ json: { items: [], unsaved: [], count: 0, diskBytes: 1 } }));
    await goTo(page, "Music and Audio", "Studio");
    await page.getByRole("button", { name: "Instrumental", exact: true }).click();
  }
  const run = (page: Page) => page.locator(".music-studio__running");
  for (const [index, page] of [windowA, windowB].entries()) {
    await page.getByPlaceholder(/warm lo-fi hip hop/).fill(`track ${index}`);
    await page.getByRole("button", { name: "Make track", exact: true }).click();
    await expect.poll(() => queue.length).toBe(index + 1);
  }
  const [a, b] = queue;

  await windowB.reload();
  await openTab(windowB, "Music and Audio", "Studio");
  await expect(run(windowB)).toContainText("Queued: yours starts after the job ahead of it.");
  await expect(run(windowB)).not.toContainText("3 / 8");
  await run(windowB).getByRole("button", { name: "Cancel" }).click();
  await expect(windowB.getByText("Cancelled.", { exact: true }).first()).toBeVisible();
  expect(cancelled).toEqual([b]);
  expect(queue).toEqual([a]);

  await windowA.reload();
  await openTab(windowA, "Music and Audio", "Studio");
  await expect(run(windowA)).toContainText("3 / 8");
  // A window that started nothing takes over nothing: its form is free.
  const windowC = await windowA.context().newPage();
  await mockMusic(windowC);
  await windowC.route("**/api/music/progress", (route: Route) => route.fulfill({ json: { progress: { ...IDLE, active: true, phase: "compose", step: 3, totalSteps: 8, startedAt: Date.now() / 1000, runId: a } } }));
  await goTo(windowC, "Music and Audio", "Studio");
  await expect(windowC.getByPlaceholder(/warm lo-fi hip hop/)).toBeEnabled();
  await expect(run(windowC)).toHaveCount(0);
  for (const page of [windowB, windowC]) await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("a sound is found again in the Sounds mode, and Cancel stops it by its id", async ({ page }) => {
  await mockMusic(page);
  const run = await mockRun(page, "sound");
  await goTo(page, "Music and Audio", "Studio");
  await page.getByRole("group", { name: "Music or sound effects" }).getByRole("button", { name: "Sounds", exact: true }).click();
  await page.locator(".music-studio textarea").first().fill("door creaking open");
  await page.getByRole("button", { name: "Make sound", exact: true }).click();
  await expect.poll(() => run.seen.asked.length).toBe(1);

  await page.reload();
  await openTab(page, "Music and Audio", "Studio");
  await page.locator(".music-studio__running").getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByText("Cancelled.")).toBeVisible();
  expect(run.seen.cancelled).toEqual([{ runId: run.seen.asked[0] }]);
  await expect(page.locator(".music-studio textarea").first()).toHaveValue("door creaking open");
});

test("by keyboard: Cancel has the focus while a track is made, and at the end it is back where it was", async ({ page }) => {
  await mockMusic(page);
  const run = await mockRun(page, "track");
  await goTo(page, "Music and Audio", "Studio");
  await page.getByRole("button", { name: "Instrumental", exact: true }).click();
  await page.getByPlaceholder(/warm lo-fi hip hop/).fill("harbour at night, slow piano");
  const make = page.getByRole("button", { name: "Make track", exact: true });
  const cancel = page.locator(".music-studio__running").getByRole("button", { name: "Cancel" });
  await make.focus();
  await page.keyboard.press("Enter");
  await expect(cancel).toBeFocused();
  await page.keyboard.press("Enter");
  run.answer(409, { detail: "cancelled" });
  await expect(page.getByText("Cancelled.", { exact: true }).first()).toBeVisible();
  await expect(make).toBeFocused();

  await page.keyboard.press("Enter");
  await expect(cancel).toBeFocused();
  run.finish();
  run.answer(200, { items: run.seen.items.slice(0, 1), seed: 4, seconds: 9 });
  await expect(page.getByRole("status").filter({ hasText: "Track ready" })).toBeAttached();
  await expect(make).toBeFocused();
});

test("lyrics that are too long stay whole, and the page says by how much for the model that is chosen (SND-16)", async ({ page }) => {
  await mockMusic(page);
  await goTo(page, "Music and Audio", "Studio");
  await page.getByPlaceholder(/warm lo-fi hip hop/).fill("slow piano");
  const lyrics = page.getByPlaceholder(/\[verse\]/);
  await lyrics.fill("la ".repeat(2000));
  await expect(lyrics).toHaveValue("la ".repeat(2000));
  // This model reads description and lyrics in one; the other takes 4096 characters of lyrics alone.
  await expect(page.getByText("6000 / 4086 · 1,914 characters too many")).toBeVisible();
  await expect(page.getByText("ACE Music V1 Flash reads at most 4096 characters in the description and the lyrics together.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Make track", exact: true })).toBeDisabled();
  await page.locator(".music-studio__model-bar select").selectOption({ label: "ACE-Step 1.5 turbo" });
  await expect(page.getByText("6000 / 4096 · 1,904 characters too many")).toBeVisible();
  await expect(page.getByRole("button", { name: "Make track", exact: true })).toBeDisabled();
  await lyrics.fill("la la");
  await expect(page.getByRole("button", { name: "Make track", exact: true })).toBeEnabled();
});
