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
  const seen = { progress: { ...IDLE }, asked: [] as string[], cancelled: [] as unknown[], items: [] as unknown[] };
  await page.route("**/api/music/progress", (route: Route) => route.fulfill({ json: { progress: seen.progress } }));
  await page.route(kind === "sound" ? "**/api/music/sound/generate" : "**/api/music/generate", (route: Route) => {
    const { runId } = route.request().postDataJSON() as { runId: string };
    seen.asked.push(runId);
    const now = Date.now() / 1000;
    seen.progress = { ...IDLE, active: true, phase: "compose", step: 3, totalSteps: 8, startedAt: now, updatedAt: now, elapsedSeconds: 4, runId };
    // No answer: the page that asked is gone before the track is done.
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
    finish() {
      const now = Math.ceil(Date.now() / 1000) + 1;
      seen.items = [track(1, kind, { createdAt: now, updatedAt: now, source: "ui" }), track(2, kind, { source: "ui" })];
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
