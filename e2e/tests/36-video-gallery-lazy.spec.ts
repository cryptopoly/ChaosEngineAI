import { test, expect } from "./fixtures";
import { goTo } from "./helpers";

// Review stream D: the Video Gallery fetched every clip as a whole file the moment it opened (133 clips, about
// 100 MB, on the owner's library). A card now fetches when it scrolls into view: its poster frame, and its clip
// when the clip is going to play (B1391). Forty mocked clips: only the first rows are asked for, the last one
// only after scrolling to it, and with Auto-Play off no clip is fetched at all until one is played.

function clip(i: number) {
  return {
    artifactId: `lazy-${i}`,
    modelId: "mock/video",
    modelName: "Mock video",
    prompt: `clip prompt ${i}`,
    width: 640,
    height: 360,
    numFrames: 24,
    fps: 24,
    steps: 4,
    guidance: 1,
    seed: i,
    createdAt: new Date(Date.UTC(2026, 10, 1, 12, 0, 0) - i * 60_000).toISOString(),
    durationSeconds: 2,
    clipDurationSeconds: 1,
    projectId: null,
    projectName: null,
  };
}

const POSTER = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="36"><rect width="64" height="36" fill="#246"/></svg>';

test("Video Gallery: clips load as their cards come into view, not all at once", async ({ page }) => {
  const asked = new Set<string>();
  const posters = new Set<string>();
  await page.route("**/api/video/outputs", (route) =>
    route.fulfill({ json: { outputs: Array.from({ length: 40 }, (_, i) => clip(i + 1)) } }),
  );
  await page.route("**/api/video/outputs/*/file", (route) => {
    if (route.request().method() === "GET") asked.add(/outputs\/([^/]+)\/file/.exec(route.request().url())![1]);
    return route.fulfill({ status: 404, body: "" });
  });
  await page.route("**/api/video/outputs/*/poster", (route) => {
    posters.add(/outputs\/([^/]+)\/poster/.exec(route.request().url())![1]);
    return route.fulfill({ status: 200, contentType: "image/svg+xml", body: POSTER });
  });
  await goTo(page, "Video", "Gallery");
  const cards = page.locator(".video-output-card");
  await expect(cards).toHaveCount(40);
  await expect.poll(() => asked.size).toBeGreaterThan(0);
  await page.waitForTimeout(1500);
  expect(asked.size, `asked for ${[...asked].join(", ")}`).toBeLessThanOrEqual(16);
  expect(posters.size, `posters for ${[...posters].join(", ")}`).toBeLessThanOrEqual(16);
  expect(asked.has("lazy-1")).toBe(true);
  expect(posters.has("lazy-1")).toBe(true);
  expect(asked.has("lazy-40")).toBe(false);
  expect(posters.has("lazy-40")).toBe(false);
  // A card that was never in view has no picture yet, and has not failed.
  await expect(cards.last().locator("img")).toHaveCount(0);
  await expect(cards.last().locator('[role="alert"]')).toHaveCount(0);

  await cards.last().scrollIntoViewIfNeeded();
  await expect.poll(() => posters.has("lazy-40")).toBe(true);
  await expect.poll(() => asked.has("lazy-40")).toBe(true);
  expect(asked.size).toBeLessThan(40);
});

test("Video Gallery: with Auto-Play off a card shows its poster and fetches the clip only when played", async ({ page }) => {
  let files = 0;
  const posters = new Set<string>();
  await page.route("**/api/video/outputs", (route) =>
    route.fulfill({ json: { outputs: Array.from({ length: 6 }, (_, i) => clip(i + 1)) } }),
  );
  await page.route("**/api/video/outputs/*/file", (route) => {
    files += 1;
    return route.fulfill({ status: 404, body: "" });
  });
  await page.route("**/api/video/outputs/*/poster", (route) => {
    posters.add(/outputs\/([^/]+)\/poster/.exec(route.request().url())![1]);
    return route.fulfill({ status: 200, contentType: "image/svg+xml", body: POSTER });
  });
  await goTo(page, "Video", "Gallery");
  const cards = page.locator(".video-output-card");
  await expect(cards).toHaveCount(6);
  // Auto-Play starts on. Once it is off, cards that come back onto the page ask for their poster only.
  await page.locator(".gallery-toolbar").getByLabel("Auto-Play").uncheck();
  await expect.poll(() => posters.size).toBe(6);
  await expect(cards.first().locator(".gallery-card__preview img")).toBeVisible();
  const before = files;
  await page.locator(".gallery-toolbar").getByRole("searchbox").fill("clip prompt 3");
  await expect(cards).toHaveCount(1);
  await page.locator(".gallery-toolbar").getByRole("searchbox").fill("");
  await expect(cards).toHaveCount(6);
  await page.waitForTimeout(800);
  expect(files, "no clip fetched while Auto-Play is off").toBe(before);
});
