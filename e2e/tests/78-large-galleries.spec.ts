import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo } from "./helpers";
import { CLIP_WEBM } from "./libraryMocks";

// Galleries with hundreds or thousands of saved items: only what is on the screen may cost anything.

const POSTER = '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="36"><rect width="64" height="36" fill="#246"/></svg>';

function clip(i: number) {
  return {
    artifactId: `clip-${i}`, modelId: "mock/video", modelName: "Mock video", prompt: `clip prompt ${i}`, width: 320, height: 192,
    numFrames: 24, fps: 24, steps: 4, guidance: 1, seed: i, createdAt: new Date(Date.UTC(2026, 10, 1, 12, 0, 0) - i * 60_000).toISOString(),
    durationSeconds: 2, clipDurationSeconds: 1, hasAudio: i === 1, projectId: null, projectName: null,
  };
}

async function openClips(page: Page, count: number) {
  await page.route("**/api/video/outputs", (route) =>
    route.fulfill({ json: { outputs: Array.from({ length: count }, (_, i) => clip(i + 1)) } }));
  await page.route("**/api/video/outputs/*/file", (route) => route.fulfill({ contentType: "video/webm", body: CLIP_WEBM }));
  await page.route("**/api/video/outputs/*/poster", (route) => route.fulfill({ contentType: "image/svg+xml", body: POSTER }));
  await goTo(page, "Video", "Gallery");
  await expect(page.locator(".video-output-card")).toHaveCount(count);
}

/** Clips playing on the screen and off it, and clips whose file is held. */
const clipsNow = (page: Page) =>
  page.evaluate(() => {
    const all = [...document.querySelectorAll("video")];
    const seen = (el: Element) => {
      const box = el.getBoundingClientRect();
      return box.bottom > 0 && box.top < window.innerHeight;
    };
    const playing = all.filter((video) => !video.paused);
    return { held: all.length, onScreen: playing.filter(seen).length, offScreen: playing.filter((video) => !seen(video)).length };
  });

/** Scrolls the page the way a person does, a part of a screen at a time. */
async function scrollThrough(page: Page, direction: 1 | -1) {
  await page.mouse.move(700, 450);
  let before = -1;
  for (let i = 0; i < 400; i += 1) {
    await page.mouse.wheel(0, direction * 1200);
    await page.waitForTimeout(25);
    const at = await page.evaluate(() => Math.round(document.querySelector(".gallery-grid")!.getBoundingClientRect().top));
    if (at === before) return;
    before = at;
  }
}

test("Video Gallery: a clip plays only while it is on the screen, and few are held in memory (PF-3)", async ({ page }) => {
  test.setTimeout(120_000);
  await openClips(page, 300);
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBeGreaterThan(0);

  await scrollThrough(page, 1);
  await expect(page.locator(".video-output-card").last()).toBeInViewport();
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBeGreaterThan(0);
  const atTheEnd = await clipsNow(page);
  expect(atTheEnd.offScreen).toBe(0);
  expect(atTheEnd.held).toBeLessThanOrEqual(24);

  await scrollThrough(page, -1);
  await expect(page.locator(".video-output-card").first()).toBeInViewport();
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBeGreaterThan(0);
  const backAtTheTop = await clipsNow(page);
  expect(backAtTheTop.offScreen).toBe(0);
  expect(backAtTheTop.held).toBeLessThanOrEqual(24);
});

test("Video Gallery: a clip scrolled past comes back where the person left it", async ({ page }) => {
  test.setTimeout(60_000);
  await openClips(page, 120);
  const first = page.locator(".video-output-card").first();
  await expect(first.locator("video")).toBeVisible();
  // The person stops the first clip part of the way through and turns its sound on.
  await first.locator("video").evaluate(async (video: HTMLVideoElement) => {
    video.pause();
    video.currentTime = 0.5;
    video.muted = false;
  });
  for (const far of [6, 119]) {
    await page.locator(".video-output-card").nth(far).scrollIntoViewIfNeeded();
    await expect(first).not.toBeInViewport();
    await page.waitForTimeout(400);
    // Far away its file is let go of; a poster stands in for it, never an empty card.
    if (far === 119) {
      await scrollThrough(page, -1);
      await scrollThrough(page, 1);
      await expect(first.locator("video")).toHaveCount(0);
      await expect(first.locator("img")).toHaveCount(1);
    }
    await first.scrollIntoViewIfNeeded();
    await expect(first.locator("video")).toBeVisible();
    await page.waitForTimeout(400);
    expect(await first.locator("video").evaluate((video: HTMLVideoElement) => ({ paused: video.paused, muted: video.muted, time: video.currentTime })))
      .toEqual({ paused: true, muted: false, time: 0.5 });
  }
});

test("Video Gallery: every clip stops while the window is hidden, and goes on when it shows again", async ({ page }) => {
  await openClips(page, 12);
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBeGreaterThan(1);
  const show = (state: "hidden" | "visible") =>
    page.evaluate((value) => {
      Object.defineProperty(document, "visibilityState", { configurable: true, get: () => value });
      Object.defineProperty(document, "hidden", { configurable: true, get: () => value === "hidden" });
      document.dispatchEvent(new Event("visibilitychange"));
    }, state);
  await show("hidden");
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBe(0);
  expect((await clipsNow(page)).offScreen).toBe(0);
  await show("visible");
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBeGreaterThan(1);
  // Another page of the app keeps no gallery clip at all.
  await goTo(page, "Image", "Gallery");
  await expect(page.locator("video")).toHaveCount(0);
});
