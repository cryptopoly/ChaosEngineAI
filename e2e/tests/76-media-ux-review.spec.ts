import { test, expect } from "./fixtures";
import { goTo } from "./helpers";
import { mockMusicLibrary, track } from "./libraryMocks";

// UX review 2026-12-21, media: two checks the review asked for.
// MEDIA-1: on a cold start Image Studio says it is checking the models until the catalogue and the runtime have
// answered; it never says "No models installed" or "Using placeholder outputs" while they are still on the way.
// MEDIA-11: a Music Library card plays in one press (the file still loads only when asked for).

/** A silent mono 16-bit WAV of `seconds` at 8 kHz. */
function silentWav(seconds: number): Buffer {
  const rate = 8000;
  const samples = rate * seconds;
  const data = samples * 2;
  const buffer = Buffer.alloc(44 + data);
  buffer.write("RIFF", 0);
  buffer.writeUInt32LE(36 + data, 4);
  buffer.write("WAVE", 8);
  buffer.write("fmt ", 12);
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20);
  buffer.writeUInt16LE(1, 22);
  buffer.writeUInt32LE(rate, 24);
  buffer.writeUInt32LE(rate * 2, 28);
  buffer.writeUInt16LE(2, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write("data", 36);
  buffer.writeUInt32LE(data, 40);
  return buffer;
}

test("Image Studio: Checking models while the catalogue loads, never No models installed (MEDIA-1)", async ({ page }) => {
  let release!: () => void;
  const answered = new Promise<void>((resolve) => {
    release = resolve;
  });
  const hold = async (route: import("@playwright/test").Route) => {
    await answered;
    await route.fallback();
  };
  await page.route("**/api/images/catalog", hold);
  await page.route("**/api/images/runtime", hold);
  await goTo(page, "Images", "Studio");

  const model = page.locator(".image-studio__model");
  await expect(model.locator("option", { hasText: "Checking models…" })).toHaveCount(1);
  // Still checking a moment later, and no false alarm meanwhile.
  await page.waitForTimeout(1000);
  const main = page.getByRole("main");
  await expect(model.locator("option", { hasText: "Checking models…" })).toHaveCount(1);
  for (const alarm of ["No models installed", "Using placeholder outputs", "Install GPU runtime", "You don't have any image models"]) {
    await expect(main).not.toContainText(alarm);
  }

  release();
  await expect(model.locator("option", { hasText: "Checking models…" })).toHaveCount(0);
});

test("Music Library: one press on a card's play button loads the audio and plays it (MEDIA-11)", async ({ page }) => {
  await mockMusicLibrary(page, [track(1, "track")]);
  let fetched = 0;
  await page.route(/\/api\/music\/library\/m-1\/audio/, (route) => {
    fetched += 1;
    return route.fulfill({ status: 200, contentType: "audio/wav", body: silentWav(20) });
  });
  await goTo(page, "Music and Audio", "Library");

  const card = page.locator(".music-library__item").first();
  await expect(card).toBeVisible();
  await expect(card).not.toContainText("Load the audio");
  const play = card.getByRole("button", { name: /^Play Harbour lights 1/ });
  await expect(play).toBeVisible();
  await play.click();

  // The same press plays it: the button turns into Stop and the audio element is running, with no second press.
  await expect(card.getByRole("button", { name: "Stop" })).toBeVisible();
  await expect.poll(() => card.locator("audio").evaluate((audio: HTMLAudioElement) => !audio.paused)).toBe(true);
  expect(fetched).toBeGreaterThanOrEqual(1);
});
