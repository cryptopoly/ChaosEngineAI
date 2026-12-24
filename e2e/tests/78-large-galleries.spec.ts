import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openTab } from "./helpers";
import { CLIP_WEBM, image, picture } from "./libraryMocks";
import { LTX_PC, mockVideoStudio, WAN_22, WAN_SMALL } from "./videoMocks";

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
  // The first cards at once, the others as the person scrolls towards them.
  await expect(page.locator(".video-output-card")).toHaveCount(Math.min(count, 60));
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
  let still = 0;
  for (let i = 0; i < 800; i += 1) {
    await page.mouse.wheel(0, direction * 1200);
    await page.waitForTimeout(25);
    const at = await page.evaluate(() => Math.round(document.querySelector(".gallery-grid")!.getBoundingClientRect().top));
    still = at === before ? still + 1 : 0;
    if (still === 20) return; // the end, and not the wait for the next cards on a busy computer
    before = at;
  }
}

test("Video Gallery: a clip plays only while it is on the screen, and few are held in memory (PF-3)", async ({ page }) => {
  test.setTimeout(120_000);
  await openClips(page, 300);
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBeGreaterThan(0);

  await scrollThrough(page, 1);
  await expect(page.locator(".video-output-card")).toHaveCount(300);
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
  await openClips(page, 60);
  const first = page.locator(".video-output-card").first();
  await expect(first.locator("video")).toBeVisible();
  // The person stops the first clip part of the way through and turns its sound on.
  await first.locator("video").evaluate(async (video: HTMLVideoElement) => {
    video.pause();
    video.currentTime = 0.5;
    video.muted = false;
  });
  for (const far of [6, 59]) {
    await page.locator(".video-output-card").nth(far).scrollIntoViewIfNeeded();
    await expect(first).not.toBeInViewport();
    await page.waitForTimeout(400);
    // Far away its file is let go of; a poster stands in for it, never an empty card.
    if (far === 59) {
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

/** Goes straight to one end, as the End and Home keys do with smooth scrolling off. */
const jumpTo = (page: Page, end: "top" | "bottom") =>
  page.evaluate((to) => {
    for (let area = document.querySelector(".gallery-grid"); area; area = area.parentElement) {
      area.scrollTo({ top: to === "top" ? 0 : area.scrollHeight, behavior: "instant" });
    }
  }, end);

test("Video Gallery: after a jump away and back in one step every clip on the screen plays again (PF-3)", async ({ page }) => {
  test.setTimeout(60_000);
  await openClips(page, 60);
  const shownClips = () =>
    page.evaluate(() => [...document.querySelectorAll(".video-output-card")]
      .filter((card) => {
        const box = card.getBoundingClientRect();
        return box.bottom > 40 && box.top < window.innerHeight - 40;
      })
      .map((card) => { const video = card.querySelector("video"); return video ? !video.paused : null; }));
  await expect.poll(async () => { const all = await shownClips(); return all.length > 3 && all.every((plays) => plays === true); }).toBe(true);
  for (let round = 0; round < 3; round += 1) {
    await jumpTo(page, "bottom");
    await expect(page.locator(".video-output-card").first()).not.toBeInViewport();
    await page.waitForTimeout(500);
    await jumpTo(page, "top");
    await expect(page.locator(".video-output-card").first()).toBeInViewport();
    await expect.poll(async () => (await shownClips()).every((plays) => plays === true), { message: `round ${round + 1}` }).toBe(true);
  }
});

test("Video Gallery: a clip watched in its own small window stops and is let go of when that closes far from its card (PF-3)", async ({ page }) => {
  test.setTimeout(60_000);
  await openClips(page, 60);
  const first = page.locator(".video-output-card").first();
  await expect.poll(() => first.locator("video").evaluate((video: HTMLVideoElement) => video.paused)).toBe(false);
  // The test browser has no such window, so the page is told what a browser with one tells it.
  await first.locator("video").evaluate((video: HTMLVideoElement) => {
    const small = (on: boolean) => {
      Object.defineProperty(document, "pictureInPictureElement", { configurable: true, get: () => (on ? video : null) });
      video.dispatchEvent(new Event(on ? "enterpictureinpicture" : "leavepictureinpicture"));
    };
    Object.assign(window, { watched: video, closeSmallWindow: () => small(false) });
    small(true);
  });
  const watched = () => page.evaluate(() => {
    const video = (window as unknown as { watched: HTMLVideoElement }).watched;
    return { paused: video.paused, held: video.isConnected };
  });
  await scrollThrough(page, 1);
  await expect(first).not.toBeInViewport();
  await page.waitForTimeout(400);
  expect(await watched()).toEqual({ paused: false, held: true });
  await page.evaluate(() => (window as unknown as { closeSmallWindow: () => void }).closeSmallWindow());
  await expect.poll(watched).toEqual({ paused: true, held: true });
  // One of the clips out of sight now, so it is freed in its turn.
  await scrollThrough(page, -1);
  await scrollThrough(page, 1);
  await expect.poll(async () => (await watched()).held).toBe(false);
});

test("Video Gallery: with reduced motion asked for, clips wait for a click (PF-3)", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await openClips(page, 12);
  const autoPlay = page.getByRole("checkbox", { name: "Auto-play" });
  await expect(autoPlay).not.toBeChecked();
  const first = page.locator(".video-output-card").first();
  await expect(first.locator("img")).toBeVisible();
  await page.waitForTimeout(400);
  await expect(page.locator("video")).toHaveCount(0);
  await first.getByRole("button", { name: "Play clip" }).click();
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBe(1);
  // Asked for all the same, they play.
  await autoPlay.check();
  await expect.poll(async () => (await clipsNow(page)).onScreen).toBeGreaterThan(1);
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

// ---- Image Gallery with thousands of pictures (M2) ----

const DRAWING = Buffer.from(picture(0).split(",")[1], "base64");

/** A saved picture as the backend lists it: where the picture is, never the picture. */
const savedPicture = (i: number, extra: Record<string, unknown> = {}) => ({
  ...image(i), artifactId: `pic-${i}`, prompt: `picture prompt ${i}`, imagePath: `/out/pic-${i}.png`,
  previewUrl: `/api/images/outputs/pic-${i}/preview`, ...extra,
});

/** Serves the pictures' own addresses to a signed-in page only; returns the ids asked for, in order. */
async function servePictures(page: Page): Promise<{ asked: string[]; unsigned: number }> {
  const seen = { asked: [] as string[], unsigned: 0 };
  await page.route("**/api/images/outputs/*/preview**", (route) => {
    const headers = route.request().headers();
    if (!headers.authorization && !headers["x-chaosengine-token"]) seen.unsigned += 1;
    seen.asked.push(/outputs\/([^/]+)\/preview/.exec(route.request().url())![1]);
    return route.fulfill({ contentType: "image/svg+xml", body: DRAWING });
  });
  return seen;
}

const openPictures = async (page: Page, outputs: unknown[]) => {
  await page.route("**/api/images/outputs", (route) => route.fulfill({ json: { outputs } }));
  await goTo(page, "Images", "Gallery");
};

test("Image Gallery: 2,000 pictures open quickly and only those near the screen are fetched (M2)", async ({ page }) => {
  test.setTimeout(120_000);
  const pictures = await servePictures(page);
  await openPictures(page, Array.from({ length: 2000 }, (_, i) => savedPicture(i)));
  const cards = page.locator(".image-output-card");
  await expect(cards.first().locator("img")).toBeVisible();
  await expect(page.getByText(/^2,?000 of 2,?000 saved outputs$/)).toBeVisible();
  expect(await cards.count()).toBe(60);
  await page.waitForTimeout(800);
  expect(pictures.asked.length, "one request per picture near the screen").toBeLessThanOrEqual(16);
  expect(new Set(pictures.asked).size).toBe(pictures.asked.length);
  expect(pictures.unsigned).toBe(0);

  // Scrolling adds cards ahead of the person, all the way to the oldest picture.
  await scrollThrough(page, 1);
  await expect(cards).toHaveCount(2000);
  await expect(cards.last().locator("img")).toBeVisible();
  expect(pictures.asked).toContain("pic-1999");
  // The search looks at every saved picture, not only at those drawn so far.
  await page.locator(".gallery-toolbar").getByRole("searchbox").fill("picture prompt 1234");
  await expect(cards).toHaveCount(1);
});

test("Image Gallery: a picture that cannot be fetched says so, and the others still show (M2)", async ({ page }) => {
  await servePictures(page);
  await page.route("**/api/images/outputs/pic-1/preview**", (route) => route.fulfill({ status: 404, json: { detail: "gone" } }));
  await openPictures(page, [0, 1, 2].map((i) => savedPicture(i)));
  const cards = page.locator(".image-output-card");
  await expect(cards.nth(1)).toContainText("This picture could not be shown.");
  await expect(cards.nth(0).locator("img")).toBeVisible();
  await expect(cards.nth(2).locator("img")).toBeVisible();
  // The preview is near black in the light theme too, so the words stay light.
  await page.evaluate(() => document.documentElement.setAttribute("data-theme", "light"));
  await expect(cards.nth(1).locator(".output-image-failed")).toHaveCSS("color", "rgb(184, 192, 200)");
});

// ---- A gallery that cannot be read (M8) ----

test("Image Gallery: loading, not readable and empty are three different states (M8)", async ({ page }) => {
  let answer: "wait" | "fail" | "list" = "wait";
  let letGo: () => void = () => undefined;
  const waited = new Promise<void>((resolve) => { letGo = resolve; });
  await servePictures(page);
  await page.route("**/api/images/outputs", async (route) => {
    if (answer === "wait") await waited;
    if (answer !== "list") return route.fulfill({ status: 500, json: { detail: "no" } });
    return route.fulfill({ json: { outputs: [savedPicture(0)] } });
  });
  await goTo(page, "Images", "Gallery");
  const main = page.locator("main");
  // The app-wide banner may show the backend's own words as well.
  const said = main.locator(".empty-state").getByRole("alert");
  await expect(main).toContainText("Loading your saved images...");
  await expect(main).not.toContainText("No images yet");
  answer = "fail";
  letGo();
  await expect(said).toHaveText("Your saved images could not be loaded.");
  await expect(main).not.toContainText("No images yet");
  await main.getByRole("button", { name: "Try again" }).click();
  await expect(said).toHaveText("Your saved images could not be loaded.");
  answer = "list";
  await main.getByRole("button", { name: "Try again" }).click();
  await expect(page.locator(".image-output-card")).toHaveCount(1);
  // A later read that fails in the background leaves what is shown.
  answer = "fail";
  await openTab(page, "Images", "Studio");
  await openTab(page, "Images", "Gallery");
  await expect(page.locator(".image-output-card")).toHaveCount(1);
  await expect(said).toHaveCount(0);
});

// ---- Settings used again bring their pictures (M6, M12), and the whole gallery can be picked from (M18) ----

const EDIT_MODEL = "mock/edit-model";

/** One installed image model that takes two reference pictures; returns the generate requests. */
async function mockEditModel(page: Page, deviceMemoryGb = 24): Promise<Record<string, unknown>[]> {
  await page.route("**/api/images/catalog", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const variant = body.families[0].variants[0];
    Object.assign(variant, { id: EDIT_MODEL, name: "Edit model", engine: "diffusers", gated: false, availableLocally: true, hasLocalData: true, maxReferenceImages: 2, sizeGb: 6 });
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/images/runtime", (route) =>
    route.fulfill({ json: { runtime: { activeEngine: "diffusers", realGenerationAvailable: true, message: "ready", missingDependencies: [], deviceMemoryGb } } }));
  const sent: Record<string, unknown>[] = [];
  await page.route("**/api/images/generate", (route) => {
    sent.push(route.request().postDataJSON());
    return route.fulfill({ json: { artifacts: [savedPicture(900 + sent.length, { modelId: EDIT_MODEL })] } });
  });
  return sent;
}

test("Image Gallery: used settings bring their reference pictures back, clear stale ones and name one that is gone (M6)", async ({ page }) => {
  const sent = await mockEditModel(page);
  await servePictures(page);
  await page.route(/\/api\/images\/outputs\/pic-\d+$/, (route) =>
    route.fulfill({ json: { missingPictures: route.request().url().endsWith("pic-3") ? ["/out/gone fox.png"] : [] } }));
  await openPictures(page, [
    savedPicture(1, { modelId: EDIT_MODEL, referenceImagePaths: ["/out/pic-9.png", "/elsewhere/sea.jpg"] }),
    savedPicture(2, { modelId: EDIT_MODEL }),
    savedPicture(3, { modelId: EDIT_MODEL, referenceImagePaths: ["/out/gone fox.png"] }),
    savedPicture(9),
  ]);
  const card = (i: number) => page.locator(".image-output-card").filter({ hasText: `picture prompt ${i}` });
  const names = page.locator(".input-image-name");

  await card(1).getByRole("button", { name: "Use same settings" }).click();
  await expect(names).toHaveText(["pic-9.png", "sea.jpg"]);
  // Its small copy comes from the gallery's own entry for the same file.
  await expect(page.locator(".input-image-item img.input-image-thumb")).toHaveCount(1);

  await openTab(page, "Images", "Gallery");
  await card(2).getByRole("button", { name: "Use same settings" }).click();
  await expect(page.getByRole("textbox", { name: "Prompt", exact: true })).toHaveValue("picture prompt 2");
  await expect(names).toHaveCount(0);

  await openTab(page, "Images", "Gallery");
  await card(3).getByRole("button", { name: "Use same settings" }).click();
  await expect(page.getByText(/^Made with gone fox\.png, which can no longer be found/)).toBeVisible();
  await expect(names).toHaveCount(0);

  // Vary seed: with the saved pictures, then with none though the form still holds two, then not at all.
  await openTab(page, "Images", "Gallery");
  await card(1).getByRole("button", { name: "Vary seed" }).click();
  await expect.poll(() => sent.length).toBe(1);
  expect(sent[0].referenceImagePaths).toEqual(["/out/pic-9.png", "/elsewhere/sea.jpg"]);
  await page.getByRole("dialog").getByRole("button", { name: "Done" }).click();
  await openTab(page, "Images", "Gallery");
  await card(2).getByRole("button", { name: "Vary seed" }).click();
  await expect.poll(() => sent.length).toBe(2);
  expect(sent[1].referenceImagePaths ?? null).toBeNull();
  await page.getByRole("dialog").getByRole("button", { name: "Done" }).click();
  await openTab(page, "Images", "Gallery");
  await card(3).getByRole("button", { name: "Vary seed" }).click();
  await expect(page.getByText(/^No new picture was made: this one used gone fox\.png/)).toBeVisible();
  expect(sent).toHaveLength(2);
});

test("Image Gallery: a picture whose model is gone says so and changes nothing (M6)", async ({ page }) => {
  const sent = await mockEditModel(page);
  await servePictures(page);
  await openPictures(page, [savedPicture(1, { modelId: "mock/gone", modelName: "Gone model" }), savedPicture(2, { modelId: EDIT_MODEL })]);
  const card = (i: number) => page.locator(".image-output-card").filter({ hasText: `picture prompt ${i}` });
  const said = page.getByRole("alert").filter({ hasText: /^Gone model, which made this picture, is not installed.* Look for it in Images > Models\./ });
  for (const button of ["Use same settings", "Vary seed"]) {
    await card(1).getByRole("button", { name: button }).click();
    await expect(said).toBeVisible();
    await expect(card(1), "the gallery stays open").toBeVisible();
    await said.getByRole("button", { name: "Dismiss" }).click();
  }
  await expect(page.getByRole("dialog")).toHaveCount(0);
  expect(sent).toHaveLength(0);
  await openTab(page, "Images", "Studio");
  await expect(page.getByRole("textbox", { name: "Prompt", exact: true })).toHaveValue("");
});

test("a gallery that could not be read still says so after one more is made, until a list was read (M8)", async ({ page }) => {
  test.setTimeout(60_000);
  await mockEditModel(page, 96);
  await servePictures(page);
  let readable = false;
  await page.route("**/api/images/outputs", (route) =>
    readable ? route.fulfill({ json: { outputs: [savedPicture(901), savedPicture(1)] } }) : route.fulfill({ status: 500, json: { detail: "no" } }));
  await goTo(page, "Images", "Studio");
  await page.getByRole("textbox", { name: "Prompt", exact: true }).fill("a pier");
  await page.getByRole("button", { name: /^Generate/ }).first().click();
  await page.getByRole("dialog").getByRole("button", { name: "Done" }).click();
  await openTab(page, "Images", "Gallery");
  const said = page.locator(".gallery-page").getByRole("alert");
  await expect(page.locator(".image-output-card")).toHaveCount(1);
  await expect(said).toContainText("Your saved images could not be loaded.");
  await expect(page.getByText(/1 of 1 saved/)).toHaveCount(0);
  readable = true;
  await said.getByRole("button", { name: "Try again" }).click();
  await expect(page.locator(".image-output-card")).toHaveCount(2);
  await expect(said).toHaveCount(0);

  // A clip's own answer carries every saved clip, so nothing is missing after it.
  await mockVideoStudio(page, { host: "pc", installed: [WAN_SMALL], clips: 0 });
  await page.route("**/api/video/outputs", (route) => route.fulfill({ status: 500, json: { detail: "no" } }));
  await page.route("**/api/video/generate", (route) => route.fulfill({ json: { artifact: clip(1), outputs: [clip(1), clip(2)] } }));
  await page.reload();
  await goTo(page, "Video", "Studio");
  await page.locator(".video-studio textarea").first().fill("a kite");
  await page.getByRole("button", { name: "Generate video" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Done" }).click();
  await openTab(page, "Video", "Gallery");
  await expect(page.locator(".video-output-card")).toHaveCount(2);
  await expect(page.getByText("2 saved clips")).toBeVisible();
  await expect(said).toHaveCount(0);
});

test("Image Studio: From gallery shows more pictures twelve at a time (M18)", async ({ page }) => {
  await mockEditModel(page);
  const pictures = await servePictures(page);
  await openPictures(page, Array.from({ length: 30 }, (_, i) => savedPicture(i)));
  await openTab(page, "Images", "Studio");
  await page.locator(".studio-picker select, select").first().selectOption(EDIT_MODEL).catch(() => undefined);
  await page.getByRole("button", { name: "From gallery" }).click();
  const choices = page.locator(".input-image-choice");
  await expect(choices).toHaveCount(12);
  await page.getByRole("button", { name: "Show more" }).click();
  await expect(choices).toHaveCount(24);
  await page.getByRole("button", { name: "Show more" }).click();
  await expect(choices).toHaveCount(30);
  await expect(page.getByRole("button", { name: "Show more" })).toHaveCount(0);
  await choices.last().click();
  await expect(page.locator(".input-image-name")).toHaveText(["pic-29.png"]);
  expect(pictures.unsigned).toBe(0);
});

test("Video Gallery: Use same settings opens the Studio with the clip's model, settings and pictures, or says why not (M12, M6)", async ({ page }) => {
  await mockVideoStudio(page, {
    host: "pc", installed: [LTX_PC, WAN_SMALL], clips: 8,
    clipOverrides: {
      0: { modelId: WAN_22, modelName: "Wan 2.2 TI2V 5B" },
      6: { prompt: "The seventh clip", startImagePath: "C:/pics/first.png", endImagePath: "C:/pics/gone last.png" },
    },
  });
  await page.route(/\/api\/video\/outputs\/studio-clip-\d+$/, (route) => route.fulfill({ json: { missingPictures: ["C:/pics/gone last.png"] } }));
  await goTo(page, "Video", "Gallery");
  const cards = page.locator(".video-output-card");
  await cards.nth(0).getByRole("button", { name: "Use same settings" }).click();
  await expect(cards.nth(0)).toContainText("Wan 2.2 TI2V 5B, which made this clip, is not installed, so its settings were not applied. Look for it in Video > Models.");

  // Older than the four clips the Studio itself lists.
  await cards.filter({ hasText: "The seventh clip" }).getByRole("button", { name: "Use same settings" }).click();
  await expect(page.locator(".video-studio__picker select")).toHaveValue(LTX_PC);
  await expect(page.locator(".video-studio textarea").first()).toHaveValue("The seventh clip");
  await expect(page.locator("#disclosure-options .disclosure__values")).toContainText("Seed 1007");
  await expect(page.locator(".video-studio__result-note")).toContainText("Made with gone last.png, which can no longer be found on this computer.");
  await expect(page.locator(".input-image-name")).toHaveText(["first.png"]);
  await expect(page.locator(".studio-result")).toContainText("The seventh clip");
});
