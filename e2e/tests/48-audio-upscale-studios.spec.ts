import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, showExperimentalTabs } from "./helpers";
import { mockHost, mockMusic, mockUpscale, upscaleJob } from "./audioUpscaleMocks";
import { ADA, mockVoiceApi } from "./voiceMocks";

// UX declutter phase 4 (D0173 to D0175, D0196 to D0200): Music and Sounds, Voice Studio and Upscale on the shared studio pieces.
// At 1400 x 920 the controls each page needs are in view without scrolling; Music has one status line that names a
// missing pack and shows the latest track in the shared result area; Voice Studio folds a ready setup into one chip,
// keeps pitch and seed under Advanced and gives the Transcribe model a row of its own; Upscale asks one question
// (Fast, Fast with clean-up, Quality), offers only the sizes the chosen upscaler can make and shows its jobs in the
// result area. Catalogues, runtimes and jobs are mocked (`tests/audioUpscaleMocks.ts`, `tests/voiceMocks.ts`);
// nothing is installed, downloaded or run.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

async function noPageScroll(page: Page): Promise<boolean> {
  return page.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight);
}

test.describe("Music and Sounds", () => {
  test("the model, its status, the prompt and Make track are in view; a track fills the result area", async ({ page }) => {
    await showExperimentalTabs(page);
    await mockHost(page, "pc");
    await mockMusic(page, { host: "pc" });
    await goTo(page, "Music and Audio", "Studio");
    const prompt = page.locator("main textarea").first();
    await expect(prompt).toBeVisible({ timeout: 20_000 });

    const status = page.locator(".music-studio .studio-status");
    await expect(page.locator(".music-studio__model-bar")).toBeInViewport({ ratio: 1 });
    await expect(status).toHaveCount(1);
    await expect(status).toContainText("Installed");
    await expect(prompt).toBeInViewport({ ratio: 1 });
    const make = page.getByRole("button", { name: /^Make track/ });
    await expect(make).toBeInViewport({ ratio: 1 });
    expect(await noPageScroll(page)).toBe(true);

    await prompt.fill("warm lo-fi piano, vinyl crackle, 85 bpm");
    await page.getByRole("button", { name: "Instrumental" }).click();
    await make.click();
    const area = page.getByRole("region", { name: "Latest track" });
    await expect(area.getByRole("button", { name: "Again" })).toBeVisible();
    await expect(area.getByRole("button", { name: "Vary" })).toBeVisible();
    await expect(area).toBeInViewport();
    await make.click();
    await expect(area.getByRole("list", { name: "Recent results" }).locator("button[aria-pressed]")).toHaveCount(2);
  });

  test("the status line names a missing music pack instead of saying ready", async ({ page }) => {
    await showExperimentalTabs(page);
    await mockHost(page, "pc");
    await mockMusic(page, { host: "pc", musicReady: false, soundsReady: false });
    await goTo(page, "Music and Audio", "Studio");
    const status = page.locator(".music-studio .studio-status");
    await expect(status).toContainText("Music pack not installed", { timeout: 20_000 });
    await expect(status).not.toContainText("Installed, loads");
  });
});

const VOICES = ["qwen3-tts-0.6b", "qwen3-tts-custom-0.6b", "qwen3-tts-custom-1.7b", "qwen3-tts-design-1.7b"];

async function openVoice(page: Page, speakVoice = "qwen3:Ryan"): Promise<void> {
  await showExperimentalTabs(page);
  await mockHost(page, "pc");
  await mockVoiceApi(page, { installed: VOICES, clones: [ADA], ready: true, speakVoice });
  await goTo(page, "Voice", "Studio");
  await expect(page.locator('main [role="tab"]').first()).toBeVisible({ timeout: 20_000 });
}

test.describe("Voice Studio", () => {
  test("a ready setup is one chip beside the tabs; Speak's text box and Generate are in view", async ({ page }) => {
    await openVoice(page);
    await page.locator('main [role="tab"]', { hasText: /^Speak/ }).click();

    const chip = page.locator(".voice-setup-chip");
    await expect(chip).toHaveText(/Voice setup ready/);
    await expect(chip).toBeInViewport({ ratio: 1 });
    await expect(page.getByText("Quick speech", { exact: true })).toBeHidden();
    await expect(page.locator(".voice-studio-page textarea").first()).toBeInViewport({ ratio: 1 });
    await expect(page.getByRole("button", { name: "Generate audio" })).toBeInViewport({ ratio: 1 });
    expect(await noPageScroll(page)).toBe(true);

    // The chip opens the setup card with every part's state.
    await chip.click();
    await expect(page.locator(".voice-setup-panel--ready")).toHaveAttribute("open", "");
    await expect(page.getByText("Quick speech", { exact: true })).toBeVisible();
  });

  for (const [width, height] of [[1400, 920], [1100, 760]]) {
    test(`${width} x ${height}: Generate stays in view under a longer form, with what stops it and why a run failed (M10)`, async ({ page }) => {
      await page.setViewportSize({ width, height });
      await openVoice(page, "design"); // a voice from a description: the form is taller than the window
      await page.route("**/api/voice/speak", (route) => route.fulfill({ status: 500, json: { detail: "The voice model stopped." } }));
      await page.locator('main [role="tab"]', { hasText: /^Speak/ }).click();
      const generate = page.getByRole("button", { name: "Generate audio" });
      const seen = async () => {
        await expect(generate).toBeInViewport({ ratio: 1 });
        // In view and not covered: a click in its middle lands on it.
        const top = await generate.evaluate((el) => {
          const box = el.getBoundingClientRect();
          return el.contains(document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2));
        });
        expect(top).toBe(true);
      };
      await seen();
      await page.locator("#disclosure-speak-advanced summary").click();
      const scroller = page.locator(".workspace-content-frame");
      await scroller.evaluate((el) => el.scrollTo(0, 0));
      const long = await scroller.evaluate((el) => el.scrollHeight - el.clientHeight);
      expect(long).toBeGreaterThan(40); // the page does scroll, so the button is only in view because it is pinned
      await seen();
      await expect(page.getByText("Describe the voice you want before generating.")).toBeInViewport({ ratio: 1 });

      await page.getByLabel("Text to speak").fill("Hello world.");
      await page.getByLabel("Describe the voice").fill("A calm, clear voice.");
      await scroller.evaluate((el) => el.scrollTo(0, 0));
      await generate.click();
      await expect(page.locator(".voice-speak-split .voice-error")).toBeInViewport({ ratio: 1 });
      await seen();
      await scroller.evaluate((el) => el.scrollTo(0, el.scrollHeight));
      await seen();
    });
  }

  /** Tabs from the text box to the end of the form and names each control that stops under the pinned strip, or outside the page. */
  async function coveredStops(page: Page): Promise<{ stops: number; covered: string[] }> {
    await page.locator(".workspace-content-frame").evaluate((el) => el.scrollTo(0, 0));
    await page.getByLabel("Text to speak").focus();
    const covered: string[] = [];
    for (let stops = 1; stops < 40; stops += 1) {
      const stop = await page.evaluate(() => {
        const el = document.activeElement as HTMLElement;
        const strip = document.querySelector(".voice-speak__generate")!;
        const frame = document.querySelector(".workspace-content-frame")!;
        const box = el.getBoundingClientRect();
        return {
          done: strip.contains(el) || !document.querySelector(".voice-speak-split")!.contains(el), // Generate may be off
          clear: box.bottom <= strip.getBoundingClientRect().top + 1 && box.top >= frame.getBoundingClientRect().top - 1,
          name: `${el.tagName} ${(el.getAttribute("aria-label") ?? el.textContent ?? "").slice(0, 30)}`,
        };
      });
      if (stop.done) return { stops, covered };
      if (!stop.clear) covered.push(stop.name);
      await page.keyboard.press("Tab");
    }
    throw new Error("Tab never left the form");
  }

  for (const [width, height, voice] of [[1100, 760, "qwen3:Ryan"], [1100, 760, `clone:${ADA.id}`], [375, 800, "design"]] as const) {
    test(`${width} x ${height}, ${voice}: Tab never stops on a control under the pinned Generate strip (M10)`, async ({ page }) => {
      await page.setViewportSize({ width, height });
      await openVoice(page, voice);
      await page.route("**/api/voice/speak", (route) => route.fulfill({ status: 500, json: { detail: "The voice model stopped. ".repeat(12) } }));
      await page.locator('main [role="tab"]', { hasText: /^Speak/ }).click();
      await page.getByLabel("Text to speak").fill("Hello world.");
      const plain = await coveredStops(page);
      expect(plain.stops).toBeGreaterThan(4);
      expect(plain.covered).toEqual([]);

      // A failed run makes the strip taller, and its open details taller still.
      if (voice === "design") await page.getByLabel("Describe the voice").fill("A calm, clear voice.");
      const strip = page.locator(".voice-speak__generate");
      const before = (await strip.boundingBox())!.height;
      await page.getByRole("button", { name: "Generate audio" }).click();
      await strip.locator(".voice-error").waitFor();
      if (await strip.locator("details").count()) await strip.locator("details summary").click();
      expect((await strip.boundingBox())!.height).toBeGreaterThan(before + 20);
      expect((await coveredStops(page)).covered).toEqual([]);
    });
  }

  test("Advanced keeps pitch and seed, says what is set, and Reset puts it back", async ({ page }) => {
    await openVoice(page);
    await page.locator('main [role="tab"]', { hasText: /^Speak/ }).click();

    const advanced = page.locator("#disclosure-speak-advanced");
    await expect(advanced.locator(".disclosure__values")).toHaveText("Random seed");
    await expect(advanced.locator(".disclosure__changed")).toHaveCount(0);
    await advanced.locator("summary").click();
    await expect(advanced.getByText(/^Pitch/).first()).toBeVisible();
    await advanced.locator('input[type="number"]').fill("42");
    await expect(advanced.locator(".disclosure__values")).toHaveText("Seed 42");
    await expect(advanced.locator(".disclosure__changed")).toHaveText("1 changed");
    await page.getByRole("button", { name: "Reset Advanced to the model's defaults" }).click();
    await expect(advanced.locator(".disclosure__values")).toHaveText("Random seed");
    await expect(advanced.locator('input[type="number"]')).toHaveValue("");
  });

  test("the Transcribe model has a row of its own, wider than the language", async ({ page }) => {
    await openVoice(page);
    await page.locator('main [role="tab"]', { hasText: /^Transcribe/ }).click();
    const model = page.locator(".voice-studio__model-field select");
    const language = page.locator(".voice-studio__row select").first();
    await expect(model).toBeVisible();
    await expect(language).toBeVisible();
    const modelBox = (await model.boundingBox())!;
    const languageBox = (await language.boundingBox())!;
    expect(modelBox.width).toBeGreaterThan(languageBox.width);
    expect(modelBox.y + modelBox.height).toBeLessThanOrEqual(languageBox.y);
  });
});

async function openUpscale(page: Page, path = "C:/clips/tape-1.mp4"): Promise<void> {
  await showExperimentalTabs(page);
  await goTo(page, "Video", "Upscale");
  const input = page.getByRole("textbox", { name: "Video" });
  await expect(input).toBeVisible({ timeout: 20_000 });
  if (path) {
    await input.fill(path);
    await input.blur();
    await expect(page.getByText("720 × 576, 25 frames a second", { exact: false })).toBeVisible();
  }
}

test.describe("Upscale", () => {
  test("one question with three tiles, the sizes and Start are in view; Quality offers only what it can make", async ({ page }) => {
    await mockHost(page, "pc");
    const seen = await mockUpscale(page, { quality: "offered", qualityInstalled: true });
    await openUpscale(page);

    const tiles = page.getByRole("radiogroup", { name: "Upscaler" }).getByRole("radio");
    await expect(tiles).toHaveCount(3);
    await expect(tiles.nth(0)).toContainText("Fast");
    await expect(tiles.nth(0)).toHaveAttribute("aria-checked", "true");
    await expect(tiles.nth(1)).toContainText("Fast, stronger clean-up");
    await expect(tiles.nth(2)).toContainText("Quality");
    for (let i = 0; i < 3; i += 1) await expect(tiles.nth(i)).toBeInViewport({ ratio: 1 });
    const sizes = page.getByRole("radiogroup", { name: "Size" }).getByRole("radio");
    await expect(sizes.filter({ hasText: "2160p" })).toHaveCount(1);
    await expect(sizes.first()).toBeInViewport({ ratio: 1 });
    const start = page.getByRole("button", { name: "Start upscaling" });
    await expect(start).toBeInViewport({ ratio: 1 });
    await expect(start).toBeEnabled();
    expect(await noPageScroll(page)).toBe(true);

    // The quality upscaler makes at most 2560 x 1440 here: 4x and 2160p are not offered, and a note says why.
    await tiles.nth(2).click();
    await expect(tiles.nth(2)).toHaveAttribute("aria-checked", "true");
    await expect(page.getByText("This upscaler invents detail")).toBeVisible();
    await expect(sizes.filter({ hasText: "2160p" })).toHaveCount(0);
    await expect(sizes.filter({ hasText: /^4x/ })).toHaveCount(0);
    await expect(page.getByText("The quality upscaler makes at most 2560 × 1440", { exact: false })).toBeVisible();
    await sizes.filter({ hasText: "1440p" }).click();
    await expect(start).toBeInViewport({ ratio: 1 });
    await start.click();
    await expect.poll(() => seen.starts.length).toBe(1);
    expect(seen.starts[0].modelId).toBe("flashvsr-plus-turbo");
    const area = page.getByRole("region", { name: "Latest upscale" });
    await expect(area.getByRole("button", { name: "Cancel" })).toBeVisible();
  });

  test("the newest job shows in the result area, and a strip tile shows another with its own buttons", async ({ page }) => {
    await mockHost(page, "pc");
    await mockUpscale(page, {
      quality: "offered",
      qualityInstalled: true,
      jobs: [
        upscaleJob(1),
        upscaleJob(2, { state: "interrupted", framesDone: 1200, fraction: 0.5, segment: 2, resumable: true, finishedAt: null }),
      ],
    });
    await openUpscale(page, "");

    const area = page.getByRole("region", { name: "Latest upscale" });
    await expect(area.getByRole("button", { name: "Open the result" })).toBeVisible();
    await expect(area.getByRole("button", { name: "Resume" })).toHaveCount(0);
    const strip = area.getByRole("list", { name: "Recent results" }).locator("button[aria-pressed]");
    await expect(strip).toHaveCount(2);
    await expect(strip.first()).toHaveAttribute("aria-pressed", "true");
    await strip.nth(1).click();
    await expect(strip.nth(1)).toHaveAttribute("aria-pressed", "true");
    await expect(area.getByRole("button", { name: "Resume" })).toBeVisible();
    await expect(area).toContainText("tape-2.mp4");
  });

  test("the Mac upscaler that runs on mflux offers the engine here, and its download once the engine is there", async ({ page }) => {
    await mockHost(page, "mac");
    await mockUpscale(page, { quality: "none" });
    let ready = false;
    const extra = { id: "seedvr2-3b", name: "SeedVR2 3B", label: "Quality", installed: false, downloadMb: 4700, pinned: true, sha256Seen: null, optional: true };
    await page.route("**/api/setup/video-upscale/status", (route) => route.fulfill({ json: {
      installed: true, needsGpuRuntime: false, packagesInstalled: true, folder: "/x/video-upscale", diskMb: 72, packages: [], mfluxReady: ready, models: [extra],
      job: { phase: "idle", error: null, running: false, models: [], done: false, startedAt: 0, finishedAt: 0 },
    } }));
    await page.route("**/api/setup/mflux-status", (route) => route.fulfill({ json: { supported: true, installed: ready, outdated: false, version: null, requiredVersion: "0.20.0" } }));
    const idle = { id: "", phase: "idle", message: "", packageCurrent: null, packageIndex: 0, packageTotal: 1, percent: 0, targetDir: null, error: null, startedAt: 0, finishedAt: 0, attempts: [], done: false };
    await page.route("**/api/setup/install-mflux/status", (route) => route.fulfill({ json: ready ? { ...idle, id: "m", phase: "done", done: true } : idle }));
    await page.route("**/api/setup/install-mflux", (route) => {
      ready = true;
      return route.fulfill({ json: { ...idle, id: "m", phase: "done", done: true } });
    });
    await openUpscale(page, "");
    const install = page.getByRole("button", { name: "Install mflux engine" });
    await expect(install).toBeVisible();
    await page.screenshot({ path: test.info().outputPath("mflux.png") });
    await install.click();
    await expect(page.getByRole("button", { name: "Download Quality (4.7 GB)" })).toBeVisible();
    await expect(install).toHaveCount(0);
  });

  test("a card under the quality floor gets no Quality tile, and a note says why", async ({ page }) => {
    await mockHost(page, "pc");
    await mockUpscale(page, { quality: "smallCard" });
    await openUpscale(page);
    const tiles = page.getByRole("radiogroup", { name: "Upscaler" }).getByRole("radio");
    await expect(tiles).toHaveCount(2);
    await expect(page.getByText("needs a graphics card with at least 12 GB", { exact: false })).toBeVisible();
  });
});
