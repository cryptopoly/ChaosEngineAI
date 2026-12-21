import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, SHOTS_DIR, showExperimentalTabs } from "./helpers";
import { clip, image, mockImageGallery, mockImageModels, mockVideoGallery, mockVideoModels, mockWorkspace } from "./libraryMocks";
import { mockVoiceApi, speakAnswer } from "./voiceMocks";

// Owner decision D0289 on the media UX review of 2026-12-21. MEDIA-12: Voice Studio's voice list tab is Voices.
// MEDIA-13: Speak is on the shared Studio split, the form left with Generate pinned under it and the clips right.
// MEDIA-15: Image Studio's model advice is one quiet Better options line, never an amber Words only warning.
// MEDIA-16: Upscale this beside the Image Studio result opens the upscale dialog with that picture.
// MEDIA-23: Image and Video Gallery cards are titled by the prompt, the model under it. Mock data only.

const SHOTS = process.env.MEDIA_DECISION_SHOTS ?? path.join(SHOTS_DIR, "media-decisions");

async function shot(page: Page, name: string): Promise<void> {
  mkdirSync(SHOTS, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS, `${name}.png`), animations: "disabled" });
}

test.describe("media decisions at 1400 x 920", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("Voice Studio: the voice list tab is Voices, and Speak puts its clips beside the form (MEDIA-12, MEDIA-13)", async ({ page }) => {
    await mockVoiceApi(page, { speakVoice: "af_heart", ready: true });
    await page.route("**/api/voice/speak", (route) => route.fulfill({ json: speakAnswer() }));
    await page.route("**/api/voice/library/speech", (route) =>
      route.fulfill({ json: { id: "1790000000_abcdef12", kind: "speech", title: "Hello", text: "Hello", createdAt: 1, updatedAt: 1, audio: ".wav", speakers: {}, segments: [] } }),
    );
    await goTo(page, "Voice", "Studio");
    const tabs = page.locator('main [role="tablist"]').first().getByRole("tab");
    await expect(tabs).toHaveText(["Speak", "Voices", "Transcribe"]);
    await expect(page.getByRole("tab", { name: "Clone a voice" })).toHaveCount(0);

    await page.getByRole("tab", { name: "Speak" }).click();
    const split = page.locator('.studio-shell--split[data-studio="voice-speak"]');
    const form = split.locator(".studio-shell__form");
    const takes = split.locator(".voice-speak__takes");
    await expect(takes).toContainText("Your clips show here.");
    // Side by side: the clips start to the right of the form, level with it.
    const formBox = (await form.boundingBox())!;
    const takesBox = (await takes.boundingBox())!;
    expect(takesBox.x).toBeGreaterThanOrEqual(formBox.x + formBox.width);
    expect(Math.abs(takesBox.y - formBox.y)).toBeLessThan(4);
    // Generate sits in the form's pinned footer and is on the first screen.
    const generate = form.locator(".studio-shell__estimate").getByRole("button", { name: "Generate audio" });
    await expect(generate).toBeInViewport({ ratio: 1 });
    await shot(page, "voice-speak-empty");

    await page.getByLabel("Text to speak").fill("Hello there. This is the first clip.");
    await generate.click();
    await expect(takes.getByRole("button", { name: "WAV" })).toBeVisible();
    await expect(takes).toContainText("Recent clips");
    await expect(takes).not.toContainText("Your clips show here.");
    await shot(page, "voice-speak-take");

    await page.getByRole("tab", { name: "Voices", exact: true }).click();
    await expect(page.getByRole("tab", { name: "Voices", exact: true })).toHaveAttribute("aria-selected", "true");
    await expect(page.getByRole("button", { name: "New cloned voice" })).toBeVisible();
    await shot(page, "voice-voices-tab");
  });

  test("Image Studio: a quiet Better options line, and Upscale this beside the result (MEDIA-15, MEDIA-16)", async ({ page }) => {
    await mockWorkspace(page, { host: "pc" });
    await mockImageModels(page);
    await mockImageGallery(page, Array.from({ length: 4 }, (_, i) => image(i)));
    await goTo(page, "Images", "Studio");
    const model = page.locator(".image-studio__model");
    await expect(model.locator("select").first()).toBeEnabled({ timeout: 20_000 });

    // No amber warning above the prompt; any advice is one closed line that opens the suggestions.
    await expect(model.locator(".model-advice__pictures--none")).toHaveCount(0);
    const quiet = model.locator(".model-advice--quiet");
    if ((await quiet.count()) > 0) {
      await expect(quiet.locator("summary")).toHaveText(/^Better options: \d$/);
      await expect(quiet).not.toHaveAttribute("open", "");
    }
    await shot(page, "image-studio");
    if ((await quiet.count()) > 0) {
      await quiet.locator("summary").click();
      await expect(quiet.locator(".model-advice__pick").first()).toBeVisible();
      await shot(page, "image-studio-better-options-open");
      await quiet.locator("summary").click();
    }

    const result = page.locator(".studio-result");
    await expect(result.locator(".studio-result__actions > button")).toHaveText(["Use same settings", "Vary seed", "Upscale this"]);
    await result.getByRole("button", { name: "Upscale this" }).click();
    const dialog = page.getByRole("dialog", { name: "Upscale an image" });
    await expect(dialog).toBeVisible();
    await expect(dialog).toContainText("img-0.png");
    await shot(page, "image-studio-upscale-this");
    await dialog.getByRole("button", { name: "Close" }).click();
    await expect(dialog).toHaveCount(0);
  });

  test("Image and Video Gallery: cards are titled by the prompt, the model under it (MEDIA-23)", async ({ page }) => {
    await showExperimentalTabs(page);
    await mockWorkspace(page, { host: "pc" });
    await mockImageModels(page);
    await mockVideoModels(page);
    await mockImageGallery(page, Array.from({ length: 6 }, (_, i) => image(i)));
    await mockVideoGallery(page, Array.from({ length: 4 }, (_, i) => clip(i)));

    await goTo(page, "Images", "Gallery");
    const card = page.locator(".gallery-card").first();
    await expect(card.locator(".media-library-card__title strong")).toHaveText("A lighthouse on dark rocks at dusk");
    await expect(card.locator(".media-library-card__meta")).toContainText("FLUX.2 Klein 4B · diffusers");
    await expect(card.locator(".gallery-card__chips")).not.toContainText("diffusers");
    // A long prompt is cut to two lines; the whole prompt is its tooltip.
    const long = page.locator(".gallery-card").nth(2).locator(".gallery-card__prompt-title");
    await expect(long).toHaveAttribute("title", /^A very long title/);
    const lines = await long.evaluate((el) => Math.round(el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).lineHeight)));
    expect(lines).toBeLessThanOrEqual(2);
    await shot(page, "image-gallery");

    await goTo(page, "Video", "Gallery");
    const clipCard = page.locator(".gallery-card").first();
    await expect(clipCard.locator(".media-library-card__title strong")).toHaveText("A beam sweeps over the sea at night");
    await expect(clipCard.locator(".media-library-card__meta")).toContainText("LTX-2.3 · distilled 4-bit (diffusers) · diffusers");
    await shot(page, "video-gallery");
  });
});
