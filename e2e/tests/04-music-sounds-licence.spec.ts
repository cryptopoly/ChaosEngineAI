import { test, expect } from "./fixtures";
import { goTo, openTab } from "./helpers";
import { mockMusicFit, mockPacks } from "./musicMocks";

// Music Studio's Music | Sounds switch, and the Stable Audio Open licence screen. The catalog is the
// backend's own (no model is downloaded or run here), so these also pin the licence wording shipped.

test("Music | Sounds switch shows the sound model with its attribution and the next step", async ({ page }) => {
  // On a computer with room for a song model, whatever this one is.
  await mockMusicFit(page, "fits");
  await mockPacks(page);
  await goTo(page, "Music and Audio", "Studio");
  const mode = page.getByRole("group", { name: "Music or sound effects" });
  const music = mode.getByRole("button", { name: "Music", exact: true });
  const sounds = mode.getByRole("button", { name: "Sounds", exact: true });
  await expect(music).toBeVisible();
  await expect(sounds).toBeVisible();
  // Music mode first: the recommended model, and its pack is not installed on a clean run.
  const model = page.locator(".music-studio__model-bar");
  await expect(model).toContainText("ACE Music V1 Flash");
  await expect(page.getByText("The ACE Music pack is not installed yet.")).toBeVisible();

  await expect(music).toHaveAttribute("aria-pressed", "true");
  await sounds.click();
  await expect(sounds).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByText("Stable Audio Open Small")).toBeVisible();
  await expect(page.getByText("Powered by Stability AI")).toBeVisible();
  await expect(page.getByText(/asks you to accept its licence first/)).toBeVisible();
  await expect(page.getByRole("button", { name: "Open Music and Audio Models" })).toBeVisible();

  await music.click();
  await expect(model).toContainText("ACE Music V1 Flash");
  await expect(page.getByText("Powered by Stability AI")).toHaveCount(0);
});

test("Stable Audio Open licence screen: terms, attribution, Not now and I have accepted", async ({ page }) => {
  await goTo(page, "Music and Audio", "Models");
  // Two sound models are listed (Small and 1.0), each with its own licence gate: act on Small's row.
  const smallRow = page.locator('[data-model-id="stabilityai/stable-audio-open-small"]');
  await expect(smallRow).toBeVisible();
  await expect(smallRow.getByText("NEEDS LICENCE", { exact: false }).first()).toBeVisible();

  await smallRow.getByRole("button", { name: "Accept licence" }).click();
  const dialog = page.getByRole("dialog", { name: /Stable Audio Open Small/ });
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText("Stability AI Community Licence");
  await expect(dialog).toContainText("What this licence asks of you");
  await expect(dialog).toContainText("US$1 million a year");
  await expect(dialog).toContainText("Powered by Stability AI");
  await expect(dialog).toContainText("The weights are never bundled with ChaosEngineAI.");
  await expect(dialog.getByRole("button", { name: "Read the full licence" })).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Open on Hugging Face" })).toBeVisible();

  // Not now leaves it unaccepted.
  await dialog.getByRole("button", { name: "Not now" }).click();
  await expect(dialog).toBeHidden();
  await expect(smallRow.getByRole("button", { name: "Accept licence" })).toBeVisible();

  // Accepting is remembered in this browser and the Studio's next step moves on to the download.
  await smallRow.getByRole("button", { name: "Accept licence" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "I have accepted" }).click();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(smallRow.getByRole("button", { name: "Accept licence" })).toHaveCount(0);
  // Acceptance is per model: 1.0 still asks.
  await expect(page.locator('[data-model-id="stabilityai/stable-audio-open-1.0"]').getByRole("button", { name: "Accept licence" })).toBeVisible();

  await openTab(page, "Music and Audio", "Studio");
  await page.getByRole("group", { name: "Music or sound effects" }).getByRole("button", { name: "Sounds", exact: true }).click();
  await expect(page.getByText(/asks you to accept its licence first/)).toHaveCount(0);
  await expect(page.getByText(/Download Stable Audio Open Small from Music and Audio Models/)).toBeVisible();
});

// FU-139: off Apple Silicon (mocked here, the real screen is checked on Windows and Linux) the Music Studio and the
// Sounds Studio say the same single sentence, the Models page says it once at the top, and every row's fit chip
// reads "Not available on this computer yet" with Download and Install disabled.
const UNSUPPORTED_SENTENCE =
  "Music generation needs an Apple Silicon Mac or an NVIDIA GPU on Windows or Linux; nothing is installed or downloaded on this computer.";

async function mockUnsupportedPlatform(page: import("@playwright/test").Page) {
  await page.route("**/api/music/runtime", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    const runtime = {
      ...body.runtime,
      lane: "unsupported",
      installed: false,
      unavailableReason: UNSUPPORTED_SENTENCE,
      unavailableCode: "music.unsupportedPlatform",
      sound: {
        ...(body.runtime.sound ?? {}),
        lane: "unsupported",
        installed: false,
        unavailableReason: UNSUPPORTED_SENTENCE,
        unavailableCode: "music.unsupportedPlatform",
      },
      acemusic: {
        ...(body.runtime.acemusic ?? {}),
        lane: "unsupported",
        installed: false,
        unavailableReason: UNSUPPORTED_SENTENCE,
        unavailableCode: "music.unsupportedPlatform",
      },
    };
    await route.fulfill({ response, json: { runtime } });
  });
}

test("off Apple Silicon: one sentence in Music and Sounds, rows say Not available on this computer yet", async ({ page }) => {
  await mockUnsupportedPlatform(page);
  await goTo(page, "Music and Audio", "Studio");
  await expect(page.getByText(UNSUPPORTED_SENTENCE)).toBeVisible();
  await expect(page.getByText(/pack is not installed yet/)).toHaveCount(0);

  await page.getByRole("group", { name: "Music or sound effects" }).getByRole("button", { name: "Sounds", exact: true }).click();
  await expect(page.getByText(UNSUPPORTED_SENTENCE)).toBeVisible();

  await openTab(page, "Music and Audio", "Models");
  await expect(page.getByText(UNSUPPORTED_SENTENCE)).toHaveCount(1);
  const rows = page.locator("[data-model-id]");
  expect(await rows.count()).toBeGreaterThan(0);
  const chips = page.locator('[data-fit-status="unknown"]', { hasText: "Not available on this computer yet" });
  await expect(chips).toHaveCount(await rows.count());
  await expect(page.getByText("not measured", { exact: false })).toHaveCount(0);
  // No row offers a download or an install (the filter tab "Downloading" is not a row button).
  await expect(rows.getByRole("button", { name: /download|install|licence/i })).toHaveCount(0);
});
