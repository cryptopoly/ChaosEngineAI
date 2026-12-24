import { test, expect } from "./fixtures";
import type { Page, Route } from "@playwright/test";
import { goTo, openTab } from "./helpers";
import { mockMusicFit, mockPacks } from "./musicMocks";

// Music Models' first card and the pack notices (SND-03, SND-12, SND-13): it names a song model only where one runs,
// takes licence, pack and files in that order, and a failed pack install says why. The catalogue is the backend's own
// with a verdict of the test's choice; installs and downloads are answered here, nothing is installed.

const card = (page: Page) => page.locator(".music-models__first-run");

test("no song model fits: the card and the Studio say so and lead to the sounds", async ({ page }) => {
  await mockMusicFit(page, "wont-fit");
  await mockPacks(page);
  await goTo(page, "Music and Audio", "Models");
  await expect(card(page)).toContainText(/No song model fits this computer\. Stable Audio Open Small \(.*\) makes sound effects here\./);
  await expect(card(page)).not.toContainText("ACE");
  await expect(card(page).getByRole("button")).toHaveText(["Accept licence"]);
  await expect(page.getByText("needs the music pack")).toHaveCount(0);

  await openTab(page, "Music and Audio", "Studio");
  await expect(page.getByText("No song model fits this computer. Stable Audio Open Small makes sound effects here.")).toBeVisible();
  await expect(page.getByText(/pack (is )?not installed/)).toHaveCount(0);
  await page.getByRole("button", { name: "Switch to Sounds" }).click();
  await expect(page.getByRole("group", { name: "Music or sound effects" }).getByRole("button", { name: "Sounds", exact: true })).toHaveAttribute("aria-pressed", "true");
});

test("a song model fits: licence, then its own pack, then the download, one button each", async ({ page }) => {
  const packs = { ace: false };
  await mockMusicFit(page, "fits");
  await mockPacks(page, packs);
  const job = { phase: "idle", phaseLabel: "", phaseIndex: 0, phaseTotal: 0, percent: 0, message: "", error: null as string | null, log: [] as string[], startedAt: 0, finishedAt: 0, running: false };
  await page.route("**/api/music/acemusic/install", (route: Route) => {
    // The first try is refused before pip ran, so there is no log; the second goes through.
    if (!job.error) Object.assign(job, { phase: "error", error: "Only 2.0 GB free; the ACE Music pack needs about 9.5 GB. Free some space and try again." });
    else Object.assign(job, { phase: "pip", percent: 40, error: null, running: true });
    return route.fulfill({ json: job });
  });
  let done = false;
  await page.route("**/api/music/acemusic/install/status", (route: Route) => {
    if (done) Object.assign(job, { phase: "done", percent: 100, running: false });
    packs.ace = done;
    return route.fulfill({ json: job });
  });

  await goTo(page, "Music and Audio", "Models");
  const buttons = card(page).getByRole("button");
  await expect(card(page)).toContainText(/ACE Music V1 Flash \(.*\) fits this machine/);
  await expect(buttons).toHaveText(["Accept licence"]);
  await buttons.click();
  await page.getByRole("dialog").getByRole("button", { name: "Accept licence" }).click();

  await expect(buttons).toHaveText(["Install the ACE Music pack"]);
  await expect(page.getByText("ACE Music runs in a pack of its own.")).toHaveCount(1);
  await buttons.click();
  await expect(card(page).getByRole("alert")).toHaveText("Only 2.0 GB free; the ACE Music pack needs about 9.5 GB. Free some space and try again.");
  await expect(card(page)).not.toContainText("The details are below");

  // The files can come down while the pack installs, and are what is left when it is done.
  await buttons.click();
  await expect(buttons).toHaveText(["Cancel", "Download ACE Music V1 Flash"]);
  done = true;
  await expect(buttons).toHaveText(["Download ACE Music V1 Flash"]);
  // The music pack is for the ACE-Step models: nobody chose one, so its banner is not here.
  await expect(page.getByText("needs the music pack")).toHaveCount(0);
});

test("the music pack's banner names the downloaded model that needs it", async ({ page }) => {
  await mockMusicFit(page, "fits", ["ACE-Step/Ace-Step1.5"]);
  await mockPacks(page);
  await goTo(page, "Music and Audio", "Models");
  const banner = page.locator(".music-pack-banner").first();
  await expect(banner).toContainText("ACE-Step 1.5 turbo needs the music pack");
  await expect(banner.getByRole("button")).toHaveText(["Install the music pack"]);
  await expect(card(page)).toHaveCount(0);
});
