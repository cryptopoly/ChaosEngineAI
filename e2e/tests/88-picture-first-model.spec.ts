import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo } from "./helpers";
import { mockVideoStudio } from "./videoMocks";

// Image Studio and Video Studio with no model installed (IMG-17, FS-13, FS-15, FS-20): one card with the one next step,
// and nothing beside it about sizes, options or engines. The catalogue rows are the backend's own with the test's
// figures; no download is started, the request is only counted.

test.setTimeout(120_000);
test.use({ viewport: { width: 1400, height: 920 } });

type Row = Record<string, unknown>;
const fit = (status: string, needGb: number, usableGb: number) => ({ status, needGb, usableGb, headroomPct: null, reason: "", basis: "estimated" });
const MFLUX = { engine: "mflux", name: "mflux", installable: true, noBuild: false, downloadGb: 1.3, message: "" };
const LTX_MLX = { engine: "ltx2-mlx", name: "LTX-2.3 MLX", installable: true, noBuild: false, downloadGb: 1, message: "" };
const NO_BUILD = { engine: "sdcpp", name: "stable-diffusion.cpp", installable: false, noBuild: true, downloadGb: null, message: "", reasonCode: "macTooOld" };

/** One family with one row of the test's own, not on disk, and more of them where a test needs others beside it. */
async function oneRow(page: Page, area: "images" | "video", row: Row, more: Row[] = []): Promise<string[]> {
  const started: string[] = [];
  await page.route(`**/api/${area}/catalog`, async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    const template = body.families.flatMap((family: { variants: Row[] }) => family.variants).find((item: Row) => !item.gated);
    const variant = {
      ...template, id: "test/first", repo: "test/first", name: "First Model", availableLocally: false, hasLocalData: false, localStatusReason: null,
      territoryGate: null, engine: null, engineMissing: null, fit: fit("fits", 9, 48), slowOn: [], licence: null, sizeGb: 2, downloadGb: 8, onDiskGb: 1, repoSizeGb: 90,
      advice: [{ job: area === "images" ? "pictures" : "clip-from-words", pick: "best", id: "test/first", name: "First Model", reason: "", thin: false, tight: false, installed: false, sizeGb: 8, gated: false, seconds: 30, licence: null }],
      ...row,
    };
    body.families = [{ ...body.families[0], id: "test", name: "Test", variants: [variant, ...more.map((other) => ({ ...variant, advice: [], ...other }))], defaultVariantId: "test/first" }];
    body.latest = [];
    await route.fulfill({ response, json: body });
  });
  const download = { repo: "test/first", state: "downloading", progress: 0.1, downloadedGb: 0.8, totalGb: 8, error: null };
  await page.route(`**/api/${area}/download`, (route) => {
    started.push(String(route.request().postDataJSON().repo));
    return route.fulfill({ json: { download } });
  });
  // The page asks every two seconds: the download goes on until the test says otherwise.
  await page.route(`**/api/${area}/download/status`, (route) => route.fulfill({ json: { downloads: started.length > 0 ? [download] : [] } }));
  return started;
}

/** What a Studio must not say before there is a model. */
const quiet = async (page: Page) => {
  await expect(page.getByRole("button", { name: /^Generate/ })).toHaveCount(0);
  await expect(page.getByText("More options")).toHaveCount(0);
  await expect(page.getByText(/This model runs on/)).toHaveCount(0);
};

test("Image Studio without a model: one card, its button starts the download and the form follows (IMG-17)", async ({ page }) => {
  const started = await oneRow(page, "images", { engine: "mflux", engineMissing: MFLUX });
  await goTo(page, "Images", "Studio");
  const card = page.getByTestId("first-model");
  await expect(card).toContainText("Your first image model: First Model · 9.3 GB");
  await expect(card).toContainText("The download also installs its mflux engine (about 1.3 GB).");
  await expect(card.getByRole("button")).toHaveText(["Download model", "Other models"]);
  await quiet(page);
  await card.getByRole("button", { name: "Download model" }).click();
  await expect(page.getByText("First Model is downloading. You can write your prompt meanwhile.")).toBeVisible();
  await expect(card).toHaveCount(0);
  await expect(page.getByLabel("Prompt", { exact: true })).toBeVisible();
  expect(started).toEqual(["test/first"]);
});

test("Image Studio offers no download that cannot run here, and says so of one that only just fits (FS-13, FS-15)", async ({ page }) => {
  await oneRow(page, "images", { engine: "sdcpp", engineMissing: NO_BUILD, advice: [] });
  await goTo(page, "Images", "Studio");
  const card = page.getByTestId("first-model");
  // Nothing can run: the reason is what the card is for, and the way on is the Models page.
  await expect(card).toContainText("No image model yet");
  await expect(card).toContainText("which the app cannot install on this computer");
  await expect(card.getByRole("button")).toHaveText(["Open Image Models"]);

  await oneRow(page, "images", { fit: fit("wont-fit", 8.9, 9.6), advice: [] });
  await goTo(page, "Images", "Studio");
  await expect(card).toContainText("It runs here with little memory to spare: close large apps first.");
  await expect(card.getByRole("button")).toHaveText(["Download model", "Other models"]);
  await expect(page.getByText(/fits this computer well|crash/)).toHaveCount(0);
});

test("Video Studio without a model: one card, and no engine of a model nobody chose (FS-20)", async ({ page }) => {
  await mockVideoStudio(page, { host: "mac", installed: [], clips: 0 });
  await oneRow(page, "video", { runtime: "ltx-2-mlx (MLX native)", engineMissing: LTX_MLX });
  await goTo(page, "Video", "Studio");
  const card = page.getByTestId("first-model");
  await expect(card).toContainText("Your first video model: First Model · 9 GB");
  await expect(card).toContainText("The download also installs its LTX-2.3 MLX engine (about 1 GB).");
  await expect(card.getByRole("button")).toHaveText(["Download model", "Other models"]);
  await quiet(page);
});

test("a video download that fails says why on the card, with the way on, and Try again starts it again (FS-15)", async ({ page }) => {
  await mockVideoStudio(page, { host: "mac", installed: [], clips: 0 });
  const licence = { id: "own", name: "Own Licence", commercial: "yes", gated: true, summary: "", url: "https://example.org/licence" };
  const started = await oneRow(page, "video", { licence });
  let error = "Hugging Face refused access to test/first. If the repo is gated or private, make sure your account has access.";
  await page.route("**/api/video/download/status", (route) =>
    route.fulfill({ json: { downloads: started.length > 0 ? [{ repo: "test/first", state: "failed", progress: 0, downloadedGb: 0, totalGb: null, error }] : [] } }));
  await goTo(page, "Video", "Studio");
  const card = page.getByTestId("first-model");
  await expect(card).toContainText("This model is gated: accept the terms on Hugging Face, then download here with your token (Settings > Providers).");
  await expect(card.getByRole("button")).toHaveText(["Download model", "Open on Hugging Face", "Other models"]);
  await card.getByRole("button", { name: "Download model" }).click();
  await expect(card.getByRole("alert")).toContainText("Download failed", { timeout: 30_000 });
  await expect(card.getByRole("alert")).toContainText("First Model is gated on Hugging Face. Your account or token is not approved for it yet.");
  await expect(card.getByRole("button")).toHaveText(["Hugging Face", "Settings", "Try again", "Other models"]);
  // Any other reason in the backend's words.
  error = "The disk is full.";
  await card.getByRole("button", { name: "Try again" }).click();
  await expect(card.getByRole("alert")).toContainText("The disk is full.", { timeout: 30_000 });
  await expect(card.getByRole("button")).toHaveText(["Try again", "Open on Hugging Face", "Other models"]);
  expect(started).toEqual(["test/first", "test/first"]);
  // The reason is there after a reload too.
  await goTo(page, "Video", "Studio");
  await expect(card.getByRole("alert")).toContainText("The disk is full.");
});

test("a video download that fails after a part has arrived says why under the model (FS-15)", async ({ page }) => {
  await mockVideoStudio(page, { host: "mac", installed: [], clips: 0 });
  const started = await oneRow(page, "video", { hasLocalData: true, localStatusReason: "Some files are missing." });
  await page.route("**/api/video/download/status", (route) =>
    route.fulfill({ json: { downloads: started.length > 0 ? [{ repo: "test/first", state: "failed", progress: 0.4, downloadedGb: 3, totalGb: 8, error: "The connection was lost." }] : [] } }));
  await goTo(page, "Video", "Studio");
  await page.getByRole("button", { name: "Download model" }).click();
  await expect(page.locator(".video-studio__model").getByRole("alert")).toContainText("The connection was lost.", { timeout: 30_000 });
  await expect(page.getByRole("button", { name: "Download model" })).toBeEnabled();
});

test("Image Studio without a model stands on one that is on its way from the Models page (IMG-17)", async ({ page }) => {
  await oneRow(page, "images", {}, [{ id: "test/second", repo: "test/second", name: "Second Model" }]);
  await page.route("**/api/images/download/status", (route) =>
    route.fulfill({ json: { downloads: [{ repo: "test/second", state: "downloading", progress: 0.1, downloadedGb: 0.8, totalGb: 8, error: null }] } }));
  await goTo(page, "Images", "Studio");
  await expect(page.getByText("Second Model is downloading. You can write your prompt meanwhile.")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByTestId("first-model")).toHaveCount(0);
});

test("a model list that could not be read says so, and Try again reads it (IMG-16)", async ({ page }) => {
  await oneRow(page, "images", {});
  let broken = true;
  await page.route("**/api/images/catalog", (route) => (broken ? route.fulfill({ status: 500, json: { detail: "no" } }) : route.fallback()));
  await goTo(page, "Images", "Studio");
  const unread = page.getByTestId("models-unread");
  await expect(unread).toContainText("The list of image models could not be read.", { timeout: 30_000 });
  await expect(page.getByTestId("first-model")).toHaveCount(0);
  broken = false;
  await unread.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByTestId("first-model")).toContainText("First Model");
});
