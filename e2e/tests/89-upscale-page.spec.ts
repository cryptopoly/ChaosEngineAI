import path from "node:path";
import { test, expect } from "./fixtures";
import { goTo, openApp, openMenuIfCompact, showExperimentalTabs } from "./helpers";
import { mockHost, mockUpscale, upscaleJob } from "./audioUpscaleMocks";

// Video > Upscale: Start is off while the chosen file cannot be read, and Enter takes a typed path (VID-20); the strip
// shows the progress of the job shown large; a stopped job says whether Resume carries on or starts again (VID-15).
// The models, the probe and the jobs are mocked; nothing is installed or run.

const SHOTS = path.join(__dirname, "..", "test-results", "upscale-page");
const JOBS = [
  upscaleJob(3, { state: "running", framesDone: 0, fraction: 0, framesPerSecond: 0, finishedAt: null }),
  upscaleJob(2, { state: "cancelled", framesDone: 0, fraction: 0, keptFrames: 0, resumable: true }),
  upscaleJob(1, { state: "cancelled", framesDone: 480, fraction: 0.2, keptFrames: 480, resumable: true }),
];

test.setTimeout(120_000);

test("a file that cannot be read turns Start off, and Enter reads the path", async ({ page }) => {
  await showExperimentalTabs(page);
  await mockHost(page, "pc");
  const seen = await mockUpscale(page, { quality: "none" });
  let readable = false;
  await page.route("**/api/video/upscale/probe", (route) => {
    const { inputPath } = route.request().postDataJSON() as { inputPath: string };
    return inputPath.endsWith("text.mp4") && !readable
      ? route.fulfill({ status: 400, json: { detail: "Could not read text.mp4 as a video." } })
      : route.fallback();
  });
  await goTo(page, "Video", "Upscale");
  const input = page.getByRole("textbox", { name: "Video" });
  const start = page.getByRole("button", { name: "Start upscaling" });
  await input.fill("C:/clips/tape-1.mp4");
  await input.press("Enter");
  await expect(page.getByText("720 × 576, 25 frames a second", { exact: false })).toBeVisible();
  await expect(start).toBeEnabled();

  await input.fill("C:/clips/text.mp4");
  await input.press("Enter");
  await expect(page.getByText("text.mp4 could not be read as a video.")).toBeVisible();
  await expect(start).toBeDisabled();
  readable = true; // the drive is back, say
  await page.getByRole("button", { name: "Read it again" }).click();
  await expect(start).toBeEnabled();
  await start.click();
  await expect.poll(() => seen.starts.map((body) => body.inputPath)).toEqual(["C:/clips/text.mp4"]);
});

test("the strip follows the running job, and a stopped job says what Resume does", async ({ page }) => {
  await showExperimentalTabs(page);
  await mockHost(page, "pc");
  await mockUpscale(page, { quality: "none", jobs: JOBS });
  await page.route("**/api/video/upscale/jobs/job-3", (route) =>
    route.fulfill({ json: { ...JOBS[0], framesDone: 1272, fraction: 0.53, framesPerSecond: 12 } }));
  await goTo(page, "Video", "Upscale");
  const area = page.getByRole("region", { name: "Latest upscale" });
  const strip = area.getByRole("list", { name: "Recent results" }).locator("button[aria-pressed]");
  await expect(area.getByText("53% ·", { exact: false })).toBeVisible({ timeout: 20_000 });
  await expect(strip.first()).toContainText("Upscaling · 53%");
  await strip.nth(1).click();
  await expect(area).toContainText("Nothing was finished yet, so Resume starts from the beginning.");
  await strip.nth(2).click();
  await expect(area).toContainText("The finished parts are kept, so Resume carries on from there.");
});

for (const [locale, tab, problem] of [
  ["en-US", "Upscale", "text.mp4 could not be read as a video."],
  ["de-DE", "Hochskalieren", "text.mp4 konnte nicht als Video gelesen werden."],
] as const) {
  for (const theme of ["light", "dark"] as const) {
    for (const width of [1100, 390]) {
      test.describe(`${locale}, ${theme}, ${width} px`, () => {
        test.use({ locale, viewport: { width, height: 844 } });

        test("the new lines fit the page", async ({ page }) => {
          await page.addInitScript((value) => window.localStorage.setItem("chaosengine.theme.v1", value), theme);
          await showExperimentalTabs(page);
          await mockHost(page, "mac");
          await page.route("**/api/workspace", async (route) => {
            const response = await route.fetch();
            const body = await response.json();
            await route.fulfill({ response, json: { ...body, settings: { ...body.settings, theme } } });
          });
          await mockUpscale(page, { quality: "none", jobs: JOBS.slice(1) });
          await page.route("**/api/video/upscale/probe", (route) =>
            route.fulfill({ status: 400, json: { detail: "Could not read text.mp4 as a video." } }));
          await openApp(page);
          await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
          await openMenuIfCompact(page);
          const nav = page.locator("aside.sidebar");
          const group = nav.locator(".nav-group-header", { hasText: "Video" });
          if ((await group.getAttribute("aria-expanded")) !== "true") await group.click();
          await nav.locator(".nav-child-button", { hasText: tab }).click();
          const input = page.locator(".video-upscale-path-row input");
          await input.fill("/Users/you/Movies/text.mp4");
          await input.press("Enter");
          await expect(page.locator(".error-text")).toHaveText(problem);
          await expect(page.locator(".video-upscale-job")).toBeVisible();
          expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
          const tag = `${locale.slice(0, 2)}-${theme}-${width}`;
          await page.screenshot({ path: path.join(SHOTS, `${tag}-form.png`), animations: "disabled" });
          await page.locator(".video-upscale-job").scrollIntoViewIfNeeded();
          await page.screenshot({ path: path.join(SHOTS, `${tag}-job.png`), animations: "disabled" });
        });
      });
    }
  }
}
