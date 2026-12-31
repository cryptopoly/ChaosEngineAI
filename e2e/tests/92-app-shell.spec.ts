import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { desktopShell, inShell, shellCalls } from "./desktopShell";
import { openApp, openTab, primaryNav } from "./helpers";
import { mockImageModels } from "./libraryMocks";

// Updates, closing and a failed start in the desktop app (FS-01, FS-02, FS-03, FS-10, FS-11, FS-17, D0319). The shell is
// pretended: nothing is downloaded, installed, restarted or closed.

const idle = { replies: 0, jobs: [], waiting: 0, downloads: [], installs: [], unchecked: [] };
const busy = { ...idle, replies: 1, jobs: [{ kind: "video", label: "Wan 2.2", step: 4, totalSteps: 40 }] };
const UPDATE = { version: "0.11.0", notes: "## New\n- **Faster** chat\n- [Guides](https://example.com) in the app\n" };

/** The running work the page is told of; null: the backend does not answer. */
async function runningWork(page: Page, first: object | null = idle) {
  const world = { work: first, asked: 0 };
  await page.route("**/api/running-work", (route) => {
    world.asked += 1;
    return world.work ? route.fulfill({ json: world.work }) : undefined;
  });
  return world;
}

const notice = (page: Page) => page.locator(".update-notice");
const question = (page: Page) => page.getByRole("alertdialog");
const press = (page: Page, name: string) => notice(page).getByRole("button", { name, exact: true }).click();

async function openAbout(page: Page) {
  await (await primaryNav(page)).locator(".nav-button", { hasText: /^Settings/ }).click();
  return page.locator(".settings-about-panel");
}

/** The offer at the start, some seconds after the page is there. */
async function offered(page: Page) {
  await openApp(page);
  await expect(notice(page)).toContainText("Version 0.11.0 is available. You have 0.10.0.", { timeout: 20_000 });
}

async function download(page: Page) {
  await press(page, "Download");
  await expect(notice(page)).toContainText("Downloading version 0.11.0");
}

test.describe("An update (FS-01, FS-02, FS-10, FS-11)", () => {
  test("downloads in sight, asks what a restart would end, and Later keeps it for Settings", async ({ page }) => {
    const world = await runningWork(page, busy);
    await desktopShell(page, { update: UPDATE });
    await offered(page);
    await expect(notice(page)).toContainText("The app restarts afterwards to install it.");
    await expect(notice(page).getByRole("listitem")).toHaveText(["New", "Faster chat", "Guides in the app"]);
    expect(await shellCalls(page)).toEqual(["plugin:updater|check"]);

    await download(page);
    await inShell(page, (shell) => shell.chunk(340));
    await expect(notice(page)).toContainText("34%");
    await openTab(page, "Chat", "Chat"); // it goes on on every page
    await inShell(page, (shell) => shell.chunk(660));
    await expect(notice(page)).toContainText("100%");
    await inShell(page, (shell) => shell.downloaded());
    await expect(notice(page)).toContainText("Version 0.11.0 is downloaded. The app restarts to install it.");
    expect(await shellCalls(page)).toEqual(["plugin:updater|check", "plugin:updater|download"]);

    await press(page, "Restart now");
    await expect(question(page)).toContainText("Restart to install version 0.11.0?");
    await expect(question(page)).toContainText("Video: Wan 2.2, step 4 of 40");
    await expect(question(page)).toContainText("1 chat or API reply");
    await question(page).getByRole("button", { name: "Later" }).click();
    await press(page, "Later");
    await expect(notice(page)).toHaveCount(0);
    expect(await shellCalls(page)).not.toContain("plugin:updater|install");

    world.work = idle;
    await (await openAbout(page)).getByRole("button", { name: "Restart and install version 0.11.0" }).click();
    await expect.poll(() => shellCalls(page)).toEqual(["plugin:updater|check", "plugin:updater|download", "plugin:updater|install", "plugin:process|restart"]);
    await expect(question(page)).toHaveCount(0);
  });

  test("text typed on any page is asked about before the restart, from the line and from Settings", async ({ page }) => {
    await runningWork(page);
    await mockImageModels(page, 1); // without a model the Studio shows no prompt field
    await desktopShell(page, { update: UPDATE });
    await offered(page);
    await openTab(page, "Images", "Studio");
    const prompt = page.locator("main textarea").first();
    await prompt.fill("A harbour at dawn");
    await (await primaryNav(page)).locator(".nav-button", { hasText: /^Dashboard/ }).click();
    await expect(prompt).toHaveCount(0);
    await download(page);
    await inShell(page, (shell) => shell.downloaded());

    await press(page, "Restart now");
    await expect(question(page)).toContainText("Text you typed: check that it is sent or saved");
    await question(page).getByRole("button", { name: "Later" }).click();
    await press(page, "Later");

    await (await openAbout(page)).getByRole("button", { name: "Restart and install version 0.11.0" }).click();
    await expect(question(page)).toContainText("Text you typed: check that it is sent or saved");
    expect(await shellCalls(page)).not.toContain("plugin:updater|install");
    await question(page).getByRole("button", { name: "Restart now" }).click();
    await expect.poll(() => shellCalls(page)).toContain("plugin:process|restart");
  });

  test("a check that answers late leaves the download that began meanwhile alone", async ({ page }) => {
    await runningWork(page);
    await desktopShell(page, { update: UPDATE });
    await offered(page);
    const about = await openAbout(page);
    await inShell(page, (shell) => shell.holdCheck());
    await about.getByRole("button", { name: "Check for updates" }).click();
    await download(page);
    await inShell(page, (shell) => { shell.chunk(340); shell.answerCheck(); });
    await expect(notice(page)).toContainText("34%");
    await expect(about.getByRole("button", { name: "Check for updates" })).toBeVisible(); // no longer Checking
    await expect(notice(page)).toContainText("Downloading version 0.11.0");
    await expect(notice(page).getByRole("button")).toHaveCount(0);
  });

  test("Later puts the offer away for this session only", async ({ page }) => {
    await desktopShell(page, { update: UPDATE });
    await offered(page);
    await press(page, "Later");
    await expect(notice(page)).toHaveCount(0);
    await offered(page);
  });

  test("says a failed download and a failed install, each in its own words, and can try again", async ({ page }) => {
    await runningWork(page);
    await desktopShell(page, { update: UPDATE });
    await offered(page);
    await download(page);
    await inShell(page, (shell) => shell.downloadFails("error sending request for url (https://example.com/app.tar.gz)"));
    await expect(notice(page).getByRole("alert")).toHaveText("No connection to the update server. Check your internet connection, then try again.");
    await press(page, "Try again");
    await expect(notice(page)).toContainText("Downloading version 0.11.0");
    await expect.poll(async () => (await shellCalls(page)).filter((call) => call.endsWith("|download")).length).toBe(2);
    await inShell(page, (shell) => shell.downloaded());

    await inShell(page, (shell) => { shell.installFails = "failed to unpack the update: No space left on device (os error 28)"; });
    await press(page, "Restart now");
    await expect(notice(page).getByRole("alert")).toHaveText("Version 0.11.0 could not be installed. You can go on working with version 0.10.0.");
    await expect(notice(page).getByText("os error 28")).toBeHidden();
    await notice(page).getByText("Details", { exact: true }).click();
    await expect(notice(page).getByText("os error 28")).toBeVisible();
    expect(await shellCalls(page)).not.toContain("plugin:process|restart");
  });

  test("a skipped version is not offered at the next start, only by hand", async ({ page }) => {
    await desktopShell(page, { update: UPDATE });
    await offered(page);
    await press(page, "Skip this version");
    await expect(notice(page)).toHaveCount(0);
    await openApp(page);
    await expect.poll(() => shellCalls(page), { timeout: 20_000 }).toEqual(["plugin:updater|check"]);
    await expect(notice(page)).toHaveCount(0);
    await (await openAbout(page)).getByRole("button", { name: "Check for updates" }).click();
    await expect(notice(page)).toContainText("Version 0.11.0 is available.");
  });

  test("no connection is quiet at the start and plain when the person asks", async ({ page }) => {
    await desktopShell(page, { checkError: "error sending request for url (https://example.com/latest.json)" });
    await openApp(page);
    await expect.poll(() => shellCalls(page), { timeout: 20_000 }).toEqual(["plugin:updater|check"]);
    await expect(notice(page)).toHaveCount(0);
    await (await openAbout(page)).getByRole("button", { name: "Check for updates" }).click();
    await expect(notice(page).getByRole("alert")).toHaveText("No connection to the update server. Check your internet connection, then try again.");
    await press(page, "Dismiss");
    await expect(notice(page)).toHaveCount(0);
  });

  test("waits until the terms are accepted", async ({ page }) => {
    let accepted = 0;
    await page.route("**/api/workspace", async (route) => {
      const response = await route.fetch();
      const body = await response.json();
      body.settings.termsAcceptedVersion = accepted;
      await route.fulfill({ response, json: body });
    });
    await page.route("**/api/settings", async (route) => {
      if (route.request().method() !== "PATCH") return route.fallback();
      accepted = 1;
      return route.fulfill({ json: { settings: { termsAcceptedVersion: 1, termsAcceptedAt: "2026-12-24T00:00:00Z" } } });
    });
    await page.clock.install();
    await desktopShell(page, { update: UPDATE });
    await page.goto("/");
    const agree = page.getByRole("button", { name: "I agree" });
    await expect(agree).toBeVisible({ timeout: 60_000 });
    await page.clock.runFor(10_000);
    expect(await shellCalls(page)).toEqual([]);
    await agree.click();
    await expect(agree).toBeHidden();
    await page.clock.runFor(5_000);
    await expect(notice(page)).toContainText("Version 0.11.0 is available.");
  });
});

test.describe("Closing the app (D0319)", () => {
  const close = (page: Page) => inShell(page, (shell) => shell.send("close-asked"));
  const answers = async (page: Page) => (await shellCalls(page)).filter((call) => !call.startsWith("plugin:updater"));

  test("goes at once when nothing is running, and asks while something is", async ({ page }) => {
    const world = await runningWork(page, busy);
    await desktopShell(page);
    await openApp(page);
    await close(page);
    await expect(question(page)).toContainText("Close the app?");
    await expect(question(page)).toContainText("Closing the app ends this work:");
    await expect(question(page)).toContainText("Video: Wan 2.2, step 4 of 40");
    expect(await answers(page)).toEqual(["hold_close"]);
    await question(page).getByRole("button", { name: "Cancel" }).click();
    await expect.poll(() => answers(page)).toEqual(["hold_close", "stay_open"]);

    await close(page);
    await question(page).getByRole("button", { name: "Close" }).click();
    await expect.poll(() => answers(page)).toEqual(["hold_close", "stay_open", "hold_close", "plugin:process|exit"]);

    world.work = idle;
    await close(page);
    await expect.poll(async () => (await answers(page)).slice(4)).toEqual(["plugin:process|exit"]);
    await expect(question(page)).toHaveCount(0);
  });

  test("a backend that does not answer is asked about in time", async ({ page }) => {
    await runningWork(page, null);
    await desktopShell(page);
    await openApp(page);
    await close(page);
    await expect(question(page)).toContainText("The app could not check everything that may be running. Closing it ends");
    expect(await answers(page)).toEqual(["hold_close"]);
  });

  test("closes without a question while the terms are not accepted, as Quit does there", async ({ page }) => {
    await runningWork(page, null);
    await page.route("**/api/workspace", async (route) => {
      const response = await route.fetch();
      const body = await response.json();
      body.settings.termsAcceptedVersion = 0;
      await route.fulfill({ response, json: body });
    });
    await desktopShell(page);
    await page.goto("/");
    await expect(page.getByRole("button", { name: "I agree" })).toBeVisible({ timeout: 60_000 });
    await close(page);
    await expect.poll(() => answers(page)).toEqual(["plugin:process|exit"]);
    await expect(question(page)).toHaveCount(0);
  });
});

test.describe("A start that takes time or fails (FS-03, FS-17)", () => {
  /** No backend answers until `world.up`. */
  async function backendDown(page: Page) {
    const world = { up: false };
    for (const path of ["**/api/workspace", "**/api/health", "**/api/auth/session"]) {
      await page.route(path, (route) => (world.up ? route.fallback() : route.abort("connectionrefused")));
    }
    return world;
  }

  test("a failed start has Try again, Copy details and the log on every page, and comes up", async ({ page, context }) => {
    await context.grantPermissions(["clipboard-read", "clipboard-write"]);
    const world = await backendDown(page);
    await desktopShell(page, { startupError: "Could not unpack the app's Python runtime. No space left on device (os error 28)" });
    await page.goto("/");
    const panel = page.locator(".loading-state");
    await expect(panel).toContainText("ChaosEngineAI could not start", { timeout: 30_000 });
    await (await primaryNav(page)).locator(".nav-button", { hasText: /^Settings/ }).click();
    await expect(panel).toContainText("No space left on device (os error 28)");
    await panel.getByRole("button", { name: "Copy details" }).click();
    await expect(panel.getByRole("button", { name: "Copied" })).toBeVisible();
    // Windows keeps the text of its clipboard with its own line endings.
    expect((await page.evaluate(() => navigator.clipboard.readText())).replace(/\r\n/g, "\n")).toBe(
      "Could not unpack the app's Python runtime. No space left on device (os error 28)\n\nBackend log: /tmp/chaosengine-backend.log",
    );
    await panel.getByRole("button", { name: "Show log file" }).click();
    await expect.poll(() => shellCalls(page)).toContain("plugin:opener|reveal_item_in_dir");
    await panel.getByRole("button", { name: "Try again" }).click();
    await expect(panel).toContainText("Getting ready", { timeout: 15_000 });
    expect(await shellCalls(page)).toContain("restart_backend_sidecar");
    world.up = true;
    await expect(panel).toHaveCount(0, { timeout: 30_000 });
  });

  test("a start that keeps failing still finds the update that may repair it", async ({ page }) => {
    await backendDown(page);
    await desktopShell(page, { startupError: "The backend sidecar exited with status exit status: 1.", update: UPDATE });
    await page.goto("/");
    await expect(page.locator(".loading-state")).toContainText("ChaosEngineAI could not start", { timeout: 30_000 });
    await expect(notice(page)).toContainText("Version 0.11.0 is available.", { timeout: 20_000 });
  });
});
