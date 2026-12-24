import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { openApp, primaryNav, openTab } from "./helpers";

// The first steps of a newcomer (review of the first start, FS-04 to FS-09, FS-18, FS-19, FS-21): one first model on
// every computer, the way from Get to its row, how far it is or why it failed, and where help is. The workspace answer
// and the downloads are patched in the browser: nothing is downloaded or loaded, and no other page is opened.

test.use({ viewport: { width: 1400, height: 900 } });

const FIRST = { id: "Nanbeige/Nanbeige4.3-3B-GGUF", name: "Nanbeige4.3 3B GGUF" };
const SMALL = { id: "LiquidAI/LFM3-1.7B-GGUF-q4km", name: "LFM3 1.7B GGUF Q4_K_M" };
const FIT = { status: "fits", needGb: 3.4, usableGb: 5.3, headroomPct: 36, reason: "", basis: "estimated" };

type Variant = Record<string, unknown> & { id: string; repo: string; quickTry?: boolean };

/** No model on disk, no chat, no ranked model for this computer, and a best fit: a small Mac, or a PC without a card. */
async function smallComputer(page: Page, change: (body: any) => void = () => undefined): Promise<void> {
  await page.route("**/api/workspace", async (route) => {
    // As if the page had nothing yet: a later answer leaves out the models it has.
    const response = await route.fetch({ headers: { ...route.request().headers(), accept: "application/json;page=0" } });
    const body = await response.json();
    body.library = [];
    body.libraryStatus = "ready";
    body.chatIds = []; // a chat that another spec left would open, and name its own model
    body.chatRows = [];
    body.runtime = { ...body.runtime, loadedModel: null };
    const variants: Variant[] = (body.featuredModels ?? []).flatMap((family: { variants: Variant[] }) => family.variants);
    for (const variant of variants) {
      variant.advice = [];
      if (variant.quickTry) variant.fit = { ...FIT, status: variant.id === SMALL.id ? "fits" : "unknown" };
    }
    const first = variants.find((variant) => variant.id === FIRST.id)!;
    first.fit = FIT;
    body.recommendation = {
      ...body.recommendation,
      bestFit: { variantId: FIRST.id, familyId: "nanbeige", name: FIRST.name, repo: first.repo, sizeGb: 2.8, availableLocally: false, fit: FIT },
    };
    change(body);
    await route.fulfill({ response, json: body });
  });
}

/** The download the page asks for, as far as the test says it is. */
async function pretendDownloads(page: Page) {
  const asked: string[] = [];
  let now: Record<string, unknown> = { state: "downloading", progress: 0.42, downloadedGb: 1.2, error: null };
  const downloads = () => asked.length ? [{ repo: asked[asked.length - 1], totalGb: 2.8, ...now }] : [];
  await page.route("**/api/models/download", async (route) => {
    asked.push(route.request().postDataJSON().repo);
    await route.fulfill({ json: { download: downloads()[0] } });
  });
  await page.route("**/api/models/download/status", (route) => route.fulfill({ json: { downloads: downloads() } }));
  return { asked, set: (next: Record<string, unknown>) => { now = next; } };
}

async function openTop(page: Page, label: string): Promise<void> {
  await (await primaryNav(page)).locator(".nav-button", { hasText: new RegExp(`^${label}`) }).click();
}

const title = (page: Page) => page.locator(".workspace-header h2");
const row = (page: Page, id: string) => page.locator(`[data-model-id="catalog:${id}"]`);

test("Start here gets the best fit when no ranked model runs here, opens its row, and tells how it goes", async ({ page }) => {
  await smallComputer(page);
  const download = await pretendDownloads(page);
  await openApp(page);
  await openTop(page, "Dashboard");
  const offer = page.getByTestId("first-model");
  await expect(offer).toContainText("Recommended to start with");
  await expect(offer).toContainText("A chat model that runs well on this computer. About 2.8 GB to download.");
  await expect(page.locator(".start-here-card .primary-button")).toHaveCount(1);

  await offer.getByRole("button", { name: `Get ${FIRST.name}` }).click();
  await expect(title(page)).toHaveText("Chat Models");
  await expect(row(page, FIRST.id)).toBeInViewport();
  await expect(row(page, FIRST.id).locator(".models-card__toggle")).toBeFocused();
  await expect(row(page, FIRST.id).locator("[data-start-here]")).toHaveText("Recommended to start with");
  await expect(page.locator("[data-start-here]")).toHaveCount(1);
  expect(download.asked).toHaveLength(1);

  await openTop(page, "Dashboard");
  await expect(offer).toContainText("Downloading 42%");
  await expect(offer).toContainText("1.2 / 2.8 GB");

  download.set({ state: "failed", progress: 0.42, downloadedGb: 1.2, error: "Check your internet connection, then try again." });
  await expect(offer.getByRole("alert")).toHaveText("The download failed. Check your internet connection, then try again.", { timeout: 20_000 });
  download.set({ state: "downloading", progress: 0.5, downloadedGb: 1.4, error: null });
  await offer.getByRole("button", { name: `Try again: ${FIRST.name}` }).click();
  await expect(offer).toContainText("Downloading 50%", { timeout: 20_000 });
  await expect(title(page)).toHaveText("Dashboard");
  expect(download.asked).toHaveLength(2);
  await offer.getByRole("button", { name: `Downloading ${FIRST.name}` }).click();
  await expect(row(page, FIRST.id).locator(".models-card__toggle")).toBeFocused();
});

test("Chat offers the same model and a small one for a quick try, above what was searched for before", async ({ page }) => {
  await smallComputer(page);
  const download = await pretendDownloads(page);
  await openApp(page);
  await openTab(page, "Chat", "Models");
  await page.getByPlaceholder(/search/i).first().fill("no such model anywhere");
  await openTab(page, "Chat", "Chat");
  await expect(page.getByTestId("first-model")).toContainText(`Get ${FIRST.name}`);
  const small = page.getByTestId("quick-try-model");
  await expect(small).toContainText("For a quick try");
  await small.getByRole("button", { name: `Get ${SMALL.name}` }).click();
  await expect(title(page)).toHaveText("Chat Models");
  await expect(row(page, SMALL.id)).toBeInViewport();
  await expect(row(page, SMALL.id).locator(".models-card__toggle")).toBeFocused();
  expect(download.asked).toHaveLength(1);

  // The reason of a failure looks like one here too: Chat's empty state greys its other paragraphs.
  download.set({ state: "failed", error: "Check your internet connection, then try again." });
  await openTab(page, "Chat", "Chat");
  const reason = small.getByRole("alert");
  await expect(reason).toHaveText("The download failed. Check your internet connection, then try again.", { timeout: 20_000 });
  const [colour, danger] = await reason.evaluate((node) => {
    const probe = node.parentElement!.appendChild(Object.assign(document.createElement("i"), { style: "color: var(--danger)" }));
    const colours = [getComputedStyle(node).color, getComputedStyle(probe).color];
    probe.remove();
    return colours;
  });
  expect(colour).toBe(danger);
});

for (const [width, height] of [[1100, 760], [1440, 900], [390, 844]]) {
  test(`Get moves the list and not the window at ${width} x ${height}, and a double click on it stays one click`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await smallComputer(page);
    const download = await pretendDownloads(page);
    await openApp(page);
    await openTab(page, "Chat", "Chat");
    const get = page.getByTestId("quick-try-model").getByRole("button", { name: `Get ${SMALL.name}` });
    await get.scrollIntoViewIfNeeded();
    const box = (await get.boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.up();
    const toggle = row(page, SMALL.id).locator(".models-card__toggle");
    await expect(toggle).toBeFocused();
    await expect(row(page, SMALL.id)).toBeInViewport();
    // The wait is over when the row shows its download: the hidden word in that label made the window itself scroll.
    await expect(row(page, SMALL.id)).toContainText("42%");
    const windowAt = () => page.evaluate(() => [document.scrollingElement!.scrollTop, document.body.scrollTop, document.scrollingElement!.scrollHeight - innerHeight]);
    expect(await windowAt()).toEqual([0, 0, 0]);
    await expect(page.locator(width < 1180 ? ".sidebar-menu-button" : ".sidebar .nav-button").first()).toBeInViewport({ ratio: 1 });

    // The second click of a double click lands on whatever row of the list has come under the pointer.
    await page.mouse.down({ clickCount: 2 });
    await page.mouse.up({ clickCount: 2 });
    await expect(toggle).toBeFocused();
    await expect(page.locator('.models-card__toggle[aria-expanded="true"]')).toHaveCount(0);
    expect(download.asked).toHaveLength(1);
    // The next click is an ordinary one again.
    await toggle.click();
    await expect(toggle).toHaveAttribute("aria-expanded", "true");
  });
}

test("the empty Select model window leads to the models", async ({ page }) => {
  await smallComputer(page);
  await openApp(page);
  await openTab(page, "Chat", "Chat");
  await page.getByRole("button", { name: "Select model", exact: true }).first().click();
  const window_ = page.getByRole("dialog", { name: "Select model" });
  await window_.getByRole("button", { name: "Browse models" }).click();
  await expect(window_).toBeHidden();
  await expect(title(page)).toHaveText("Chat Models");
  await expect(page.locator("#main-content")).toBeFocused();
});

test("after I agree the next Tab is on the page, not at the top of the window", async ({ page }) => {
  await smallComputer(page, (body) => { body.settings = { ...body.settings, termsAcceptedVersion: 0, termsAcceptedAt: "" }; });
  await page.goto("/");
  await page.getByRole("dialog", { name: "Terms of use" }).getByRole("button", { name: "I agree" }).click();
  await expect(page.locator("#main-content")).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(page.getByTestId("first-model").getByRole("button")).toBeFocused();
});

test("Start here leaves music out only where neither music nor sounds can run", async ({ page }) => {
  await smallComputer(page);
  let runs = false;
  await page.route("**/api/music/runtime", async (route) => {
    const response = await route.fetch();
    const { runtime } = await response.json();
    const lane = runs ? { unavailableReason: null, unavailableCode: null } : { unavailableReason: "Not on this computer.", unavailableCode: "music.unsupportedPlatform" };
    await route.fulfill({ response, json: { runtime: { ...runtime, ...lane, sound: { ...runtime.sound, ...lane }, acemusic: { ...runtime.acemusic, ...lane } } } });
  });
  await openApp(page);
  await openTop(page, "Dashboard");
  const links = page.getByTestId("start-here-links").getByRole("button");
  await expect(links).toHaveText(["Chat models", "Image models", "Video models", "Voice models"]);
  await expect(page.locator(".start-here-card")).not.toContainText(/music/i);
  runs = true;
  await openApp(page);
  await openTop(page, "Dashboard");
  await expect(links).toHaveCount(5);
});

test("Settings: help in About, the removal guide and grey default folders in Storage", async ({ page }) => {
  await page.addInitScript(() => {
    const opened: string[] = [];
    Object.assign(window, { opened, open: (url: string) => { opened.push(url); return window; } });
  });
  await smallComputer(page, (body) => {
    const folder = { enabled: true, exists: false, modelCount: 0, realPath: null };
    body.settings.modelDirectories = [
      { ...folder, id: "home-models", label: "Models", path: "~/Models", source: "default" },
      { ...folder, id: "user-1", label: "My drive", path: "/Volumes/models", source: "user" },
    ];
  });
  await openApp(page);
  await openTop(page, "Settings");
  const about = page.locator(".settings-about-panel");
  for (const name of ["Guide", "What is new", "Report a problem"]) await about.getByRole("link", { name }).click();
  await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: "Storage", exact: true }).click();
  await expect(page.locator(".directory-row", { hasText: "~/Models" }).locator(".badge").first()).toHaveText("Not there yet");
  await expect(page.locator(".directory-row", { hasText: "My drive" }).locator(".badge").first()).toHaveText("Missing");
  await page.getByRole("link", { name: "How to remove ChaosEngineAI and its files" }).click();
  await expect.poll(() => page.evaluate(() => (window as unknown as { opened: string[] }).opened.map((url) => url.replace(/^.*ChaosEngineAI\//, ""))))
    .toEqual(["blob/main/docs/index.md", "releases/latest", "issues", "blob/main/docs/getting-started/installation.md#remove-chaosengineai"]);
});

for (const [width, height, scale] of [[1180, 760, 1.25], [1180, 760, 1.1], [1100, 760, 1.25], [390, 844, 1]]) {
  test(`the process table keeps its columns apart at ${width} px and ${Math.round(scale * 100)} %`, async ({ page }) => {
    const running = { owner: "ChaosEngineAI", memoryGb: 12.34, cpuPercent: 101, kind: "engine", ownedHere: true };
    await smallComputer(page, (body) => {
      body.settings.locale = "de";
      body.system.runningLlmProcesses = [
        { ...running, pid: 101, name: "llama-server", modelStatus: "active", modelName: "A model with a long name (Q4_K_M)" },
        { ...running, pid: 102, name: "python3.12", modelStatus: null, modelName: null },
      ];
    });
    await page.addInitScript((value) => localStorage.setItem("chaosengine.uiScale.v1", String(value)), scale);
    await page.setViewportSize({ width, height });
    await openApp(page);
    await expect(page.locator("html")).toHaveAttribute("lang", "de");
    await expect(page.locator(".process-table .process-name-cell")).toHaveCount(2);
    const faults = await page.locator(".process-table").evaluate((table) => {
      const right = table.getBoundingClientRect().right;
      const found: string[] = [];
      for (const line of table.querySelectorAll(".table-row")) {
        const cells = [...line.children].filter((cell) => cell.getClientRects().length).map((cell) => cell.getBoundingClientRect());
        if (cells[0].width < 60) found.push(`the name is ${cells[0].width} px wide`);
        cells.forEach((cell, at) => { if (at && cell.left < cells[at - 1].right - 1) found.push(`column ${at} over the one before`); });
        for (const button of line.querySelectorAll("button")) if (button.getBoundingClientRect().right > right) found.push(`${button.textContent} cut off`);
      }
      return found;
    });
    expect(faults).toEqual([]);
  });
}
