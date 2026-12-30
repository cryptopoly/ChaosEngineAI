import { chmodSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { APIRequestContext, Page, Route } from "@playwright/test";
import { MAC_LIBRARY } from "./chatMocks";
import { test, expect } from "./fixtures";
import { API_BASE, answerAppConfirm, goTo, openApp, openTab, primaryNav, RUN_HOME, SHOTS_DIR, TOKEN } from "./helpers";

// Folders tell the truth and lose nothing (MS-04, MS-11, MS-15, MS-16, MS-18, MS-20). The model directories are saved for
// real in the test backend's throwaway home; a moved or missing model folder, the computer's hardware and a running
// conversion are answers of the spec. The move itself and the deletes run in tests/test_moved_model_folder.py and in
// scripts/e2e_phases/.

test.use({ viewport: { width: 1400, height: 920 } });

const auth = { headers: { Authorization: `Bearer ${TOKEN}` } };
const FOLDERS = path.join(RUN_HOME, "model-folders");

async function shot(page: Page, name: string): Promise<void> {
  mkdirSync(SHOTS_DIR, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS_DIR, `model-folders-${name}.png`) });
}

async function openSettings(page: Page, section: string): Promise<void> {
  await openApp(page);
  await (await primaryNav(page)).locator(".nav-button", { hasText: /^Settings/ }).click();
  await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: section, exact: true }).click();
}

async function patchWorkspace(page: Page, change: (body: Record<string, any>) => void): Promise<void> {
  await page.route("**/api/workspace", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    change(body);
    await route.fulfill({ response, json: body });
  });
}

async function savedDirectories(request: APIRequestContext): Promise<string[]> {
  const body = await (await request.get(`${API_BASE}/api/workspace`, auth)).json();
  return body.settings.modelDirectories.map((entry: { path: string }) => entry.path);
}

async function addDirectory(page: Page, folder: string): Promise<void> {
  await page.getByLabel("Folder path", { exact: true }).fill(folder);
  await page.getByRole("button", { name: "Add", exact: true }).click();
}

test.describe("Model directories (MS-18)", () => {
  let before: unknown[] = [];
  test.beforeEach(async ({ request }) => {
    before = (await (await request.get(`${API_BASE}/api/workspace`, auth)).json()).settings.modelDirectories;
    for (const name of ["first", "second"]) mkdirSync(path.join(FOLDERS, name), { recursive: true });
    writeFileSync(path.join(FOLDERS, "notes.txt"), "x");
  });
  test.afterEach(async ({ request }) => {
    await request.patch(`${API_BASE}/api/settings`, { ...auth, data: { modelDirectories: before } });
    rmSync(FOLDERS, { recursive: true, force: true });
  });

  test("a folder is added once, a file never, and the page says why", async ({ page, request }) => {
    await openSettings(page, "Storage");
    const first = path.join(FOLDERS, "first");
    const note = page.getByTestId("model-directories-note");
    await addDirectory(page, first);
    await expect(page.locator(".directory-row", { hasText: first })).toHaveCount(1);
    await expect(page.getByLabel("Folder path", { exact: true })).toHaveValue("");

    await addDirectory(page, `${first}/`);
    await expect(note).toContainText("in the list already");
    await expect(page.getByLabel("Folder path", { exact: true })).toHaveValue(`${first}/`); // what was typed is kept
    await expect(page.locator(".directory-row", { hasText: first })).toHaveCount(1);
    await addDirectory(page, path.join(FOLDERS, "notes.txt"));
    await expect(note).toContainText("This is a file, not a folder.");
    await shot(page, "refused");
    expect((await savedDirectories(request)).filter((entry) => entry.startsWith(FOLDERS))).toEqual([first]);
  });

  test("a second window adds to the list and takes nothing from it", async ({ page, context, request }) => {
    const other = await context.newPage();
    await openSettings(other, "Storage"); // open before the first window changes anything
    await openSettings(page, "Storage");
    await addDirectory(page, path.join(FOLDERS, "first"));
    await expect(page.locator(".directory-row", { hasText: "first" })).toHaveCount(1);
    await addDirectory(other, path.join(FOLDERS, "second"));
    await expect(other.locator(".directory-row", { hasText: "second" })).toHaveCount(1);
    const saved = await savedDirectories(request);
    expect(saved).toContain(path.join(FOLDERS, "first"));
    expect(saved).toContain(path.join(FOLDERS, "second"));
    await other.unrouteAll({ behavior: "ignoreErrors" });
    await other.close();
  });
});

const IDLE = {
  id: "", phase: "idle", message: "", sourcePath: "", destinationPath: "", bytesTotal: 0, bytesCopied: 0, percent: 0,
  filesTotal: 0, filesCopied: 0, currentEntry: "", entries: [], error: null, deleteSource: true, startedAt: 0, finishedAt: 0, done: false,
};

test("MS-04: Reset to default offers to move the models, or asks first", async ({ page }) => {
  const saved: unknown[] = [];
  const moves: unknown[] = [];
  let configuredPath = "/Volumes/Models/hf";
  const storage = () => ({
    configuredPath, effectivePath: "/Volumes/Models/hf", effectiveHubPath: "/Volumes/Models/hf/hub", defaultPath: "/home/me/.cache/huggingface",
    lmstudioDir: "", currentHubSizeBytes: 40e9, currentFreeBytes: 5e9, hasModels: true, usesDefault: configuredPath === "",
    restartRequired: configuredPath === "", moveJob: IDLE,
  });
  await page.route("**/api/settings/storage", (route) => {
    if (route.request().method() !== "POST") return route.fulfill({ json: storage() });
    saved.push(route.request().postDataJSON());
    configuredPath = "";
    return route.fulfill({ json: { ...storage(), restartRequired: true } });
  });
  await page.route("**/api/settings/storage/move", (route) => {
    moves.push(route.request().postDataJSON());
    return route.fulfill({ json: { ...IDLE, id: "m", phase: "cancelled", done: true } });
  });
  await openSettings(page, "Storage");
  const reset = page.locator(".directory-add-row", { has: page.getByLabel("Override path (requires restart)") })
    .getByRole("button", { name: "Reset to default" });
  await reset.click();
  const ask = page.getByTestId("model-folder-reset");
  await expect(ask).toContainText("The folder in use holds");
  await ask.scrollIntoViewIfNeeded();
  await shot(page, "reset-asks");
  expect(saved).toEqual([]);
  await ask.getByRole("button", { name: "Cancel" }).click();
  await expect(ask).toHaveCount(0);

  await reset.click();
  await ask.getByRole("button", { name: "Move the models to the default folder" }).click();
  await answerAppConfirm(page, true);
  await expect.poll(() => moves).toEqual([{ destinationPath: "/home/me/.cache/huggingface", deleteSourceAfter: true }]);
  expect(saved).toEqual([]);

  await reset.click();
  await ask.getByRole("button", { name: "Reset without moving" }).click();
  await expect(page.getByText(/^Reset to default\. Restart/)).toBeVisible();
  expect(saved).toHaveLength(1);
});

test("MS-04: a model folder that is gone is told in Storage and on the Models pages", async ({ page }) => {
  const gone = "/Volumes/Models/hf";
  await patchWorkspace(page, (body) => { body.settings.modelFolderMissing = gone; });
  await page.route("**/api/settings/storage/notices", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.notices.push({ id: "missing-model-folder", kind: "missingModelFolder", path: gone });
    await route.fulfill({ response, json: body });
  });
  await openApp(page);
  const start = page.getByTestId("data-notices");
  await expect(start).toContainText(gone);
  await start.getByRole("button", { name: "OK" }).click();
  await openTab(page, "Chat", "Models");
  const notice = page.getByTestId("model-folder-missing");
  await expect(notice).toContainText(gone);
  const above = (await notice.boundingBox())!;
  const list = (await page.locator(".models-page").boundingBox())!;
  expect(above.y + above.height).toBeLessThanOrEqual(list.y); // above the list, not a column beside it
  expect(Math.abs(above.width - list.width)).toBeLessThanOrEqual(1);
  await shot(page, "missing-chat-models");
  await openTab(page, "Images", "Models");
  await expect(notice).toContainText(gone);
  await notice.getByRole("button", { name: "Open Storage" }).click();
  await expect(page.getByTestId("data-notice-missingModelFolder")).toContainText(gone);
  await expect(page.getByTestId("data-notice-missingModelFolder")).toHaveCount(1); // not again with the data folder's notices
});

test("MS-11: an error that the app did not expect is a sentence on the page, not a lost connection", async ({ page, request }) => {
  test.skip(process.platform === "win32" || process.getuid?.() === 0, "needs a folder that cannot be written to");
  const data: string = (await (await request.get(`${API_BASE}/api/settings/storage/notices`, auth)).json()).dataFolder.path;
  await openSettings(page, "Storage");
  chmodSync(data, 0o500);
  try {
    mkdirSync(path.join(FOLDERS, "third"), { recursive: true });
    await addDirectory(page, path.join(FOLDERS, "third"));
    const note = page.getByTestId("model-directories-note");
    await expect(note).toContainText("Something went wrong in the app");
    await expect(note).not.toContainText("Failed to fetch");
    await expect(note).not.toContainText(data);
  } finally {
    chmodSync(data, 0o700);
    rmSync(FOLDERS, { recursive: true, force: true });
  }
});

const JOB = {
  request: { modelRef: "mock-org/Mock-Model-4B", path: "/mock/Mock-Model-4B", quantize: true, qBits: 8, qGroupSize: 64, dtype: "float16", measureQuality: true },
  conversion: null as unknown, error: null as string | null,
};
const progress = (active: boolean) => ({
  kind: "conversion", active, phase: active ? "quantizing" : "idle", message: "", step: 0, totalSteps: 0, startedAt: 1, updatedAt: 1,
  elapsedSeconds: active ? 95 : 0, runLabel: JOB.request.path, cancelRequested: false, thumbnail: null, warning: null, detail: {},
});

async function macThatConverts(page: Page, library: Record<string, unknown>[] = []): Promise<void> {
  await patchWorkspace(page, (body) => {
    body.system = { ...body.system, platform: "Darwin", arch: "arm64", mlxAvailable: true, mlxLmAvailable: true };
    Object.assign(body.runtime.nativeBackends, { mlxAvailable: true, mlxLmAvailable: true, mlxUsable: true, converterAvailable: true });
    body.library = library;
    if (library.length > 0) body.libraryStatus = "ready";
  });
}

test("MS-15: a conversion that runs is shown again after a reload, with Cancel, and then its end", async ({ page }) => {
  await macThatConverts(page);
  let job = JOB;
  let cancels = 0;
  await page.route("**/api/models/convert/progress", (route) => route.fulfill({ json: { progress: progress(!job.error), job } }));
  await page.route("**/api/models/convert/cancel", (route) => {
    cancels += 1;
    job = { ...JOB, error: "Conversion cancelled" };
    return route.fulfill({ json: { cancelled: true } });
  });
  await goTo(page, "Tools", "Conversion");
  const dialog = page.getByRole("dialog", { name: "Converting model" });
  await expect(dialog).toContainText("mock-org/Mock-Model-4B");
  await expect(dialog).toContainText("Quantizing to 8-bit");
  await expect(dialog).toContainText(/1:3\d|1m 3\d|9\ds/); // counted from its real start
  await shot(page, "conversion-again");
  await dialog.getByRole("button", { name: "Cancel conversion" }).click();
  const failed = page.getByRole("dialog", { name: "Conversion failed" });
  await expect(failed).toContainText("Conversion cancelled");
  expect(cancels).toBe(1);
  await failed.getByRole("button", { name: "Close" }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
});

test("MS-15: the result of a conversion that ended meanwhile is shown once, not again after Clear", async ({ page }) => {
  // In one stand-in: a second one on the same address answers alone, and the page would see this computer, not a Mac.
  await macThatConverts(page, MAC_LIBRARY);
  const conversion = { sourceLabel: "Mock-Model-4B", sourcePath: JOB.request.path, sourceFormat: "Transformers", outputPath: "/mock/out/Mock-Model-4B-mlx" };
  await page.route("**/api/models/convert/progress", (route) => route.fulfill({ json: { progress: progress(false), job: { ...JOB, conversion } } }));
  const other = MAC_LIBRARY[2];
  await page.route("**/api/models/list-weights*", (route) => route.fulfill({
    json: { path: other.path, format: "GGUF", files: [{ name: "a.gguf", path: `${other.path}/a.gguf`, sizeGb: 2, role: "main" }], broken: false, brokenReason: null },
  }));
  await goTo(page, "Tools", "Conversion");
  const result = page.getByText(conversion.outputPath);
  await expect(result.first()).toBeVisible();
  await page.getByRole("button", { name: "Select a model to convert..." }).click();
  await page.getByRole("dialog").getByText(other.name).first().click();
  await expect(result).toHaveCount(0);
  await page.getByRole("button", { name: "Clear", exact: true }).click();
  await openTab(page, "Chat", "Chat");
  const asked = page.waitForResponse("**/api/models/convert/progress");
  await openTab(page, "Tools", "Conversion");
  await asked;
  await expect(page.getByRole("heading", { name: "Choose a source" }).first()).toBeVisible();
  await expect(result).toHaveCount(0);
});

test("MS-20: without a model to convert the page leads to Chat Models", async ({ page }) => {
  await macThatConverts(page);
  await goTo(page, "Tools", "Conversion");
  await expect(page.getByText("There is no model to convert yet.")).toBeVisible();
  await shot(page, "conversion-empty");
  await page.getByRole("button", { name: "Open Chat Models" }).click();
  await expect(page.locator(".workspace-header").getByRole("heading", { name: "Chat Models" })).toBeVisible();
});

test("MS-16: Boost Pack checks before it says Not installed, and is left out where it has no row", async ({ page }) => {
  let answer: () => void = () => undefined;
  const asked = new Promise<void>((resolve) => { answer = resolve; });
  let host = { platform: "Darwin", arch: "arm64", gpuVramTotalGb: null };
  await patchWorkspace(page, (body) => { body.system = { ...body.system, ...host }; });
  await page.route("**/api/setup/refresh-capabilities", async (route) => {
    await asked;
    await route.fulfill({ json: { capabilities: { mlxAvailable: true, dflashMlxAvailable: false } } });
  });
  await openSettings(page, "Accelerators");
  const row = page.locator('tr[data-accelerator-id="dflash-mlx"]');
  await expect(row).toContainText("Checking");
  await expect(row.getByRole("button")).toHaveCount(0);
  await shot(page, "boost-checking");
  answer();
  await expect(row).toContainText("Not installed");
  await expect(row.getByRole("button", { name: /Install/ })).toBeVisible();
  const title = page.getByRole("heading", { name: "Boost Pack" });
  await expect(title).toBeVisible();

  host = { platform: "Windows", arch: "AMD64", gpuVramTotalGb: null };
  await openSettings(page, "Accelerators");
  await expect(page.getByRole("tab", { name: "Accelerators" })).toHaveAttribute("aria-selected", "true");
  await expect(page.getByText("Video tools (FFmpeg)", { exact: true })).toBeVisible(); // the page is there
  await expect(title).toHaveCount(0);
});
