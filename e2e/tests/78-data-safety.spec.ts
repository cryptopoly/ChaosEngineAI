import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { answerAppConfirm, openApp, primaryNav, RUN_HOME, SHOTS_DIR } from "./helpers";

// The user's own files (review BC-04, BC-05, BC-10, BC-13). The data folder calls run for real against the test
// backend's throwaway home; its restart is stubbed. The model move and the notices are stubbed answers.

test.use({ viewport: { width: 1400, height: 920 } });

const NEW = path.join(RUN_HOME, "data-safety-folder");

async function shot(page: Page, name: string): Promise<void> {
  mkdirSync(SHOTS_DIR, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS_DIR, `data-safety-${name}.png`) });
}

async function openStorage(page: Page): Promise<void> {
  await openApp(page);
  await (await primaryNav(page)).locator(".nav-button", { hasText: /^Settings/ }).click();
  await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: "Storage", exact: true }).click();
}

/** Browse with the desktop folder picker answering ``folder``. */
async function pick(page: Page, folder: string): Promise<void> {
  await page.evaluate((answer) => {
    (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {
      invoke: async (command: string) => (command === "pick_directory" ? answer : null),
    };
  }, folder);
  await page.locator(".panel", { hasText: "Data directory" }).first().getByRole("button", { name: "Browse..." }).click();
  await expect(page.getByTestId("data-directory-pending")).toBeVisible();
  await page.evaluate(() => { delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__; });
}

test.beforeEach(async ({ page }) => {
  rmSync(NEW, { recursive: true, force: true });
  await page.route("**/api/server/shutdown", (route) => route.fulfill({ json: {} }));
});

test("BC-13: a new data folder says what happens to chats before the restart, and can be called off", async ({ page }) => {
  await openStorage(page);
  await pick(page, NEW);
  const pending = page.getByTestId("data-directory-pending");
  await expect(pending).toContainText("Chats and changes you make before the restart are brought over too");
  await shot(page, "new-folder");
  await pending.getByRole("button", { name: "Save and restart" }).click();
  const next = page.getByTestId("data-directory-next");
  await expect(next).toContainText(NEW);
  await expect(next).toContainText("are brought over");
  expect(existsSync(path.join(NEW, "settings.json"))).toBe(true);
  await shot(page, "until-restart");
  const stay = next.getByRole("button", { name: "Stay in the current folder" });
  await expect(stay).toBeEnabled({ timeout: 15_000 });
  await stay.click();
  await expect(next).toHaveCount(0);
});

test("BC-13: a folder with data asks which to use, and keeps both", async ({ page }) => {
  mkdirSync(NEW, { recursive: true });
  const theirs = JSON.stringify([{ id: "x", title: "Theirs", messages: [{ role: "user", text: "hi" }] }]);
  writeFileSync(path.join(NEW, "chat-sessions.json"), theirs);
  await openStorage(page);
  await pick(page, NEW);
  const pending = page.getByTestId("data-directory-pending");
  await expect(pending).toContainText("already holds app data (1 chat)");
  await expect(pending).toContainText("Film projects and HTML challenges of both folders are shown together");
  const save = pending.getByRole("button", { name: "Save and restart" });
  await expect(save).toBeDisabled();
  await pending.getByRole("radio", { name: /^The data in that folder/ }).check();
  await expect(pending).toContainText("Chats you write before the restart stay in");
  await pending.getByRole("radio", { name: /^The data I see now/ }).check();
  await shot(page, "which-data");
  await save.click();
  await expect(page.getByTestId("data-directory-next")).toBeVisible();
  await expect(page.getByTestId("data-directory-replaced")).toContainText("replaced-");
  const [aside] = readdirSync(NEW).filter((name) => name.startsWith("replaced-"));
  expect(readFileSync(path.join(NEW, aside, "chat-sessions.json"), "utf8")).toBe(theirs);
  const stay = page.getByTestId("data-directory-next").getByRole("button", { name: "Stay in the current folder" });
  await expect(stay).toBeEnabled({ timeout: 15_000 });
  await stay.click();
  await expect(page.getByTestId("data-directory-next")).toHaveCount(0);
});

test("BC-13: a folder with only film projects says they will be shown too", async ({ page }) => {
  mkdirSync(path.join(NEW, "storyboards", "p1"), { recursive: true });
  writeFileSync(path.join(NEW, "storyboards", "p1", "project.json"), "{}");
  await openStorage(page);
  await pick(page, NEW);
  const pending = page.getByTestId("data-directory-pending");
  await expect(pending).toContainText("already holds 1 film project. It will be shown together with yours.");
  await expect(pending.getByRole("button", { name: "Save and restart" })).toBeEnabled();
  await shot(page, "only-films");
});

test("BC-13: another program's folder is refused", async ({ page }) => {
  mkdirSync(NEW, { recursive: true });
  writeFileSync(path.join(NEW, "settings.json"), JSON.stringify({ "editor.fontSize": 12 }));
  await openStorage(page);
  await pick(page, NEW);
  const pending = page.getByTestId("data-directory-pending");
  await expect(pending.getByRole("alert")).toContainText("files of another program");
  await expect(pending.getByRole("button", { name: "Save and restart" })).toBeDisabled();
  await pending.getByRole("button", { name: "Cancel" }).click();
  await expect(pending).toHaveCount(0);
});

test("BC-05, BC-10: a damaged chat file is said at the start, once, and again in Settings", async ({ page }) => {
  await page.route("**/api/settings/storage/notices", (route) => route.fulfill({
    json: {
      dataFolder: { path: "/data", isDefault: false, nextPath: null, nextBringsChats: false },
      notices: [
        { id: "u1", kind: "unreadable", file: "chat-sessions.json", path: "/data/chat-sessions.unreadable-20261222-101500.json" },
        { id: "many-chats-1", kind: "manyChats", count: 1200 },
      ],
    },
  }));
  await page.goto("/");
  const dialog = page.getByTestId("data-notices");
  await expect(dialog).toContainText("The file with your chats is damaged");
  await expect(dialog).toContainText("chat-sessions.unreadable-20261222-101500.json");
  await expect(dialog).not.toContainText("1,200");
  await shot(page, "damaged-file");
  await dialog.getByRole("button", { name: "OK" }).click();
  await expect(dialog).toHaveCount(0);
  await openStorage(page);
  await expect(dialog).toHaveCount(0);
  await expect(page.getByTestId("data-notice-unreadable")).toContainText("Yours was not deleted");
  await expect(page.getByTestId("data-notice-manyChats")).toContainText("You have 1,200 chats");
  await shot(page, "notices-in-settings");
});

test("BC-04: old copies left by a stopped move are said at the next start, once", async ({ page }) => {
  await page.route("**/api/settings/storage/notices", (route) => route.fulfill({
    json: {
      dataFolder: { path: "/data", isDefault: false, nextPath: null, nextBringsChats: false },
      notices: [{ id: "old-models-/old/hub", kind: "oldModels", path: "/old/hub" }],
    },
  }));
  await page.goto("/");
  const dialog = page.getByRole("alertdialog", { name: "Old copies of your models are left" });
  await expect(dialog).toContainText("/old/hub");
  await shot(page, "old-models");
  await dialog.getByRole("button", { name: "OK" }).click();
  await openStorage(page);
  await expect(dialog).toHaveCount(0);
  await expect(page.getByTestId("data-notice-oldModels")).toContainText("/old/hub");
});

test("BC-04: the move says what is deleted, can be cancelled, and explains a stop", async ({ page }) => {
  const idle = {
    id: "", phase: "idle", message: "", sourcePath: null, destinationPath: null, bytesTotal: 0, bytesCopied: 0, percent: 0,
    filesTotal: 0, filesCopied: 0, currentEntry: null, error: null, errorCode: null, deleteSource: false, leftBehind: [], notMoved: [],
    startedAt: 0, finishedAt: 0, done: false,
  };
  const copying = {
    ...idle, id: "m1", phase: "copying", sourcePath: "/old/hub", destinationPath: "/new/hub", bytesTotal: 40e9, bytesCopied: 10e9,
    percent: 25, filesTotal: 12, filesCopied: 3, currentEntry: "models--mock--Model", deleteSource: true,
  };
  let job: Record<string, unknown> = idle;
  const asked: Record<string, unknown>[] = [];
  let configuredPath = "";
  await page.route("**/api/settings/storage", (route) => route.fulfill({
    json: {
      configuredPath, effectivePath: "/old", effectiveHubPath: "/old/hub", defaultPath: "/old", lmstudioDir: "",
      currentHubSizeBytes: 40e9, currentFreeBytes: 5e9, hasModels: true, usesDefault: configuredPath === "", moveJob: job,
    },
  }));
  await page.route("**/api/settings/storage/move", (route) => {
    asked.push(route.request().postDataJSON());
    job = copying;
    return route.fulfill({ json: job });
  });
  await page.route("**/api/settings/storage/move/status", (route) => route.fulfill({ json: job }));
  await page.route("**/api/settings/storage/move/cancel", (route) => {
    job = { ...copying, phase: "cancelled", done: true };
    return route.fulfill({ json: { cancelled: true, moveJob: job } });
  });
  await openStorage(page);
  await page.getByLabel("Override path (requires restart)").fill("/new");
  const tick = page.getByRole("checkbox", { name: /^Delete the old copies/ });
  await expect(tick).toBeChecked();
  const start = page.getByRole("button", { name: "Move existing models to new path" });
  await start.click();
  await expect(page.getByText("deleted for good")).toBeVisible();
  await expect(page.getByText("Other programs on this computer that use it will no longer find these models")).toBeVisible();
  await shot(page, "move-confirm");
  await answerAppConfirm(page, true);
  const status = page.getByTestId("model-move");
  await expect(status).toContainText("25.0%");
  await status.scrollIntoViewIfNeeded();
  await shot(page, "move-copying");
  await status.getByRole("button", { name: "Cancel" }).click();
  await expect(status).toContainText("Nothing was deleted");
  expect(asked).toEqual([{ destinationPath: "/new", deleteSourceAfter: true }]);

  await tick.uncheck();
  await start.click();
  const keeps = await answerAppConfirm(page, true);
  expect(keeps).toContain("The old copies stay");
  expect(keeps).not.toContain("Other programs");
  await expect(status).toContainText("25.0%");
  expect(asked[1]).toEqual({ destinationPath: "/new", deleteSourceAfter: false });
  job = { ...copying, phase: "error", errorCode: "noSpace", error: "The new drive has 5.0 GB free and the move needs 41.0 GB.", done: true };
  await expect(status).toContainText("not enough free space");
  await expect(status).toContainText("Nothing was deleted");
  await status.scrollIntoViewIfNeeded();
  await shot(page, "move-no-space");

  await start.click();
  await answerAppConfirm(page, true);
  await expect(status).toContainText("25.0%");
  configuredPath = "/disk/new";
  job = { ...copying, phase: "done", percent: 100, bytesCopied: 40e9, notMoved: ["my-model.gguf"], done: true };
  await expect(status).toContainText("The old copies in /old/hub were deleted.");
  await expect(status.getByTestId("model-move-not-moved")).toContainText("my-model.gguf");
  await expect(page.getByLabel("Override path (requires restart)")).toHaveValue("/disk/new");
  await expect(start).toHaveCount(0);
  // The backend still looks at the old folder: nothing about the folder can be changed before the restart.
  await expect(page.getByLabel("Override path (requires restart)")).toBeDisabled();
  await expect(page.getByRole("button", { name: "Save and restart" }).first()).toBeDisabled();
  await expect(page.getByRole("button", { name: /^Restart backend/ })).toHaveCount(1);
  // After the restart nothing of the move is left on screen.
  job = idle;
  await status.getByRole("button", { name: "Restart backend" }).click();
  await expect(status).toHaveCount(0, { timeout: 15_000 });
});
