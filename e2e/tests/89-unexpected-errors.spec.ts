import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";
import { mockChat, PC_LIBRARY } from "./chatMocks";
import { test, expect } from "./fixtures";
import { answerAppConfirm, goTo, showExperimentalTabs, SHOTS_DIR } from "./helpers";

// MS-11: the answer of backend_service/unexpected_errors.py (tests/test_unexpected_errors.py holds its shape) is a
// sentence on the pages that read a stream themselves. Its `detail` is an object: put on the page as it is, it took the
// whole page down.

const SENTENCE = "The disk is full, so this could not be saved.";
const ANSWER = {
  status: 500,
  json: { detail: { message: `${SENTENCE} In English.`, localized: `${SENTENCE} In English.`, say: { key: "diskFull" } } },
};

async function shot(page: Page, name: string): Promise<void> {
  mkdirSync(SHOTS_DIR, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS_DIR, `unexpected-errors-${name}.png`) });
}

async function expectSentence(page: Page): Promise<void> {
  await expect(page.getByText(SENTENCE)).toHaveCount(1);
  await expect(page.locator("body")).not.toContainText(/crashed|object Object|"message"|In English|Failed to fetch/);
}

/** Picks a model for Model A and for Model B. */
async function pickModels(page: Page): Promise<void> {
  for (const [index, slot] of ["A", "B"].entries()) {
    await page.getByRole("button", { name: "Select", exact: true }).first().click();
    const picker = page.getByRole("dialog", { name: `Select Model ${slot}` });
    await picker.getByText(PC_LIBRARY[index].name).first().click();
    await picker.getByRole("button", { name: `Use for Model ${slot}`, exact: true }).click();
    await expect(picker).toBeHidden();
  }
}

test("Chat", async ({ page }) => {
  await mockChat(page, { sameSettings: true });
  await page.route("**/api/chat/generate/stream", (route) => route.fulfill(ANSWER));
  await goTo(page, "Chat", "Chat");
  await expect(page.getByText("Day 1").first()).toBeVisible();
  await page.locator(".composer-input-wrap textarea").fill("And where do we park?");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect(page.locator(".error-banner")).toContainText(SENTENCE);
  await expectSentence(page);
  await shot(page, "chat");
});

test("Compare", async ({ page }) => {
  await showExperimentalTabs(page);
  await mockChat(page);
  await page.route("**/api/chat/compare", (route) => route.fulfill(ANSWER));
  await goTo(page, "Chat", "Compare");
  await pickModels(page);
  await page.getByLabel("Prompt to compare").fill("Name a harbour.");
  await page.locator("#main-content").getByRole("button", { name: "Compare", exact: true }).click();
  await expectSentence(page);
  await expect(page.getByLabel("Prompt to compare")).toBeEnabled();
  await shot(page, "compare");
});

test("HTML Challenge", async ({ page }) => {
  await showExperimentalTabs(page);
  await mockChat(page);
  const slot = (slotId: string, index: number) => ({
    slotId, status: "failed", modelName: PC_LIBRARY[index].name, modelRef: PC_LIBRARY[index].name, path: PC_LIBRARY[index].path,
    source: "library", backend: "llama.cpp",
  });
  const saved = {
    id: "harbour", title: "Harbour", prompt: "A page about a harbour.", createdAt: "2026-12-05T10:00:00", updatedAt: "2026-12-05T10:00:00",
    folderPath: "/mock/harbour", slots: [{ ...slot("a", 0), error: "The model stopped." }, { ...slot("b", 1), filename: "b.html" }],
  };
  await page.route("**/api/chat/html-challenges", (route) =>
    route.fulfill(route.request().method() === "POST" ? ANSWER : { json: { challenges: [saved] } }));
  await page.route("**/api/chat/html-challenges/harbour", (route) =>
    route.fulfill(route.request().method() === "DELETE" ? ANSWER : { json: { challenge: saved } }));
  await page.route("**/api/chat/html-challenges/harbour/**", (route) => route.fulfill(ANSWER));
  await goTo(page, "Chat", "HTML Challenge");
  await pickModels(page);
  const panels = page.locator(".html-challenge-preview-panel");
  await page.getByLabel("Challenge title").fill("Harbour");
  await page.getByLabel("Challenge prompt").fill("A page about a harbour.");
  await page.getByRole("button", { name: "Run challenge", exact: true }).click();
  await expectSentence(page);
  await expect(page.getByLabel("Challenge title")).toBeEnabled();
  await shot(page, "html-challenge");

  // A saved one: the page of Model B cannot be read, then Model A's second try and the delete fail.
  const history = page.locator(".html-challenge-history-input");
  await history.click();
  await page.locator(".html-challenge-history-option-main").click();
  await expect(panels.first()).toContainText("The model stopped.");
  await expect(panels.last()).toContainText(SENTENCE);
  await panels.first().getByRole("button", { name: "Retry", exact: true }).click();
  await expect(panels.first()).toContainText(SENTENCE);
  await expect(page.getByText("The model stopped.")).toHaveCount(0);

  await page.getByRole("button", { name: "New challenge", exact: true }).click();
  await expect(page.getByText(SENTENCE)).toHaveCount(0);
  await history.click();
  await page.locator(".html-challenge-history-option-delete").click();
  await answerAppConfirm(page, true);
  await expectSentence(page);
});
