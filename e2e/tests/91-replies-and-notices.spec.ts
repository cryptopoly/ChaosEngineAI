import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openTab } from "./helpers";
import { mockChat, savedThread, type ChatWorld } from "./chatMocks";

// Fresh review 2026-12-22 (CHAT-02, 03, 10, 13, 15 and "missed" 5): what a reply can do to the page, errors that stay,
// chats that cannot be saved, and a saved file that is named. No model runs, and nothing leaves this computer: every
// request to another host is caught here.

const OUTSIDE = "https://pictures.example/pier.png?seen=chat";
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");
const REPLY = [
  "See the [tide table](https://tides.example/table) and [this page](javascript:alert(1)), or the [settings](/settings).",
  `![The pier at dawn](${OUTSIDE})`,
  `![A dot](data:image/png;base64,${PNG.toString("base64")})`,
  "The height is \\(h = 2\\pi r\\), so:",
  "\\[ E = mc^2 \\]",
  "In code it stays: `\\(x\\)`",
].join("\n\n");

const reply = (page: Page) => page.locator(".message-bubble").last();
const banner = (page: Page) => page.locator(".error-banner");
const notSaved = (page: Page) => page.getByRole("status").filter({ hasText: "Your chats cannot be saved." });

/** Everything the page asks of another host. */
async function catchOutside(page: Page) {
  const asked: string[] = [];
  await page.context().route((url) => url.hostname.endsWith(".example"), (route) => {
    asked.push(route.request().url());
    return route.request().resourceType() === "image"
      ? route.fulfill({ contentType: "image/png", body: PNG })
      : route.fulfill({ contentType: "text/html", body: "<title>outside</title>" });
  });
  return asked;
}

const withReply: ChatWorld = {
  threadOverrides: { messages: [{ ...savedThread("pc").messages[0] }, { ...savedThread("pc").messages[1], text: REPLY }] },
};

for (const [width, height] of [[1400, 900], [390, 844]]) {
  test.describe(`${width} px`, () => {
    test.use({ viewport: { width, height } });

    test("CHAT-03, CHAT-10, CHAT-13: a link opens outside, a picture from the web waits, and maths is drawn", async ({ page }) => {
      const asked = await catchOutside(page);
      await mockChat(page, withReply);
      await goTo(page, "Chat", "Chat");
      const here = page.url();
      await expect(reply(page).locator(".katex")).toHaveCount(2);
      await expect(reply(page).locator(".katex-display")).toHaveCount(1);
      await expect(reply(page).locator("code")).toHaveText("\\(x\\)");

      const [outside] = await Promise.all([page.context().waitForEvent("page"), reply(page).getByRole("link", { name: "tide table" }).click()]);
      await expect(outside).toHaveURL("https://tides.example/table");
      expect(page.url()).toBe(here);
      await outside.close();
      await expect(reply(page).getByRole("link")).toHaveCount(1); // the other two lead nowhere a browser can go

      expect(asked.filter((url) => url.includes("pictures"))).toEqual([]);
      await expect(reply(page).getByRole("img", { name: "A dot" })).toBeVisible();
      await expect(reply(page).getByRole("img", { name: "The pier at dawn" })).toHaveCount(0);
      await reply(page).getByRole("button", { name: "Load picture from pictures.example" }).click();
      await expect(reply(page).getByRole("img", { name: "The pier at dawn" })).toBeVisible();
      expect(asked.filter((url) => url.includes("pictures"))).toEqual([OUTSIDE]);
    });
  });
}

test("CHAT-02, CHAT-15: while chats cannot be saved every page says so, and an error stands until it is dismissed", async ({ page }) => {
  const world: ChatWorld = { chatsNotSaved: true };
  await mockChat(page, world);
  await page.route("**/api/models/load", (route) => route.fulfill({ status: 500, json: { detail: "Not enough memory." } }));
  await goTo(page, "Chat", "Chat");
  await expect(notSaved(page)).toBeVisible();
  await openTab(page, "Chat", "Models");
  await expect(notSaved(page)).toBeVisible();

  await openTab(page, "Chat", "Chat");
  await page.locator(".composer-model__button").click();
  const dialog = page.getByRole("dialog", { name: "Select model" });
  await dialog.locator(".modal-footer .primary-button").click();
  await expect(banner(page)).toContainText("Not enough memory.");

  // The next save worked: the notice goes with the next look at the backend, and the error is still there.
  world.chatsNotSaved = false;
  await expect(notSaved(page)).toHaveCount(0, { timeout: 20_000 });
  await expect(banner(page)).toContainText("Not enough memory.");
  await banner(page).getByRole("button", { name: "Dismiss" }).click();
  await expect(banner(page)).toHaveCount(0);
});

test("missed 5: an exported chat is named", async ({ page }) => {
  await mockChat(page);
  await goTo(page, "Chat", "Chat");
  await page.locator(".thread-export-menu summary, .thread-export-menu button").first().click();
  const [file] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: /^Markdown/ }).click()]);
  await expect(page.locator(".saved-file-notice")).toHaveText(new RegExp(`Your browser is saving ${file.suggestedFilename().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\.`));
});
