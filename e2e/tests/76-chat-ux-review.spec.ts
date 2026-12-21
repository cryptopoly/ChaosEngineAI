import { test, expect } from "./fixtures";
import { answerAppConfirm, goTo, openApp, openMenuIfCompact } from "./helpers";
import { mockChat } from "./chatMocks";

// UX review 2026-12-21, Chat area: the narrow chat layout (CHAT-1), Undo for a deleted thread (CHAT-2) and the
// confirm before the engine stops (CHAT-3). No model runs: the workspace is mocked as in spec 49.

test.describe("narrow window", () => {
  test.use({ viewport: { width: 1100, height: 800 } });

  test("CHAT-1: under 1180 px the thread list is a drawer and the conversation keeps the height", async ({ page }) => {
    await mockChat(page, { host: "pc" });
    await goTo(page, "Chat", "Chat");

    // No thread list stacked above the conversation.
    await expect(page.locator(".chat-sidebar, .session-list").first()).toBeHidden();
    const thread = page.locator(".chat-thread");
    await expect(thread).toBeVisible();
    const box = await thread.boundingBox();
    expect(box?.height ?? 0).toBeGreaterThan(560);
    await expect(page.getByText("Plan a two-day shoot at the harbour. Keep it short.")).toBeInViewport();

    // The Chats button opens the list in a drawer; picking a thread closes it.
    await page.getByRole("button", { name: "Chats" }).click();
    const drawer = page.getByRole("dialog", { name: "Chats" });
    await expect(drawer).toBeVisible();
    await expect(drawer.locator(".session-button")).toHaveCount(1);
    const width = (await drawer.boundingBox())?.width ?? 0;
    expect(width).toBeLessThanOrEqual(381);
    await drawer.locator(".session-button").first().click();
    await expect(drawer).toBeHidden();
  });
});

test.describe("wide window", () => {
  test.use({ viewport: { width: 1400, height: 900 } });

  test("CHAT-2: deleting a thread can be undone, and is sent only once the Undo has gone", async ({ page }) => {
    await page.clock.install();
    const deletes: string[] = [];
    await page.route("**/api/chat/sessions/*", async (route) => {
      if (route.request().method() !== "DELETE") return route.fallback();
      deletes.push(route.request().url());
      await route.fulfill({ status: 204, body: "" });
    });
    await mockChat(page, { host: "pc" });
    await goTo(page, "Chat", "Chat");

    const row = page.locator(".session-row").filter({ hasText: "Trip plan for the harbour shoot" });
    await expect(row).toHaveCount(1);
    const remove = page.getByRole("button", { name: 'Delete "Trip plan for the harbour shoot"' });
    await row.hover();
    await remove.click();

    const toast = page.locator(".chat-undo-toast");
    await expect(toast).toBeVisible();
    await expect(toast).toContainText('Deleted "Trip plan for the harbour shoot"');
    await expect(row).toHaveCount(0);
    await toast.getByRole("button", { name: "Undo" }).click();
    await expect(toast).toBeHidden();
    await expect(row).toHaveCount(1);
    await expect(page.getByText("Plan a two-day shoot at the harbour. Keep it short.")).toBeVisible();
    expect(deletes).toHaveLength(0);

    // Delete again and let the Undo run out: now the backend is told.
    await row.hover();
    await remove.click();
    await expect(toast).toBeVisible();
    await page.clock.fastForward(9000);
    await expect(toast).toBeHidden();
    await expect.poll(() => deletes.length).toBe(1);
    expect(deletes[0]).toContain("/api/chat/sessions/session-phase5");
  });

  test("CHAT-3: Stop is in the More menu and asks first; Cancel keeps the engine running", async ({ page }) => {
    let shutdowns = 0;
    await page.route("**/api/server/shutdown", async (route) => {
      shutdowns += 1;
      await route.fulfill({ json: { status: "stopping" } });
    });
    await openApp(page);
    await openMenuIfCompact(page);
    await page.getByRole("navigation", { name: "Primary" }).getByRole("button", { name: "Server", exact: true }).click();

    await expect(page.locator(".server-actions > button", { hasText: /^Stop$/ })).toHaveCount(0);
    await page.getByRole("button", { name: "More server actions" }).click();
    await page.getByRole("menuitem", { name: "Stop engine…" }).click();
    const message = await answerAppConfirm(page, false);
    expect(message).toContain("chat, images, video, music and this API go offline");
    expect(shutdowns).toBe(0);
    await expect(page.locator(".sidebar").getByText("Backend online", { exact: false })).toBeVisible();
  });
});
