import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, goTo } from "./helpers";
import { mockChat } from "./chatMocks";

// "Missed" 2 of the fresh review 2026-12-22: the launch settings of a load from Select model are the ones the next
// start has. The settings go to the real backend of the run; the load itself is answered here.

const headers = { Authorization: `Bearer ${TOKEN}` };
const launchOf = async (page: Page) => (await (await page.request.get(`${API_BASE}/api/settings`, { headers })).json()).settings.launchPreferences;

async function openLaunchSettings(page: Page) {
  await page.locator(".composer-model__button").click();
  const dialog = page.getByRole("dialog", { name: "Select model" });
  await dialog.locator("#disclosure-launch-settings > summary").click();
  await expect(dialog.getByText("When the model has loaded, these settings are kept")).toBeVisible();
  return dialog;
}

test("a load from Select model keeps its settings for the next start", async ({ page }) => {
  const before = await launchOf(page);
  await mockChat(page, { host: "pc" });
  try {
    await goTo(page, "Chat", "Chat");
    let dialog = await openLaunchSettings(page);
    const slider = (name: RegExp) => dialog.getByRole("slider", { name });
    await slider(/^Temperature/).fill("0");
    await slider(/^Max tokens/).fill("256");
    // Closed without a load: nothing is saved.
    await page.keyboard.press("Escape");
    expect(await launchOf(page)).toEqual(before);

    dialog = await openLaunchSettings(page);
    await dialog.locator(".modal-footer .primary-button").click();
    await expect.poll(() => launchOf(page)).toMatchObject({ temperature: 0, maxTokens: 256, contextTokens: before.contextTokens });

    await goTo(page, "Chat", "Chat");
    dialog = await openLaunchSettings(page);
    await expect(slider(/^Temperature/)).toHaveValue("0");
    await expect(slider(/^Max tokens/)).toHaveValue("256");
  } finally {
    await page.request.patch(`${API_BASE}/api/settings`, { headers, data: { launchPreferences: before } });
  }
});
