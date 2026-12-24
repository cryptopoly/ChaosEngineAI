import type { Locator, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { goTo, openChatSettings, primaryNav, showExperimentalTabs } from "./helpers";
import { CHAT_MODEL, mockChat } from "./chatMocks";

// UX declutter phase 5 (D0177): Chat. The composer row carries the model (its name opens Select Model), attach,
// the thinking level, one Settings button and Send; everything that sat under the message box as separate chips is
// in the Settings popover. The thread header keeps the thread name, Export, Call and Voice. Select Model keeps its
// list and its Load button in view, with the launch settings in a closed group. The workspace is mocked
// (`tests/chatMocks.ts`); nothing loads.

/** Picks the saved thread: from the sidebar, or under 1180 px from the Chats drawer (CHAT-1). */
async function pickThread(page: Page) {
  const listButton = page.locator(".thread-list-open");
  if (await listButton.isVisible()) await listButton.click();
  await page.locator(".session-button", { hasText: "Trip plan" }).click();
}

async function openThread(page: Page) {
  await goTo(page, "Chat", "Chat");
  await pickThread(page);
  await expect(page.locator(".composer-input-wrap textarea")).toBeVisible();
}

/** The element is wholly inside the window, without scrolling. */
async function expectInWindow(page: Page, target: Locator, label: string) {
  await expect(target, label).toBeVisible();
  const box = (await target.boundingBox())!;
  const view = page.viewportSize()!;
  expect(box.x, `${label}: left`).toBeGreaterThanOrEqual(0);
  expect(box.y, `${label}: top`).toBeGreaterThanOrEqual(0);
  expect(box.x + box.width, `${label}: right`).toBeLessThanOrEqual(view.width + 1);
  expect(box.y + box.height, `${label}: bottom`).toBeLessThanOrEqual(view.height + 1);
}

const composer = (page: Page) => page.locator(".composer");
const settingsDialog = (page: Page) => page.getByRole("dialog", { name: "Chat settings" });
const selectModel = (page: Page) => page.getByRole("dialog", { name: "Select model" });

for (const [width, height] of [[1400, 920], [390, 560]]) {
  test(`the list of loaded models to send the next message through can be read and reached whole at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    const warm = ["Coder 14B", "Tiny 2B", "Writer 9B", "Planner 30B with a rather long name", "Reader 7B"];
    await mockChat(page, { host: "pc", warmModels: warm.map((name) => ({ ref: `org/${name}`, name, engine: "llama.cpp" })) });
    await openThread(page);
    await page.locator(".composer-model__more, .composer-model__split button").last().click();
    const details = page.getByRole("dialog", { name: "Model details" });
    await details.getByRole("button", { name: "Send via..." }).click();
    const list = page.locator(".swap-menu__popover");
    for (const part of [list.getByText("Override applies for one turn only."), list.getByRole("button", { name: /^Coder/ }), list.getByRole("button", { name: /^Reader/ })]) {
      await part.scrollIntoViewIfNeeded();
      await expect(part).toBeInViewport({ ratio: 0.95 });
      const [inner, outer] = [(await part.boundingBox())!, (await details.boundingBox())!];
      expect([inner.x >= outer.x, inner.y >= outer.y, inner.x + inner.width <= outer.x + outer.width, inner.y + inner.height <= outer.y + outer.height])
        .toEqual([true, true, true, true]);
    }
    await list.getByRole("button", { name: /^Coder/ }).click();
    await expect(details.getByRole("button", { name: /^Next: Coder/ })).toBeVisible();
  });
}

test.describe("1400 x 920", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("the model, attach, thinking, Settings and Send are in view without scrolling; the header has no model controls", async ({ page }) => {
    await mockChat(page, { host: "pc" });
    await openThread(page);
    const row = composer(page);
    await expectInWindow(page, row.locator(".composer-model__button"), "model name");
    await expect(row.locator(".composer-model__button")).toContainText(CHAT_MODEL);
    await expect(row.locator(".composer-model__dot--ready")).toHaveCount(1);
    await expectInWindow(page, row.locator(".composer-attach-btn"), "attach");
    await expectInWindow(page, row.getByRole("group", { name: "Thinking" }), "thinking level");
    await expectInWindow(page, row.locator(".chat-settings__button"), "Settings");
    await expectInWindow(page, row.getByRole("button", { name: "Send", exact: true }), "Send");
    // Nothing is changed yet, and the old chips are not in the row.
    await expect(row.locator(".chat-settings__changed")).toHaveCount(0);
    await expect(row.locator(".temp-chip__trigger, .sampler-panel__trigger, .kv-chip__trigger, .keep-going__toggle, .chat-prompts__trigger")).toHaveCount(0);
    await expect(row.getByRole("switch")).toHaveCount(0);
    // No Clear with nothing typed.
    await expect(row.getByRole("button", { name: "Clear", exact: true })).toHaveCount(0);
    await row.locator(".composer-input-wrap textarea").fill("A draft");
    await expect(row.getByRole("button", { name: "Clear", exact: true })).toBeVisible();
    await row.getByRole("button", { name: "Clear", exact: true }).click();
    await expect(row.locator(".composer-input-wrap textarea")).toHaveValue("");

    // Header: the thread name and Export; the model button, the capability chips, Ready and Unload moved out.
    const header = page.locator(".thread-toolbar-actions").first();
    await expect(page.locator(".thread-title__button")).toHaveText("Trip plan for the harbour shoot");
    await expect(header.locator(".thread-export-menu")).toBeVisible();
    await expect(header.locator(".capability-badge, .badge.success")).toHaveCount(0);
    await expect(header.getByRole("button", { name: "Unload" })).toHaveCount(0);
    await expect(page.getByText("Response metadata is collapsed by default")).toHaveCount(0);
  });

  test("Settings holds every control and counts what is changed; Escape closes it and returns focus", async ({ page }) => {
    await mockChat(page, { host: "pc" });
    await openThread(page);
    const button = composer(page).locator(".chat-settings__button");
    await openChatSettings(page);
    const dialog = settingsDialog(page);
    await expectInWindow(page, dialog, "Settings popover");
    await expect(dialog.getByRole("switch", { name: "Tools", exact: true })).toBeVisible();
    // The Prompts library was removed from Chat (c3ddaa94).
    await expect(dialog.locator(".chat-prompts__trigger")).toHaveCount(0);
    for (const id of ["chat-temperature", "chat-samplers", "chat-kv"]) {
      await expect(dialog.locator(`#disclosure-${id}`)).not.toHaveAttribute("open", "");
    }
    await expect(dialog.locator("#disclosure-chat-kv .disclosure__values")).toHaveText("Native f16");

    // Keyboard: focus is inside, Escape closes and focus goes back to the button.
    expect(await page.evaluate(() => Boolean(document.activeElement?.closest(".chat-settings__popover")))).toBe(true);
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
    await expect(button).toBeFocused();

    // Tools on and a temperature of its own: two changed. Studio and Keep going are not in Chat (D0230).
    await page.keyboard.press("Enter");
    await expect(dialog).toBeVisible();
    await dialog.getByRole("switch", { name: "Tools", exact: true }).click();
    await expect(dialog.getByRole("switch", { name: /Studio/ })).toHaveCount(0);
    await expect(dialog.locator(".keep-going__toggle")).toHaveCount(0);
    await dialog.locator("#disclosure-chat-temperature > summary").click();
    await dialog.locator("#disclosure-chat-temperature input[type=range]").fill("0.2");
    await expect(dialog.locator("#disclosure-chat-temperature .disclosure__changed")).toHaveText("1 changed");
    await expect(button.locator(".chat-settings__changed")).toHaveText("2 changed");
    await expectInWindow(page, dialog, "Settings popover with a group open");
    // A click outside closes it; the mark stays on the button.
    await page.locator(".message-list").first().click({ position: { x: 4, y: 4 } });
    await expect(dialog).toHaveCount(0);
    await expect(button.locator(".chat-settings__changed")).toHaveText("2 changed");

    // Reset puts the temperature back; the switches go off again (they are remembered across specs).
    await openChatSettings(page);
    await dialog.locator(".disclosure-group:has(#disclosure-chat-temperature)").getByRole("button", { name: "Reset temperature to the launch setting" }).click();
    await expect(button.locator(".chat-settings__changed")).toHaveText("1 changed");
    await expect(dialog.getByRole("switch", { name: "Tools", exact: true })).toHaveAttribute("aria-checked", "true");
    await dialog.getByRole("switch", { name: "Tools", exact: true }).click();
    await expect(button.locator(".chat-settings__changed")).toHaveCount(0);
  });

  test("the model details show what the header used to: Ready, capability chips, launch summary, Unload", async ({ page }) => {
    await mockChat(page, { host: "pc" });
    await openThread(page);
    const details = composer(page).getByRole("button", { name: "Model details" });
    await details.click();
    const dialog = page.getByRole("dialog", { name: "Model details" });
    await expectInWindow(page, dialog, "model details");
    await expect(dialog.locator(".badge.success")).toHaveText("Ready");
    await expect(dialog.locator(".capability-badge")).toHaveText(["Vision", "Tools", "Reasoning"]);
    await expect(dialog.locator(".thread-runtime-summary")).toContainText("Native f16 · 8K context");
    await expect(dialog.getByRole("button", { name: "Unload", exact: true })).toBeVisible();
    await expect(dialog.getByRole("button", { name: "Change model" })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
    await expect(details).toBeFocused();
  });

  test("a thread whose model is not loaded offers Load model beside the name", async ({ page }) => {
    await mockChat(page, { host: "pc", loaded: false });
    await openThread(page);
    await expect(composer(page).locator(".composer-model__dot--ready")).toHaveCount(0);
    await expectInWindow(page, composer(page).locator(".composer-model__load"), "Load model");
  });

  test("with no thread and no model the name reads Select Model and opens the dialog", async ({ page }) => {
    await mockChat(page, { host: "pc", loaded: false, thread: false });
    await goTo(page, "Chat", "Chat");
    const name = composer(page).locator(".composer-model__button");
    await expect(name).toHaveText("Select model");
    await expect(composer(page).locator(".composer-input-wrap textarea")).toHaveAttribute("placeholder", "Load a model first: click Select model below.");
    await name.click();
    await expect(selectModel(page)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(name).toBeFocused();
  });
});

for (const size of [{ width: 1400, height: 920 }, { width: 1100, height: 760 }]) {
  test.describe(`Select Model at ${size.width} x ${size.height}`, () => {
    test.use({ viewport: size });

    test("the list and Load stay in view; launch settings are a closed group with a summary, a changed mark and Reset", async ({ page }) => {
      await mockChat(page, { host: "pc" });
      await openThread(page);
      await composer(page).locator(".composer-model__button").click();
      const dialog = selectModel(page);
      await expectInWindow(page, dialog, "dialog");
      const load = dialog.locator(".modal-footer .primary-button");
      await expectInWindow(page, load, "Load button");
      const launch = dialog.locator("#disclosure-launch-settings");
      await expect(launch).not.toHaveAttribute("open", "");
      await expect(launch.locator(".disclosure__values")).toContainText("context");
      await expect(launch.locator(".disclosure__changed")).toHaveCount(0);
      await expect(dialog.locator(".runtime-controls, .perf-preview").first()).toBeHidden();

      // The list, opened with Change, and Load are in view together.
      await dialog.getByRole("button", { name: "Change", exact: true }).click();
      await expectInWindow(page, dialog.locator(".model-select-list"), "model list");
      await expectInWindow(page, load, "Load button with the list open");
      await dialog.locator(".model-select-item").nth(1).click();

      // Open the group: Load is still in view (the body scrolls, the footer does not).
      await launch.locator("summary").click();
      await expect(launch).toHaveAttribute("open", "");
      await expectInWindow(page, load, "Load button with Launch settings open");
      await expectInWindow(page, dialog, "dialog with Launch settings open");

      // A changed value (the first slider: the KV cache type) shows in the summary and the mark; Reset puts it back.
      const before = await launch.locator(".disclosure__values").innerText();
      const firstSlider = launch.locator("input[type=range]").first();
      const original = await firstSlider.inputValue();
      await firstSlider.focus();
      await page.keyboard.press("ArrowRight");
      await expect(launch.locator(".disclosure__values")).not.toHaveText(before);
      const group = dialog.locator(".disclosure-group:has(#disclosure-launch-settings)");
      await expect(launch.locator(".disclosure__changed")).toHaveText("1 changed");
      await group.getByRole("button", { name: "Reset launch settings to the app's defaults" }).click();
      await expect(launch.locator(".disclosure__changed")).toHaveCount(0);
      await expect(firstSlider).toHaveValue(original);
      await expect(launch.locator(".disclosure__values")).toHaveText(before);

      // Tab reaches the group's summary and stays in the dialog; Escape closes and focus returns to the name.
      await launch.locator("summary").click();
      await launch.locator("summary").focus();
      await page.keyboard.press("Tab");
      expect(await page.evaluate(() => Boolean(document.activeElement?.closest("[role=dialog]")))).toBe(true);
      expect(await page.evaluate(() => document.activeElement?.tagName === "SUMMARY")).toBe(false);
      await page.keyboard.press("Escape");
      await expect(dialog).toBeHidden();
      await expect(composer(page).locator(".composer-model__button")).toBeFocused();
    });

    test("Server's Load Model and the Compare picker use the same dialog", async ({ page }) => {
      await showExperimentalTabs(page);
      await mockChat(page, { host: "pc" });
      await goTo(page, "Chat", "Compare");
      await page.getByRole("button", { name: "Select", exact: true }).first().click();
      const compare = page.getByRole("dialog", { name: /^Select (Model [AB]|model)/ });
      await expectInWindow(page, compare.locator(".modal-footer .primary-button"), "Compare: confirm button");
      await expect(compare.locator("#disclosure-launch-settings")).not.toHaveAttribute("open", "");
      await page.keyboard.press("Escape");

      await (await primaryNav(page)).locator(".nav-button", { hasText: /^Server/ }).click();
      await page.getByRole("button", { name: /^Load model$/i }).first().click();
      const server = selectModel(page);
      await expectInWindow(page, server.locator(".modal-footer .primary-button"), "Server: Load button");
      await expect(server.locator("#disclosure-launch-settings")).not.toHaveAttribute("open", "");
      await page.keyboard.press("Escape");
    });
  });
}

test.describe("1100 x 760 and 375 x 812", () => {
  for (const size of [{ width: 1100, height: 760 }, { width: 375, height: 812 }]) {
    test(`the popovers open inside a ${size.width} px window and nothing scrolls sideways`, async ({ page }) => {
      await page.setViewportSize(size);
      await mockChat(page, { host: "pc" });
      await goTo(page, "Chat", "Chat");
      await pickThread(page);
      await expect(composer(page).locator(".composer-input-wrap textarea")).toBeVisible();
      // At 375 px the page itself scrolls; bring the composer row up.
      await composer(page).getByRole("button", { name: "Send", exact: true }).scrollIntoViewIfNeeded();
      await expectInWindow(page, composer(page).locator(".chat-settings__button"), "Settings");
      await expectInWindow(page, composer(page).getByRole("button", { name: "Send", exact: true }), "Send");

      await openChatSettings(page);
      await expectInWindow(page, settingsDialog(page), "Settings popover");
      await settingsDialog(page).locator("#disclosure-chat-samplers > summary").click();
      await expectInWindow(page, settingsDialog(page), "Settings popover with Samplers open");
      // Nothing clips it: the point at its top left corner is the popover itself, not the panel behind.
      expect(await settingsDialog(page).evaluate((el) => {
        const box = el.getBoundingClientRect();
        return el.contains(document.elementFromPoint(box.left + 12, box.top + 4));
      })).toBe(true);
      await page.keyboard.press("Escape");
      await expect(settingsDialog(page)).toHaveCount(0);

      await composer(page).getByRole("button", { name: "Model details" }).click();
      await expectInWindow(page, page.getByRole("dialog", { name: "Model details" }), "model details");
      await page.keyboard.press("Escape");
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(size.width);
      const scrolled = await page.evaluate(() =>
        [document.documentElement, ...document.querySelectorAll<HTMLElement>("main, main *")].filter((el) => el.scrollLeft > 0).length);
      expect(scrolled).toBe(0);
    });
  }
});

test("Mac: the launch settings keep the MLX cache strategies and DFlash", async ({ page }) => {
  await page.setViewportSize({ width: 1400, height: 920 });
  await mockChat(page, { host: "mac" });
  await openThread(page);
  await composer(page).locator(".composer-model__button").click();
  const dialog = selectModel(page);
  await expectInWindow(page, dialog.locator(".modal-footer .primary-button"), "Load button");
  const launch = dialog.locator("#disclosure-launch-settings");
  await expect(launch.locator(".disclosure__values")).toContainText("Native f16");
  await launch.locator("summary").click();
  await expect(launch.locator(".disclosure__changed")).toHaveCount(0);
  await expect(launch).toContainText("TurboQuant");
  await expect(launch).toContainText("DFlash");
  await expectInWindow(page, dialog.locator(".modal-footer .primary-button"), "Load button with Launch settings open");
});
