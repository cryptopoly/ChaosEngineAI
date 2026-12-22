import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { mockMusic } from "./audioUpscaleMocks";
import { goTo, openTab } from "./helpers";

// M24: with the music catalogue or the runtime not answering, Music Studio said "Loading the music models…" for good
// and Music Models said "No music models in the catalog yet.". Both now say loading, then that it failed, with a way
// to try again. The answers are mocked; nothing is installed or run.

const FAILED = "The music models could not be loaded.";

/** Lets the test decide how one of the lists answers: not yet, with an error, or as `mockMusic` has it. */
async function hold(page: Page, path: string) {
  const world: { answer: "wait" | "fail" | "ok"; asked: number; release: () => void } = { answer: "wait", asked: 0, release: () => undefined };
  let open: Array<() => void> = [];
  world.release = () => { for (const go of open) go(); open = []; };
  await page.route(`**${path}`, async (route: Route) => {
    world.asked += 1;
    if (world.answer === "wait") await new Promise<void>((resolve) => open.push(resolve));
    if (world.answer === "ok") return route.fallback();
    return route.fulfill({ status: 500, json: { detail: "The catalogue is busy." } });
  });
  return world;
}

test("Music Models: loading, then failed with Try again, then the list", async ({ page }) => {
  await mockMusic(page);
  const catalog = await hold(page, "/api/music/catalog");
  await goTo(page, "Music and Audio", "Models");
  const list = page.locator(".music-models-page");
  await expect(list).toContainText("Loading the music models…");
  await expect(list).not.toContainText("No music models in the catalog yet.");

  catalog.answer = "fail";
  catalog.release();
  await expect(list.getByRole("alert").filter({ hasText: FAILED })).toBeVisible();
  // It is asked again only on a press: nothing keeps asking in the background.
  const asked = catalog.asked;
  await page.waitForTimeout(2500);
  expect(catalog.asked).toBe(asked);

  // A second failure leaves the keyboard where it was: on the button that was pressed.
  const again = list.getByRole("button", { name: "Try again" });
  catalog.answer = "wait";
  await again.focus();
  await page.keyboard.press("Enter");
  await expect(list).toContainText("Loading the music models…");
  await expect(again).toBeFocused();
  await page.keyboard.press("Enter"); // one try at a time
  catalog.answer = "fail";
  catalog.release();
  await expect(list.getByRole("alert").filter({ hasText: FAILED })).toBeVisible();
  await expect(again).toBeFocused();
  expect(catalog.asked).toBe(asked + 1);

  catalog.answer = "wait";
  await again.click();
  await expect(list).toContainText("Loading the music models…");
  await expect(list).not.toContainText(FAILED);
  catalog.answer = "ok";
  catalog.release();
  await expect(list).toContainText("ACE-Step 1.5 turbo");
  await expect(list).not.toContainText(FAILED);
});

for (const path of ["/api/music/catalog", "/api/music/runtime"]) {
  test(`Music Studio: ${path} fails, is said, and Try again brings the form`, async ({ page }) => {
    await mockMusic(page);
    const answer = await hold(page, path);
    await goTo(page, "Music and Audio", "Studio");
    const studio = page.locator(".music-studio");
    await expect(studio).toContainText("Loading the music models…");
    answer.answer = "fail";
    answer.release();
    await expect(studio.getByRole("alert").filter({ hasText: FAILED })).toBeVisible();
    await expect(studio).not.toContainText("Loading the music models…");
    answer.answer = "ok";
    await studio.getByRole("button", { name: "Try again" }).click();
    await expect(page.getByLabel("Describe the music")).toBeVisible();
  });
}

test("Music Studio: opened after the lists failed at the start, it reads them again by itself", async ({ page }) => {
  await mockMusic(page);
  const catalog = await hold(page, "/api/music/catalog");
  catalog.answer = "fail";
  await goTo(page, "Images", "Studio");
  await expect.poll(() => catalog.asked).toBeGreaterThan(0);
  catalog.answer = "ok";
  await openTab(page, "Music and Audio", "Studio");
  await expect(page.getByLabel("Describe the music")).toBeVisible();
});
