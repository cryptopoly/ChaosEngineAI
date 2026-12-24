import { test, expect } from "./fixtures";
import type { Page, Route } from "@playwright/test";
import { mockMusic, track } from "./audioUpscaleMocks";
import { goTo, openTab } from "./helpers";

// The Music and Audio Library loses no track: Delete selected takes only what is shown (SND-07), a long list is drawn
// in steps (SND-21), and a finished track that could not be saved is offered again. The list is answered here.

type Item = ReturnType<typeof track> & Record<string, unknown>;

async function mockLibrary(page: Page, items: Item[], unsaved: Item[] = []): Promise<{ deleted: string[] }> {
  const seen = { deleted: [] as string[] };
  await page.route("**/api/music/library", (route: Route) => route.fulfill({ json: { items, unsaved, count: items.length, diskBytes: 1_000_000 } }));
  await page.route("**/api/music/library/delete", (route: Route) => {
    const { ids } = route.request().postDataJSON() as { ids: string[] };
    seen.deleted.push(...ids);
    for (const id of ids) items.splice(items.findIndex((item) => item.id === id), 1);
    return route.fulfill({ json: { deleted: ids } });
  });
  return seen;
}

test("Delete selected leaves a ticked track alone that the search hides", async ({ page }) => {
  await mockMusic(page);
  const seen = await mockLibrary(page, [track(1, "track"), track(2, "track"), track(3, "track", { title: "Rainy window" })]);
  await goTo(page, "Music and Audio", "Library");
  await page.getByRole("checkbox", { name: "Select Harbour lights 1" }).check();
  await page.getByRole("checkbox", { name: "Select Harbour lights 2" }).check();
  await expect(page.getByRole("button", { name: "Delete selected (2)" })).toBeVisible();

  await page.getByPlaceholder("Search titles, prompts, tags").fill("rainy");
  await expect(page.getByRole("button", { name: /^Delete selected/ })).toHaveCount(0);
  await page.getByRole("checkbox", { name: "Select Rainy window" }).check();
  await page.getByRole("button", { name: "Delete selected (1)" }).click();
  await page.getByRole("alertdialog").getByRole("button", { name: "Delete", exact: true }).click();
  await expect(page.getByText("Nothing matches.")).toBeVisible();
  expect(seen.deleted).toEqual(["track-3"]);

  // Shown again, the two are still there and still ticked.
  await page.getByPlaceholder("Search titles, prompts, tags").fill("");
  await expect(page.getByRole("button", { name: "Delete selected (2)" })).toBeVisible();
});

test("a long Library draws its first cards and the rest on scrolling", async ({ page }) => {
  await mockMusic(page);
  await mockLibrary(page, Array.from({ length: 300 }, (_, i) => track(i, "track")));
  await goTo(page, "Music and Audio", "Library");
  const cards = page.locator(".music-library__item");
  await expect(cards.first()).toBeVisible();
  expect(await cards.count()).toBeLessThan(200);
  await expect(async () => {
    await cards.last().scrollIntoViewIfNeeded();
    expect(await cards.count()).toBe(300);
  }).toPass({ timeout: 25_000 });
});

test("a finished track that could not be saved is shown in the Studio and can be saved again", async ({ page }) => {
  await mockMusic(page);
  const made = track(7, "track");
  const items: Item[] = [];
  const unsaved: Item[] = [];
  await mockLibrary(page, items, unsaved);
  await page.route("**/api/music/generate", (route: Route) => {
    unsaved.push({ ...made, saveError: { code: "disk-full", text: "[Errno 28] No space left on device" } });
    return route.fulfill({ json: { items: [], unsaved, seed: made.seed, jobId: "job-1", model: made.model, seconds: 16 } });
  });
  let room = false;
  await page.route("**/api/music/library/unsaved/*/save", (route: Route) => {
    if (!room) return route.fulfill({ status: 507, json: { detail: "The disk is full." } });
    items.push(...unsaved.splice(0));
    return route.fulfill({ json: made });
  });

  await goTo(page, "Music and Audio", "Studio");
  await page.getByRole("button", { name: "Instrumental", exact: true }).click();
  await page.getByPlaceholder(/warm lo-fi hip hop/).fill("warm lo-fi piano");
  await page.getByRole("button", { name: "Make track", exact: true }).click();
  const notice = page.locator(".music-unsaved");
  await expect(notice).toContainText("Harbour lights 7 is finished but could not be saved.");
  await expect(notice).toContainText("The disk is full.");

  // It waits in the Studio also after a reload, with the Library page never opened.
  await page.reload();
  await openTab(page, "Music and Audio", "Studio");
  await expect(notice).toContainText("Harbour lights 7 is finished but could not be saved.");

  // By keyboard: a try that fails leaves the focus on the button, one that works leaves it before the new track.
  const again = notice.getByRole("button", { name: "Save again" });
  const latest = page.getByRole("region", { name: "Latest track" });
  await again.focus();
  await page.keyboard.press("Enter");
  await expect(notice).toContainText("Still not saved.");
  await expect(again).toBeFocused();
  room = true;
  await page.keyboard.press("Enter");
  await expect(notice).toHaveCount(0);
  await expect(latest).toContainText("warm lo-fi piano, vinyl crackle, 85 bpm");
  await expect(page.getByRole("status").filter({ hasText: "Track ready" })).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(latest.locator(":focus")).toHaveCount(1);
});
