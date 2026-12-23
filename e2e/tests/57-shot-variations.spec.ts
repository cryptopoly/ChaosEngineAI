import type { Locator, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { openProject, openProjectTab } from "./helpers";
import { STILL_SECONDS, addVariations, loadFilm, mockVariationRuns, sampleFilm } from "./variationsMocks";

// Shot variations (plan progress/plans/shot-variations.md in the project hub): more pictures of a shot, or more clips
// from one of its pictures, shown grouped by picture so one can be picked. No model runs: the estimate and the batch
// are stood in for, and the takes a run would make are imported from the shot's own picture (variationsMocks.ts).
//
// The journey, as the plan lists it:
//   1. Clips: a row's Variations, 4 clips; the time shows; it sends more-clips, count 4, from the picked picture.
//   2. The four clips arrive on the row, under their picture; the film's take is unchanged.
//   3. Use this on clip 3; Discard the others; Undo brings them back.
//   4. The large viewer's footer starts More pictures (Overview's contact sheet).
//   5. Board: the stack mark with the count; select the shot; pick from the side column. The Board's and the
//      Overview's pictures shown large have the take footer, as the Drafts card's and the Shots page's do.
//   6. Pictures: a row's picture opens large with the shot's takes; the Board's More pictures… for many shots shows
//      the total time (the step flow moved both off the Shots page, which is the words now).
//   7. 375 px wide: the Shots rows keep their words in view; the panel is a sheet; nothing is cut off.
//   8. A run started while another runs waits its turn: the panel shows its steps; the run bar cancels it.
// The Variations panel's own names (its dialog "Shot 1 · Variations", "More clips", the 1 / 2 / 4 radios, Start,
// "Use this", "Discard the others", "New", "In the film") are the plan's words (section 2.4 and 2.5).

const viewer = (page: Page) => page.locator(".media-viewer[role='dialog']");
const shell = (page: Page) => page.locator(".project-shell");

/** The Variations panel of shot `n`. */
function panel(page: Page, n: number): Locator {
  return page.getByRole("dialog", { name: new RegExp(`^Shot ${n} · Variations`) });
}

async function sideways(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
}

test.describe("shot variations", () => {
  test("1-2. Clips: 4 more clips of the picked picture start one run; the clips land on the shot's row", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations drafts");
    const runs = await mockVariationRuns(page, film);
    const first = film.shots[0];
    await openProject(page, film.name, "Clips");

    const row = page.locator("[data-shot-row]").first();
    await row.getByRole("combobox", { name: "How many" }).selectOption("4");
    await expect(row.getByText(/^about 6 min$/)).toBeVisible();
    await expect.poll(() => runs.estimates.some((body) => body.what === "more-clips")).toBe(true);
    await row.getByRole("button", { name: "More clips" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "more-clips", count: 4, takeId: first.activeTake, shotIds: [first.id] });

    // The run makes four clips of picture 1 (stood in for by imports), then ends.
    const made = await addVariations(request, film, 0, 4, true);
    runs.finish(made);
    await expect(row.locator(".flow-tile--clip")).toHaveCount(5, { timeout: 15_000 });
    await expect(row.getByRole("button", { name: "Clip 1 · from picture 1, in the film" })).toBeVisible();
    // One picture, five clips from it: the grouping reads the still's hash.
    await expect(row.getByRole("button", { name: /^Pick Clip \d · from picture 1$/ })).toHaveCount(4);
    expect((await loadFilm(request, film.id)).shots[0].activeTake).toBe(first.activeTake);
  });

  test("3. Use this on clip 3, Discard the others, and Undo brings them back", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations pick");
    const made = await addVariations(request, film, 0, 4, true);
    await openProject(page, film.name, "Pictures");
    await page.locator("[data-shot-row]").first().getByRole("button", { name: "All pictures and clips (5)" }).click();
    const dialog = panel(page, 1);
    await dialog.getByRole("group", { name: /Clip 3\b/ }).getByRole("button", { name: "Use this" }).click();
    await expect.poll(async () => (await loadFilm(request, film.id)).shots[0].activeTake).toBe(made[1]);

    await dialog.getByRole("button", { name: "Discard the others" }).click();
    await expect.poll(async () => (await loadFilm(request, film.id)).shots[0].takes.map((take) => take.id)).toEqual([made[1]]);
    await dialog.getByRole("button", { name: "Undo" }).click();
    await expect.poll(async () => (await loadFilm(request, film.id)).shots[0].takes).toHaveLength(5);
    expect((await loadFilm(request, film.id)).shots[0].activeTake).toBe(made[1]);
  });

  test("4. The large viewer's footer asks for more pictures", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations viewer");
    const runs = await mockVariationRuns(page, film);
    await openProject(page, film.name, "Overview");
    await page.getByRole("button", { name: "Open shot 1 large" }).click();
    await expect(viewer(page)).toBeVisible();
    await viewer(page).getByRole("button", { name: /^More pictures/ }).click();
    await page.getByRole("radio", { name: "2", exact: true }).click();
    await page.getByRole("button", { name: "Start", exact: true }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "more-stills", count: 2, shotIds: [film.shots[0].id] });
  });

  test("5. Board: a shot with variations shows a stack with the count; the toolbar offers Variations and more for several", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations board");
    await addVariations(request, film, 0, 2, false);
    await openProject(page, film.name, "Board");
    const cards = page.locator(".board-card");
    await expect(cards).toHaveCount(4);
    const first = page.locator(`[data-card-id="${film.shots[0].id}"]`);
    await expect(first).toHaveAttribute("aria-label", "Shot 1 · Dawn on the cliff · 3 takes");
    await expect(first.locator(".board-card__takes")).toHaveText("3");
    // One take: no stack.
    await expect(page.locator(".board-card__takes")).toHaveCount(1);

    const toolbar = page.getByRole("toolbar", { name: "Board tools" });
    await first.click();
    await expect(toolbar.getByRole("button", { name: "Variations", exact: true })).toBeVisible();
    // The side column with the shot's takes is beside the board here: no line points to them.
    await expect(toolbar.getByText("Variations shows this shot's takes.")).toBeHidden();
    await expect(toolbar.getByRole("button", { name: "More pictures…" })).toHaveCount(0);
    await page.locator(`[data-card-id="${film.shots[1].id}"]`).click({ modifiers: ["Shift"] });
    await expect(page.locator(".board-card[aria-pressed='true']")).toHaveCount(2);
    await expect(toolbar.getByRole("button", { name: "Variations", exact: true })).toHaveCount(0);
    await expect(toolbar.getByRole("button", { name: "More pictures…" })).toBeEnabled();
    await expect(toolbar.getByRole("button", { name: "More clips…" })).toBeEnabled();

    // Overview's contact sheet says it too.
    await openProjectTab(page, "Overview");
    await expect(page.locator(".contact-sheet__takes")).toHaveText(["3 takes"]);
  });

  test("5. Board: the selected shot's variations are in the side column, and one is picked there", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations board pick");
    const made = await addVariations(request, film, 0, 2, true);
    await openProject(page, film.name, "Board");
    await page.locator(`[data-card-id="${film.shots[0].id}"]`).click();
    const side = page.locator(".board-side");
    await expect(side.getByRole("button", { name: "Use this" }).first()).toBeVisible();
    await side.getByRole("group", { name: /Clip 3\b/ }).getByRole("button", { name: "Use this" }).click();
    await expect.poll(async () => (await loadFilm(request, film.id)).shots[0].activeTake).toBe(made[1]);
    // The toolbar's Variations opens the whole panel.
    await page.getByRole("toolbar", { name: "Board tools" }).getByRole("button", { name: "Variations", exact: true }).click();
    await expect(panel(page, 1)).toBeVisible();
  });

  test("5. Board: a shot's picture shown large has the take footer; More pictures opens its panel ready, and focus comes back", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations board large");
    const runs = await mockVariationRuns(page, film);
    await openProject(page, film.name, "Board");
    const card = page.locator(`[data-card-id="${film.shots[1].id}"]`);
    await card.dblclick();
    await expect(viewer(page)).toBeVisible();
    const footer = viewer(page).getByRole("group", { name: "This take" });
    await expect(footer).toContainText("In the film");
    await footer.getByRole("button", { name: "More pictures" }).click();
    await expect(viewer(page)).toHaveCount(0);
    const dialog = panel(page, 2);
    await expect(dialog).toBeVisible();
    await dialog.getByRole("radio", { name: "2", exact: true }).click();
    await dialog.getByRole("button", { name: "Start" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "more-stills", count: 2, shotIds: [film.shots[1].id] });
    await expect(dialog.getByText(/^Started\./)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
    await expect(card).toBeFocused();
  });

  test("5. Overview: a shot's picture shown large has the take footer; More clips opens its panel ready, and focus comes back", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations overview large");
    const runs = await mockVariationRuns(page, film);
    await openProject(page, film.name, "Overview");
    const open = page.getByRole("button", { name: "Open shot 2 large" });
    await open.click();
    const footer = viewer(page).getByRole("group", { name: "This take" });
    await expect(footer).toContainText("In the film");
    await footer.getByRole("button", { name: "More clips from this picture" }).click();
    await expect(viewer(page)).toHaveCount(0);
    const dialog = panel(page, 2);
    await expect(dialog).toBeVisible();
    await dialog.getByRole("button", { name: "Start" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "more-clips", count: 2, takeId: film.shots[1].activeTake, shotIds: [film.shots[1].id] });
    await expect(dialog.getByText(/^Started\./)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
    await expect(open).toBeFocused();
  });

  test("6. Pictures: a row's picture opens large and steps through the shot's takes; All pictures and clips opens its Variations", async ({ page, request }) => {
    // The step flow moved pictures and takes from the Shots page (now words only) to the Pictures step.
    const film = await sampleFilm(request, "Variations shots");
    await addVariations(request, film, 0, 2, false);
    await openProject(page, film.name, "Pictures");
    const rows = page.locator("[data-shot-row]");
    await expect(rows).toHaveCount(4);
    await expect(rows.nth(0).getByRole("button", { name: "All pictures and clips (3)" })).toBeVisible();
    await expect(rows.nth(1).getByRole("button", { name: /^All \d+ takes$/ })).toHaveCount(0);
    // The three takes share one picture, so the row shows Picture 1 once; large, it opens on a take of that picture
    // with no clip (Pictures shows pictures), and the viewer steps through the shot's three takes.
    const open = rows.nth(0).getByRole("button", { name: "Open Picture 1 large" });
    await open.click();
    await expect(viewer(page)).toHaveAttribute("aria-label", "Shot 1 · Picture 1");
    await expect(viewer(page)).toContainText(/\d of 3/);
    await page.keyboard.press("Escape");
    await expect(viewer(page)).toHaveCount(0);
    await expect(open).toBeFocused();
    await rows.nth(0).getByRole("button", { name: "All pictures and clips (3)" }).click();
    await expect(panel(page, 1)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(panel(page, 1)).toHaveCount(0);
  });

  test("6. Board: More pictures… for the selected shots shows the total time and starts one run", async ({ page, request }) => {
    // "Variations for every shot…" left with the old Plan page; the Board's selection asks for many shots at once.
    const film = await sampleFilm(request, "Variations every shot");
    const runs = await mockVariationRuns(page, film);
    await openProject(page, film.name, "Board");
    for (const [i, shot] of film.shots.entries()) {
      await page.locator(`[data-card-id="${shot.id}"]`).click(i === 0 ? undefined : { modifiers: ["Shift"] });
    }
    await expect(page.locator(".board-card[aria-pressed='true']")).toHaveCount(4);
    await page.getByRole("toolbar", { name: "Board tools" }).getByRole("button", { name: "More pictures…" }).click();
    const dialog = page.getByRole("dialog", { name: "Variations for 4 shots" });
    await expect(dialog).toBeVisible();
    await dialog.getByRole("radio", { name: "4" }).click();
    // Four shots, four pictures each, at the stand-in's time per picture.
    await expect(dialog.getByText(new RegExp(`About ${Math.round((4 * 4 * STILL_SECONDS) / 60)} min`))).toBeVisible();
    await dialog.getByRole("button", { name: "Start" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "more-stills", count: 4 });
  });

  test("8. A run started while another runs waits its turn: its steps show on the row, and the bar cancels it", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations waiting");
    const runs = await mockVariationRuns(page, film);
    await openProject(page, film.name, "Pictures");

    // Shot 2: more pictures, which run now.
    await page.locator("[data-shot-row]").nth(1).getByRole("button", { name: "More pictures" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);

    // Shot 1: two more clips, which wait for that run to end.
    await openProjectTab(page, "Clips");
    const row = page.locator("[data-shot-row]").first();
    await row.getByRole("button", { name: "More clips" }).click();
    await expect.poll(() => runs.starts.length).toBe(2);
    await expect(row.getByRole("group", { name: "Clip 1 of 2" })).toContainText("Waiting");
    await expect(row.getByRole("group", { name: "Clip 2 of 2" })).toContainText("Waiting");

    const bar = page.locator(".batch-bar");
    await expect(bar).toContainText("1 more run waiting");
    await bar.getByRole("button", { name: "Cancel the waiting run" }).click();
    await expect.poll(() => runs.cancels).toEqual(["b-waiting-1"]);
    // The run being made goes on: on Clips it is one line that opens Pictures, where its bar is (design review M2).
    await expect(bar).toHaveCount(0);
    const link = page.locator(".flow-run-link");
    await expect(link).toContainText("Making variations");
    await link.getByRole("button", { name: "Go to Pictures" }).click();
    await expect(bar.getByRole("button", { name: "Stop the rest" })).toBeVisible();
    await openProjectTab(page, "Clips");
    await expect(row.getByRole("group", { name: /^Clip \d of 2$/ })).toHaveCount(0);
  });

  test("8. A run started before the first start is answered shows as waiting too (FE-19)", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations answered late");
    const runs = await mockVariationRuns(page, film, 2_000);
    await openProject(page, film.name, "Pictures");
    await page.locator("[data-shot-row]").nth(1).getByRole("button", { name: "More pictures" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    await openProjectTab(page, "Clips");
    const row = page.locator("[data-shot-row]").first();
    await row.getByRole("button", { name: "More clips" }).click();
    await expect.poll(() => runs.starts.length).toBe(2);
    // The bar follows the first run once both are answered; the second one's steps are still on the row then.
    await expect(page.locator(".batch-bar")).toContainText("1 more run waiting");
    await expect(row.getByRole("group", { name: "Clip 1 of 2" })).toContainText("Waiting");
  });

  test.describe("at 375 px wide", () => {
    test.use({ viewport: { width: 375, height: 812 } });

    test("7. Shots rows keep their words in view; a phone leaves the picture out; nothing scrolls sideways", async ({ page, request }) => {
      // The Shots step is the words; its small picture is dropped on a phone (review m20), the pictures are on Pictures.
      const film = await sampleFilm(request, "Variations phone");
      await addVariations(request, film, 0, 1, false);
      await openProject(page, film.name, "Shots");
      const row = page.locator("li.flow-shot").first();
      const title = row.getByRole("textbox", { name: "Title of shot 1" });
      await title.scrollIntoViewIfNeeded();
      const box = await title.boundingBox();
      expect(box).toBeTruthy();
      expect(box!.x).toBeGreaterThanOrEqual(0);
      expect(box!.x + box!.width).toBeLessThanOrEqual(375);
      await expect(row.locator(".flow-shot__thumb")).toBeHidden();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
    });

    test("7. Board: selecting a shot says Variations shows its takes, and Variations opens them as a sheet", async ({ page, request }) => {
      const film = await sampleFilm(request, "Variations phone board");
      await addVariations(request, film, 0, 2, true);
      await openProject(page, film.name, "Board");
      await page.locator(`[data-card-id="${film.shots[0].id}"]`).click();
      const toolbar = page.getByRole("toolbar", { name: "Board tools" });
      await expect(toolbar.getByText("Variations shows this shot's takes.")).toBeInViewport();
      const button = toolbar.getByRole("button", { name: "Variations", exact: true });
      await expect(button).toBeInViewport();
      await button.click();
      const dialog = panel(page, 1);
      await expect(dialog).toBeVisible();
      await expect(dialog.getByRole("button", { name: "Use this" }).first()).toBeInViewport();
      const box = await dialog.boundingBox();
      expect(box!.x).toBeGreaterThanOrEqual(0);
      expect(box!.x + box!.width).toBeLessThanOrEqual(375);
      expect(Math.round(box!.y + box!.height)).toBeGreaterThanOrEqual(812 - 2);
      expect(await sideways(page)).toBeLessThanOrEqual(0);
    });

    test("7. The Variations panel is a sheet from the bottom; nothing is cut off", async ({ page, request }) => {
      const film = await sampleFilm(request, "Variations sheet");
      await addVariations(request, film, 0, 2, true);
      await openProject(page, film.name, "Pictures");
      await page.locator("[data-shot-row]").first().getByRole("button", { name: "All pictures and clips (3)" }).click();
      const dialog = panel(page, 1);
      await expect(dialog).toBeVisible();
      const box = await dialog.boundingBox();
      expect(box!.x).toBeGreaterThanOrEqual(0);
      expect(box!.x + box!.width).toBeLessThanOrEqual(375);
      expect(Math.round(box!.y + box!.height)).toBeGreaterThanOrEqual(812 - 2);
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await expect(dialog.getByRole("button", { name: "Close" })).toBeInViewport();
    });
  });
});
