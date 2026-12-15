import type { Locator, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { openProject, openProjectTab } from "./helpers";
import { STILL_SECONDS, addVariations, loadFilm, mockVariationRuns, sampleFilm } from "./variationsMocks";

// Shot variations (plan progress/plans/shot-variations.md in the project hub): more pictures of a shot, or more clips
// from one of its pictures, shown grouped by picture so one can be picked. No model runs: the estimate and the batch
// are stood in for, and the takes a run would make are imported from the shot's own picture (variationsMocks.ts).
//
// The journey, as the plan lists it:
//   1. Drafts: a card's Variations opens the panel; 4 clips; the time shows; Start sends more-clips, count 4, the take.
//   2. The four takes arrive grouped under their picture, marked New; the film's take is unchanged.
//   3. Use this on clip 3; Discard the others; Undo brings them back.
//   4. The large viewer's footer starts More pictures.
//   5. Board: the stack mark with the count; select the shot; pick from the side column. The Board's and the
//      Overview's pictures shown large have the take footer, as the Drafts card's and the Shots page's do.
//   6. Shots page: every row shows its picture; Variations for every shot… shows the total time.
//   7. 375 px wide: the Shots rows put the picture above; the panel is a sheet; nothing is cut off.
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
  test("1-2. Drafts: 4 more clips of a picture start one run; the clips land under their picture, marked New", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations drafts");
    const runs = await mockVariationRuns(page, film);
    const first = film.shots[0];
    await openProject(page, film.name, "Storyboard");

    const card = page.locator("article.shot-card").first();
    await card.getByRole("button", { name: /^Variations/ }).click();
    const dialog = panel(page, 1);
    await expect(dialog).toBeVisible();
    await dialog.getByRole("button", { name: /^More clips/ }).first().click();
    await dialog.getByRole("radio", { name: "4", exact: true }).click();
    await expect(dialog.getByText(/About .+ for 4\./)).toBeVisible();
    await expect(dialog.getByText("Each variation adds the same time again.")).toBeVisible();
    await expect.poll(() => runs.estimates.some((body) => body.what === "more-clips" && body.count === 4)).toBe(true);
    await dialog.getByRole("button", { name: "Start" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "more-clips", count: 4, takeId: first.activeTake, shotIds: [first.id] });

    // The run makes four clips of picture 1 (stood in for by imports), then ends.
    const made = await addVariations(request, film, 0, 4, true);
    runs.finish(made);
    await expect(dialog.getByText("New", { exact: true })).toHaveCount(4, { timeout: 15_000 });
    await expect(dialog.getByText("In the film", { exact: true }).first()).toBeVisible();
    // One picture, five clips under it: the grouping reads the still's hash.
    await expect(dialog.getByRole("button", { name: /^More clips/ })).toHaveCount(1);
    expect((await loadFilm(request, film.id)).shots[0].activeTake).toBe(first.activeTake);
  });

  test("3. Use this on clip 3, Discard the others, and Undo brings them back", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations pick");
    const made = await addVariations(request, film, 0, 4, true);
    await openProject(page, film.name, "Storyboard");
    await page.locator("article.shot-card").first().getByRole("button", { name: /^Variations/ }).click();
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
    await openProject(page, film.name, "Storyboard");
    // The sample's take has a clip, so Play sits on the picture's middle: the corner opens it large.
    await page.locator("article.shot-card").first().getByRole("button", { name: "Open shot 1 large" }).click({ position: { x: 12, y: 12 } });
    await expect(viewer(page)).toBeVisible();
    await viewer(page).getByRole("button", { name: /^More pictures/ }).click();
    await page.getByRole("radio", { name: "2", exact: true }).click();
    await page.getByRole("button", { name: "Start" }).click();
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

  test("6. Shots page: every row shows its picture, which opens large, with the take count", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations shots");
    await addVariations(request, film, 0, 2, false);
    await openProject(page, film.name, "Plan");
    const rows = page.locator("li.plan-shot");
    await expect(rows).toHaveCount(4);
    for (let n = 1; n <= 4; n++) await expect(rows.nth(n - 1).getByRole("button", { name: `Open shot ${n} large` })).toBeVisible();
    await expect(rows.nth(0).locator(".plan-shot__takes")).toContainText("3 takes");
    await expect(rows.nth(1).locator(".plan-shot__takes")).toContainText("1 take");
    // The picture is the take in use (the first, kept by the variations); the viewer steps through the shot's takes
    // and names them as the Variations panel does.
    await rows.nth(0).getByRole("button", { name: "Open shot 1 large" }).click();
    await expect(viewer(page)).toContainText("Shot 1 · Picture 1, clip 1");
    await expect(viewer(page)).toContainText("1 of 3");
    await page.keyboard.press("Escape");
    await expect(viewer(page)).toHaveCount(0);
    await expect(rows.nth(0).getByRole("button", { name: "Open shot 1 large" })).toBeFocused();
    await expect(page.getByRole("button", { name: "Variations for every shot…" })).toBeEnabled();
  });

  test("6. Shots page: a row's Variations opens its panel; Variations for every shot… shows the total time", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations every shot");
    const runs = await mockVariationRuns(page, film);
    await openProject(page, film.name, "Plan");
    await page.locator("li.plan-shot").nth(1).getByRole("button", { name: /^Variations/ }).click();
    await expect(panel(page, 2)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(panel(page, 2)).toHaveCount(0);

    await page.getByRole("button", { name: "Variations for every shot…" }).click();
    const dialog = page.getByRole("dialog", { name: /Variations for every shot/ });
    await expect(dialog).toBeVisible();
    await dialog.getByRole("radio", { name: /Pictures/ }).click();
    await dialog.getByRole("radio", { name: "4" }).click();
    // Four shots, four pictures each, at the stand-in's time per picture.
    await expect(dialog.getByText(new RegExp(`About ${Math.round((4 * 4 * STILL_SECONDS) / 60)} min`))).toBeVisible();
    await dialog.getByRole("button", { name: "Start" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "more-stills", count: 4 });
  });

  test("8. A run started while another runs waits its turn: its steps show in the panel, and the bar cancels it", async ({ page, request }) => {
    const film = await sampleFilm(request, "Variations waiting");
    const runs = await mockVariationRuns(page, film);
    await openProject(page, film.name, "Storyboard");
    const cards = page.locator("article.shot-card");

    // Shot 2: more pictures, which run now.
    await cards.nth(1).getByRole("button", { name: /^Variations/ }).click();
    await panel(page, 2).getByRole("button", { name: "More pictures", exact: true }).click();
    await panel(page, 2).getByRole("button", { name: "Start" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    await expect(panel(page, 2).getByText(/^Started\./)).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(panel(page, 2)).toHaveCount(0);

    // Shot 1: two more clips, which wait for that run to end.
    await cards.nth(0).getByRole("button", { name: /^Variations/ }).click();
    const dialog = panel(page, 1);
    await dialog.getByRole("button", { name: /^More clips/ }).first().click();
    await dialog.getByRole("button", { name: "Start" }).click();
    await expect.poll(() => runs.starts.length).toBe(2);
    await expect(dialog.getByRole("group", { name: "Clip 1 of 2" })).toContainText("Waiting");
    await expect(dialog.getByRole("group", { name: "Clip 2 of 2" })).toContainText("Waiting");
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);

    const bar = page.locator(".batch-bar");
    await expect(bar).toContainText("1 more run waiting");
    await bar.getByRole("button", { name: "Cancel the waiting run" }).click();
    await expect.poll(() => runs.cancels).toEqual(["b-waiting-1"]);
    await expect(bar).not.toContainText("waiting");
    // The run being made goes on.
    await expect(bar.getByRole("button", { name: "Cancel batch" })).toBeVisible();
    await cards.nth(0).getByRole("button", { name: /^Variations/ }).click();
    await expect(panel(page, 1).getByRole("group", { name: /^Clip \d of 2$/ })).toHaveCount(0);
  });

  test.describe("at 375 px wide", () => {
    test.use({ viewport: { width: 375, height: 812 } });

    test("7. Shots rows put the picture above the text; nothing scrolls sideways", async ({ page, request }) => {
      const film = await sampleFilm(request, "Variations phone");
      await addVariations(request, film, 0, 1, false);
      await openProject(page, film.name, "Plan");
      const row = page.locator("li.plan-shot").first();
      const picture = row.getByRole("button", { name: "Open shot 1 large" });
      await picture.scrollIntoViewIfNeeded();
      const pic = await picture.boundingBox();
      const title = await row.getByRole("textbox", { name: "Title of shot 1" }).boundingBox();
      expect(pic && title).toBeTruthy();
      expect(pic!.y + pic!.height).toBeLessThanOrEqual(title!.y);
      expect(pic!.x).toBeGreaterThanOrEqual(0);
      expect(pic!.x + pic!.width).toBeLessThanOrEqual(375);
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
      await openProject(page, film.name, "Storyboard");
      await page.locator("article.shot-card").first().getByRole("button", { name: /^Variations/ }).click();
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
