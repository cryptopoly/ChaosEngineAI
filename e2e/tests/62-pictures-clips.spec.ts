import type { Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { openProject, openProjectTab } from "./helpers";
import { loadFilm, mockVariationRuns, op, sampleFilm } from "./variationsMocks";

// The Pictures and Clips steps (Studio flow WP5): one row per shot. Pictures: make a shot's picture, make more
// (Variations), pick one; the references the picture uses beside it; every picture with the film's one picture model
// at full size. Clips: a clip from the picked picture, Variations, a pick; Draft or Full size per shot and for every
// shot; shots that do not fit memory are named, with "Shorten to N s". No model runs: the estimate and the batch are
// stood in for (variationsMocks.ts), and a second picture is imported from another shot's file.

const row = (page: Page, n: number) => page.locator("[data-shot-row]").nth(n - 1);

async function sideways(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
}

test.describe("Pictures and Clips steps", () => {
  test("Pictures: a row per shot, the picture in the film marked, references shown; Variations asks for full-size pictures", async ({ page, request }) => {
    const film = await sampleFilm(request, "Flow pictures");
    const runs = await mockVariationRuns(page, film);
    await openProject(page, film.name, "Pictures");

    await expect(page.locator("[data-shot-row]")).toHaveCount(film.shots.length);
    await expect(page.getByText(`${film.shots.length} of ${film.shots.length} shots have a picked picture.`)).toBeVisible();
    // The progress line above says it; no second "Every shot has a picture" (STUDIO-9).
    await expect(page.getByText("Every shot has a picture", { exact: true })).toHaveCount(0);
    const first = row(page, 1);
    await expect(first.getByRole("button", { name: "Picture 1, in the film" })).toHaveAttribute("aria-pressed", "true");
    await expect(first.getByText("References", { exact: true })).toBeVisible();
    await expect(page.getByText(/Every picture is made with the film's picture model/)).toBeVisible();

    await first.getByRole("combobox", { name: "How many" }).selectOption("2");
    await expect(first.getByText(/^about .+/).last()).toBeVisible();
    await expect.poll(() => runs.estimates.some((body) => body.what === "more-stills" && body.draft === false)).toBe(true);
    await first.getByRole("button", { name: "More pictures" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    expect(runs.starts[0]).toMatchObject({ what: "more-stills", count: 2, draft: false, shotIds: [film.shots[0].id] });
  });

  test("Pictures: picking another picture leaves the clip behind; Clips then offers a clip from the new pick", async ({ page, request }) => {
    const film = await sampleFilm(request, "Flow pick");
    // A second picture for shot 1: shot 2's still, imported with no clip (it becomes the take in use, so pick back).
    let latest = await op(request, film, "import_take", { shotId: film.shots[0].id, still: film.shots[1].takes[0].still });
    latest = await op(request, latest, "pick_take", { shotId: film.shots[0].id, takeId: film.shots[0].activeTake });
    latest = await op(request, latest, "set_clip_size", { size: "draft", shotIds: [film.shots[0].id] });
    const runs = await mockVariationRuns(page, latest);
    await openProject(page, film.name, "Pictures");

    const first = row(page, 1);
    await first.getByRole("button", { name: "Pick Picture 2" }).click();
    await expect(first.getByRole("button", { name: "Picture 2, in the film" })).toHaveAttribute("aria-pressed", "true");
    await expect(first.getByText(/The clip in the film was made from another picture/)).toBeVisible();
    const imported = (await loadFilm(request, film.id)).shots[0];
    expect(imported.activeTake).not.toBe(film.shots[0].activeTake);

    await first.getByRole("button", { name: "Go to Clips" }).click();
    await expect(page.getByText(`${film.shots.length - 1} of ${film.shots.length} shots have a clip in the film.`)).toBeVisible();
    await expect(row(page, 1).getByText("Starts from picture 2.")).toBeVisible();
    await page.getByRole("button", { name: "Make a clip for the 1 shot without one" }).click();
    await expect.poll(() => runs.starts.length).toBe(1);
    // Shot 1 is set to Draft: its clip is made at the clip model's quick size.
    expect(runs.starts[0]).toMatchObject({ what: "clip", shotIds: [film.shots[0].id], draft: true });
  });

  test("Clips: Draft or Full size for every shot, then one shot back to Draft; the sizes are named", async ({ page, request }) => {
    const film = await sampleFilm(request, "Flow sizes");
    await mockVariationRuns(page, film);
    await openProject(page, film.name, "Clips");
    const every = page.getByRole("radiogroup", { name: "New clips, every shot" });
    await expect(page.getByText(/^Draft, \d+ × \d+: quick, to check the motion\. Full size, \d+ × \d+: for the film\./)).toBeVisible();

    await every.getByRole("radio", { name: "Full size" }).click();
    await expect(every.getByRole("radio", { name: "Full size" })).toHaveAttribute("aria-checked", "true");
    await expect.poll(async () => (await loadFilm(request, film.id)).shots.map((s) => (s as unknown as { clipSize?: string }).clipSize)).toEqual(
      film.shots.map(() => "full"),
    );
    await row(page, 2).getByRole("radiogroup", { name: "New clips of shot 2" }).getByRole("radio", { name: "Draft" }).click();
    await expect(every.getByRole("radio", { name: "Full size" })).toHaveAttribute("aria-checked", "false");
    await expect(every.getByRole("radio", { name: "Draft" })).toHaveAttribute("aria-checked", "false");
    await expect.poll(async () => (await loadFilm(request, film.id)).shots.map((s) => (s as unknown as { clipSize?: string }).clipSize)).toEqual(
      film.shots.map((_, i) => (i === 1 ? "draft" : "full")),
    );
    // Each clip says its size; a clip tile picks, and its corner opens it large.
    await expect(row(page, 1).locator(".flow-tile--clip .badge").filter({ hasText: /^(Draft|Full size)$/ })).toHaveCount(1);
    await row(page, 1).getByRole("button", { name: /^Open Clip 1 · from picture 1 large$/ }).click();
    await expect(page.locator(".media-viewer[role='dialog']")).toBeVisible();
  });

  test("Clips: shots that do not fit memory at full size are named, and Shorten to N s shortens them in one edit", async ({ page, request }) => {
    const film = await sampleFilm(request, "Flow too long");
    await mockVariationRuns(page, film);
    await op(request, film, "set_clip_size", { size: "full", shotIds: null });
    const ids = [film.shots[0].id, film.shots[2].id];
    await page.route(`**/api/storyboard/projects/${film.id}/estimate`, async (route: Route) => {
      const body = (route.request().postDataJSON() ?? {}) as Record<string, unknown>;
      if (body.draft !== false) return route.fallback();
      await route.fulfill({
        json: {
          what: body.what, shots: 4, stills: 0, clips: 4, seconds: 400, stillSeconds: 0, clipSeconds: 400, peakGb: 70, totalGb: 64, diskMb: 40,
          basis: "estimated", missing: [], imageModel: "Img", videoModel: "Vid", room: "tight",
          tooLong: { shots: 2, shotIds: ids, longest: 3, width: 1280, height: 720 },
        },
      });
    });
    await openProject(page, film.name, "Clips");
    const note = page.getByRole("note").filter({ hasText: "do not fit this computer's memory" });
    await expect(note).toContainText("Shots 1, 3 do not fit this computer's memory at 1280 × 720. The longest clip that fits is 3 s.");
    await note.getByRole("button", { name: "Shorten to 3 s" }).click();
    await expect.poll(async () => (await loadFilm(request, film.id)).shots.map((s) => (s as unknown as { seconds: number }).seconds)).toEqual(
      film.shots.map((s, i) => (i === 0 || i === 2 ? 3 : (s as unknown as { seconds: number }).seconds)),
    );
  });

  test("Clips: the card's Make is the step's one Make and honours each shot's size; a shot with no picture is sent to Pictures (design review M4)", async ({ page, request }) => {
    const film = await sampleFilm(request, "Flow step sizes");
    // Shots 1 and 2 get a picture with no clip (an imported still becomes the take in use); a fifth shot has nothing.
    let latest = await op(request, film, "import_take", { shotId: film.shots[0].id, still: film.shots[2].takes[0].still });
    latest = await op(request, latest, "import_take", { shotId: film.shots[1].id, still: film.shots[2].takes[0].still });
    latest = await op(request, latest, "add_shot", { stillPrompt: "a gull over the harbour", motionPrompt: "it glides" });
    const fifth = latest.shots.at(-1)!.id;
    latest = await op(request, latest, "set_clip_size", { size: "draft", shotIds: [film.shots[0].id, fifth] });
    latest = await op(request, latest, "set_clip_size", { size: "full", shotIds: [film.shots[1].id] });
    const runs = await mockVariationRuns(page, latest);
    await openProject(page, film.name, "Clips");

    // The step line has no second Make on Clips.
    await expect(page.locator(".stage-rail__panel").getByRole("button", { name: "Make the clips" })).toHaveCount(0);
    await expect(page.getByText("1 shot has no picked picture yet.")).toBeVisible();
    await expect(page.locator(".flow-make__actions").getByRole("button", { name: "Go to Pictures" })).toBeVisible();
    const make = page.getByRole("button", { name: "Make a clip for the 2 shots without one" });
    await expect(make).toHaveClass(/primary-button/);
    await make.click();
    await expect.poll(() => runs.starts.length).toBe(2);
    expect(runs.starts[0]).toMatchObject({ what: "clip", shotIds: [film.shots[0].id], draft: true });
    expect(runs.starts[1]).toMatchObject({ what: "clip", shotIds: [film.shots[1].id] });
    expect(runs.starts[1].draft ?? false).toBe(false);
  });

  test.describe("at 375 px wide", () => {
    test.use({ viewport: { width: 375, height: 812 } });

    test("Pictures and Clips rows stack; nothing scrolls sideways", async ({ page, request }) => {
      const film = await sampleFilm(request, "Flow phone");
      await mockVariationRuns(page, film);
      await openProject(page, film.name, "Pictures");
      await expect(row(page, 1)).toBeVisible();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await openProjectTab(page, "Clips");
      await expect(row(page, 1).getByRole("radiogroup", { name: "New clips of shot 1" })).toBeVisible();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
    });
  });

  test("Pictures: Edit the words opens the shot on Shots with its words focused; More settings uses the step words and has no Make (review M6)", async ({ page, request }) => {
    const film = await sampleFilm(request, "Flow words");
    await mockVariationRuns(page, film);
    await openProject(page, film.name, "Pictures");
    await row(page, 2).getByRole("button", { name: "Edit the words" }).click();
    await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Shots\b/ })).toHaveAttribute("aria-selected", "true");
    await expect(page.locator(".flow-shot").nth(1).locator("textarea:not([disabled])").first()).toBeFocused();

    await openProjectTab(page, "Pictures");
    await row(page, 1).getByRole("button", { name: "More settings" }).click();
    const editor = page.locator(".shot-editor");
    const title = film.shots[0].title?.trim();
    await expect(editor.getByRole("heading", { level: 3 }).first()).toHaveText(title ? `Shot 1: ${title}` : "Shot 1");
    await expect(editor.getByLabel("What we see")).toBeVisible();
    await expect(editor.getByLabel("What moves")).toBeVisible();
    await expect(editor).not.toContainText("Still prompt");
    await expect(editor.getByRole("button", { name: "Make this shot" })).toHaveCount(0);
  });

  test("All takes: the 'no clip yet' callout is one line high and the foot stays inside the dialog (review m15)", async ({ page, request }) => {
    const film = await sampleFilm(request, "Flow takes dialog");
    await op(request, film, "import_take", { shotId: film.shots[0].id, still: film.shots[1].takes[0].still });
    await mockVariationRuns(page, film);
    await openProject(page, film.name, "Pictures");
    await row(page, 1).getByRole("button", { name: "All pictures and clips (2)" }).click();
    const dialog = page.locator(".modal-content.variations");
    const callout = dialog.locator(".variations__still-only");
    await expect(callout).toBeVisible();
    expect((await callout.boundingBox())!.height).toBeLessThan(120);
    const foot = dialog.locator(".variations__foot");
    await foot.scrollIntoViewIfNeeded();
    const box = (await dialog.boundingBox())!;
    const footBox = (await foot.boundingBox())!;
    expect(footBox.y + footBox.height).toBeLessThanOrEqual(box.y + box.height);
  });
});
