import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { openProject, SHOTS_DIR } from "./helpers";
import { deleteSeededProjects, seedProject } from "./seededProjects";

// UX declutter phase 7: Projects (D0178). The project's header is one row: the back link, the navigation row
// (Overview, the Board, the stages of the film from Cast, the Editor; the old tab row merged into the stage rail) with the stage's sentence and
// one button under it (the button ends at the header's right edge), and Project settings, Undo and Redo. The workspace
// header names the project once. The format chips and the rename field moved into the Project settings popover; the
// group on Overview is Film setup. The shot editor keeps the prompts, where the shot starts and its length on
// top; seed, sound level, trims and speed sit in a closed "More" group with a summary, an "N changed" mark and Reset. Export reads: the check, the Export button, the settings, then the brand cards and
// "Captions and extras" as closed groups. Projects are seeded through the backend; nothing is rendered.

deleteSeededProjects();

const SHOTS = process.env.PHASE7_SHOTS ?? path.join(SHOTS_DIR, "projects-declutter");

async function shoot(page: Page, name: string) {
  mkdirSync(SHOTS, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS, `${name}.png`), animations: "disabled" });
}

const header = (page: Page) => page.locator(".project-shell__header");
const row = (page: Page) => page.getByRole("tablist", { name: "Project" });

test.describe("1400 x 920", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("one navigation row, the project named once, and the stage's button in view", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Declutter Harbour", shots: 3, takes: 1 });
    await openProject(page, project.name, "Overview");
    // One tab list in the header: the steps from Overview, then the Board and the Editor last; no second row of tabs.
    await expect(page.locator(".project-shell [role=tablist]")).toHaveCount(1);
    const items = row(page).getByRole("tab");
    await expect(items.first()).toHaveAccessibleName(/^Overview /);
    await expect(items.last()).toHaveAccessibleName("Editor");
    await expect(items).toHaveCount(10);
    expect(await row(page).locator(".stage-rail__step--done, .stage-rail__step--current, .stage-rail__step--todo, .stage-rail__step--attention, .stage-rail__step--progress, .stage-rail__step--skipped").count()).toBeGreaterThanOrEqual(8);
    // At this width the row is one line: every item shares the first item's top.
    const tops = await items.evaluateAll((els) => els.map((el) => Math.round(el.getBoundingClientRect().top)));
    expect(new Set(tops).size).toBe(1);
    // The workspace header names the project; the project header does not repeat it.
    await expect(page.locator(".workspace-header").getByRole("heading", { name: project.name })).toBeVisible();
    await expect(header(page)).not.toContainText(project.name);
    // The stage's sentence and its one primary button sit under the row, in view without scrolling.
    // Not on Overview, whose step line has Next only; on the steps that make something, yes.
    const primary = header(page).locator(".stage-rail__button");
    await expect(primary).toHaveCount(0);
    // The Board shows no step line (STUDIO-18: the rail already marks the current step). Export's line has its Back
    // button (Pictures and Clips leave their Make to the step's card, review M4).
    await items.filter({ hasText: "Board" }).click();
    await expect(primary).toHaveCount(0);
    await expect(header(page).locator(".stage-rail__message")).toHaveCount(0);
    await items.filter({ hasText: "Export" }).click();
    const back = header(page).locator(".stage-rail__back");
    await expect(back).toHaveCount(1);
    await expect(back).toBeInViewport();
    // On the sentence's line, its right edge lined up with Redo's.
    const button = (await back.boundingBox())!;
    const redo = (await header(page).getByRole("button", { name: "Redo" }).boundingBox())!;
    const sentence = (await header(page).locator(".stage-rail__message").boundingBox())!;
    expect(Math.abs(button.x + button.width - (redo.x + redo.width))).toBeLessThanOrEqual(2);
    expect(button.y).toBeLessThan(sentence.y + sentence.height);
    expect(button.y + button.height).toBeGreaterThan(sentence.y);
    // One name, one place: Project settings is the header's popover; on Overview the film is Your film and Models.
    await expect(page.getByText("Project settings", { exact: true })).toHaveCount(1);
    await items.first().click();
    await expect(page.locator("#project-panel-overview").getByRole("region", { name: "Your film" })).toBeVisible();
    const content = await page.locator(".project-shell__panel").boundingBox();
    expect(content!.y).toBeLessThan(300);
    await shoot(page, "d-overview");
  });

  test("each step opens its screen; the Board and the Editor keep their own; arrow keys move along the row", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Row Film", shots: 2 });
    await openProject(page, project.name, "Overview");
    const stage = (name: string) => row(page).getByRole("tab", { name: new RegExp(`^${name} `) });
    for (const [name, tab] of [["Overview", "overview"], ["Style", "style"], ["Cast", "cast"], ["Shots", "shots"], ["Pictures", "pictures"], ["Clips", "clips"], ["Timeline", "timeline"], ["Export", "export"]] as const) {
      await stage(name).click();
      await expect(stage(name)).toHaveAttribute("aria-selected", "true");
      await expect(page.locator(`#project-panel-${tab}`)).toBeVisible();
    }
    await row(page).getByRole("tab", { name: "Board", exact: true }).click();
    await expect(page.locator("#project-panel-freestyle")).toBeVisible();
    await row(page).getByRole("tab", { name: "Editor", exact: true }).click();
    await expect(page.locator("#project-panel-editor")).toBeVisible();
    await page.keyboard.press("Home");
    await expect(row(page).getByRole("tab", { name: "Overview" })).toBeFocused();
    await expect(page.locator("#project-panel-overview")).toBeVisible();
    await page.keyboard.press("ArrowLeft");
    await expect(row(page).getByRole("tab", { name: "Editor", exact: true })).toBeFocused();
  });

  test("Project settings: the name and a link to Overview, in a popover inside the window", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Settings Film", shots: 1 });
    await openProject(page, project.name, "Pictures");
    const button = header(page).getByRole("button", { name: "Project settings" });
    await expect(button).toHaveAttribute("title", "16:9 · 720p · 24 fps");
    await button.click();
    const popover = page.getByRole("dialog", { name: "Project settings" });
    await expect(popover).toBeVisible();
    const box = (await popover.boundingBox())!;
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width).toBeLessThanOrEqual(1400);
    expect(box.y + box.height).toBeLessThanOrEqual(920);
    // Over the Storyboard's sticky run bar, not under it.
    const onTop = await popover.evaluate((el) => {
      const r = el.getBoundingClientRect();
      const hit = document.elementFromPoint(r.right - 24, r.bottom - 24);
      return !!hit && el.contains(hit);
    });
    expect(onTop).toBe(true);
    // The format is neither said nor asked again here (D0290): only the button's title names it; Overview edits it.
    await expect(popover).not.toContainText("16:9 · 720p · 24 fps");
    await expect(popover.getByRole("radio")).toHaveCount(0);
    await shoot(page, "d-project-settings");
    // Rename: the workspace header follows.
    const name = popover.getByLabel("Project name");
    await expect(name).toHaveValue(project.name);
    await name.fill("Settings Film Two");
    await name.press("Enter");
    await expect(page.locator(".workspace-header").getByRole("heading", { name: "Settings Film Two" })).toBeVisible();
    // Escape closes it and gives the focus back to the button.
    await page.keyboard.press("Escape");
    await expect(popover).toHaveCount(0);
    await expect(button).toBeFocused();
    // Size, shape, models and voice are edited on Overview only (D0290): the popover's link goes there, with the Models
    // card brought into view and Your film (the size, the shape) beside it.
    await button.click();
    await popover.getByRole("button", { name: "Film settings on Overview" }).click();
    const overview = page.locator("#project-panel-overview");
    await expect(overview).toBeVisible();
    await expect(overview.getByRole("heading", { name: "Models" })).toBeFocused();
    await overview.getByRole("region", { name: "Your film" }).getByRole("radiogroup", { name: "Size" }).getByRole("radio", { name: /^1080p/ }).click();
    await expect(button).toHaveAttribute("title", "16:9 · 1080p · 24 fps");
  });

  test("shot editor: prompts and length on top, the rest under More with a summary and Reset", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Editor Film", shots: 2, takes: 1 });
    await openProject(page, project.name, "Pictures");
    await page.locator("[data-shot-row]").first().getByRole("button", { name: "More settings" }).click();
    const editor = page.locator(".shot-editor");
    await expect(editor.getByLabel("What we see")).toBeVisible();
    await expect(editor.getByLabel("What moves")).toBeVisible();
    await expect(editor.getByLabel("Length (s)")).toBeVisible();
    const more = editor.locator("#disclosure-shot-more");
    await expect(more).not.toHaveAttribute("open", "");
    await expect(more.locator(".disclosure__values")).toHaveText("Random seed · Sound 0 dB");
    await expect(editor.getByLabel("Seed")).toBeHidden();
    await more.locator("summary").click();
    for (const label of ["Seed", "Shot sound level (dB)", "Trim in (s)", "Trim out (s)", "Speed"]) await expect(editor.getByLabel(label, { exact: true })).toBeVisible();
    await editor.getByLabel("Seed").fill("42");
    await editor.getByLabel("Speed").fill("2");
    await expect(more.locator(".disclosure__values")).toHaveText("Seed 42 · Sound 0 dB · Speed 2×");
    await expect(more.locator(".disclosure__changed")).toHaveText("2 changed");
    await shoot(page, "d-shot-editor-more");
    await editor.getByRole("button", { name: /^Reset More/ }).click();
    await expect(editor.getByLabel("Seed")).toHaveValue("");
    await expect(editor.getByLabel("Speed")).toHaveValue("1");
    await expect(more.locator(".disclosure__changed")).toHaveCount(0);
    await expect(editor.getByRole("button", { name: "Save changes" })).toBeDisabled();
  });

  test("Export: the check first, then the settings, brand and captions under closed groups, then the Export button", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Export Film", shots: 1, takes: 1 });
    await openProject(page, project.name, "Export");
    const check = page.getByRole("region", { name: "Check" });
    const exportButton = page.getByRole("button", { name: /^Export (MP4|anyway)$/ });
    const shape = page.getByText(/as set on Overview\./);
    const brand = page.locator("#disclosure-export-brand");
    const extras = page.locator("#disclosure-export-extras");
    const y = async (locator: ReturnType<Page["locator"]>) => (await locator.boundingBox())!.y;
    // The button after the settings it uses (B1533 m11).
    expect(await y(check)).toBeLessThan(await y(shape));
    expect(await y(shape)).toBeLessThan(await y(brand));
    expect(await y(brand)).toBeLessThan(await y(extras));
    expect(await y(extras)).toBeLessThan(await y(exportButton));
    await expect(brand).not.toHaveAttribute("open", "");
    await expect(extras).not.toHaveAttribute("open", "");
    await expect(brand.locator(".disclosure__values")).toHaveText("Nothing added");
    await expect(extras.locator(".disclosure__values")).toHaveText("No AI tag · No captions"); // its one picture is a plain file (VID-06)
    await extras.locator("summary").click();
    await expect(extras.getByRole("switch", { name: "Add a machine-readable AI tag" })).toBeVisible();
    await expect(brand.locator("summary")).toContainText("Title and end cards");
    await brand.locator("summary").click();
    await expect(brand.getByRole("checkbox", { name: "Title card at the start" })).toBeVisible();
    await expect(brand.getByRole("button", { name: "Edit the brand kit" })).toHaveCount(0);
    await expect(brand.getByText(/Logo in the corner/)).toHaveCount(0);
    await shoot(page, "d-export");
  });
});

test.describe("1100 x 760", () => {
  test.use({ viewport: { width: 1100, height: 760 } });

  test("the row takes its own line and the stage's button still ends at the header's right edge", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Narrow Row", shots: 2 });
    // Export: its step line has its Back button (the Board shows no step line, STUDIO-18).
    await openProject(page, project.name, "Export");
    const back = (await header(page).getByRole("button", { name: "Projects" }).boundingBox())!;
    const first = (await row(page).getByRole("tab").first().boundingBox())!;
    expect(first.y).toBeGreaterThan(back.y + back.height - 1);
    const button = (await header(page).locator(".stage-rail__back").boundingBox())!;
    const redo = (await header(page).getByRole("button", { name: "Redo" }).boundingBox())!;
    expect(Math.abs(button.x + button.width - (redo.x + redo.width))).toBeLessThanOrEqual(2);
    await shoot(page, "s-storyboard");
  });
});

test.describe("375 x 812", () => {
  test.use({ viewport: { width: 375, height: 812 } });

  test("the row is one line that scrolls inside the window and the popover opens inside it", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Phone Row", shots: 2 });
    await openProject(page, project.name, "Overview");
    // One line (B1402): every tab on the same top, the list box inside the window, the open tab inside the list box.
    const tops = await row(page).getByRole("tab").evaluateAll((els) => els.map((el) => Math.round(el.getBoundingClientRect().top)));
    expect(new Set(tops).size).toBe(1);
    const list = (await row(page).boundingBox())!;
    expect(list.x + list.width).toBeLessThanOrEqual(376);
    const open = (await row(page).getByRole("tab", { selected: true }).boundingBox())!;
    expect(open.x).toBeGreaterThanOrEqual(list.x - 1);
    expect(open.x + open.width).toBeLessThanOrEqual(list.x + list.width + 1);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
    await header(page).getByRole("button", { name: "Project settings" }).click();
    const box = (await page.getByRole("dialog", { name: "Project settings" }).boundingBox())!;
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width).toBeLessThanOrEqual(376);
    await shoot(page, "m-project-settings");
  });
});
