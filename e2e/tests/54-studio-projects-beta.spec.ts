import { mkdirSync } from "node:fs";
import path from "node:path";
import type { APIRequestContext, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, SHOTS_DIR, TOKEN, goToProjects, openApp, openProject, primaryNav, projectsNavButton, seedProject } from "./helpers";

// Studio Projects beta (D0230), the entry: the sidebar and the page title read "Studio Projects" with an italic
// "beta"; the list leads with the start card (one brief box and Start, then the by-hand ways in); Start makes a
// project named and sized from the brief, saves the brief as the plan's brief and opens Overview; a project's
// step bar is Overview, Style, Cast (with the cast count), Shots, Pictures, Clips, Timeline, Export, then Board and Editor,
// with no More menu, on one line at 1400 px, on its own line at 1100 px and as one scrolling line at 375 px, in
// English and in German. No model is installed in the run's backend and nothing is rendered.

const SHOTS = process.env.STUDIO_BETA_SHOTS ?? path.join(SHOTS_DIR, "studio-projects-beta");
const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

async function shoot(page: Page, name: string) {
  mkdirSync(SHOTS, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS, `${name}.png`), animations: "disabled" });
}

const card = (page: Page) => page.locator(".start-film");
const brief = (page: Page) => page.getByRole("textbox", { name: "What film do you want to make?" });
const start = (page: Page) => card(page).getByRole("button", { name: "Start", exact: true });
/** The navigation row's tab list ("Project" in English; found by class so the German run reads it too). */
const row = (page: Page) => page.locator(".stage-rail__list[role=tablist]");
const title = (page: Page, name: string) => page.locator(".workspace-header").getByRole("heading", { name, exact: true });

/** The saved project with this name, read from the backend. */
async function savedProject(request: APIRequestContext, name: string) {
  const list = await (await request.get(`${API_BASE}/api/storyboard/projects`, { headers })).json();
  const found = (list.projects as Array<{ id: string; name: string }>).find((item) => item.name === name);
  expect(found, `a project named ${name}`).toBeTruthy();
  return (await (await request.get(`${API_BASE}/api/storyboard/projects/${found!.id}`, { headers })).json()).project;
}

/** The distinct tops of the row's items: one value means one line. */
async function rowLines(page: Page): Promise<number[]> {
  return row(page).getByRole("tab").evaluateAll((els) => [...new Set(els.map((el) => Math.round(el.getBoundingClientRect().top)))]);
}

async function sideways(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
}

async function saveLocale(request: APIRequestContext, locale: string): Promise<void> {
  const response = await request.patch(`${API_BASE}/api/settings`, { headers, data: { locale } });
  expect(response.ok(), `PATCH locale ${locale} -> ${response.status()}`).toBeTruthy();
}

test.afterEach(async ({ request }) => {
  await saveLocale(request, "system");
});

test.describe("1400 x 920", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("the sidebar entry and the page title read Studio Projects with an italic beta", async ({ page }) => {
    await goToProjects(page);
    const entry = projectsNavButton(await primaryNav(page));
    await expect(entry).toHaveAccessibleName("Studio Projects (beta)");
    await expect(entry).toHaveAttribute("aria-current", "page");
    for (const mark of [entry.locator(".nav-beta"), page.locator(".workspace-header h2 .nav-beta")]) {
      await expect(mark).toHaveText("beta");
      await expect(mark).toHaveCSS("font-style", "italic");
      await expect(mark).toHaveCSS("text-transform", "none");
    }
    await expect(page.locator(".workspace-header p")).toHaveText("Films made step by step, or with Do the rest for me");
    await expect(page.getByText("Beta: Do the rest for me is new. It can get stuck; your film is always saved and every step works by hand.")).toBeVisible();
  });

  test("the start card: focus in the brief, Start waits for a few words, and the by-hand ways in follow", async ({ page }) => {
    await goToProjects(page);
    await expect(brief(page)).toBeFocused();
    await expect(start(page)).toBeDisabled();
    await expect(card(page)).toContainText("Opens the film's Overview with your words as its brief. Nothing renders until you ask.");
    // The run's backend has no chat model: the card still starts and says where that is handled.
    await expect(card(page)).toContainText("No chat model is installed yet. You can still start: the next screen shows what to download.");
    await brief(page).fill("A trailer");
    await expect(start(page)).toBeDisabled();
    await brief(page).fill("A puppet trailer");
    await expect(start(page)).toBeEnabled();
    // Tab order: the box, Start, then the three by-hand buttons.
    for (const name of ["Start", "Blank or template", "Music video", "Edit my own files"]) {
      await page.keyboard.press("Tab");
      await expect(card(page).getByRole("button", { name, exact: true })).toBeFocused();
    }
    // The old page buttons are gone from the list's header: Start is the page's main button.
    await expect(page.getByRole("main").getByRole("button", { name: "New project" })).toHaveCount(0);
    await expect(card(page).locator(".primary-button")).toHaveCount(1);
    await expect(page.locator(".project-list .panel-header .primary-button")).toHaveCount(0);
    await shoot(page, "1400-list");
  });

  test("the by-hand buttons open the New project dialog on Blank, Music video and Edit my own files", async ({ page }) => {
    await goToProjects(page);
    for (const [button, template] of [["Blank or template", "Blank"], ["Music video", "Music video"], ["Edit my own files", "Edit my own files"]] as const) {
      await card(page).getByRole("button", { name: button, exact: true }).click();
      const dialog = page.getByRole("dialog", { name: "New project" });
      await expect(dialog.getByRole("radio", { name: new RegExp(`^${template}`) })).toHaveAttribute("aria-checked", "true");
      await dialog.getByRole("button", { name: "Cancel" }).click();
      await expect(dialog).toBeHidden();
    }
  });

  test("Start makes the project the brief describes, saves the brief and opens Overview", async ({ page, request }) => {
    await goToProjects(page);
    const text = '"Night Bus 54": a vertical 4K film, 90 seconds, with an 80\'s feel. One driver who looks the same in every shot.';
    await brief(page).fill(text);
    await brief(page).press("ControlOrMeta+Enter");
    // Named from the quoted title, on Overview, in the shape and size the brief names.
    await expect(title(page, "Night Bus 54")).toBeVisible();
    await expect(row(page).getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
    await expect(page.locator("#project-panel-overview")).toBeVisible();
    await expect(page.locator(".project-settings__button")).toHaveAttribute("title", "9:16 · 4K · 24 fps");
    const saved = await savedProject(request, "Night Bus 54");
    expect(saved.plan).toMatchObject({ brief: text, filmSeconds: 90 });
    expect(saved.defaults).toMatchObject({ exportPreset: "9:16", resolution: "2160p", width: 2160, height: 3840, fps: 24 });
    expect(saved.shots).toHaveLength(0);
    // There is one brief, on Overview: Shots offers to suggest shots from it.
    await row(page).getByRole("tab", { name: /^Shots / }).click();
    await expect(page.locator("#project-panel-shots").getByRole("button", { name: "Suggest shots" })).toBeVisible();
    await expect(page.locator("#project-panel-shots textarea")).toHaveCount(0);
    await shoot(page, "1400-started-plan");
  });

  test("a brief for a portrait post makes a 4:5 film, 1080 × 1350 at 1080p", async ({ page, request }) => {
    await goToProjects(page);
    await brief(page).fill('"Loaf Fifty Four": a portrait post for the bakery, 1080p, warm morning light');
    await start(page).click();
    await expect(title(page, "Loaf Fifty Four")).toBeVisible();
    await expect(page.locator(".project-settings__button")).toHaveAttribute("title", "4:5 · 1080p · 24 fps");
    const saved = await savedProject(request, "Loaf Fifty Four");
    expect(saved.defaults).toMatchObject({ exportPreset: "4:5", resolution: "1080p", width: 1080, height: 1350, fps: 24 });
  });

  test("a brief that names no format makes a 16:9, 720p film named by its opening words", async ({ page, request }) => {
    await goToProjects(page);
    await brief(page).fill("Tea shop advert fifty four with a warm look and a slow pan");
    await start(page).click();
    await expect(title(page, "Tea shop advert fifty four")).toBeVisible();
    await expect(page.locator(".project-settings__button")).toHaveAttribute("title", "16:9 · 720p · 24 fps");
    const saved = await savedProject(request, "Tea shop advert fifty four");
    expect(saved.plan).toMatchObject({ brief: "Tea shop advert fifty four with a warm look and a slow pan", filmSeconds: null });
    // Back on the list its card reads "Ready to start": it has a brief, and the lead has not been started.
    await page.locator(".project-shell__back").click();
    await expect(page.getByRole("article", { name: "Tea shop advert fifty four" }).locator(".project-card__status")).toHaveText("Ready to start");
    await shoot(page, "1400-list-with-projects");
  });

  test("the step bar: the eight steps, then the Board and the Editor, on one line, with no More menu", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Row Fifty Four", shots: 3, takes: 1 });
    await openProject(page, project.name, "Overview");
    const items = row(page).getByRole("tab");
    await expect(items).toHaveText([/Overview/, /Style/, /Cast/, /Shots/, /Pictures/, /Clips/, /Timeline/, /Export/, /^Board$/, /^Editor$/]);
    await expect(page.locator(".project-shell").getByRole("button", { name: "More", exact: true })).toHaveCount(0);
    await expect(items.filter({ hasText: "Cast" })).toHaveCount(1);
    await expect.poll(() => rowLines(page), "one line at 1400 px").toHaveLength(1);
    // Board and Editor open from the row; the Cast step opens the Cast screen.
    await items.filter({ hasText: /^Board$/ }).click();
    await expect(page.locator("#project-panel-freestyle")).toBeVisible();
    await items.filter({ hasText: /^Editor$/ }).click();
    await expect(page.locator("#project-panel-editor")).toBeVisible();
    await row(page).getByRole("tab", { name: /^Cast / }).click();
    await expect(page.locator("#project-panel-cast")).toBeVisible();
    await expect(row(page).getByRole("tab", { name: /^Cast / })).toHaveAttribute("aria-selected", "true");
    // The cast's count is in the Cast step's short line, not repeated by its name (review m18).
    await page.getByRole("button", { name: "Add a character" }).first().click();
    await expect(row(page).getByRole("tab", { name: /^Cast To do$/ })).toBeVisible();
    await expect(row(page).locator(".project-shell__count")).toHaveCount(0);
    await expect.poll(() => rowLines(page), "one line at 1400 px, with the short line").toHaveLength(1);
    await shoot(page, "1400-row-cast");
  });

  test("deleting a project from its card leaves focus in the list, not on the page", async ({ page, request }) => {
    await seedProject(request, { name: "Stays Fifty Four", shots: 1 });
    await seedProject(request, { name: "Goes Fifty Four", shots: 1 });
    await goToProjects(page);
    const going = page.locator(".project-card").filter({ hasText: "Goes Fifty Four" });
    await going.locator(".action-menu > button").click();
    await page.getByRole("menuitem", { name: "Delete", exact: true }).click();
    await page.getByRole("alertdialog").getByRole("button", { name: "Delete", exact: true }).click();
    await expect(going).toHaveCount(0);
    // The card and its menu are gone: the next Tab goes on from the list's search.
    await expect(page.getByRole("searchbox", { name: "Search projects" })).toBeFocused();
  });

  test("an Edit my own files project keeps its short row", async ({ page, request }) => {
    const response = await request.post(`${API_BASE}/api/storyboard/projects`, { headers, data: { name: "Own Files Fifty Four", editor: true } });
    expect(response.ok()).toBeTruthy();
    await openProject(page, "Own Files Fifty Four");
    await expect(row(page).getByRole("tab")).toHaveText(["Editor", "Timeline", "Export"]);
  });

  test("German: the row stays on one line", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Reihe Fifty Four", shots: 3, takes: 1 });
    await saveLocale(request, "de");
    await openApp(page);
    // The sidebar's landmark and its entries are named in German here.
    await page.locator("aside.sidebar nav").locator(".nav-button", { hasText: /^Studio-Projekte/ }).click();
    await page.getByRole("article", { name: project.name }).locator(".project-card__open").click();
    await expect(row(page).getByRole("tab")).toHaveCount(10);
    await expect(row(page).getByRole("tab").nth(2)).toContainText("Besetzung");
    await expect.poll(() => rowLines(page), "one line at 1400 px in German").toHaveLength(1);
    await shoot(page, "1400-row-de");
  });
});

test.describe("1100 x 760", () => {
  test.use({ viewport: { width: 1100, height: 760 } });

  test("the start card fits and the step bar sits under the back link, on two lines at most", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Narrow Fifty Four", shots: 3, takes: 1 });
    await goToProjects(page);
    await expect(start(page)).toBeVisible();
    expect(await sideways(page)).toBeLessThanOrEqual(0);
    await shoot(page, "1100-list");
    await page.getByRole("button", { name: `Open ${project.name}`, exact: true }).click();
    await expect(row(page).getByRole("tab")).toHaveCount(10);
    // The step bar wraps as the design does (each step carries its status line), onto two lines at most.
    await expect.poll(async () => (await rowLines(page)).length, "at most two lines at 1100 px").toBeLessThanOrEqual(2);
    await expect.poll(async () => {
      const [back, list] = [await page.locator(".project-shell__back").boundingBox(), await row(page).boundingBox()];
      return back && list ? list.y - back.y - back.height : -99;
    }, "the row sits under the back link").toBeGreaterThanOrEqual(-1);
    expect(await sideways(page)).toBeLessThanOrEqual(0);
    await shoot(page, "1100-row");
  });
});

test.describe("375 x 812", () => {
  test.use({ viewport: { width: 375, height: 812 } });

  test("the start card stacks, and the row is one line that scrolls with the open item in view", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Phone Fifty Four", shots: 3, takes: 1 });
    await goToProjects(page);
    // Start under the hint at full width; the by-hand buttons one per line.
    const box = (await card(page).boundingBox())!;
    const go = (await start(page).boundingBox())!;
    expect(go.width).toBeGreaterThan(box.width * 0.8);
    const lefts = await card(page).locator(".start-film__by-hand button").evaluateAll((els) => els.map((el) => Math.round(el.getBoundingClientRect().left)));
    expect(new Set(lefts).size).toBe(1);
    expect(await sideways(page)).toBeLessThanOrEqual(0);
    await shoot(page, "375-list");
    await page.getByRole("button", { name: `Open ${project.name}`, exact: true }).click();
    await expect(row(page).getByRole("tab")).toHaveCount(10);
    await expect.poll(() => rowLines(page), "one line at 375 px").toHaveLength(1);
    // The last item, the Editor, is reached by scrolling the row, not the page; nothing sits over the row.
    await row(page).getByRole("tab", { name: "Editor", exact: true }).click();
    const editor = (await row(page).getByRole("tab", { name: "Editor", exact: true }).boundingBox())!;
    const list = (await row(page).boundingBox())!;
    expect(editor.x).toBeGreaterThanOrEqual(list.x - 1);
    expect(editor.x + editor.width).toBeLessThanOrEqual(list.x + list.width + 1);
    expect(await sideways(page)).toBeLessThanOrEqual(0);
    await shoot(page, "375-row");
  });
});
