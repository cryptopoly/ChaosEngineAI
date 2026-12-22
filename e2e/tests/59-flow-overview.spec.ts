import { test, expect } from "./fixtures";
import type { APIRequestContext, Page } from "@playwright/test";
import path from "node:path";
import { API_BASE, SHOTS_DIR, TOKEN, goToProjects, openNewProjectDialog, openProject, seedProject } from "./helpers";

// Studio flow, step 1 (WP1): Overview has "Your film" (name, brief with Tidy it up offered as Use this or Keep mine,
// the eight lengths and Other, the size with its fit, the shape and the frame rate), one "Models" card for every
// kind, "What it takes" with every line Measured or Estimated, and the lead's setup beside them. New project offers
// music, effects and the writer too. Nothing is rendered; the writer's answer is stood in for.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

async function saved(request: APIRequestContext, id: string) {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return (await response.json()).project as {
    name: string; plan: { brief: string; filmSeconds: number | null };
    defaults: { musicModel: string | null; soundModel: string | null; chatModel: string | null };
  };
}

const film = (page: Page) => page.getByRole("region", { name: "Your film" });
const models = (page: Page) => page.getByRole("region", { name: "Models" });

// What a save may take on a busy computer.
const SLOW = { timeout: 30_000 };
test.setTimeout(240_000);

/**
 * "What it takes" once the estimates have answered: it says "Working it out…" until then. That always ends, since a
 * request gives up after 60 s; on a busy computer the answers took 12 s to over 30 s.
 */
async function whatItTakes(page: Page) {
  const time = page.getByRole("region", { name: "What it takes" });
  await expect(time).toBeVisible();
  await expect(time.getByText("Working it out…")).toHaveCount(0, { timeout: 75_000 });
  return time;
}

test.describe("Overview", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("Your film: the name, the brief, the eight lengths and Other, the size, the shape and the frame rate", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Flow Overview Film", shots: 2, prompt: "a fox on a frozen lake" });
    await openProject(page, project.name, "Overview");
    const card = film(page);
    await expect(card.getByRole("heading", { name: "Your film" })).toBeVisible();
    for (const region of ["Models", "What it takes", "The film so far"]) await expect(page.getByRole("region", { name: region })).toBeVisible();
    await page.screenshot({ path: path.join(SHOTS_DIR, "59-overview-1400.png"), fullPage: true });

    await card.getByRole("textbox", { name: "Name" }).fill("Fox on the Lake");
    await card.getByRole("textbox", { name: "Name" }).press("Enter");
    await expect.poll(async () => (await saved(request, project.id)).name, SLOW).toBe("Fox on the Lake");

    const brief = card.getByRole("textbox", { name: "Brief" });
    await brief.fill("A fox crosses a frozen lake at dawn.");
    await expect(brief).toHaveValue("A fox crosses a frozen lake at dawn.");
    await brief.blur();
    // Until the save is in, the project has the brief from before.
    await expect.poll(async () => (await saved(request, project.id)).plan.brief, SLOW).toBe("A fox crosses a frozen lake at dawn.");

    const lengths = card.getByRole("group", { name: "Length" });
    for (const label of ["15 s", "30 s", "45 s", "1 min", "1 min 30 s", "2 min", "3 min", "5 min", "Other"]) {
      await expect(lengths.getByRole("button", { name: label, exact: true })).toBeVisible();
    }
    await lengths.getByRole("button", { name: "45 s", exact: true }).click();
    await expect.poll(async () => (await saved(request, project.id)).plan.filmSeconds, SLOW).toBe(45);
    await expect(lengths.getByRole("button", { name: "45 s", exact: true })).toHaveAttribute("aria-pressed", "true");
    await lengths.getByRole("button", { name: "Other", exact: true }).click();
    const other = card.getByRole("spinbutton", { name: "Length in seconds, 5 to 600" });
    await other.fill("700");
    await other.blur();
    await expect(other).toHaveAttribute("aria-invalid", "true");
    await expect(card).toContainText("A film is 5 to 600 seconds long.");
    expect((await saved(request, project.id)).plan.filmSeconds).toBe(45);
    await other.fill("75");
    await other.press("Enter");
    await expect.poll(async () => (await saved(request, project.id)).plan.filmSeconds, SLOW).toBe(75);

    // The same five sizes New project offers (review m4).
    await expect(card.getByRole("radiogroup", { name: "Size" }).getByRole("radio")).toHaveCount(5);
    await expect(card.getByRole("radiogroup", { name: "Aspect ratio" })).toBeVisible();
    await card.getByRole("radiogroup", { name: "Frame rate" }).getByRole("radio", { name: "30 fps" }).click();
    await expect(page.locator(".project-shell")).toBeVisible();
  });

  test("Tidy it up for me: the writer's brief is offered, Keep mine leaves the brief, Use this saves it", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Flow Tidy Film" });
    const tidied = "A lone fox crosses a frozen lake at dawn and stops to look back.";
    let asked: unknown = null;
    await page.route(`**/api/storyboard/projects/${project.id}/brief/tidy`, async (route) => {
      asked = route.request().postDataJSON();
      await route.fulfill({ json: { brief: tidied, model: "Writer 4B", seconds: 2.1 } });
    });
    await openProject(page, project.name, "Overview");
    const card = film(page);
    await expect(card.getByRole("button", { name: "Tidy it up for me" })).toHaveCount(0);
    const brief = card.getByRole("textbox", { name: "Brief" });
    await brief.fill("fox, frozen lake, dawn, looks back");
    await card.getByRole("button", { name: "Tidy it up for me" }).click();
    expect(asked).toEqual({ brief: "fox, frozen lake, dawn, looks back" });
    const offer = card.getByRole("region", { name: "The writer suggests" });
    await expect(offer).toContainText(tidied);
    await offer.getByRole("button", { name: "Keep mine" }).click();
    await expect(offer).toHaveCount(0);
    await expect(brief).toHaveValue("fox, frozen lake, dawn, looks back");
    await card.getByRole("button", { name: "Tidy it up for me" }).click();
    await offer.getByRole("button", { name: "Use this" }).click();
    await expect(brief).toHaveValue(tidied);
    await expect.poll(async () => (await saved(request, project.id)).plan.brief, SLOW).toBe(tidied);
  });

  test("Models: one row for every kind; No music and Clip sound only save to the project", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Flow Models Film", shots: 1 });
    await openProject(page, project.name, "Overview");
    const card = models(page);
    for (const label of ["Writer", "Pictures", "Clips", "Music", "Effects"]) await expect(card.getByRole("combobox", { name: label })).toBeVisible();
    await expect(card.getByRole("button", { name: "Change voice" })).toBeVisible();
    await card.getByRole("combobox", { name: "Music" }).selectOption({ label: "No music" });
    await expect.poll(async () => (await saved(request, project.id)).defaults.musicModel, SLOW).toBe("none");
    await expect(card).toContainText("The film has no music.");
    await card.getByRole("combobox", { name: "Effects" }).selectOption({ label: "Clip sound only" });
    await expect.poll(async () => (await saved(request, project.id)).defaults.soundModel, SLOW).toBe("none");
    // What it takes follows: no music adds nothing.
    // With nothing known yet the card is one sentence (STUDIO-7); once a time is known the music line says so.
    const time = await whatItTakes(page);
    await expect(time.locator('[data-row="music"]').or(time.getByTestId("time-unknown"))).toBeVisible();
    if (await time.locator('[data-row="music"]').count()) await expect(time.locator('[data-row="music"]')).toContainText("No music, as chosen");
  });

  test("What it takes: four lines and the totals, each time Measured or Estimated or saying why it is not known", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Flow Times Film", shots: 2, prompt: "a lighthouse at dusk" });
    await openProject(page, project.name, "Overview");
    const time = await whatItTakes(page);
    // Nothing known yet (no picture or clip model in this run): one sentence that says why, not a table of "Not known"
    // lines (STUDIO-7). The lines are checked whenever a time is known.
    await expect(time.locator('[data-row="pictures"]').or(time.getByTestId("time-unknown"))).toBeVisible();
    if (await time.getByTestId("time-unknown").count()) {
      await expect(time.getByTestId("time-unknown")).toContainText(/^Not known yet/);
      const empty = await seedProject(request, { name: "Flow Times Empty" });
      await openProject(page, empty.name, "Overview");
      await expect((await whatItTakes(page)).getByTestId("time-unknown")).toContainText(/once the film has a length/);
      return;
    }
    for (const row of ["pictures", "draftClips", "fullClips", "music", "total-draft", "total-full"]) await expect(time.locator(`[data-row="${row}"]`)).toBeVisible();
    await expect(time.locator('[data-row="pictures"]')).toContainText("2 pictures, one a shot");
    for (const row of ["pictures", "draftClips", "fullClips"]) {
      await expect(time.locator(`[data-row="${row}"]`)).toContainText(/Measured|Estimated|Not known/);
    }
    // No music model is installed in this run: the music line says so instead of pricing one (review M4).
    await expect(time.locator('[data-row="music"]')).toContainText("Not known: no model installed");
    await expect(time.locator('[data-row="music"]')).not.toContainText("Estimated");
    const empty = await seedProject(request, { name: "Flow Times Empty" });
    await openProject(page, empty.name, "Overview");
    // Nothing known yet: one sentence instead of a table of lines that each wait (STUDIO-7).
    await expect((await whatItTakes(page)).getByTestId("time-unknown")).toContainText(/once the film has a length/);
  });
});

test("New project: music, effects and the writer are offered with the picture and clip models", async ({ page, request }) => {
  await goToProjects(page);
  const dialog = await openNewProjectDialog(page);
  await dialog.getByRole("textbox").first().fill("Flow Dialog Film");
  const group = dialog.locator("#disclosure-new-project-models");
  if ((await group.getAttribute("open")) === null) await group.locator("summary").click();
  await expect(dialog.getByRole("combobox", { name: "Writer" })).toBeVisible();
  await dialog.getByRole("combobox", { name: "Music" }).selectOption({ label: "No music" });
  await dialog.getByRole("combobox", { name: "Effects" }).selectOption({ label: "Clip sound only" });
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(page.locator(".workspace-header").getByRole("heading", { name: "Flow Dialog Film", exact: true })).toBeVisible();
  const list = await request.get(`${API_BASE}/api/storyboard/projects`, { headers });
  const projects = (await list.json()).projects as Array<{ id: string; name: string }>;
  const made = projects.find((p) => p.name === "Flow Dialog Film")!;
  const project = await saved(request, made.id);
  expect(project.defaults.musicModel).toBe("none");
  expect(project.defaults.soundModel).toBe("none");
  expect(project.defaults.chatModel).toBeNull();
});

test("a project reopens on the step it was left at, also where this window remembers none (review m17)", async ({ page, request }) => {
  const project = await seedProject(request, { name: "Flow Reopen Film", shots: 2, prompt: "a fox on a frozen lake" });
  const read = async () => {
    const response = await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers });
    return (await response.json()).project as { flow: { step: string | null }; revision: number };
  };
  const revision = (await read()).revision;
  await openProject(page, project.name, "Clips");
  // The step is kept with the project, without an edit: the revision stays.
  await expect.poll(async () => { const body = await read(); return [body.flow.step, body.revision]; }).toEqual(["clips", revision]);
  // A window that remembers nothing (another computer, cleared storage) opens the project on Clips too.
  await page.evaluate(() => window.localStorage.removeItem("chaos.storyboard.route"));
  await goToProjects(page);
  await page.getByRole("button", { name: `Open ${project.name}`, exact: true }).click();
  await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { selected: true })).toHaveAccessibleName(/^Clips\b/);
  await expect(page.locator("#project-panel-clips")).toBeVisible();
});
