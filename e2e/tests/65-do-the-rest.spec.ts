import { test, expect } from "./fixtures";
import type { APIRequestContext, Page, Route } from "@playwright/test";
import { readFileSync } from "node:fs";
import { API_BASE, TOKEN, openProject, openProjectTab, writeFixtureMedia } from "./helpers";

// "Do the rest for me" (D0242, WP9) and the journey review's M1 and M7. The run home has no chat model, so a real run
// does the app's own steps (the first picture of the style and of each character, marked "Writer's pick") and stops
// at Shots, which need the writer. The running and finished states are served by a mock of the lead's snapshot.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Ref { id: string; picked: string | null; candidates: Array<{ id: string }> }
interface Film { id: string; revision: number; flow?: { writerPicks?: string[] }; references: { characters: Ref[]; styles: Ref[] } }

async function post(request: APIRequestContext, url: string, data: unknown): Promise<Film> {
  const response = await request.post(`${API_BASE}${url}`, { headers, data });
  expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return ((await response.json()) as { project: Film }).project;
}

async function load(request: APIRequestContext, id: string): Promise<Film> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return ((await response.json()) as { project: Film }).project;
}

/** A film with a brief, a style and a character, each with `pictures` pictures of one's own and none picked. */
async function seed(request: APIRequestContext, name: string, pictures = 2) {
  let film = await post(request, "/api/storyboard/projects", { name, defaults: {} });
  const op = async (opName: string, args: Record<string, unknown>) => {
    film = await post(request, `/api/storyboard/projects/${film.id}/ops`, { revision: film.revision, op: opName, args });
  };
  await op("set_plan", { brief: "A lighthouse keeper keeps the light on through a storm." });
  await op("add_reference", { kind: "style", name: "", description: "foggy blue dawn, soft light" });
  await op("add_reference", { kind: "character", name: "Elara", description: "a keeper in a yellow coat" });
  const png = readFileSync(writeFixtureMedia().still);
  for (const ref of [film.references.styles[0].id, film.references.characters[0].id]) {
    for (let i = 0; i < pictures; i += 1) {
      const upload = await request.post(`${API_BASE}/api/storyboard/uploads`, {
        headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/octet-stream" }, data: png,
      });
      expect(upload.ok()).toBeTruthy();
      await op("add_own_candidate", { refId: ref, source: ((await upload.json()) as { handle: string }).handle });
    }
  }
  return film;
}

const header = (page: Page) => page.locator(".project-shell__actions");
const doTheRest = (page: Page) => header(page).getByRole("button", { name: /Do the rest for me/ });

const restRun = (over: Record<string, unknown> = {}) => ({
  runId: "kg-1", sessionId: "lead-x", state: "running", phase: "turn", nudges: 1, cap: 20, goal: "g", projectId: "x",
  startedAt: 1, updatedAt: 2, noProgress: 0, stopCode: null, stopReason: null, stopDetail: null, stoppedAt: null,
  resumable: false, gpuMode: "auto", turnRunning: true, pendingPlans: 0, messageCount: 2, job: "rest",
  grant: { mode: "auto", until: 9, secondsLeft: 7200 }, lastGrant: null, ...over,
});

async function mockLead(page: Page, projectId: string, body: () => Record<string, unknown>, posts: string[]) {
  await page.route(`**/api/storyboard/projects/${projectId}/lead**`, async (route: Route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/ready")) return route.fallback();
    if (route.request().method() === "POST") posts.push(url.pathname.split("/lead/")[1] ?? "");
    await route.fulfill({ json: {
      projectId, sessionId: `lead-${projectId}`, messageCount: 0, messages: [], resting: false, job: null, notes: [],
      turn: { running: false, plans: [], partial: null }, kept: [], run: null, ...body(),
    } });
  });
}

test("Do the rest picks the first picture of the style and the cast, marks them Writer's pick, and stops at Shots", async ({ page, request }) => {
  const film = await seed(request, "Rest Real Film");
  await openProject(page, "Rest Real Film", "Overview");
  await expect(doTheRest(page)).toBeEnabled();
  await doTheRest(page).click();
  // No chat model: the picks are the app's own, then the shots need the writer, so the run pauses there.
  await expect.poll(async () => (await load(request, film.id)).flow?.writerPicks?.length ?? 0, { timeout: 15_000 }).toBe(2);
  const saved = await load(request, film.id);
  expect(saved.references.styles[0].picked).toBe(saved.references.styles[0].candidates[0].id);
  expect(saved.references.characters[0].picked).toBe(saved.references.characters[0].candidates[0].id);
  await expect(page.getByTestId("lead-status")).toBeVisible({ timeout: 15_000 });
  // The page has the project as the run left it (both picks) before the owner acts, so a click is not refused as
  // changed elsewhere.
  await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Cast\b.*1 picked/ })).toBeVisible();

  await openProjectTab(page, "Style");
  const style = page.locator("[data-flow-step=style]");
  const first = style.locator(".flow-tile.is-picked");
  await expect(first.getByTestId("writer-pick")).toHaveText("Writer's pick");
  await expect(style.getByTestId("writer-pick")).toHaveCount(1);
  // The owner's own pick takes the mark off.
  await style.getByRole("button", { name: "Picture 2", exact: true }).click();
  await expect(style.getByRole("button", { name: "Picture 2, picked" })).toBeVisible();
  await expect(style.getByTestId("writer-pick")).toHaveCount(0);
  await expect.poll(async () => (await load(request, film.id)).flow?.writerPicks?.length ?? 0).toBe(1);
});

test("with no chat model a film with no cast gets none: the style is picked and the cast stays empty, not skipped", async ({ page, request }) => {
  let film = await post(request, "/api/storyboard/projects", { name: "Rest No Cast Film", defaults: {} });
  const op = async (opName: string, args: Record<string, unknown>) => {
    film = await post(request, `/api/storyboard/projects/${film.id}/ops`, { revision: film.revision, op: opName, args });
  };
  await op("set_plan", { brief: "A lighthouse keeper keeps the light on through a storm." });
  await op("add_reference", { kind: "style", name: "", description: "foggy blue dawn" });
  const upload = await request.post(`${API_BASE}/api/storyboard/uploads`, {
    headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/octet-stream" }, data: readFileSync(writeFixtureMedia().still),
  });
  await op("add_own_candidate", { refId: film.references.styles[0].id, source: ((await upload.json()) as { handle: string }).handle });
  // The plan the header reads: with no chat model to write a cast (D0244), the cast is skipped for this run.
  const lead = await request.get(`${API_BASE}/api/storyboard/projects/${film.id}/lead`, { headers });
  const rest = ((await lead.json()) as { rest: { steps: Array<{ id: string; state: string }> } }).rest;
  expect(rest.steps.find((s) => s.id === "cast")?.state).toBe("skipped");
  await openProject(page, "Rest No Cast Film", "Overview");
  await doTheRest(page).click();
  await expect.poll(async () => (await load(request, film.id)).flow?.writerPicks?.length ?? 0, { timeout: 15_000 }).toBe(1);
  const saved = await load(request, film.id) as Film & { flow?: { castSkipped?: boolean } };
  expect(saved.references.characters).toHaveLength(0);
  expect(saved.flow?.castSkipped ?? false).toBe(false);
});

test("while it runs, the header names the step with Stop; with nothing left the button is off", async ({ page, request }) => {
  const film = await post(request, "/api/storyboard/projects", { name: "Rest Mock Film", defaults: {} });
  const posts: string[] = [];
  const state = { now: "running" as "running" | "done" };
  await mockLead(page, film.id, () => state.now === "running"
    ? { run: restRun({ projectId: film.id }), rest: { current: "cast", steps: [{ id: "style", state: "done" }, { id: "cast", state: "todo" }] } }
    : { run: restRun({ projectId: film.id, state: "stopped", phase: "stopped", stopCode: "complete_rest", turnRunning: false, grant: null }),
        rest: { current: null, steps: [{ id: "pictures", state: "done" }] } }, posts);
  await openProject(page, "Rest Mock Film", "Overview");
  // The writer's cast (D0244) is being made: the header names the Cast step.
  await expect(header(page).getByText("Doing the rest · Cast")).toBeVisible();
  await header(page).getByRole("button", { name: "Stop", exact: true }).click();
  await expect.poll(() => posts).toContain("stop");
  state.now = "done";
  await page.reload();
  await expect(doTheRest(page)).toBeDisabled();
  await expect(doTheRest(page)).toHaveAttribute("title", "Every step before Export is done.");
  await expect(page.getByTestId("lead-status")).toContainText("Everything before Export is done.");
});

test("a new film starts at Style: the step line stays on Overview beside the lead's card, and Work by hand opens Style", async ({ page, request }) => {
  const film = await post(request, "/api/storyboard/projects", { name: "Rest Order Film", defaults: {} });
  await post(request, `/api/storyboard/projects/${film.id}/ops`, {
    revision: film.revision, op: "set_plan", args: { brief: "A tea shop at dawn." },
  });
  await openProject(page, "Rest Order Film", "Overview");
  const tabs = page.getByRole("tablist", { name: "Project" });
  await expect(tabs.locator(".stage-rail__step.is-current")).toContainText("Style");
  const rail = page.locator(".project-shell__top > .stage-rail");
  await expect(rail.locator(".stage-rail__panel").first()).toContainText("Step 1 of 8");
  await expect(rail.getByRole("button", { name: "Next: Style" })).toBeVisible();
  // The lead's sentence (waiting for the setup to be checked) has its own card under the step line.
  await expect(rail.locator(".project-shell__lead-card").getByTestId("lead-status")).toBeVisible();
  // The card sits under the step line, never on top of it, at a wide and a narrow window.
  for (const width of [1400, 900]) {
    await page.setViewportSize({ width, height: 900 });
    const step = await rail.locator(".stage-rail__panel").first().boundingBox();
    const card = await rail.locator(".project-shell__lead-card").boundingBox();
    expect(step && card, `both boxes at ${width} px`).toBeTruthy();
    const overlap = Math.min(step!.y + step!.height, card!.y + card!.height) - Math.max(step!.y, card!.y);
    expect(overlap, `step line and lead card overlap at ${width} px`).toBeLessThanOrEqual(0);
    expect(card!.y).toBeGreaterThanOrEqual(step!.y + step!.height);
  }
  await page.locator(".lead-panel").getByRole("button", { name: "Work by hand instead" }).click();
  await expect(tabs.getByRole("tab", { name: /^Style\b/ })).toHaveAttribute("aria-selected", "true");
});
