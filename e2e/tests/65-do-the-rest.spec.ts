import { test, expect } from "./fixtures";
import type { APIRequestContext, Page, Route } from "@playwright/test";
import { readFileSync } from "node:fs";
import { mockChat } from "./chatMocks";
import { API_BASE, TOKEN, openProject, openProjectTab, writeFixtureMedia } from "./helpers";

// "Do the rest for me" (D0242, WP9; D0245) and the journey review's M1 and M7. The run home has no chat model: a run
// that needs the writer later (here, for the shots) is refused before it picks anything (design review B1), even when
// the screen was told a writer is loaded. The "Writer's pick" mark is read from the project as a run leaves it; the
// running and finished states are served by a mock of the lead's snapshot.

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

test("a run that needs the writer is refused before any pick when no chat model is loaded", async ({ page, request }) => {
  const film = await seed(request, "Rest Real Film");
  // The screen is told a writer is loaded and every model is in, so the dialog lets Start through; the backend has none.
  await mockChat(page, { host: "mac", thread: false });
  await page.route(`**/api/storyboard/projects/${film.id}/lead/ready`, (route) => route.fulfill({ json: {
    lines: [{ id: "pictures", level: "ok", code: "keeps-look", model: "Iris-3B" }, { id: "clips", level: "ok", code: "safe", model: "Wan 2.2" },
      { id: "music", level: "ok", code: "ok", model: "ACE-Step 1.5" }],
    resolutions: {}, roomGb: 24, lookModels: [], canStart: true,
  } }));
  await openProject(page, "Rest Real Film", "Overview");
  await doTheRest(page).click();
  const dialog = page.getByTestId("rest-dialog");
  await expect(dialog.locator('[data-step="style"]')).toContainText("picks the first picture made");
  await expect(dialog.locator('[data-step="cast"]')).toContainText("picks the first picture made");
  await dialog.getByRole("button", { name: "Start", exact: true }).click();
  await expect(header(page).getByRole("alert")).toContainText("No chat model is loaded. Load one first: it is the writer.");
  await page.waitForTimeout(1500);
  const saved = await load(request, film.id);
  expect(saved.flow?.writerPicks ?? []).toHaveLength(0);
  expect(saved.references.styles[0].picked).toBeNull();
  expect(saved.references.characters[0].picked).toBeNull();
  await expect(page.getByTestId("lead-status")).toHaveCount(0);
});

test("the Writer's pick mark: on the picture the run picked, and gone once the owner picks another", async ({ page, request }) => {
  const film = await seed(request, "Rest Mark Film");
  const style = film.references.styles[0];
  // The project as a run leaves it: the first picture picked and marked.
  const picked = await post(request, `/api/storyboard/projects/${film.id}/ops`, {
    revision: film.revision, op: "pick_candidate", args: { refId: style.id, candidateId: style.candidates[0].id },
  });
  let marked = true;
  await page.route(`**/api/storyboard/projects/${film.id}`, async (route: Route) => {
    if (route.request().method() !== "GET" || !marked) return route.fallback();
    const response = await route.fetch();
    const body = (await response.json()) as { project: Film };
    body.project.flow = { ...(body.project.flow ?? {}), writerPicks: [style.candidates[0].id] };
    await route.fulfill({ response, json: body });
  });
  expect(picked.references.styles[0].picked).toBe(style.candidates[0].id);
  await openProject(page, "Rest Mark Film", "Style");
  const step = page.locator("[data-flow-step=style]");
  await expect(step.locator(".flow-tile.is-picked").getByTestId("writer-pick")).toHaveText("Writer's pick");
  await expect(step.getByTestId("writer-pick")).toHaveCount(1);
  marked = false;
  await step.getByRole("button", { name: "Picture 2", exact: true }).click();
  await expect(step.getByRole("button", { name: "Picture 2, picked" })).toBeVisible();
  await expect(step.getByTestId("writer-pick")).toHaveCount(0);
});

test("with no chat model a film with no cast has its cast skipped in the plan, not written", async ({ page, request }) => {
  let film = await post(request, "/api/storyboard/projects", { name: "Rest No Cast Film", defaults: {} });
  const op = async (opName: string, args: Record<string, unknown>) => {
    film = await post(request, `/api/storyboard/projects/${film.id}/ops`, { revision: film.revision, op: opName, args });
  };
  await op("set_plan", { brief: "A lighthouse keeper keeps the light on through a storm." });
  await op("add_reference", { kind: "style", name: "", description: "foggy blue dawn" });
  // The plan the header reads: with no chat model to write a cast (D0244), the cast is skipped for this run.
  const lead = await request.get(`${API_BASE}/api/storyboard/projects/${film.id}/lead`, { headers });
  const rest = ((await lead.json()) as { rest: { steps: Array<{ id: string; state: string }> } }).rest;
  expect(rest.steps.find((s) => s.id === "cast")?.state).toBe("skipped");
  await openProject(page, "Rest No Cast Film", "Overview");
  await doTheRest(page).click();
  const dialog = page.getByTestId("rest-dialog");
  await expect(dialog.locator('[data-step="cast"]')).toHaveCount(0);
  await expect(dialog.locator('[data-step="style"]')).toContainText("makes 1 picture and picks it");
  await expect(dialog.getByRole("button", { name: "Start", exact: true })).toBeDisabled();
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

test("a new film starts at Style: the step line keeps Back and Next on Overview, and a stopped run's card sits under it", async ({ page, request }) => {
  const film = await post(request, "/api/storyboard/projects", { name: "Rest Order Film", defaults: {} });
  await post(request, `/api/storyboard/projects/${film.id}/ops`, {
    revision: film.revision, op: "set_plan", args: { brief: "A tea shop at dawn." },
  });
  const posts: string[] = [];
  const state = { stopped: false };
  await mockLead(page, film.id, () => state.stopped
    ? { run: restRun({ projectId: film.id, state: "stopped", phase: "stopped", stopCode: "user_stopped", turnRunning: false, grant: null }),
        rest: { current: "style", steps: [{ id: "style", state: "todo" }] } }
    : { rest: { current: "style", steps: [{ id: "style", state: "todo" }] } }, posts);
  await openProject(page, "Rest Order Film", "Overview");
  const tabs = page.getByRole("tablist", { name: "Project" });
  await expect(tabs.locator(".stage-rail__step.is-current")).toContainText("Style");
  const rail = page.locator(".project-shell__top > .stage-rail");
  await expect(rail.locator(".stage-rail__panel").first()).toContainText("Step 1 of 8");
  await expect(rail.getByRole("button", { name: "Next: Style" })).toBeVisible();
  // No run yet: no card, and nothing of the retired lead column.
  await expect(page.getByTestId("lead-status")).toHaveCount(0);
  await expect(page.locator(".lead-panel")).toHaveCount(0);
  state.stopped = true;
  await expect(rail.locator(".project-shell__run-card").getByTestId("lead-status")).toContainText("Paused: you stopped it.", { timeout: 15_000 });
  // The card sits under the step line, never on top of it, at a wide and a narrow window, and Next stays.
  for (const width of [1400, 900]) {
    await page.setViewportSize({ width, height: 900 });
    const step = await rail.locator(".stage-rail__panel").first().boundingBox();
    const card = await rail.locator(".project-shell__run-card").boundingBox();
    expect(step && card, `both boxes at ${width} px`).toBeTruthy();
    const overlap = Math.min(step!.y + step!.height, card!.y + card!.height) - Math.max(step!.y, card!.y);
    expect(overlap, `step line and run card overlap at ${width} px`).toBeLessThanOrEqual(0);
    expect(card!.y).toBeGreaterThanOrEqual(step!.y + step!.height);
    await expect(rail.getByRole("button", { name: "Next: Style" })).toBeVisible();
  }
  await rail.getByRole("button", { name: "Next: Style" }).click();
  await expect(tabs.getByRole("tab", { name: /^Style\b/ })).toHaveAttribute("aria-selected", "true");
  await expect(rail.locator(".project-shell__run-card")).toBeVisible();
});
