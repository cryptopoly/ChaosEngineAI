import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page, Route } from "@playwright/test";
import { mockChat } from "./chatMocks";
import { test, expect } from "./fixtures";
import { API_BASE, SHOTS_DIR, TOKEN, goToProjects, openApp, openChatSettings, openProject, openProjectTab, openTab, seedProject } from "./helpers";

// The lead's engine as "Do the rest for me" runs it (D0245: design review B1, B2 and M6). The run's backend has no
// model, so the real routes answer "nothing installed"; the run's working states are served by route mocks of the
// lead's snapshot: the screen only ever reads that snapshot.
// Checked: the confirm dialog (the steps left and what each makes, the models, the time, the render grant, Start and
// Cancel, and the pre-flight that turns Start off while a needed model is missing, with its fix); the writer's chip;
// no lead card, Start the lead or Ask the lead on any step, the Board or the Projects page; the run's own card under
// the step line, whose Back and Next stay on every step, in each state (rendering with Stop, a pause with the one
// button that solves it, a stop put away, finished with Export); nothing heavy starting while it works; Chat never
// listing the lead's thread; an old Studio thread; leaving, Chat and reloading mid-run; the backend going away.

const SHOTS = process.env.LEAD_SHOTS ?? path.join(SHOTS_DIR, "project-lead");
const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
const SIZES = [
  { name: "1400", width: 1400, height: 920 },
  { name: "1100", width: 1100, height: 760 },
  { name: "375", width: 375, height: 812 },
];

async function shoot(page: Page, name: string) {
  mkdirSync(SHOTS, { recursive: true });
  await page.screenshot({ path: path.join(SHOTS, `${name}.png`), animations: "disabled" });
}

async function sideways(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
}

// As the backend sends it: a stopped run has no grant any more, and says how it worked in `lastGrant`.
const run = (over: Record<string, unknown> = {}) => ({
  runId: "kg-1", sessionId: "lead-x", state: "running", phase: "turn", nudges: 2, cap: 20, goal: "g", projectId: "x",
  startedAt: 1, updatedAt: 2, noProgress: 0, stopCode: null, stopReason: null, stopDetail: null, stoppedAt: null,
  resumable: true, gpuMode: "auto", turnRunning: true, pendingPlans: 0, messageCount: 2, job: "rest",
  ...(over.state === "stopped"
    ? { grant: null, lastGrant: { mode: "auto", hours: 2 } }
    : { grant: { mode: "auto", until: 9, secondsLeft: 5 * 3600 + 40 * 60 }, lastGrant: null }),
  ...over,
});

const REST = {
  current: "clips",
  steps: [{ id: "style", state: "done" }, { id: "cast", state: "skipped" }, { id: "shots", state: "done" }, { id: "pictures", state: "done" },
    { id: "clips", state: "todo" }, { id: "timeline", state: "skipped" }],
};
const stopped = (stopCode: string, over: Record<string, unknown> = {}) =>
  ({ run: run({ state: "stopped", phase: "stopped", stopCode, turnRunning: false, ...over }) });

type Snapshot = Record<string, unknown>;
const STATES: Record<string, () => Snapshot> = {
  rendering: () => ({
    run: run({ phase: "gpu_swap" }), resting: true,
    job: { id: "job-1", kind: "video", label: "clips", state: "running", progress: { phase: "clip 2 of 3", step: 12, totalSteps: 30, etaSeconds: 380 } },
  }),
  working: () => ({ run: run(), turn: { running: true, plans: [], partial: { text: "Looking at the shots", reasoning: "", toolCalls: [] } } }),
  paused: () => stopped("user_stopped"),
  restart: () => stopped("app_restart", { lastGrant: null }),
  sizeRefused: () => stopped("needs_owner", {
    stopDetail: "storyboard_project edit: The film's size, shape and frame rate are the owner's choice; you may not change them.",
  }),
  reloadFailed: () => stopped("gpu_reload_failed", { stopDetail: "RuntimeError: [metal] Command buffer execution failed: Insufficient Memory" }),
  noModel: () => stopped("model_unavailable", { stopDetail: "No chat model is loaded." }),
  finished: () => ({ ...stopped("complete_rest"), notes: [{ code: "cast-words", shots: 2 }, { code: "tries", shot: 1, tries: 3 }], rest: { current: null, steps: REST.steps.map((s) => ({ ...s, state: s.state === "todo" ? "done" : s.state })) } }),
};

/** Serve this project's lead snapshot from a mock; `current.state` can change while the page is open. */
async function mockLead(page: Page, projectId: string, current: { state: keyof typeof STATES | "real" }, posts: string[] = []) {
  await page.route(`**/api/storyboard/projects/${projectId}/lead**`, async (route: Route) => {
    const url = new URL(route.request().url());
    if (current.state === "real" || url.pathname.endsWith("/ready")) return route.fallback();
    if (route.request().method() === "POST") posts.push(url.pathname.split("/lead/")[1] ?? "");
    await route.fulfill({ json: {
      projectId, sessionId: `lead-${projectId}`, messageCount: 2, messages: [], resting: false, job: null, notes: [],
      turn: { running: false, plans: [], partial: null }, kept: [], rest: REST, ...STATES[current.state](),
    } });
  });
}

const READY_OK = {
  lines: [
    { id: "pictures", level: "ok", code: "keeps-look", model: "Iris-3B" },
    { id: "clips", level: "ok", code: "safe", model: "Wan 2.2" },
    { id: "music", level: "ok", code: "ok", model: "ACE-Step 1.5" },
  ],
  resolutions: { "480p": { level: "safe", needGb: 8 }, "720p": { level: "safe", needGb: 12 }, "1080p": { level: "tight", needGb: 21 }, "1440p": { level: "wontfit", needGb: 40 }, "2160p": { level: "wontfit", needGb: 70 } },
  roomGb: 24, lookModels: [{ id: "iris", name: "Iris-3B" }], canStart: true,
};
const READY_WONTFIT = {
  ...READY_OK,
  lines: [READY_OK.lines[0], { id: "clips", level: "stop", code: "wontfit", model: "Wan 2.2", fitsAt: "720p" }, READY_OK.lines[2]],
  canStart: false,
};

async function mockReady(page: Page, projectId: string, body: unknown) {
  await page.route(`**/api/storyboard/projects/${projectId}/lead/ready`, (route) => route.fulfill({ json: body }));
}

const card = (page: Page) => page.locator(".project-shell__run-card");
const statusLine = (page: Page) => page.getByTestId("lead-status");
const stepLine = (page: Page) => page.locator(".project-shell__top > .stage-rail .stage-rail__panel").first();
const header = (page: Page) => page.locator(".project-shell__actions");
const doTheRest = (page: Page) => header(page).getByRole("button", { name: /Do the rest for me/ });
const dialog = (page: Page) => page.getByTestId("rest-dialog");

/** Nothing of the retired lead column, its card or its buttons is on the page (design review B2). */
async function noLead(page: Page) {
  for (const css of [".lead-panel", ".lead-card", ".lead-setup", ".lead-thread", ".flow-shots__aside", ".plan-tab__aside"]) {
    await expect(page.locator(css)).toHaveCount(0);
  }
  for (const name of [/^Start the lead/, /^Ask the lead/, /^Work by hand/]) await expect(page.getByRole("button", { name })).toHaveCount(0);
}

/** The step line keeps its place, its sentence and its Back and Next (design review M6). */
async function stepLineKept(page: Page) {
  await expect(stepLine(page)).toContainText(/Step \d of 8/);
  await expect(page.locator(".project-shell__top .stage-rail__next")).toBeVisible();
  const step = await stepLine(page).boundingBox();
  const box = await card(page).boundingBox();
  if (step && box) expect(box.y, "the run card is under the step line").toBeGreaterThanOrEqual(step.y + step.height - 1);
}

for (const size of SIZES) {
  test.describe(`${size.width} x ${size.height}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } });

    test("Do the rest asks first: nothing installed says what is missing, with its fix, and Start is off", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Rest Empty ${size.name}`, shots: 2, prompt: "A red fox on a frozen lake" });
      const starts: string[] = [];
      page.on("request", (r) => { if (r.method() === "POST" && r.url().includes("/lead/start")) starts.push(r.url()); });
      await openProject(page, project.name, "Overview");
      await noLead(page);
      await expect(header(page).getByTestId("writer-chip")).toHaveText("No writer");
      await doTheRest(page).click();
      await expect(dialog(page)).toBeVisible();
      await expect(page.getByRole("dialog", { name: "Do the rest for me" })).toBeVisible();
      await expect(dialog(page).locator('[data-step="pictures"]')).toContainText("2 pictures, one a shot");
      await expect(dialog(page).locator('[data-step="clips"]')).toContainText("2 clips");
      await expect(dialog(page).locator(".flow-rest-dialog__models")).toContainText("Writernone");
      await expect(dialog(page)).toContainText("Renders are approved for up to 2 hours.");
      const problems = dialog(page).locator(".flow-rest-dialog__problems");
      await expect(problems).toContainText("No chat model is installed. The writer needs one.");
      await expect(problems).toContainText("No picture model is installed.");
      await expect(problems).toContainText("No clip model is installed.");
      await expect(dialog(page).getByRole("button", { name: "Start", exact: true })).toBeDisabled();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-dialog-nothing-installed`);
      // Cancel closes it and nothing was sent.
      await dialog(page).getByRole("button", { name: "Cancel" }).click();
      await expect(dialog(page)).toHaveCount(0);
      expect(starts).toHaveLength(0);
      // The fix opens Chat Models, and the page leads back to the film.
      await doTheRest(page).click();
      await dialog(page).getByRole("button", { name: "Get a chat model" }).click();
      const back = page.getByRole("button", { name: `Back to ${project.name}` });
      await expect(back).toBeVisible();
      await back.click();
      await expect(page.locator(".project-shell")).toBeVisible();
      expect(starts).toHaveLength(0);
    });

    test("all clear: the dialog shows the steps, models, times and grant, and Start sends the rest's run", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Rest Clear ${size.name}`, shots: 2, takes: 1 });
      await mockReady(page, project.id, READY_OK);
      await mockChat(page, { host: "mac", thread: false });
      const bodies: Record<string, unknown>[] = [];
      await page.route(`**/api/storyboard/projects/${project.id}/lead/start`, async (route) => {
        bodies.push(route.request().postDataJSON());
        await route.fulfill({ json: {
          projectId: project.id, sessionId: `lead-${project.id}`, messageCount: 0, messages: [], resting: false, job: null, notes: [],
          turn: { running: false, plans: [], partial: null }, run: run(), rest: REST,
        } });
      });
      await openProject(page, project.name, "Overview");
      await expect(header(page).getByTestId("writer-chip")).toHaveText("Writer: Mock Chat 8B");
      await doTheRest(page).click();
      const models = dialog(page).locator(".flow-rest-dialog__models");
      await expect(models).toContainText("WriterMock Chat 8B");
      await expect(models).toContainText("PicturesIris-3B");
      await expect(models).toContainText("ClipsWan 2.2");
      await expect(dialog(page).locator(".flow-rest-dialog__problems")).toHaveCount(0);
      // Each step's time, from the estimate routes, once they answer; the writing has none of its own.
      await expect(dialog(page).locator('[data-step="clips"]')).not.toContainText("working it out", { timeout: 15_000 });
      await expect(dialog(page).locator(".flow-rest-dialog__total")).not.toContainText("working it out");
      const start = dialog(page).getByRole("button", { name: "Start", exact: true });
      await expect(start).toBeEnabled();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-dialog-all-clear`);
      await start.click();
      await expect.poll(() => bodies.length).toBe(1);
      expect(bodies[0]).toMatchObject({ grant: "auto", hours: 2, job: "rest" });
      await expect(dialog(page)).toHaveCount(0);
    });

    test("the run's card sits under the step line on every step: rendering with Stop, a pause, put away", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Rest Card ${size.name}`, shots: 3, takes: 1 });
      const current: { state: keyof typeof STATES | "real" } = { state: "rendering" };
      const posts: string[] = [];
      await mockLead(page, project.id, current, posts);
      await openProject(page, project.name, "Pictures");
      await expect(statusLine(page)).toContainText("Making clip 2 of 3 · about 6 min left. The writer is resting.");
      await expect(statusLine(page)).toContainText("Keeps going by itself · 5 h 40 min left.");
      await expect(header(page)).toContainText("Doing the rest · Clips");
      // A screen reader is told the sentence alone: the minutes left and the buttons are outside the live region.
      const said = statusLine(page).locator("[aria-live]");
      await expect(said).toHaveCount(1);
      await expect(said).toHaveText("Do the rest · Making clip 2 of 3. The writer is resting.");
      await stepLineKept(page);
      await noLead(page);
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-card-rendering`);
      for (const tab of ["Overview", "Cast", "Shots", "Timeline", "Export"] as const) {
        await openProjectTab(page, tab);
        await expect(card(page).getByRole("button", { name: "Stop" })).toBeVisible();
        await noLead(page);
      }
      await openProjectTab(page, "Board");
      await noLead(page);
      await openProjectTab(page, "Pictures");
      await card(page).getByRole("button", { name: "Stop" }).click();
      await expect.poll(() => posts).toContain("stop");

      // Stopped: one sentence and Carry on, and the step line's Back and Next stay (M6).
      current.state = "paused";
      await expect(statusLine(page)).toContainText("Paused: you stopped it.", { timeout: 15_000 });
      await expect(card(page).getByRole("button", { name: "Stop" })).toHaveCount(0);
      await stepLineKept(page);
      await expect(page.locator(".project-shell__top .stage-rail__back")).toBeVisible();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-card-paused`);
      await card(page).getByRole("button", { name: "Carry on", exact: true }).click();
      await expect.poll(() => posts).toContain("start");
      // Put away: the card goes, the step line stays.
      await card(page).getByRole("button", { name: "Dismiss" }).click();
      await expect(card(page)).toHaveCount(0);
      await expect(stepLine(page)).toContainText(/Step \d of 8/);
    });

    test("a pause offers the button that solves it: the size that fits, loading the chat model, getting one", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Rest Pause ${size.name}`, shots: 2, takes: 1 });
      const set = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, {
        headers, data: { revision: (await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json()).project.revision,
          op: "edit_project", args: { defaults: { width: 1920, height: 1080, resolution: "1080p" } } },
      });
      expect(set.ok(), `edit_project -> ${set.status()}`).toBeTruthy();
      const current: { state: keyof typeof STATES | "real" } = { state: "sizeRefused" };
      await mockLead(page, project.id, current);
      await mockReady(page, project.id, READY_WONTFIT);
      await openProject(page, project.name, "Cast");
      await expect(statusLine(page)).toContainText("Paused: 1080p does not fit.");
      // Words written for the model are not the owner's text.
      await expect(page.getByText("you may not change them")).toHaveCount(0);
      await expect(card(page).getByRole("button", { name: "Carry on", exact: true })).toHaveCount(0);
      await shoot(page, `${size.name}-card-size`);
      await card(page).getByRole("button", { name: "Use 720p" }).click();
      await expect.poll(async () => (await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json()).project.defaults.resolution).toBe("720p");

      current.state = "reloadFailed";
      await expect(statusLine(page)).toContainText("Paused: the chat model did not load again.", { timeout: 15_000 });
      await expect(card(page).getByRole("button", { name: "Load the model again" })).toBeVisible();
      await expect(statusLine(page)).toContainText("Command buffer execution failed: Insufficient Memory"); // why (ST-9)

      // No model and no render behind it: never "after the render" (design review B1), and the fix is to get one.
      current.state = "noModel";
      await expect(statusLine(page)).toContainText("Paused: no chat model is installed.", { timeout: 15_000 });
      await expect(page.getByText("could not be loaded again after the render")).toHaveCount(0);
      await expect(statusLine(page)).not.toContainText("again");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-card-no-model`);
      await card(page).getByRole("button", { name: "Get a chat model" }).click();
      await expect(page.getByRole("button", { name: `Back to ${project.name}` })).toBeVisible();
    });

    test("finished: the card says so with Export, lists the run's notes with links, and stays put away once dismissed", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Rest Done ${size.name}`, shots: 2, takes: 1 });
      // The project as the run left it: its picture marked Writer's pick.
      await page.route(`**/api/storyboard/projects/${project.id}`, async (route: Route) => {
        if (route.request().method() !== "GET") return route.fallback();
        const response = await route.fetch();
        const body = (await response.json()) as { project: { flow?: Record<string, unknown>; shots: Array<{ takes: Array<{ id: string }> }> } };
        body.project.flow = { ...(body.project.flow ?? {}), writerPicks: [body.project.shots[0].takes[0].id] };
        await route.fulfill({ response, json: body });
      });
      await mockLead(page, project.id, { state: "finished" });
      await openProject(page, project.name, "Timeline");
      await expect(statusLine(page)).toContainText("Everything before Export is done.");
      await expect(doTheRest(page)).toBeDisabled();
      const notes = card(page).getByTestId("run-notes");
      await notes.getByText("2 notes").click(); // folded (ST-17)
      await expect(notes).toContainText("2 pictures were made without the cast picture: the pictures model cannot use one.");
      await expect(notes).toContainText("Shot 1 took 3 tries.");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-card-finished`);
      await card(page).getByTestId("run-picks").getByRole("button", { name: "Pictures (1)" }).click();
      await expect(page.locator("#project-panel-pictures")).toBeVisible();
      await card(page).getByRole("button", { name: "Export" }).click();
      await expect(page.locator("#project-panel-export")).toBeVisible();
      await expect(card(page).getByRole("button", { name: "Export" })).toHaveCount(0); // it is open (ST-16)
      // Put away: it stays away for this run after a reload.
      await card(page).getByRole("button", { name: "Dismiss" }).click();
      await expect(card(page)).toHaveCount(0);
      await page.reload();
      await expect(doTheRest(page)).toBeDisabled({ timeout: 20_000 });
      await expect(card(page)).toHaveCount(0);
    });

    test("while the lead renders, nothing else heavy starts in the project and editing stays possible", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Rest Hold ${size.name}`, shots: 3, takes: 1 });
      const current: { state: keyof typeof STATES | "real" } = { state: "rendering" };
      await mockLead(page, project.id, current);
      await openProject(page, project.name, "Pictures");
      const note = page.locator(".lead-hold-note");
      await expect(note).toContainText("While Do the rest works, making, exporting and loading a chat model are off.");
      const pictures = page.locator("#project-panel-pictures");
      // Making is off, with the lead's reason as the title; a shot's editor still opens, so editing stays possible.
      const more = pictures.getByRole("button", { name: "More pictures" }).first();
      await expect(more).toBeDisabled();
      await expect(more).toHaveAttribute("title", "Do the rest is making clip 2 of 3.");
      await expect(pictures.getByRole("button", { name: "More settings" }).first()).toBeEnabled();
      await expect(pictures.getByRole("button", { name: "Write the words" })).toBeEnabled();
      await shoot(page, `${size.name}-hold-drafts`);
      await openProjectTab(page, "Export");
      await expect(page.getByRole("button", { name: /^Export (MP4|anyway)/ })).toBeDisabled();
      // The chat model is only put down for the render: no amber notice, no Load.
      await openProjectTab(page, "Shots");
      await expect(page.getByText("No chat model is loaded.")).toHaveCount(0);
      await expect(page.locator(".plan-model")).toContainText("Do the rest is using the chat model.");
      await expect(page.getByRole("button", { name: "Redo all shots" })).toBeDisabled();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-hold-shots`);
      // Once the lead stops, the starts are back.
      current.state = "paused";
      await expect(note).toHaveCount(0, { timeout: 15_000 });
    });

    test("the Projects page's Start opens Overview with the brief filled in, and no lead", async ({ page }) => {
      await goToProjects(page);
      await noLead(page);
      const brief = `A fox crosses a frozen lake at dawn, ${size.name}. Three shots.`;
      await page.locator(".start-film__brief").fill(brief);
      await page.locator(".start-film").getByRole("button", { name: "Start", exact: true }).click();
      await expect(page.locator("#project-panel-overview")).toBeVisible();
      await expect(page.getByRole("region", { name: "Your film" }).getByRole("textbox", { name: "Brief" })).toHaveValue(brief);
      await noLead(page);
      await expect(statusLine(page)).toHaveCount(0);
      await expect(stepLine(page)).toContainText("Step 1 of 8");
      await expect(doTheRest(page)).toBeEnabled();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-overview-from-start`);
    });

    test("Chat has no Studio or Keep going, and a lead's thread is not in its list", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Hidden ${size.name}` });
      // Reading the lead makes its thread in the backend.
      const lead = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}/lead`, { headers })).json();
      expect(lead.sessionId).toBe(`lead-${project.id}`);
      const workspace = await (await request.get(`${API_BASE}/api/workspace`, { headers })).json();
      expect((workspace.chatSessions as Array<{ id: string }>).some((s) => s.id.startsWith("lead-"))).toBe(false);
      await openApp(page);
      await openTab(page, "Chat", "Chat");
      await expect(page.locator(".composer")).toBeVisible();
      await expect(page.locator(".composer")).not.toContainText("Keep going");
      await expect(page.locator(".composer")).not.toContainText("Studio");
      await shoot(page, `${size.name}-chat-composer`);
      await openChatSettings(page);
      const dialog = page.getByRole("dialog", { name: "Chat settings" });
      await expect(dialog).not.toContainText("Studio");
      await expect(dialog).not.toContainText("Keep going");
      await shoot(page, `${size.name}-chat-settings`);
      await expect(page.getByText(project.name)).toHaveCount(0);
    });

    test("an old Studio thread opens in Chat with its cards and a banner to its project", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Old Thread ${size.name}`, shots: 1 });
      await mockChat(page, { host: "mac", threadOverrides: { title: "Harbour advert", messages: [
        { role: "user", text: "Make a short advert for the harbour cafe.", metrics: null },
        { role: "assistant", text: "The storyboard is ready: three shots.", metrics: null, toolCalls: [
          { id: "c1", name: "storyboard_project", arguments: { project_id: project.id }, result: "{}", elapsed: 0.2, renderAs: "studio", data: { projectId: project.id } },
        ] },
        { role: "user", text: "Keep going (automatic message 2 of 20 from the app, not from the user).\nNext step: render the clips.", keepGoing: { nudge: 2, cap: 20 }, metrics: null },
        { role: "assistant", text: "(Reached maximum tool-use iterations)", metrics: null },
      ] } });
      await openApp(page);
      await openTab(page, "Chat", "Chat");
      const banner = page.locator(".chat-studio-banner");
      await expect(banner).toContainText("This chat used the Studio tools. They now work inside a project, where Do the rest for me makes the film.");
      await expect(page.locator(".message-bubble--keep-going")).toContainText("Next step: render the clips.");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-old-studio-thread`);
      await banner.getByRole("button", { name: "Open its project" }).click();
      await expect(page.locator(".workspace-header").getByRole("heading", { name: project.name, exact: true })).toBeVisible();
      await expect(page.locator("#project-panel-overview")).toBeVisible();
      // The chat's first message is offered as the project's brief in Your film; nothing is saved until Use this.
      const film = page.getByRole("region", { name: "Your film" });
      const offer = film.getByRole("region", { name: "From your Studio chat" });
      await expect(offer).toContainText("Make a short advert for the harbour cafe.");
      await expect(film.getByRole("textbox", { name: "Brief" })).toHaveValue("");
      await offer.getByRole("button", { name: "Use this" }).click();
      await expect(film.getByRole("textbox", { name: "Brief" })).toHaveValue("Make a short advert for the harbour cafe.");
      await expect(offer).toHaveCount(0);
    });
  });
}

test.describe("runs that outlive the screen", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("leaving the project, opening Chat and reloading the window mid-run all come back to the same run", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Rest Mid Run", shots: 2, takes: 1 });
    const other = await seedProject(request, { name: "Rest Other Film", shots: 1 });
    await mockLead(page, project.id, { state: "working" });
    await openProject(page, project.name, "Overview");
    await expect(statusLine(page)).toContainText("Working out the next step");
    // Chat mid-run: nothing of the run shows there, and Chat's own box is free.
    await openTab(page, "Chat", "Chat");
    await expect(page.locator(".composer")).toBeVisible();
    await expect(statusLine(page)).toHaveCount(0);
    // Another project in between has no run, so no card.
    await openProject(page, other.name, "Overview");
    await expect(statusLine(page)).toHaveCount(0);
    await expect(header(page)).not.toContainText("Doing the rest");
    // Back, then a window reload: the same run is there again.
    await openProject(page, project.name, "Overview");
    await expect(statusLine(page)).toContainText("Working out the next step");
    await page.reload();
    await expect(statusLine(page)).toContainText("Working out the next step", { timeout: 20_000 });
    await expect(header(page)).toContainText("Doing the rest · Clips");
  });

  test("the backend going away mid-run shows no error wall, and the run comes back as paused with Carry on", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Rest Restart", shots: 2, takes: 1 });
    const current: { state: keyof typeof STATES | "real" } = { state: "working" };
    let down = false;
    await mockLead(page, project.id, current);
    // Registered last, so it is asked first: while "down" the snapshot cannot be read at all.
    await page.route(`**/api/storyboard/projects/${project.id}/lead**`, async (route) => {
      if (down && !new URL(route.request().url()).pathname.endsWith("/ready")) return route.abort("connectionrefused");
      return route.fallback();
    });
    await openProject(page, project.name, "Overview");
    await expect(statusLine(page)).toContainText("Working out the next step");
    down = true;
    await page.waitForTimeout(3000);
    await expect(page.locator(".project-shell .callout.error")).toHaveCount(0);
    current.state = "restart";
    down = false;
    await expect(statusLine(page)).toContainText("Paused: the app was closed.", { timeout: 20_000 });
    await expect(card(page).getByRole("button", { name: "Carry on", exact: true })).toBeVisible();
  });
});
