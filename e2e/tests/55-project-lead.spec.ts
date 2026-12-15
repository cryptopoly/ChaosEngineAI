import { mkdirSync } from "node:fs";
import path from "node:path";
import type { Page, Route } from "@playwright/test";
import { mockChat } from "./chatMocks";
import { test, expect } from "./fixtures";
import { API_BASE, SHOTS_DIR, TOKEN, openApp, openChatSettings, openProject, openProjectTab, openTab, seedProject } from "./helpers";

// The project lead (D0230). The run's backend has no model, so the real routes answer "nothing installed" and the
// lead's working states are served by route mocks of its own snapshot: the screen only ever reads that snapshot.
// Checked: the setup list and Start in three conditions; the lead column asking for approval, resting while a
// render runs, asking a question, paused and finished; the one status line with Stop on other tabs; the small
// lead card on Plan and the Board; a Chat with no Studio or Keep going whose list never shows a lead's thread;
// an old Studio thread in Chat with its banner; leaving the project, opening Chat and reloading the window mid-turn.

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
  resumable: true, gpuMode: "auto", turnRunning: true, pendingPlans: 0, messageCount: 2,
  ...(over.state === "stopped"
    ? { grant: null, lastGrant: { mode: "manual", hours: null } }
    : { grant: { mode: "manual", until: null, secondsLeft: null }, lastGrant: null }),
  ...over,
});

const THREAD = [
  { role: "user", text: "Keep going (automatic message 1 of 20 from the app, not from the user).\nThe owner pressed Start.", keepGoing: { nudge: 1, cap: 20, why: "start" } },
  { role: "assistant", text: "I read the brief. I will make the three pictures first, then the clips.", toolCalls: [
    { id: "t1", name: "storyboard_project", arguments: {}, result: "{}", elapsed: 0.1 },
    { id: "t2", name: "list_models", arguments: {}, result: "{}", elapsed: 0.1 },
  ] },
  { role: "user", text: "Keep the fox red in every shot." },
];

const PLAN = {
  planId: "plan-1", sessionId: "lead-x", status: "pending",
  items: [
    { callId: "c1", tool: "storyboard_generate", kind: "image", prompt: "A red fox steps onto the frozen lake", model: "Iris-3B", size: "1280x720", estimatedSeconds: 40, peakGb: 12 },
    { callId: "c2", tool: "storyboard_generate", kind: "image", prompt: "The fox looks back at the shore", model: "Iris-3B", size: "1280x720", estimatedSeconds: 40, peakGb: 12 },
  ],
  memory: { chatModel: "Mock Chat 8B", freeGb: 20, level: "ok", advice: null },
};

type Snapshot = Record<string, unknown>;
const STATES: Record<string, (id: string) => Snapshot> = {
  approval: () => ({ messages: THREAD.slice(0, 2), run: run({ phase: "awaiting_approval", pendingPlans: 1 }), turn: { running: true, plans: [PLAN], partial: null } }),
  rendering: () => ({
    messages: THREAD.slice(0, 2), run: run({ phase: "gpu_swap", grant: { mode: "auto", until: 9, secondsLeft: 5 * 3600 + 40 * 60 } }),
    turn: { running: false, plans: [], partial: null }, resting: true,
    job: { id: "job-1", kind: "video", label: "clips", state: "running", progress: { phase: "clip 2 of 3", step: 12, totalSteps: 30, etaSeconds: 380 } },
  }),
  question: () => ({
    messages: [...THREAD, { role: "assistant", text: "Should the lake be at dawn or at dusk? Dawn is colder and bluer, dusk is warmer." }],
    run: run({ state: "stopped", phase: "stopped", stopCode: "asked_owner", stopReason: "The lead asked a question.", turnRunning: false }),
  }),
  paused: () => ({ messages: THREAD, run: run({ state: "stopped", phase: "stopped", stopCode: "user_stopped", stopReason: "You stopped it.", turnRunning: false }) }),
  declined: () => ({ messages: THREAD, run: run({ state: "stopped", phase: "stopped", stopCode: "plan_declined", turnRunning: false }) }),
  // Stopped while it kept going by itself for 3 hours, and stopped by the app closing (how it worked is forgotten).
  pausedAuto: () => ({ messages: THREAD, run: run({ state: "stopped", phase: "stopped", stopCode: "user_stopped", turnRunning: false, lastGrant: { mode: "auto", hours: 3 } }) }),
  restart: () => ({ messages: THREAD, run: run({ state: "stopped", phase: "stopped", stopCode: "app_restart", turnRunning: false, lastGrant: null }) }),
  sizeRefused: () => ({
    messages: THREAD,
    run: run({ state: "stopped", phase: "stopped", stopCode: "needs_owner", turnRunning: false, stopReason: "The lead needs you.",
      stopDetail: "storyboard_project edit: The film's size, shape and frame rate are the owner's choice; you may not change them." }),
  }),
  reloadFailed: () => ({
    messages: THREAD,
    run: run({ state: "stopped", phase: "stopped", stopCode: "gpu_reload_failed", turnRunning: false, stopReason: "The chat model did not load again.",
      stopDetail: "RuntimeError: [metal] Command buffer execution failed: Insufficient Memory" }),
  }),
  finished: () => ({
    messages: [...THREAD, { role: "assistant", text: "The film is rendered: three shots, 12 seconds, with music." }],
    run: run({ state: "stopped", phase: "stopped", stopCode: "complete", stopReason: "The film looks finished.", turnRunning: false }),
    notes: [{ code: "cast-words", shots: 3 }, { code: "tries", shot: 2, tries: 3 }],
  }),
};

/** Serve this project's lead snapshot from a mock; `current.state` can change while the page is open. */
async function mockLead(page: Page, projectId: string, current: { state: keyof typeof STATES | "real" }, posts: string[] = [], bodies: Record<string, unknown>[] = []) {
  const kept: Snapshot[] = []; // what the owner writes while the lead rests, as the backend keeps it
  await page.route(`**/api/storyboard/projects/${projectId}/lead**`, async (route: Route) => {
    const url = new URL(route.request().url());
    if (current.state === "real" || url.pathname.endsWith("/ready")) return route.fallback();
    if (route.request().method() === "POST") {
      posts.push(url.pathname.split("/lead/")[1] ?? "");
      bodies.push({ route: url.pathname.split("/lead/")[1] ?? "", ...(route.request().postDataJSON() ?? {}) });
    }
    if (url.pathname.endsWith("/message") && current.state === "rendering") kept.push({ role: "user", text: route.request().postDataJSON().text });
    const body = STATES[current.state](projectId);
    const messages = (body.messages as unknown[]) ?? [];
    await route.fulfill({ json: {
      projectId, sessionId: `lead-${projectId}`, messageCount: messages.length, resting: false, job: null, notes: [],
      turn: { running: false, plans: [], partial: null }, kept: current.state === "rendering" ? kept : [], ...body, messages,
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
const READY_WARN = {
  ...READY_OK,
  lines: [
    { id: "pictures", level: "warn", code: "words-only", model: "FLUX.1-schnell" },
    { id: "clips", level: "warn", code: "tight", model: "Wan 2.2" },
    { id: "music", level: "warn", code: "missing" },
  ],
};

const READY_WONTFIT = {
  ...READY_OK,
  lines: [READY_OK.lines[0], { id: "clips", level: "stop", code: "wontfit", model: "Wan 2.2", fitsAt: "720p" }, READY_OK.lines[2]],
  canStart: false,
};

async function mockReady(page: Page, projectId: string, body: unknown) {
  await page.route(`**/api/storyboard/projects/${projectId}/lead/ready`, (route) => route.fulfill({ json: body }));
}

const panel = (page: Page) => page.locator(".lead-panel");
const statusLine = (page: Page) => page.getByTestId("lead-status");
const startLead = (page: Page) => panel(page).getByRole("button", { name: "Start the lead", exact: true });
const keepGoing = (page: Page) => panel(page).getByRole("radio", { name: /^Keep going by itself/ });
const askFirst = (page: Page) => panel(page).getByRole("radio", { name: /^Ask me first/ });

for (const size of SIZES) {
  test.describe(`${size.width} x ${size.height}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } });

    test("setup with nothing installed: each stop has its fix and Start is off", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Empty ${size.name}` });
      await openProject(page, project.name, "Overview");
      await expect(panel(page)).toContainText("Before we start");
      await expect(panel(page)).toContainText("No chat model is installed");
      await expect(panel(page).locator('[data-row="pictures"]')).toHaveAttribute("data-level", "stop");
      await expect(panel(page).locator('[data-row="clips"]')).toHaveAttribute("data-level", "stop");
      await expect(startLead(page)).toBeDisabled();
      await expect(panel(page).getByRole("button", { name: "Work by hand instead" })).toBeVisible();
      // 720p, 1080p and 4K are in view, in Your film beside the lead (studio flow, WP1).
      const sizes = page.getByRole("region", { name: "Your film" }).getByRole("radiogroup", { name: "Size" });
      for (const name of ["720p", "1080p", "4K"]) await expect(sizes.getByRole("radio", { name: new RegExp(`^${name}`) })).toBeVisible();
      // No chat box before the lead has started, and no status line promising work.
      await expect(panel(page).locator(".lead-panel__reply")).toHaveCount(0);
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-setup-nothing-installed`);
    });

    test("no chat model: the lead line names the one to get, Get opens Chat Models on it, and the page leads back to the film", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Pick ${size.name}` });
      await mockReady(page, project.id, {
        ...READY_OK,
        leadRecommended: {
          job: "film-lead", pick: "best", id: "ggml-org/Qwen4-35B-A3B-GGUF", name: "Qwen4 35B A3B", thin: false, tight: false,
          reason: "It led a whole test film by itself here, from the brief to the finished film.",
          installed: false, sizeGb: 32.9, gated: false, seconds: null, licence: null,
        },
      });
      await openProject(page, project.name, "Overview");
      const lead = panel(page).locator('[data-row="lead"]');
      await expect(lead).toContainText("Recommended: Qwen4 35B A3B. It led a whole test film by itself here");
      await expect(lead.getByRole("button")).toHaveCount(1);
      // One thing at a time: how the lead works is not asked while a line keeps Start off.
      await expect(panel(page)).not.toContainText("How should the lead work?");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await lead.scrollIntoViewIfNeeded();
      await shoot(page, `${size.name}-setup-lead-pick`);
      await lead.getByRole("button", { name: "Get Qwen4 35B A3B (32.9 GB)" }).click();
      const back = page.getByRole("button", { name: `Back to ${project.name}` });
      await expect(back).toBeVisible();
      await expect(page.getByRole("searchbox").or(page.getByPlaceholder(/Search/)).first()).toHaveValue("Qwen4 35B A3B");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-chat-models-from-film`);
      await back.click();
      await expect(panel(page)).toContainText("Before we start");
      await expect(page.getByRole("button", { name: `Back to ${project.name}` })).toHaveCount(0);
    });

    test("setup with warnings, then all clear", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Ready ${size.name}` });
      await mockReady(page, project.id, READY_WARN);
      await openProject(page, project.name, "Overview");
      await expect(panel(page)).toContainText("It cannot use a cast picture, so a character is described in words and may look different from shot to shot.");
      await expect(panel(page).locator('[data-row="pictures"]')).toHaveAttribute("data-level", "warn");
      await expect(panel(page)).toContainText("the film will have no music");
      await shoot(page, `${size.name}-setup-warnings`);
      await page.unroute(`**/api/storyboard/projects/${project.id}/lead/ready`);
      await mockReady(page, project.id, READY_OK);
      // A chat model that takes tools is loaded: every line is fine and Start is on.
      await mockChat(page, { host: "mac", thread: false });
      await page.reload();
      await expect(panel(page)).toContainText("It keeps a character's look from a cast picture.");
      await expect(panel(page)).toContainText("Project lead: Mock Chat 8B. It can use tools.");
      await expect(panel(page).locator('[data-row="clips"]')).toHaveAttribute("data-level", "ok");
      await expect(panel(page).locator('[data-level="stop"]')).toHaveCount(0);
      const sizes = page.getByRole("region", { name: "Your film" }).getByRole("radiogroup", { name: "Size" });
      await expect(sizes.getByRole("radio", { name: /^1080p/ })).toContainText("Tight");
      await expect(sizes.getByRole("radio", { name: /^4K/ })).toContainText("Will not fit");
      // Everything is fine, and Start still waits: the owner chooses how the lead works, with nothing chosen at first.
      await expect(panel(page)).toContainText("How should the lead work?");
      await expect(keepGoing(page)).not.toBeChecked();
      await expect(askFirst(page)).not.toBeChecked();
      await expect(startLead(page)).toBeDisabled();
      await expect(panel(page).locator("#lead-start-why")).toHaveText("Choose how the lead should work.");
      // Everything fits side by side here, so nothing is suggested.
      await expect(panel(page)).not.toContainText("Suggested on this computer");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-setup-all-clear`);
      await askFirst(page).check();
      await expect(startLead(page)).toBeEnabled();
      await expect(panel(page).locator("#lead-start-why")).toHaveCount(0);
      await startLead(page).scrollIntoViewIfNeeded();
      await shoot(page, `${size.name}-work-ask-first`);
      await keepGoing(page).check();
      await expect(askFirst(page)).not.toBeChecked();
      await expect(startLead(page)).toBeEnabled();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-work-keep-going`);
    });

    test("Keep going by itself: suggested when the chat model steps aside, sent with its hours, said in the header and changed there", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Work ${size.name}`, shots: 3, takes: 1 });
      await mockReady(page, project.id, { ...READY_OK, stepsAside: true });
      await mockChat(page, { host: "mac", thread: false });
      const current: { state: keyof typeof STATES | "real" } = { state: "real" };
      const posts: string[] = [];
      const bodies: Record<string, unknown>[] = [];
      await mockLead(page, project.id, current, posts, bodies);
      // Start itself: the lead is then at work on a render, with the time it was given.
      await page.route(`**/api/storyboard/projects/${project.id}/lead/start`, async (route) => {
        bodies.push({ route: "start", ...route.request().postDataJSON() });
        current.state = current.state === "real" ? "rendering" : current.state;
        const body = STATES.rendering(project.id);
        await route.fulfill({ json: {
          projectId: project.id, sessionId: `lead-${project.id}`, messageCount: 2, resting: false, job: null, notes: [], kept: [], ...body,
        } });
      });
      await openProject(page, project.name, "Overview");
      const first = panel(page).locator(".lead-work__choice").first();
      await expect(first).toContainText("Suggested on this computer");
      await expect(first).toContainText("The chat model is unloaded for each render and loaded again after it, so waiting for your OK each time adds up.");
      // Suggested is not chosen: Start still waits.
      await expect(keepGoing(page)).not.toBeChecked();
      await expect(startLead(page)).toBeDisabled();
      await keepGoing(page).check();
      await first.getByRole("spinbutton", { name: "Hours" }).fill("3");
      await expect(first).toContainText("for up to 3 hours");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await startLead(page).scrollIntoViewIfNeeded();
      await shoot(page, `${size.name}-work-suggested`);
      await startLead(page).click();
      await expect.poll(() => bodies.find((b) => b.route === "start")).toMatchObject({ grant: "auto", hours: 3 });
      // The header says how the lead works and how long is left; Change is beside it.
      const line = panel(page).locator(".lead-work-line");
      await expect(line).toContainText("Keeps going by itself, 5 h 40 min left", { timeout: 15_000 });
      await shoot(page, `${size.name}-work-line`);
      await line.getByRole("button", { name: "Change" }).click();
      await line.getByRole("radio", { name: /^Ask me first/ }).check();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-work-change`);
      await line.getByRole("button", { name: "Use this" }).click();
      await expect.poll(() => bodies.find((b) => b.route === "grant")).toMatchObject({ grant: "manual" });
      // Paused: Carry on keeps what the run had, and says which.
      current.state = "paused";
      const paused = panel(page).locator(".lead-panel__paused");
      await expect(paused).toContainText("It asks you first, as before.", { timeout: 15_000 });
      await expect(line).toContainText("Asks you first");
      await line.getByRole("button", { name: "Change" }).click();
      await line.getByRole("radio", { name: /^Keep going by itself/ }).check();
      await line.getByRole("button", { name: "Use this" }).click();
      await expect(paused).toContainText("It keeps going by itself, for up to 2 hours.");
      await paused.getByRole("button", { name: "Carry on", exact: true }).click();
      await expect.poll(() => bodies.filter((b) => b.route === "start").at(-1)).toMatchObject({ grant: "auto", hours: 2 });

      // A declined plan: its buttons are gone, so focus is in the reply box, where the owner says what to change.
      current.state = "declined";
      await expect(paused).toContainText("You declined the plan.", { timeout: 15_000 });
      await expect(panel(page).locator("#lead-reply")).toBeFocused();

      // A lead that kept going by itself and was stopped: Carry on keeps that, with the same hours, and says so.
      current.state = "pausedAuto";
      await expect(paused).toContainText("It keeps going by itself, for up to 3 hours. Change is at the top.", { timeout: 15_000 });
      await expect(line).toContainText("Keeps going by itself");
      await paused.getByRole("button", { name: "Carry on", exact: true }).click();
      await expect.poll(() => bodies.filter((b) => b.route === "start").at(-1)).toMatchObject({ grant: "auto", hours: 3 });

      // The app was closed while the lead worked: how it worked is not known, so Carry on asks first.
      current.state = "restart";
      await expect(paused).toContainText("The app closed while the lead was working.", { timeout: 15_000 });
      const carryOn = paused.getByRole("button", { name: "Carry on", exact: true });
      await expect(paused).toContainText("How should the lead work?");
      await expect(carryOn).toBeDisabled();
      await expect(line).toHaveCount(0);
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-carry-on-asks`);
      await paused.getByRole("radio", { name: /^Ask me first/ }).check();
      await carryOn.click();
      await expect.poll(() => bodies.filter((b) => b.route === "start").at(-1)).toMatchObject({ grant: "manual" });
    });

    test("Start on a film with a brief and no shots writes the shot list first, then starts the lead asking each step", async ({ page, request }) => {
      const created = await request.post(`${API_BASE}/api/storyboard/projects`, { headers, data: { name: `Lead Shots ${size.name}`, defaults: {} } });
      const project = (await created.json()).project as { id: string; name: string; revision: number };
      const briefed = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, {
        headers, data: { revision: project.revision, op: "set_plan", args: { brief: "A red fox crosses a frozen lake at dawn. Three shots." } },
      });
      expect(briefed.ok(), `set_plan -> ${briefed.status()}`).toBeTruthy();
      await mockReady(page, project.id, READY_OK);
      await mockChat(page, { host: "mac", thread: false });
      await page.route(`**/api/storyboard/projects/${project.id}/plan/propose`, async (route) => {
        // The planner takes a moment, as a model does: the line under the tabs says what the lead is at meanwhile.
        await new Promise((resolve) => setTimeout(resolve, 2500));
        await route.fulfill({ json: {
          model: "Mock Chat 8B", seconds: 4, sawPictures: false, note: "Three shots, twelve seconds.",
          shots: [
            { title: "The shore", stillPrompt: "A red fox at the edge of a frozen lake, dawn light", motionPrompt: "The fox steps onto the ice", seconds: 4 },
            { title: "The crossing", stillPrompt: "The fox mid-lake, long shadow", motionPrompt: "Slow walk, camera follows", seconds: 4 },
            { title: "The far side", stillPrompt: "The fox looks back from the far shore", motionPrompt: "It turns and leaves", seconds: 4 },
          ],
        } });
      });
      const starts: unknown[] = [];
      await page.route(`**/api/storyboard/projects/${project.id}/lead/start`, async (route) => {
        starts.push(route.request().postDataJSON());
        await route.fulfill({ json: {
          projectId: project.id, sessionId: `lead-${project.id}`, messageCount: 1, messages: THREAD.slice(0, 1), resting: false, job: null, notes: [],
          turn: { running: true, plans: [], partial: null }, run: run(),
        } });
      });
      await openProject(page, project.name, "Overview");
      // The brief is in Your film beside the lead (studio flow, WP1), not in the lead's column.
      const filmCard = page.getByRole("region", { name: "Your film" });
      await expect(filmCard.getByRole("textbox", { name: "Brief" })).toHaveValue(/^A red fox crosses a frozen lake at dawn\./);
      // One voice for the next step: on a new film's Overview the line under the tabs is the lead's, not "Write the
      // shots."
      await expect(statusLine(page)).toContainText("Lead · Waiting for you to check the setup.");
      await expect(statusLine(page).getByRole("button")).toHaveCount(0);
      await shoot(page, `${size.name}-voice-setup`);
      await askFirst(page).check();
      await startLead(page).click();
      await expect(statusLine(page)).toContainText("Lead · Writing the shots…");
      await expect(panel(page)).toContainText("Writing the shots…");
      await shoot(page, `${size.name}-voice-writing`);
      await expect(panel(page)).toContainText("Here is a shot list for your brief.");
      await expect(panel(page)).toContainText("The crossing");
      // The list and its buttons are in the lead column here, so the line has no button.
      await expect(statusLine(page)).toContainText("Lead · Has a shot list for you to check.");
      await expect(statusLine(page).getByRole("button")).toHaveCount(0);
      // What was chosen a moment ago is said in one line above the shot list, with Change: it is not asked again.
      await expect(panel(page).locator(".lead-work-line")).toContainText("Asks you first");
      await expect(panel(page).locator(".lead-work-line").getByRole("button", { name: "Change" })).toBeVisible();
      await expect(panel(page)).not.toContainText("How should the lead work?");
      expect(starts, "nothing starts before the shot list is accepted").toHaveLength(0);
      await shoot(page, `${size.name}-shot-list`);
      // The same list waits on the Shots tab (it is kept with the project), and it is still on Overview afterwards.
      await page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /Shots/ }).click();
      await expect(page.locator(".flow-shots__kept")).toContainText("The project lead wrote 3 shots for this film.");
      await expect(page.locator(".flow-shots__kept").getByRole("button", { name: "Use them" })).toBeVisible();
      // Away from Overview the line still speaks for the lead, with the way back to it.
      await expect(statusLine(page)).toContainText("Lead · Has a shot list for you to check.");
      await shoot(page, `${size.name}-voice-shots`);
      await statusLine(page).getByRole("button", { name: "Review" }).click();
      await expect(page.locator("#project-panel-overview")).toBeVisible();
      await expect(panel(page)).toContainText("The crossing");
      await panel(page).getByRole("button", { name: /^Use these/ }).click();
      await expect.poll(() => starts.length).toBe(1);
      expect(starts[0]).toMatchObject({ grant: "manual" });
      // The lead has started: Your film and Models stay on Overview beside it.
      await expect(filmCard).toBeVisible();
      await expect(page.getByRole("region", { name: "Models" })).toBeVisible();
      await shoot(page, `${size.name}-film-setup-after-start`);
      const saved = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
      expect(saved.project.shots).toHaveLength(3);
    });

    test("the lead column: approval, rendering with the lead resting, a question, paused, finished", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead States ${size.name}`, shots: 3, takes: 1 });
      const current: { state: keyof typeof STATES | "real" } = { state: "approval" };
      const posts: string[] = [];
      await mockLead(page, project.id, current, posts);
      await openProject(page, project.name, "Overview");

      // A plan card: the lead's three choices, nothing else, and the line says what it waits for.
      const card = panel(page).locator(".studio-plan-card");
      await expect(card.getByRole("button", { name: "Approve this step" })).toBeVisible();
      await expect(card.getByRole("button", { name: "Approve and carry on without asking" })).toBeVisible();
      await expect(card.getByRole("button", { name: "Decline" })).toBeVisible();
      await expect(card.getByRole("button", { name: "Edit by chat" })).toHaveCount(0);
      await expect(statusLine(page)).toContainText("Needs your OK to make 2 things.");
      await expect(statusLine(page).getByRole("button", { name: "Stop" })).toBeVisible();
      await expect(panel(page)).toContainText("2 steps · Details");
      await expect(page.getByText("Reached maximum tool-use iterations")).toHaveCount(0);
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-plan-card`);

      current.state = "rendering";
      await expect(statusLine(page)).toContainText("Making clip 2 of 3 · about 6 min left. The lead is resting.", { timeout: 15_000 });
      // How the lead works is said once on Overview, in the panel's header.
      await expect(statusLine(page)).not.toContainText("5 h 40 min left");
      await expect(panel(page).locator(".lead-work-line")).toContainText("Keeps going by itself, 5 h 40 min left");
      await expect(panel(page).locator("#lead-reply")).toHaveAttribute("placeholder", /The lead is resting while this renders/);
      // What the owner writes meanwhile is kept for the lead and shows in the thread.
      await panel(page).locator("#lead-reply").fill("Make the last shot longer.");
      await panel(page).locator("#lead-reply").press("Enter");
      await expect(panel(page).locator(".lead-thread__row--owner").last()).toContainText("Make the last shot longer.");
      await expect(panel(page).locator("#lead-reply")).toHaveValue("");
      await shoot(page, `${size.name}-rendering-lead-resting`);

      // Stop is on the line and asks the backend.
      await statusLine(page).getByRole("button", { name: "Stop" }).click();
      await expect.poll(() => posts).toContain("stop");

      current.state = "question";
      await expect(panel(page).locator(".lead-thread__row--question")).toContainText("Should the lake be at dawn or at dusk?", { timeout: 15_000 });
      await expect(statusLine(page)).toContainText("Has a question for you.");
      await expect(statusLine(page).getByRole("button", { name: "Stop" })).toHaveCount(0);
      await expect(panel(page).locator("#lead-reply")).toHaveAttribute("placeholder", "Answer the lead…");
      await shoot(page, `${size.name}-question`);
      // The answer goes to the same thread.
      await panel(page).locator("#lead-reply").fill("Dawn.");
      await panel(page).locator("#lead-reply").press("Enter");
      await expect.poll(() => posts).toContain("message");

      current.state = "paused";
      // One plain sentence and one Carry on, which keeps how the lead worked and says so; nothing about counts.
      const paused = panel(page).locator(".lead-panel__paused");
      await expect(paused).toContainText("You stopped the lead. Everything made so far is saved.", { timeout: 15_000 });
      await expect(statusLine(page)).toContainText("Paused: you stopped it.");
      await expect(paused.getByRole("button").first()).toHaveText("Carry on");
      await expect(paused.getByRole("button")).toHaveCount(1);
      await expect(paused).toContainText("It asks you first, as before. Change is at the top.");
      await expect(panel(page)).not.toContainText("Carried on");
      await expect(panel(page)).not.toContainText("1 of 20");
      await expect(panel(page)).not.toContainText("The owner pressed Start");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-paused`);
      await paused.getByRole("button", { name: "Carry on", exact: true }).click();
      await expect.poll(() => posts).toContain("start");

      current.state = "finished";
      await expect(statusLine(page)).toContainText("The film is finished.", { timeout: 15_000 });
      await expect(statusLine(page).getByRole("button", { name: "Export" })).toBeVisible();
      await expect(panel(page).locator(".lead-panel__notes")).toContainText("3 pictures were made without the cast picture: the pictures model cannot use one.");
      await shoot(page, `${size.name}-finished`);
    });

    test("the status line with Stop is on the other tabs, and Plan and the Board carry the lead card", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Tabs ${size.name}`, shots: 3, takes: 1 });
      const current: { state: keyof typeof STATES | "real" } = { state: "rendering" };
      const posts: string[] = [];
      await mockLead(page, project.id, current, posts);
      await openProject(page, project.name, "Pictures");
      await expect(statusLine(page)).toContainText("The lead is resting.");
      await expect(statusLine(page)).toContainText("Keeps going by itself · 5 h 40 min left.");
      await expect(statusLine(page).getByRole("button", { name: "Stop" })).toBeVisible();
      // A screen reader is told the sentence alone: the minutes left and the buttons are outside the live region.
      const said = statusLine(page).locator("[aria-live]");
      await expect(said).toHaveCount(1);
      await expect(said).toHaveText("Lead · Making clip 2 of 3. The lead is resting.");
      await expect(said.getByRole("button")).toHaveCount(0);
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-status-line-storyboard`);
      for (const tab of ["Cast", "Timeline", "Export"] as const) {
        await openProjectTab(page, tab);
        await expect(statusLine(page).getByRole("button", { name: "Stop" })).toBeVisible();
      }
      // Plan: no Direction chat, one small lead card with the lead's last line.
      current.state = "question";
      await openProjectTab(page, "Shots");
      const leadCard = page.locator(".lead-card");
      await expect(leadCard).toContainText("Has a question for you.", { timeout: 15_000 });
      await expect(leadCard).toContainText("Should the lake be at dawn or at dusk?");
      await expect(page.locator(".plan-chat__line")).toHaveCount(0);
      await expect(statusLine(page).getByRole("button", { name: "Answer" })).toBeVisible();
      await leadCard.scrollIntoViewIfNeeded();
      await shoot(page, `${size.name}-plan-lead-card`);
      await openProjectTab(page, "Board");
      await expect(page.locator(".board-side .lead-card")).toContainText("Project lead");
      await shoot(page, `${size.name}-board-lead-card`);
      // The card's box sends to the one thread and opens the conversation.
      await page.locator(".board-side #lead-card-ask").fill("Dusk, please.");
      await page.locator(".board-side #lead-card-ask").press("Enter");
      await expect.poll(() => posts).toContain("message");
      await expect(page.locator("#project-panel-overview")).toBeVisible();
    });

    test("a pause offers the button that solves it: the size that fits, or loading the model again", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Pause ${size.name}`, shots: 2, takes: 1 });
      const set = await request.post(`${API_BASE}/api/storyboard/projects/${project.id}/ops`, {
        headers, data: { revision: (await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json()).project.revision,
          op: "edit_project", args: { defaults: { width: 1920, height: 1080, resolution: "1080p" } } },
      });
      expect(set.ok(), `edit_project -> ${set.status()}`).toBeTruthy();
      const current: { state: keyof typeof STATES | "real" } = { state: "sizeRefused" };
      await mockLead(page, project.id, current);
      await mockReady(page, project.id, READY_WONTFIT);
      await openProject(page, project.name, "Overview");
      const paused = panel(page).locator(".lead-panel__paused");
      await expect(paused).toContainText("Wan 2.2 cannot make 1080p clips on this computer, so the lead stopped.");
      await expect(statusLine(page)).toContainText("Paused: 1080p does not fit.");
      // Words written for the model are not the owner's text.
      await expect(page.getByText("you may not change them")).toHaveCount(0);
      await expect(paused.getByRole("button").first()).toHaveText("Use 720p");
      await expect(paused.getByRole("button", { name: "Carry on", exact: true })).toHaveCount(0);
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-paused-size`);
      // The same button is on the line on another tab, and it changes the film's size.
      await openProjectTab(page, "Cast");
      await statusLine(page).getByRole("button", { name: "Use 720p" }).click();
      await expect.poll(async () => (await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json()).project.defaults.resolution).toBe("720p");

      current.state = "reloadFailed";
      await openProjectTab(page, "Overview");
      await expect(paused).toContainText("The chat model could not be loaded again after the render.", { timeout: 15_000 });
      await expect(paused.getByRole("button").first()).toHaveText("Load the model again");
      // The raw error is only under Details.
      const details = paused.locator("details.lead-panel__details");
      await expect(details).not.toHaveAttribute("open", "");
      await expect(details.locator("pre")).toBeHidden();
      await details.locator("summary").click();
      await expect(details.locator("pre")).toContainText("Command buffer execution failed");
      await expect(statusLine(page)).not.toContainText("RuntimeError");
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-paused-reload`);
    });

    test("while the lead renders, nothing else heavy starts in the project and editing stays possible", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead Hold ${size.name}`, shots: 3, takes: 1 });
      const current: { state: keyof typeof STATES | "real" } = { state: "rendering" };
      await mockLead(page, project.id, current);
      await openProject(page, project.name, "Pictures");
      const note = page.locator(".lead-hold-note");
      await expect(note).toContainText("While the lead works, making, exporting and loading a chat model are off.");
      const pictures = page.locator("#project-panel-pictures");
      // Making is off, with the lead's reason as the title; a shot's editor still opens, so editing stays possible.
      const more = pictures.getByRole("button", { name: "More pictures" }).first();
      await expect(more).toBeDisabled();
      await expect(more).toHaveAttribute("title", "The lead is making clip 2 of 3.");
      await expect(pictures.getByRole("button", { name: "More settings" }).first()).toBeEnabled();
      await expect(pictures.getByRole("button", { name: "Write the words" })).toBeEnabled();
      await shoot(page, `${size.name}-hold-drafts`);
      await openProjectTab(page, "Export");
      await expect(page.getByRole("button", { name: /^Export (MP4|anyway)/ })).toBeDisabled();
      // The chat model is only put down for the render: no amber notice, no Load.
      await openProjectTab(page, "Shots");
      await expect(page.getByText("No chat model is loaded.")).toHaveCount(0);
      await expect(page.locator(".plan-model")).toContainText("The lead has the chat model.");
      await expect(page.getByRole("button", { name: "Redo all shots" })).toBeDisabled();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-hold-shots`);
      // Once the lead stops, the starts are back.
      current.state = "paused";
      await expect(note).toHaveCount(0, { timeout: 15_000 });
    });

    test("before the lead starts: Start the lead is the only bright button, and Ask the lead waits for it", async ({ page, request }) => {
      const project = await seedProject(request, { name: `Lead First ${size.name}`, shots: 2 });
      await mockReady(page, project.id, READY_OK);
      await mockChat(page, { host: "mac", thread: false });
      await openProject(page, project.name, "Overview");
      await askFirst(page).check();
      await expect(startLead(page)).toBeEnabled();
      await expect(page.locator(".project-shell .primary-button:visible")).toHaveCount(1);
      await expect(page.locator(".stage-rail__button")).toHaveCount(0);
      // On a phone the button stays in reach while the setup scrolls.
      await expect(startLead(page)).toBeInViewport();
      // A project without a brief has a box to write one, in Your film beside the lead.
      await expect(page.getByRole("region", { name: "Your film" }).getByRole("textbox", { name: "Brief" })).toHaveValue("");
      await shoot(page, `${size.name}-before-start`);
      await openProjectTab(page, "Shots");
      const card = page.locator(".lead-card");
      await expect(card.locator("#lead-card-ask")).toBeDisabled();
      await card.getByRole("button", { name: "Start the lead on Overview first" }).click();
      await expect(page.locator("#project-panel-overview")).toBeVisible();
      // Working by hand brings the step line back, on the first step not done (Style: journey review M7).
      await panel(page).getByRole("button", { name: "Work by hand instead" }).click();
      await expect(page.locator("#project-panel-style")).toBeVisible();
      await expect(page.locator(".stage-rail__panel")).toContainText("Step 2 of 8");
      await openProjectTab(page, "Overview");
      await expect(page.locator(".stage-rail__next")).toBeVisible();
    });

    test("working by hand on a new film: the line under the tabs speaks to the owner, on the tab where a shot is added too", async ({ page, request }) => {
      const created = await request.post(`${API_BASE}/api/storyboard/projects`, { headers, data: { name: `Lead By Hand ${size.name}`, defaults: {} } });
      const project = (await created.json()).project as { id: string; name: string };
      await mockReady(page, project.id, READY_OK);
      await mockChat(page, { host: "mac", thread: false });
      await openProject(page, project.name, "Overview");
      await expect(statusLine(page)).toContainText("Lead · Waiting for you to check the setup.");
      // The step line stays on Overview, the lead's sentence in its own card under it (journey review M7).
      await expect(page.locator(".project-shell__lead-card").getByTestId("lead-status")).toBeVisible();
      await expect(page.locator(".stage-rail__next")).toHaveText("Next: Style");
      // On a tab where the owner prepares something by hand, the stage's own sentence stays.
      await openProjectTab(page, "Cast");
      await expect(statusLine(page)).toHaveCount(0);
      await expect(page.locator(".stage-rail__panel")).toContainText("Cast · Add the characters and pick one picture of each (optional).");
      await openProjectTab(page, "Overview");
      await panel(page).getByRole("button", { name: "Work by hand instead" }).click();
      // The first step not done: Style, not Pictures (journey review M7).
      await expect(page.locator("#project-panel-style")).toBeVisible();
      await openProjectTab(page, "Pictures");
      await expect(page.locator(".stage-rail__panel")).toContainText("Pictures · Add your first shot.");
      await expect(page.locator("#project-panel-pictures").getByRole("button", { name: "Go to Shots" })).toBeVisible();
      expect(await sideways(page)).toBeLessThanOrEqual(0);
      await shoot(page, `${size.name}-voice-by-hand`);
      await openProjectTab(page, "Overview");
      await expect(statusLine(page)).toHaveCount(0);
      // On Overview the step line is Overview's own, with Next to the step after it.
      await expect(page.locator(".stage-rail__panel")).toContainText("Overview · Say what the film is");
      await expect(page.locator(".stage-rail__next")).toHaveText("Next: Style");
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
      await expect(banner).toContainText("This chat used the Studio tools. They now work inside a project, where the project lead makes the film.");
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

test.describe("turns that outlive the screen", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("leaving the project, opening Chat and reloading the window mid-turn all come back to the same turn", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Lead Mid Turn", shots: 2, takes: 1 });
    const other = await seedProject(request, { name: "Lead Other Film", shots: 1 });
    const current: { state: keyof typeof STATES | "real" } = { state: "approval" };
    await mockLead(page, project.id, current);
    await openProject(page, project.name, "Overview");
    await expect(panel(page).locator(".studio-plan-card")).toBeVisible();
    // Open Chat mid-turn: nothing of the lead shows there, and Chat's own box is free.
    await openTab(page, "Chat", "Chat");
    await expect(page.locator(".composer")).toBeVisible();
    await expect(page.locator(".studio-plan-card")).toHaveCount(0);
    // Another project in between: it has no lead, so its own setup shows, with none of the first film's thread.
    await openProject(page, other.name, "Overview");
    await expect(panel(page)).toContainText("Before we start");
    await expect(panel(page).locator(".studio-plan-card")).toHaveCount(0);
    await expect(statusLine(page)).toHaveCount(0);
    // Back, then a window reload: the same plan card is there again.
    await openProject(page, project.name, "Overview");
    await expect(panel(page).locator(".studio-plan-card")).toBeVisible();
    await page.reload();
    await expect(panel(page).locator(".studio-plan-card")).toBeVisible({ timeout: 20_000 });
    await expect(statusLine(page)).toContainText("Needs your OK to make 2 things.");
  });

  test("the backend going away mid-run shows no error wall, and the run comes back as paused with Carry on", async ({ page, request }) => {
    const project = await seedProject(request, { name: "Lead Restart", shots: 2, takes: 1 });
    let down = false;
    await page.route(`**/api/storyboard/projects/${project.id}/lead**`, async (route) => {
      if (new URL(route.request().url()).pathname.endsWith("/ready")) return route.fallback();
      if (down) return route.abort("connectionrefused");
      await route.fulfill({ json: {
        projectId: project.id, sessionId: `lead-${project.id}`, messageCount: 2, messages: THREAD.slice(0, 2), resting: false, job: null, notes: [],
        turn: { running: restarted ? false : true, plans: [], partial: restarted ? null : { text: "Looking at the shots", reasoning: "", toolCalls: [] } },
        run: restarted ? run({ state: "stopped", phase: "stopped", stopCode: "app_restart", stopReason: "The app restarted.", turnRunning: false }) : run(),
      } });
    });
    let restarted = false;
    await openProject(page, project.name, "Overview");
    await expect(statusLine(page)).toContainText("Working out the next step");
    down = true;
    await page.waitForTimeout(3000);
    await expect(panel(page).locator(".callout.error")).toHaveCount(0);
    restarted = true;
    down = false;
    await expect(panel(page).locator(".lead-panel__paused")).toContainText("The app closed while the lead was working. Everything made so far is saved.", { timeout: 20_000 });
    await expect(panel(page).getByRole("button", { name: "Carry on", exact: true })).toBeVisible();
  });
});
