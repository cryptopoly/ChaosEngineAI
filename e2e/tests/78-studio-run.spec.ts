import { execFileSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { APIRequestContext, Page, Route } from "@playwright/test";
import { pythonBin } from "../playwright.config";
import { mockChat } from "./chatMocks";
import { test, expect } from "./fixtures";
import { API_BASE, RUN_HOME, TOKEN, openProject, openProjectTab, seedProject } from "./helpers";
import { loadFilm, mockVariationRuns, op, sampleFilm, type Film } from "./variationsMocks";

// Full review, Studio Projects and Do the rest: what the owner sees while a run works on the film and after it.
// ST-1: Start on a film with finished clips names the models and makes nothing again.
// ST-2: the Song stage shows for every film whose shot list is a music video's, however it was started.
// ST-3: while Do the rest holds the project, its own Stop is the one way to stop.
// ST-4, ST-24: after Stop the screen says what is still being finished, then that the run is paused; Carry on is on its
// card alone. ST-9: a long error on that card is one line that opens on a click.
// ST-5: no second Make while a run started by hand works.
// ST-7: a shot whose files are gone says so on its row and can be made again; a clip that is there stays in the film.
// A paused run with only such shots left says so and can be cleared.
// ST-8: Redo all shots asks first when pictures or clips would leave the film.
// ST-10, ST-16, ST-17, ST-18, ST-24: the finished run's card is small, counts what is there and has the one bright button.
// ST-26: Tab goes through the project's header in the order it is drawn.
// The run's backend has no model, so a run at work is served by route mocks of the project's batches and of the run's
// snapshot, as in spec 55.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
// Screenshots, both themes at both desktop widths, when E2E_SHOTS_DIR is set; otherwise nowhere.
const shotsDir = process.env.E2E_SHOTS_DIR;

async function look(page: Page, name: string): Promise<void> {
  if (!shotsDir) return;
  mkdirSync(shotsDir, { recursive: true });
  const size = page.viewportSize();
  for (const width of [1100, 1400]) {
    await page.setViewportSize({ width, height: 900 });
    for (const theme of ["light", "dark"]) {
      await page.evaluate((name) => { document.documentElement.dataset.theme = name; }, theme);
      await page.screenshot({ path: path.join(shotsDir, `${name}-${width}-${theme}.png`), animations: "disabled" });
    }
  }
  if (size) await page.setViewportSize(size);
}

async function edit(request: APIRequestContext, id: string, name: string, args: Record<string, unknown>) {
  const url = `${API_BASE}/api/storyboard/projects/${id}`;
  const { project } = (await (await request.get(url, { headers })).json()) as { project: { revision: number } };
  const done = await request.post(`${url}/ops`, { headers, data: { revision: project.revision, op: name, args } });
  expect(done.ok(), `${name} -> ${done.status()} ${await done.text()}`).toBeTruthy();
}

type Batch = Record<string, unknown> & { id: string; state: string };

const batchOf = (shotIds: string[], kind: "still" | "clip", state: string, over: Record<string, unknown> = {}): Batch => ({
  id: "b-run", what: kind, force: false, draft: false, state, createdAt: Date.now() / 1000, finishedAt: null, pauseReason: state === "paused" ? "user" : null,
  results: shotIds.map((shotId, i) => ({ shotId, kind, state: i === 0 && state === "running" ? "running" : "queued", takeId: null, error: null })),
  ...over,
});

/** The project's payload carries `current.batch` as its newest batch, and its status route answers with it. */
async function mockBatch(page: Page, id: string, current: { batch: Batch }) {
  const base = `/api/storyboard/projects/${id}`;
  await page.route(new RegExp(`${base}(/ops)?$`), async (route: Route) => {
    const response = await route.fetch();
    const body = (await response.json()) as { project?: { batches: unknown[] } };
    if (body.project) body.project.batches = [...body.project.batches, current.batch];
    await route.fulfill({ response, json: body });
  });
  await page.route(new RegExp(`${base}/batches/${current.batch.id}$`), async (route: Route) => {
    const film = await loadFilm(page.request, id);
    await route.fulfill({ json: { batch: current.batch, revision: film.revision, progress: null } });
  });
}

const STEPS = ["style", "cast", "shots", "pictures", "clips", "timeline"];
const restAt = (current: string | null, making = false) => ({
  current, making, steps: STEPS.map((step) => ({ id: step, state: current !== null && STEPS.indexOf(step) >= STEPS.indexOf(current) ? "todo" : "done" })),
});
const run = (over: Record<string, unknown> = {}) => ({
  runId: "kg-1", sessionId: "lead-x", state: "waiting", phase: "waiting_job", nudges: 2, cap: 20, goal: "g", projectId: "x",
  startedAt: 1, updatedAt: 2, noProgress: 0, stopCode: null, stopReason: null, stopDetail: null, stoppedAt: null,
  resumable: true, gpuMode: "auto", turnRunning: false, pendingPlans: 0, messageCount: 2, job: "rest",
  grant: { mode: "auto", until: 9, secondsLeft: 5400 }, lastGrant: null, ...over,
});

/** Serve the run's snapshot; `current.snapshot` can change while the page is open. Returns the posts it got. */
async function mockRun(page: Page, id: string, current: { snapshot: Record<string, unknown> }): Promise<string[]> {
  const posts: string[] = [];
  await page.route(`**/api/storyboard/projects/${id}/lead**`, async (route: Route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/ready")) return route.fallback();
    if (route.request().method() === "POST") posts.push(url.pathname.split("/lead/")[1] ?? "");
    await route.fulfill({ json: {
      projectId: id, sessionId: `lead-${id}`, messageCount: 2, messages: [], resting: false, job: null, notes: [], kept: [],
      turn: { running: false, plans: [], partial: null }, run: null, rest: restAt("clips"), ...current.snapshot,
    } });
  });
  return posts;
}

/** The film's project.json in the test backend's throwaway home. */
function savedAt(film: Film): string {
  return path.join(RUN_HOME, (readdirSync(RUN_HOME, { recursive: true }) as string[]).find((file) => file.endsWith(path.join(film.id, "project.json")))!);
}

const STILL_MODEL = { id: "black-forest-labs/FLUX.1-schnell", name: "FLUX.1 Schnell" };
const CLIP_MODEL = { id: "Lightricks/LTX-Video", name: "LTX-Video" };

/**
 * Give the sample's takes what a batch records with a take: the models by name and the fingerprint of what it was made
 * from. Without a fingerprint a take never reads as changed, so nothing could go stale here.
 */
function asMadeByABatch(film: Film): void {
  const code = `
import json, sys
from pathlib import Path
from backend_service.storyboard.deps import fingerprint
from backend_service.storyboard.models import Project
path = Path(sys.argv[1])
data = json.loads(path.read_text(encoding="utf-8"))
for shot in data["shots"]:
    for take in shot["takes"]:
        take["settings"] = {**take.get("settings", {}), "stillModel": sys.argv[2], "clipModel": sys.argv[3]}
project = Project.model_validate(data)
for shot, raw in zip(project.shots, data["shots"]):
    for take, record in zip(shot.takes, raw["takes"]):
        record["basis"] = fingerprint(project, shot, take)
path.write_text(json.dumps(data), encoding="utf-8")
`;
  const root = path.resolve(process.cwd(), "..");
  execFileSync(pythonBin(), ["-c", code, savedAt(film), STILL_MODEL.name, CLIP_MODEL.name], { cwd: root, env: { ...process.env, PYTHONPATH: root } });
}

const rail = (page: Page) => page.getByRole("tablist", { name: "Project" });
const card = (page: Page) => page.locator(".project-shell__run-card");

test.use({ viewport: { width: 1400, height: 900 }, colorScheme: "dark" });

test("ST-1: Start on a film with finished clips makes nothing again", async ({ page, request }) => {
  const film = await sampleFilm(request, "Start Keeps Film");
  asMadeByABatch(film);
  const steps = { rest: restAt("style") };
  const current = { snapshot: steps as Record<string, unknown> };
  await mockRun(page, film.id, current);
  await page.route(`**/api/storyboard/projects/${film.id}/lead/ready`, (route) => route.fulfill({ json: {
    lines: [{ id: "pictures", level: "ok", code: "keeps-look", model: STILL_MODEL.name }, { id: "clips", level: "ok", code: "safe", model: CLIP_MODEL.name }],
    resolutions: { "720p": { level: "safe", needGb: 12 } }, roomGb: 24, lookModels: [], canStart: true,
  } }));
  // This backend has no model to name, so the route stands in for the first half of Start: the backend's own op names
  // the models over Automatic, on the saved film. (With models installed: E2E phase 7, "Start on a made film".)
  await page.route(`**/api/storyboard/projects/${film.id}/lead/start`, async (route) => {
    await edit(request, film.id, "edit_project", { defaults: { imageModel: STILL_MODEL.id, finalImageModel: STILL_MODEL.id, videoModel: CLIP_MODEL.id } });
    current.snapshot = { run: run({ state: "stopped", phase: "stopped", stopCode: "complete_rest", stoppedAt: 3, grant: null }), rest: restAt(null) };
    await route.fallback();
  });
  await mockChat(page, { host: "mac", thread: false }); // a writer, which the Style step ahead needs
  await openProject(page, film.name, "Clips");
  await expect(rail(page)).toContainText("Clips4 of 4");
  await page.getByRole("button", { name: /Do the rest for me/ }).click();
  await page.getByTestId("rest-dialog").getByRole("button", { name: "Start", exact: true }).click();
  await expect(card(page)).toContainText("Everything before Export is done.");
  await expect.poll(async () => ((await loadFilm(request, film.id)) as unknown as { defaults: { videoModel: string | null } }).defaults.videoModel).toBe(CLIP_MODEL.id);
  await page.reload();
  const clips = page.locator("#project-panel-clips");
  await expect(clips.getByText("4 of 4 shots have a clip in the film.")).toBeVisible({ timeout: 20_000 });
  await expect(rail(page)).toContainText("Clips4 of 4");
  // The model now named makes another size than these clips have: that is no change to the film either.
  await expect(page.locator(".project-shell__top .stage-rail__message")).toContainText("Every shot has a clip.");
  await expect(page.getByText(/changed since/)).toHaveCount(0);
  await expect(page.getByRole("button", { name: /^(Make a clip for|Make .* again)/ })).toHaveCount(0);
  const after = await loadFilm(request, film.id);
  expect(after.shots.map((s) => [s.activeTake, s.status])).toEqual(film.shots.map((s) => [s.activeTake, "done"]));
  await look(page, "st1-start-keeps");
  // A model really changed still makes the shots stale.
  await edit(request, film.id, "edit_project", { defaults: { videoModel: "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" } });
  await expect.poll(async () => (await loadFilm(request, film.id)).shots.map((s) => s.status)).toEqual(film.shots.map(() => "stale"));
});

test("ST-2: a film whose brief or shot list is a music video's has the Song stage, however it was started", async ({ page, request }) => {
  const film = await seedProject(request, { name: "Song Stage Film", shots: 1, prompt: "a singer on a roof" });
  await openProject(page, film.name, "Shots");
  await expect(rail(page).getByRole("tab", { name: /^Song/ })).toHaveCount(0);
  // The brief says so: Automatic's shot list is a music video's, so the stage and the section where the song goes show.
  await edit(request, film.id, "set_plan", { brief: "A music video for my song about the sea", filmSeconds: 60 });
  await page.reload();
  await expect(rail(page).getByRole("tab", { name: /^Song/ })).toBeVisible({ timeout: 20_000 });
  await rail(page).getByRole("tab", { name: /^Song/ }).click();
  await expect(page.getByRole("region", { name: "Song" }).getByRole("button", { name: "Attach" })).toBeVisible();
  await look(page, "st2-song-stage");
  // Another brief takes it away again, and picking the Music video shot list brings it back.
  await edit(request, film.id, "set_plan", { brief: "A short film about the sea", filmSeconds: 60 });
  await page.reload();
  await expect(rail(page).getByRole("tab", { name: /^Shots/ })).toBeVisible({ timeout: 20_000 });
  await expect(rail(page).getByRole("tab", { name: /^Song/ })).toHaveCount(0);
  await edit(request, film.id, "set_plan", { template: "music-video" });
  await page.reload();
  await expect(rail(page).getByRole("tab", { name: /^Song/ })).toBeVisible({ timeout: 20_000 });
});

test("ST-3: while Do the rest works, its Stop is the one way to stop", async ({ page, request }) => {
  const film = await sampleFilm(request, "One Stop Film");
  const ids = film.shots.map((s) => s.id);
  const batch = { batch: batchOf(ids, "still", "running") };
  const current = { snapshot: { run: run(), rest: restAt("pictures", true) } as Record<string, unknown> };
  await mockBatch(page, film.id, batch);
  const posts = await mockRun(page, film.id, current);
  await openProject(page, film.name, "Pictures");
  const bar = page.locator("#project-panel-pictures .batch-bar");
  await expect(bar).toContainText("Making pictures");
  await expect(card(page).getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  await expect(bar.getByRole("button")).toHaveCount(0);
  await look(page, "st3-run-works");
  // Stop: the picture being made is finished first, and both the card and the bar say so.
  const stopped = run({ state: "stopped", phase: "stopped", stopCode: "user_stopped", stoppedAt: Date.now() / 1000, grant: null, lastGrant: { mode: "auto", hours: 2 } });
  current.snapshot = { run: stopped, rest: restAt("pictures", true), finishing: true };
  await card(page).getByRole("button", { name: "Stop", exact: true }).click();
  await expect.poll(() => posts).toContain("stop");
  await expect(card(page)).toContainText("Stopping. What is being made now is finished first; nothing starts after it.");
  await expect(bar.getByRole("button")).toHaveCount(0);
  await look(page, "st4-stopping");
  // The run is over and the pictures it had started wait: its Carry on goes on with them, so their line has no button.
  batch.batch = batchOf(ids, "still", "paused");
  current.snapshot = { run: stopped, rest: restAt("pictures"), finishing: false };
  await expect(card(page)).toContainText("Paused: you stopped it.", { timeout: 15_000 });
  const panel = page.locator("#project-panel-pictures");
  await expect(panel.locator(".flow-run-link")).toContainText("Pictures paused: 4 to make");
  await expect(page.getByRole("button", { name: /^(Resume|Stop the rest)$/ })).toHaveCount(0);
  await expect(page.locator(".project-shell .primary-button:visible")).toHaveText(["Carry on"]);
  await look(page, "st4-paused");
  // The card put away: the run's bar has its buttons again, so there is always a way on.
  await card(page).getByRole("button", { name: "Dismiss" }).click();
  await expect(bar.getByRole("button", { name: "Resume" })).toBeVisible();
  await expect(bar.getByRole("button", { name: "Stop the rest" })).toBeVisible();
});

test("ST-7: a paused run whose shots lost their files says so and can be cleared", async ({ page, request }) => {
  const film = await sampleFilm(request, "Lost Run Film");
  const file = savedAt(film);
  const saved = JSON.parse(readFileSync(file, "utf-8")) as { batches: unknown[] };
  const left = film.shots.slice(0, 2);
  saved.batches.push({ ...batchOf(left.map((s) => s.id), "clip", "paused"), pausedAt: Date.now() / 1000 });
  writeFileSync(file, JSON.stringify(saved));
  for (const index of [0, 1]) for (const kind of ["still", "clip"] as const) lose(film, index, kind);
  await openProject(page, film.name, "Clips");
  const bar = page.locator("#project-panel-clips .batch-bar");
  await expect(bar).toContainText("The files of its shots cannot be found, so it cannot go on.");
  await expect(bar.getByRole("button")).toHaveText(["Clear"]);
  await expect(page.locator("#project-panel-clips [data-shot-row]").first()).toContainText("Make the picture again first.");
  await look(page, "st7-lost-run");
  await bar.getByRole("button", { name: "Clear" }).click();
  await expect(bar).toHaveCount(0);
  await expect.poll(async () => (JSON.parse(readFileSync(file, "utf-8")) as { batches: Array<{ state: string }> }).batches.at(-1)?.state).toBe("cancelled");
});

test("ST-9: a long error on the run's card is one line that opens on a click", async ({ page, request }) => {
  const film = await seedProject(request, { name: "Long Error Film", shots: 1 });
  const error = `RuntimeError: ${"the clip model stopped while it was loading its weights, ".repeat(6)}out of memory`;
  await mockRun(page, film.id, { snapshot: { run: run({ state: "stopped", phase: "stopped", stopCode: "step_failed", stopDetail: error, stoppedAt: 3, grant: null }) } });
  await openProject(page, film.name, "Clips");
  const line = page.getByTestId("run-details");
  await expect(line).toHaveText(error);
  const summary = line.locator("summary");
  const height = async () => (await summary.boundingBox())!.height;
  const closed = await height();
  expect(closed).toBeLessThan(30);
  await look(page, "st9-long-error");
  await summary.click();
  expect(await height()).toBeGreaterThan(closed * 1.8);
  await look(page, "st9-long-error-open");
  await summary.click();
  expect(await height()).toBe(closed);
});

test("ST-5: no second Make while a run started by hand works", async ({ page, request }) => {
  const film = await seedProject(request, { name: "One Make Film", shots: 3, prompt: "a boat at night" });
  const ids = (await loadFilm(request, film.id)).shots.map((s) => s.id);
  const batch = { batch: batchOf(ids, "still", "running") };
  await mockBatch(page, film.id, batch);
  await openProject(page, film.name, "Pictures");
  const panel = page.locator("#project-panel-pictures");
  await expect(panel.locator(".batch-bar")).toContainText("Making pictures");
  await expect(panel.getByText("0 of 3 shots have a picked picture.")).toBeVisible();
  await expect(panel.getByRole("button", { name: /^Make a picture for/ })).toHaveCount(0);
  await look(page, "st5-run-by-hand");
  batch.batch = batchOf(ids, "still", "cancelled", { finishedAt: Date.now() / 1000 });
  await expect(panel.getByRole("button", { name: "Make a picture for the 3 shots without one" })).toBeVisible({ timeout: 15_000 });
});

/** Remove a file of the take in use from the film's folder, as a disk clean-up would. */
function lose(film: Film, index: number, kind: "still" | "clip"): void {
  const shot = film.shots[index];
  unlinkSync(path.join(path.dirname(savedAt(film)), shot.takes.find((take) => take.id === shot.activeTake)![kind]!));
}

test("ST-7: a shot whose files are gone says so and can be made again; a clip that is there stays in the film", async ({ page, request }) => {
  const film = await sampleFilm(request, "Lost Files Film");
  const runs = await mockVariationRuns(page, film);
  lose(film, 0, "clip"); // only its clip: a new one is made from its picture
  lose(film, 1, "clip"); // both: the picture first
  lose(film, 1, "still");
  lose(film, 2, "still"); // only its picture: the film plays its clip as before
  // The backend is away for the first look at a picture that is there: that is not a missing file.
  let away = true;
  const there = film.shots[3].takes.find((take) => take.id === film.shots[3].activeTake)!.still!;
  await page.route((url) => url.href.includes("/files") && decodeURIComponent(url.href).includes(there), (route) => {
    if (!away) return route.fallback();
    away = false;
    return route.fulfill({ status: 503, body: "" });
  });
  await openProject(page, film.name, "Pictures");
  const pictures = page.locator("#project-panel-pictures");
  await expect(pictures.getByText("3 of 4 shots have a picked picture.")).toBeVisible();
  await expect(rail(page)).toContainText("Pictures3 of 4"); // the step bar counts as the card does
  await expect(pictures.getByText("File missing", { exact: true })).toHaveCount(2);
  await expect(pictures.locator("[data-shot-row]").nth(2).getByText("File missing", { exact: true })).toBeVisible();
  await pictures.locator("[data-shot-row]").nth(3).scrollIntoViewIfNeeded(); // a picture is asked for as it comes near
  await expect(pictures.locator("[data-shot-row]").nth(3).locator("img")).toBeVisible({ timeout: 15_000 });
  expect(away).toBe(false);
  const picture = pictures.locator("[data-shot-row]").nth(1);
  await expect(picture).toContainText("The file of this picture is missing.");
  await expect(picture.getByText("File missing", { exact: true })).toBeVisible();
  await look(page, "st7-pictures");
  await expect(pictures.getByRole("button", { name: "Make a picture for the 1 shot without one" })).toBeEnabled();
  await picture.getByRole("button", { name: "Find the file" }).click();
  await expect(page.getByText("Point the missing take at a new file.")).toBeVisible();
  await page.keyboard.press("Escape");

  await openProjectTab(page, "Clips");
  const clips = page.locator("#project-panel-clips");
  await expect(clips.getByText("2 of 4 shots have a clip in the film.")).toBeVisible();
  const rows = clips.locator("[data-shot-row]");
  await expect(rows.nth(1)).toContainText("The files of this clip and its picture are missing. Make the picture again first.");
  await expect(rows.nth(2)).not.toContainText("The file");
  await rows.nth(2).scrollIntoViewIfNeeded();
  await expect(rows.nth(2).getByText("File missing", { exact: true }).first()).toBeVisible(); // the picture it started from
  await expect(rows.nth(2).getByRole("button", { name: "More clips" })).toBeDisabled();
  await look(page, "st7-clips");
  await expect(clips.getByRole("button", { name: "Make a clip for the 1 shot without one" })).toBeEnabled();
  await rows.nth(0).getByRole("button", { name: "Make a new clip" }).click();
  await expect.poll(() => runs.starts.length).toBe(1);
  expect(runs.starts[0]).toMatchObject({ what: "clip", shotIds: [film.shots[0].id] });
});

test("ST-8: Redo all shots asks first, with what leaves the film, and only then writes", async ({ page, request }) => {
  const film = await sampleFilm(request, "Redo Asks Film");
  await edit(request, film.id, "set_plan", { brief: "A lighthouse keeper and a storm", filmSeconds: 20 });
  await page.route("**/plan/status", async (route) => {
    const real = await route.fetch();
    await route.fulfill({ json: { ...(await real.json()), chatModel: { name: "Mock Writer 8B", ref: "mock/writer", vision: false } } });
  });
  let asked = 0;
  await page.route("**/plan/propose", (route) => {
    asked += 1;
    return route.fulfill({ json: {
      model: "Mock Writer 8B", seconds: 1, sawPictures: false, note: "", shotCap: 10, capReason: "model", total: 10, fitted: 0,
      shots: [{ title: "The storm", stillPrompt: "Waves break on the rocks", motionPrompt: "Spray rises", seconds: 10, referenceImages: [], castOut: [] }],
    } });
  });
  await openProject(page, film.name, "Shots");
  const redo = page.getByRole("button", { name: "Redo all shots" }).first();
  await expect(redo).toBeEnabled({ timeout: 20_000 });
  await redo.click();
  const dialog = page.getByRole("alertdialog", { name: "Write every shot again?" });
  await expect(dialog).toContainText("4 pictures and 4 clips");
  await look(page, "st8-redo-asks");
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(dialog).toHaveCount(0);
  expect(asked).toBe(0);
  expect((await loadFilm(request, film.id)).shots).toHaveLength(4);
  await redo.click();
  await dialog.getByRole("button", { name: "Redo all shots" }).click();
  await expect(page.locator(".flow-shot")).toHaveCount(1);
  expect(asked).toBe(1);
  // With nothing made there is nothing to lose, so it does not ask.
  await page.getByRole("button", { name: "Redo all shots" }).first().click();
  await expect.poll(() => asked).toBe(2);
  await expect(page.getByRole("alertdialog")).toHaveCount(0);
});

test("ST-26: Tab goes through the header as it is drawn: settings and Undo, then the steps, then the step line", async ({ page, request }) => {
  const film = await sampleFilm(request, "Tab Order Film");
  await edit(request, film.id, "edit_shot", { shotId: film.shots[0].id, title: "A new dawn" }); // so Undo is on
  await openProject(page, film.name, "Pictures");
  const header = page.locator(".project-shell__header");
  await expect(header.getByRole("button", { name: "Undo" })).toBeEnabled();
  for (const width of [375, 1100, 1400]) {
    await page.setViewportSize({ width, height: 900 });
    await header.locator(".project-shell__back").focus();
    const tops: number[] = [];
    const names: string[] = [];
    for (;;) {
      const at = await page.evaluate(() => {
        const el = document.activeElement as HTMLElement;
        const part = el.closest(".project-shell__actions, .stage-rail__row, .stage-rail__panel, .project-shell__back");
        return el.closest(".project-shell__header") && part ? { top: part.getBoundingClientRect().top + window.scrollY, name: el.textContent ?? "" } : null;
      });
      if (!at) break;
      tops.push(Math.round(at.top));
      names.push(at.name);
      await page.keyboard.press("Tab");
    }
    expect(names.join(" | "), `${width}`).toMatch(/Projects.*Project settings.*Undo.*Pictures.*Back: Shots.*Next: Clips/);
    expect(tops, `${width}`).toEqual([...tops].sort((a, b) => a - b));
  }
});

test("ST-10, 16, 17, 18, 24: the finished run's card is small, counts what is there and has the one bright button", async ({ page, request }) => {
  const film = await sampleFilm(request, "Finished Card Film");
  // Two spoken lines, none with a sound: no voice fits, so the run left them silent.
  for (const [i, text] of ["The light is out.", "Then row faster."].entries()) await op(request, film, "set_lines", { shotId: film.shots[i].id, lines: [{ text }] });
  const picks = (await loadFilm(request, film.id)).shots.map((s) => s.activeTake);
  await page.route(new RegExp(`/api/storyboard/projects/${film.id}$`), async (route: Route) => {
    if (route.request().method() !== "GET") return route.fallback();
    const response = await route.fetch();
    const body = (await response.json()) as { project: { flow?: Record<string, unknown> }; guide: { quality: { draftShots: string[] } } };
    body.project.flow = { ...(body.project.flow ?? {}), writerPicks: picks };
    body.guide.quality.draftShots = film.shots.slice(0, 3).map((s) => s.id);
    await route.fulfill({ response, json: body });
  });
  const notes = [{ code: "cast-words", shots: 2 }, ...film.shots.map((_, i) => ({ code: "tries", shot: i + 1, tries: 3 }))];
  await mockRun(page, film.id, { snapshot: { run: run({ state: "stopped", phase: "stopped", stopCode: "complete_rest", stoppedAt: 3, grant: null }), rest: restAt(null), notes } });
  await openProject(page, film.name, "Clips");
  await expect(card(page)).toContainText("Everything before Export is done.");
  await expect(card(page)).toContainText("3 clips are draft size. Export can make them again at full size.");
  await expect(card(page).getByTestId("run-lines")).toHaveCount(0); // no line is spoken, so none is counted
  await expect(card(page).getByTestId("run-picks")).toHaveText("Writer's picks:Pictures (4)Clips (4)");
  await expect(card(page).getByText("Shot 1 took 3 tries.")).toBeHidden();
  await look(page, "st17-finished-folded");
  await card(page).getByText("5 notes").click();
  await expect(card(page).getByText("Shot 1 took 3 tries.")).toBeVisible();
  await look(page, "st17-finished-open");
  const top = page.locator(".project-shell__top");
  await expect(top.locator(".primary-button")).toHaveText(["Export"]);
  await card(page).getByRole("button", { name: "Export", exact: true }).click();
  await expect(page.locator("#project-panel-export")).toBeVisible();
  await expect(card(page)).toContainText("Everything before Export is done.");
  await expect(card(page).getByRole("button", { name: "Export", exact: true })).toHaveCount(0);
  await look(page, "st16-on-export");
});
