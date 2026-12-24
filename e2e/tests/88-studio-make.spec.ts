import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { Locator, Page, Route } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, RUN_HOME, TOKEN, openProject, writeFixtureMedia } from "./helpers";
import { loadFilm, mockVariationRuns, op, sampleFilm, type Film } from "./variationsMocks";

// Making a film tells the truth and loses no click (fresh review of films).
// SF-01: a sung film whose clips model cannot lip-sync says so on Clips and in Do the rest, before anything is made,
// with the model to get and the film without lip sync.
// SF-03: a change made while another window changed something else is kept; one that would undo the other's change is
// not made, and the notice is where the person looks.
// SF-06: a clip that failed reads in plain words with one button, also a new take beside an older one, after a reload.
// SF-10: the bright button on Lip sync starts the clips; a clip that failed reads as failed.
// Export shows the run while Make at full size works.
// The run's backend has no model: the models and the runs are stood in for here, everything else is the backend's.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
// Screenshots at both widths, in both themes, in English and German, when E2E_SHOTS_DIR is set; otherwise nowhere.
const shotsDir = process.env.E2E_SHOTS_DIR;

/** The open page in another language, as it stands. */
async function speak(page: Page, locale: string): Promise<void> {
  await page.evaluate(async (to) => { await (await import(/* @vite-ignore */ "/src/i18n/index.ts" as string)).changeLocale(to); }, locale);
}

async function look(page: Page, name: string, at: Locator): Promise<void> {
  if (!shotsDir) return;
  mkdirSync(shotsDir, { recursive: true });
  const size = page.viewportSize()!;
  for (const width of [1100, 390]) {
    await page.setViewportSize({ width, height: width === 390 ? 844 : 900 });
    for (const [locale, theme] of [["de", "light"], ["de", "dark"], ["en", "dark"], ["en", "light"]]) {
      await speak(page, locale);
      await page.evaluate((to) => { document.documentElement.dataset.theme = to; }, theme);
      await at.scrollIntoViewIfNeeded();
      await page.screenshot({ path: path.join(shotsDir, `${name}-${width}-${locale}-${theme}.png`), animations: "disabled" });
      expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth), `${name} at ${width}`).toBeLessThanOrEqual(0);
    }
  }
  await page.setViewportSize(size);
}

/** Six seconds of a soft tone: a song is at least 5 s long. */
function writeSong(): string {
  const rate = 16000, samples = rate * 6;
  const wav = Buffer.alloc(44 + samples * 2);
  wav.write("RIFF", 0); wav.writeUInt32LE(36 + samples * 2, 4); wav.write("WAVEfmt ", 8); wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22); wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write("data", 36); wav.writeUInt32LE(samples * 2, 40);
  for (let i = 0; i < samples; i++) wav.writeInt16LE(Math.round(3000 * Math.sin((2 * Math.PI * 220 * i) / rate)), 44 + i * 2);
  const file = path.join(RUN_HOME, "e2e-song-88.wav");
  writeFileSync(file, wav);
  return file;
}

const PICK = {
  id: "example/lip-sync-model", name: "Lip Sync Model", repo: "example/lip-sync-model", installed: false, sizeGb: 20.5, fits: "good",
  runtimeRequired: null, engineMissing: null, gated: false, licence: null,
};

/** The ready check's clips line, whose missing lip-sync model is always the same one whatever this computer can run. */
async function mockReady(page: Page, film: Film, gap: "pick" | "none"): Promise<void> {
  await page.route(`**/api/storyboard/projects/${film.id}/lead/ready`, async (route: Route) => {
    const response = await route.fetch();
    const body = (await response.json()) as { lines: Array<Record<string, unknown> & { lipSync?: Record<string, unknown> }> };
    for (const line of body.lines) {
      if (gap === "none") delete line.lipSync;
      else if (line.lipSync) line.lipSync.pick = PICK;
    }
    await route.fulfill({ response, json: body });
  });
}

/** Changes the saved film before the app opens it. */
function editSaved(film: Film, change: (project: Record<string, unknown> & { shots: Array<Record<string, unknown>>; batches: unknown[] }) => void): void {
  const file = path.join(RUN_HOME, (readdirSync(RUN_HOME, { recursive: true }) as string[]).find((name) => name.endsWith(path.join(film.id, "project.json")))!);
  const project = JSON.parse(readFileSync(file, "utf8"));
  change(project);
  writeFileSync(file, JSON.stringify(project));
}

/** Shot `index`'s last clip failed with `error`: the film keeps the take it has, if any. */
function failClip(film: Film, index: number, error: string): void {
  editSaved(film, (project) => {
    project.shots[index].status = "failed";
    project.batches.push({
      id: "b-failed", what: "clip", force: true, state: "done", createdAt: 1, finishedAt: Date.now() / 1000,
      results: [{ shotId: film.shots[index].id, kind: "clip", state: "failed", error }],
    });
  });
}

const SUNG = "2 shots have a vocal to lip-sync, and no clip model that can do that is ready. Lip Sync Model can, after a download of 20.5 GB.";

test.use({ viewport: { width: 1100, height: 900 }, colorScheme: "dark" });

test("SF-01: a sung film says before anything is made that no clips model can lip-sync, and films without on request", async ({ page, request }) => {
  let film = await sampleFilm(request, "Sung Film");
  const { still, tone } = writeFixtureMedia();
  for (const title of ["Verse", "Chorus"]) {
    film = await op(request, film, "add_shot", { title, stillPrompt: title });
    const shotId = film.shots.at(-1)!.id;
    film = await op(request, film, "import_take", { shotId, still });
    film = await op(request, film, "set_vocal_clip", { shotId, audio: tone });
  }
  await mockReady(page, film, "pick");
  await openProject(page, "Sung Film", "Clips");
  const note = page.getByTestId("lip-sync-gap");
  await expect(note).toContainText(SUNG);
  await expect(note.getByRole("button", { name: "Get Lip Sync Model" })).toBeVisible();
  await look(page, "sf01-clips", note);

  await page.getByRole("button", { name: "Do the rest for me" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText(SUNG);
  await look(page, "sf01-rest", dialog);
  await dialog.getByRole("button", { name: "Film without lip sync" }).click();
  await expect(dialog).not.toContainText("lip-sync");
  await page.keyboard.press("Escape");
  await expect(note).toHaveCount(0);
  const now = (await loadFilm(request, film.id)) as unknown as { shots: Array<{ vocalClip: string | null }> };
  expect(now.shots.map((shot) => shot.vocalClip)).toEqual(now.shots.map(() => null));
});

test("SF-01: vocals given after the clips are made say it too, without a reload, and the step line makes none of them", async ({ page, request }) => {
  let film = await sampleFilm(request, "Clips First Film");
  const { tone } = writeFixtureMedia();
  const sung = film.shots.slice(0, 2).map((shot) => shot.id);  // they have their clips
  await mockReady(page, film, "pick");
  const runs = await mockVariationRuns(page, film);
  await openProject(page, "Clips First Film", "Clips");
  const row = page.locator(`[data-shot-row="${sung[0]}"]`);
  await expect(row).toBeVisible();
  await expect(page.getByTestId("lip-sync-gap")).toHaveCount(0);

  for (const shotId of sung) film = await op(request, film, "set_vocal_clip", { shotId, audio: tone });
  // A clip the app made goes stale with the vocal; these were imported, so they are marked as made for other settings.
  editSaved(film, (project) => {
    for (const shot of project.shots.slice(0, 2)) for (const take of shot.takes as Array<Record<string, unknown>>) take.basis = "0123456789abcdef";
  });
  // The next change on this page brings the film as it is now.
  await page.getByRole("radiogroup", { name: "New clips, every shot" }).getByText("Draft").click();
  await expect(page.getByTestId("lip-sync-gap")).toContainText(SUNG);
  const again = page.locator(".stage-rail__button");
  await expect(again).toHaveText("Make them again");
  await expect(again).toBeDisabled();
  await expect(again).toHaveAttribute("title", /cannot|no clip model that can do that is ready/);
  await look(page, "sf01-clips-first", page.getByTestId("lip-sync-gap"));
  await page.getByRole("button", { name: "Do the rest for me" }).click();
  await expect(page.getByRole("dialog")).toContainText(SUNG);
  expect(runs.starts).toEqual([]);
});

test("SF-06: a clip that failed says why with one button, beside an older take too, and still after a reload", async ({ page, request }) => {
  let film = await sampleFilm(request, "Failed Film");
  failClip(film, 0, "RuntimeError: [METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)");
  film = await loadFilm(request, film.id);
  await openProject(page, "Failed Film", "Clips");
  const row = page.locator(`[data-shot-row="${film.shots[0].id}"]`);
  for (const again of [false, true]) {
    if (again) {
      await page.reload();
      if ((await page.locator(".project-shell").count()) === 0) await openProject(page, "Failed Film", "Clips");
    }
    await expect(row).toContainText("There was not enough free memory to make this shot at this size.");
    await expect(row).toContainText("The new clip was not made; the one in the film stays.");
    await expect(row.getByText("Technical details")).toBeVisible();
    await expect(row.getByText("Insufficient Memory")).toBeHidden();
  }
  await look(page, "sf06-clips", row.getByTestId("failure-note"));
});

test("SF-03: a change beside another window's is kept; one on the same thing is not made and says so where one looks", async ({ page, request }) => {
  const film = await sampleFilm(request, "Two Windows Film");
  await openProject(page, "Two Windows Film", "Clips");
  const size = page.getByRole("radiogroup", { name: "New clips, every shot" });
  const saved = async () => (await loadFilm(request, film.id)) as unknown as { shots: Array<{ title: string; clipSize?: string }> };

  await op(request, film, "edit_shot", { shotId: film.shots[0].id, title: "From the other window" });
  await size.getByText("Full size").click();
  await expect.poll(async () => (await saved()).shots.map((shot) => shot.clipSize)).toEqual(film.shots.map(() => "full"));
  expect((await saved()).shots[0].title).toBe("From the other window");
  await expect(page.locator(".conflict-notice")).toHaveCount(0);

  await op(request, film, "set_clip_size", { size: "draft", shotIds: [film.shots[0].id] });
  await op(request, film, "set_clip_size", { size: "full", shotIds: [film.shots[0].id] });
  await op(request, film, "remove_shot", { shotId: film.shots[3].id });
  await size.getByText("Draft").click();
  const notice = page.locator(".conflict-notice");
  await expect(notice).toBeVisible();
  await expect(notice).toBeInViewport({ ratio: 1 });
  await look(page, "sf03-notice", notice);
  await notice.getByRole("button", { name: "Dismiss" }).click();
  await expect(notice).toHaveCount(0);
});

test("SF-10: the bright button on Lip sync starts the clips that wait, and a clip that failed reads as failed", async ({ page, request }) => {
  let film = await sampleFilm(request, "Song Film");
  const { still, tone } = writeFixtureMedia();
  for (const title of ["Verse", "Chorus"]) {
    film = await op(request, film, "add_shot", { title, stillPrompt: title });
    const shotId = film.shots.at(-1)!.id;
    film = await op(request, film, "import_take", { shotId, still });
    film = await op(request, film, "set_vocal_clip", { shotId, audio: tone });
  }
  const song = await request.post(`${API_BASE}/api/storyboard/projects/${film.id}/song`, { headers, data: { revision: film.revision, path: writeSong() } });
  expect(song.ok(), await song.text()).toBeTruthy();
  const [verse, chorus] = film.shots.slice(-2);
  failClip(film, film.shots.length - 1, "OSError: [Errno 28] No space left on device");
  await mockReady(page, film, "none");
  const runs = await mockVariationRuns(page, film);
  await openProject(page, "Song Film");
  const step = (name: RegExp) => page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name });
  await step(/^Song/).click();
  const table = page.locator(".lip-sync-coverage");
  await expect(table.getByRole("row", { name: /Verse/ })).toContainText("Waiting for its clip");
  await expect(table.getByRole("row", { name: /Chorus/ })).toContainText("Did not render");
  await expect(table.getByRole("row", { name: /Chorus/ })).toContainText("The disk is full");
  await look(page, "sf10-table", table);

  await step(/^Lip sync/).click();
  await page.locator(".stage-rail__button.primary-button").click();
  await expect.poll(() => runs.starts.length).toBe(1);
  expect(runs.starts[0]).toMatchObject({ what: "clip", shotIds: [verse.id, chorus.id], force: false });
  await expect(step(/^Clips/)).toHaveAttribute("aria-selected", "true");
});

test("Export shows the run while Make at full size works, with its time left, Pause and Stop", async ({ page, request }) => {
  const film = await sampleFilm(request, "Export Run Film");
  const batch = {
    id: "b-full", what: "clip", force: false, draft: false, state: "running", createdAt: Date.now() / 1000, finishedAt: null,
    results: film.shots.map((shot, i) => ({ shotId: shot.id, kind: "clip", state: i === 0 ? "running" : "queued", takeId: null, error: null })),
  };
  const base = `/api/storyboard/projects/${film.id}`;
  await page.route(new RegExp(`${base}(/ops)?$`), async (route: Route) => {
    const response = await route.fetch();
    const body = (await response.json()) as { project?: { batches: unknown[] } };
    if (body.project) body.project.batches = [...body.project.batches, batch];
    await route.fulfill({ response, json: body });
  });
  await page.route(new RegExp(`${base}/batches/${batch.id}$`), async (route: Route) => {
    await route.fulfill({ json: { batch, revision: (await loadFilm(page.request, film.id)).revision, progress: { kind: "clip", kindIndex: 1, kindTotal: 4, elapsedSeconds: 60, etaSeconds: 540, etaBasis: "clips" } } });
  });
  const posts: string[] = [];
  await page.route(new RegExp(`${base}/batches/${batch.id}/(pause|cancel)$`), async (route: Route) => {
    posts.push(route.request().url().split("/").pop()!);
    await route.fulfill({ json: { batch, cancelled: true, paused: true } });
  });
  await openProject(page, "Export Run Film", "Export");
  const bar = page.locator(".run-bar--running");
  await expect(bar).toContainText("Making clips");
  await expect(bar).toContainText(/9 min/);
  await expect(bar).toBeInViewport();
  await look(page, "export-run", bar);
  await bar.getByRole("button", { name: "Pause" }).click();
  await expect.poll(() => posts).toEqual(["pause"]);
  await expect(bar.getByRole("button", { name: "Stop the rest" })).toBeVisible();
});
