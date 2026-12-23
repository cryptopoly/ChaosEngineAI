import type { APIRequestContext, Page, Route } from "@playwright/test";
import { expect } from "./fixtures";
import { API_BASE, TOKEN } from "./helpers";

// Stand-ins for shot variations (spec 57). The run home has no image or video model, so the estimate and the batch
// are answered here; the takes a run would make are imported through the backend's own ops, from the shot's own
// picture (same file, same hash), so they group under that picture as real variations do.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

export interface FilmTake {
  id: string;
  still: string | null;
  clip: string | null;
}

export interface FilmShot {
  id: string;
  title: string;
  activeTake: string | null;
  status?: string;
  takes: FilmTake[];
}

export interface Film {
  id: string;
  name: string;
  revision: number;
  shots: FilmShot[];
  batches: Array<{ id: string; what: string; state: string }>;
}

async function post(request: APIRequestContext, url: string, data: unknown): Promise<Film> {
  const response = await request.post(`${API_BASE}${url}`, { headers, data });
  expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return ((await response.json()) as { project: Film }).project;
}

export async function loadFilm(request: APIRequestContext, id: string): Promise<Film> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  expect(response.ok()).toBeTruthy();
  return ((await response.json()) as { project: Film }).project;
}

/** The bundled sample film: four shots, one take each, every take with a still and a clip. */
export async function sampleFilm(request: APIRequestContext, name: string): Promise<Film> {
  return await post(request, "/api/storyboard/sample", { name });
}

export async function op(request: APIRequestContext, film: Film, name: string, args: Record<string, unknown>): Promise<Film> {
  const latest = await loadFilm(request, film.id);
  return await post(request, `/api/storyboard/projects/${film.id}/ops`, { revision: latest.revision, op: name, args });
}

/**
 * `n` more takes of shot `index`, as a variation run leaves them: each holds the take in use's picture (with its clip
 * when `clips`), and the film keeps the take it used. Returns the new take ids, oldest first.
 */
export async function addVariations(request: APIRequestContext, film: Film, index: number, n: number, clips: boolean): Promise<string[]> {
  const shot = (await loadFilm(request, film.id)).shots[index];
  const source = shot.takes.find((take) => take.id === shot.activeTake)!;
  let latest = film;
  for (let i = 0; i < n; i++) {
    latest = await op(request, latest, "import_take", { shotId: shot.id, still: source.still, ...(clips && source.clip ? { clip: source.clip } : {}) });
  }
  // An import becomes the take in use; a variation never does.
  latest = await op(request, latest, "pick_take", { shotId: shot.id, takeId: source.id });
  const made = latest.shots[index].takes.slice(-n).map((take) => take.id);
  expect(made).toHaveLength(n);
  return made;
}

export interface VariationRuns {
  /** Bodies of every batch start, in order. */
  starts: Array<Record<string, unknown>>;
  /** Ids of the runs asked to cancel, in order. */
  cancels: string[];
  /** Bodies of every estimate asked for. */
  estimates: Array<Record<string, unknown>>;
  /** Ends the running stand-in batch; its record names `takeIds` as the takes it made (the panel's New marks). */
  finish: (takeIds: string[]) => void;
}

/** Seconds the stand-in estimate gives one variation: a picture, a clip. */
export const STILL_SECONDS = 20;
export const CLIP_SECONDS = 90;

/**
 * Answer the estimate and the batch routes of project `film` (and add the finished stand-in batch to its record). A run
 * started while the first one runs waits its turn (`queued`), as the backend's turns make it, until it is cancelled.
 */
export async function mockVariationRuns(page: Page, film: Film, firstAnswerMs = 0): Promise<VariationRuns> {
  type Run = Record<string, unknown> & { id: string; state: string; results: Array<Record<string, unknown>> };
  const runs: VariationRuns & { record: Run | null; waiting: Run[] } = {
    starts: [], cancels: [], estimates: [], record: null, waiting: [], finish: () => undefined,
  };
  const base = `**/api/storyboard/projects/${film.id}`;

  await page.route(`${base}/estimate`, async (route: Route) => {
    const body = (route.request().postDataJSON() ?? {}) as Record<string, unknown>;
    runs.estimates.push(body);
    const count = Number(body.count ?? 1);
    const shots = Array.isArray(body.shotIds) && body.shotIds.length > 0 ? body.shotIds.length : film.shots.length;
    const stills = body.what === "more-stills" ? count * shots : 0;
    const clips = body.what === "more-clips" ? count * shots : body.what === "more-stills" ? 0 : shots;
    const seconds = stills * STILL_SECONDS + clips * CLIP_SECONDS;
    await route.fulfill({
      json: {
        what: body.what ?? "both", shots, stills, clips, seconds, stillSeconds: stills * STILL_SECONDS, clipSeconds: clips * CLIP_SECONDS,
        peakGb: 21, totalGb: 64, diskMb: 10 * (stills + clips), basis: "estimated", missing: [], imageModel: "Img", videoModel: "Vid", room: "fits",
        passes: { draft: { clipWidth: 640, clipHeight: 368 } }, // the draft size of the model Automatic uses
      },
    });
  });

  const record = (body: Record<string, unknown>, state: string, takeIds: string[], id = "b-variations"): Run => {
    const what = String(body.what);
    const kind = what === "more-stills" ? "still" : "clip";
    const shotIds = (body.shotIds as string[] | null) ?? [film.shots[0].id];
    const count = Number(body.count ?? 1);
    const results = shotIds.flatMap((shotId) =>
      Array.from({ length: count }, (_, i) => ({
        shotId, kind, variation: i + 1, state: state === "done" ? "done" : i === 0 && state === "running" ? "running" : "queued",
        takeId: state === "done" ? takeIds[i] ?? null : null, error: null,
      })),
    );
    return { id, what, force: false, draft: false, state, createdAt: Date.now() / 1000, finishedAt: state === "done" ? Date.now() / 1000 : null, results };
  };

  await page.route(`${base}/batches`, async (route: Route) => {
    if (route.request().method() !== "POST") return route.fallback();
    const body = (route.request().postDataJSON() ?? {}) as Record<string, unknown>;
    runs.starts.push(body);
    let made: Run;
    if (runs.record?.state === "running") {
      made = record(body, "queued", [], `b-waiting-${runs.waiting.length + 1}`);
      runs.waiting.push(made);
    } else {
      made = runs.record = record(body, "running", []);
    }
    const latest = await loadFilm(page.request, film.id);
    if (runs.starts.length === 1 && firstAnswerMs > 0) await new Promise((done) => setTimeout(done, firstAnswerMs));
    await route.fulfill({ json: { batch: made, revision: latest.revision, batchId: made.id } });
  });

  const byId = (id: string) => (runs.record?.id === id ? runs.record : runs.waiting.find((run) => run.id === id) ?? null);

  await page.route(new RegExp(`/api/storyboard/projects/${film.id}/batches/([^/]+)/cancel$`), async (route: Route) => {
    const id = decodeURIComponent(/batches\/([^/]+)\/cancel$/.exec(route.request().url())![1]);
    runs.cancels.push(id);
    const run = byId(id);
    if (run) {
      run.state = "cancelled";
      run.results = run.results.map((r) => (r.state === "queued" ? { ...r, state: "skipped" } : r));
    }
    await route.fulfill({ json: { cancelled: Boolean(run) } });
  });

  await page.route(new RegExp(`/api/storyboard/projects/${film.id}/batches/([^/]+)$`), async (route: Route) => {
    if (route.request().method() !== "GET") return route.fallback();
    const id = decodeURIComponent(/batches\/([^/]+)$/.exec(route.request().url())![1]);
    const latest = await loadFilm(page.request, film.id);
    await route.fulfill({ json: { batch: byId(id), revision: latest.revision, progress: null } });
  });

  // Every project payload of this film carries the stand-in batches that are not running (the finished one, those
  // waiting their turn or cancelled), as the real record would.
  await page.route(new RegExp(`/api/storyboard/projects/${film.id}(/ops|/undo|/redo)?$`), async (route: Route) => {
    const response = await route.fetch();
    const body = (await response.json()) as { project?: { batches: unknown[] } };
    const shown = [runs.record, ...runs.waiting].filter((run): run is Run => run !== null && run.state !== "running");
    if (body.project) body.project.batches = [...body.project.batches, ...shown];
    await route.fulfill({ response, json: body });
  });

  runs.finish = (takeIds: string[]) => {
    const body = runs.starts.at(-1) ?? {};
    runs.record = record(body, "done", takeIds);
  };
  return runs;
}
