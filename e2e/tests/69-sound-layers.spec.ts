import { test, expect } from "./fixtures";
import type { APIRequestContext, Route } from "@playwright/test";
import { API_BASE, TOKEN, openProject } from "./helpers";

// Film sound layers (B1491). The run home has no sound model and no clips, so the ambience state and its job are
// answered here; the layer volumes, the dip under speech, the beds switch and keeping a clip's music go through the
// backend's own ops and are read back from the project.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Sound { levelClips: boolean; duckDb: number; ambience: boolean; dialogueDb: number; clipDb: number; ambienceDb: number; musicDb: number }
interface Film { id: string; name: string; revision: number; export: { sound?: Sound }; shots: Array<{ id: string; keepClipMusic?: boolean }> }

async function post(request: APIRequestContext, url: string, data: unknown): Promise<Film> {
  const response = await request.post(`${API_BASE}${url}`, { headers, data });
  expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return ((await response.json()) as { project: Film }).project;
}

async function load(request: APIRequestContext, id: string): Promise<Film> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return ((await response.json()) as { project: Film }).project;
}

async function seed(request: APIRequestContext, name: string): Promise<Film> {
  let film = await post(request, "/api/storyboard/projects", { name, defaults: {} });
  for (const title of ["Pier", "Cabin"]) {
    film = await post(request, `/api/storyboard/projects/${film.id}/ops`, {
      revision: film.revision, op: "add_shot", args: { title, stillPrompt: `the ${title.toLowerCase()} at night`, seconds: 3 },
    });
  }
  return film;
}

function ambience(id: string, film: Film, extra: Record<string, unknown> = {}) {
  return {
    on: true, left: 2, how: "model", reason: null, model: { id: "sa3", name: "Stable Audio 3" }, unmeasured: 0, music: [],
    estimate: { seconds: 20, basis: "estimated" }, job: null,
    scenes: [
      { first: film.shots[0].id, last: film.shots[0].id, shots: [1], place: "Pier", seconds: 3, bed: null },
      { first: film.shots[1].id, last: film.shots[1].id, shots: [2], place: "Cabin", seconds: 3, bed: null },
    ],
    ...extra,
  };
}

test("Timeline: the layer volumes, the dip under speech and the beds switch are saved on the project", async ({ page, request }) => {
  const film = await seed(request, "Sound Layers Film");
  await page.route(`${API_BASE}/api/storyboard/projects/${film.id}/ambience`, (route: Route) => route.fulfill({ json: ambience(film.id, film) }));
  await openProject(page, "Sound Layers Film", "Timeline");
  const card = page.getByTestId("sound-layers-card");
  await expect(card.getByRole("heading", { name: "Sound layers" })).toBeVisible();
  for (const name of ["Voice", "Clip sound", "Ambience", "Music"]) await expect(card.getByRole("slider", { name })).toBeVisible();

  const music = card.getByRole("slider", { name: "Music" });
  await music.focus();
  for (let i = 0; i < 4; i++) await page.keyboard.press("ArrowLeft");
  await expect(card.getByText("-4 dB")).toBeVisible();
  await expect.poll(async () => (await load(request, film.id)).export.sound?.musicDb).toBe(-4);

  await card.getByRole("combobox", { name: "Music and ambience under the voice" }).selectOption({ label: "6 dB quieter" });
  await expect.poll(async () => (await load(request, film.id)).export.sound?.duckDb).toBe(6);
  await card.getByRole("checkbox", { name: "Even out each clip's own sound" }).click(); // saved by the op, then shown
  await expect.poll(async () => (await load(request, film.id)).export.sound?.levelClips).toBe(false);

  await expect(card.getByTestId("ambience-status")).toContainText("Scenes with ambience: 0 of 2.");
  await expect(card.getByTestId("ambience-status")).toContainText("Made with Stable Audio 3");
  await card.getByRole("checkbox", { name: "One ambience bed under each scene" }).click();
  await expect.poll(async () => (await load(request, film.id)).export.sound?.ambience).toBe(false);
  await expect(card.getByRole("button", { name: "Make the ambience" })).toHaveCount(0);
});

test("Timeline: Make the ambience starts the job and the card follows it", async ({ page, request }) => {
  const film = await seed(request, "Sound Ambience Film");
  let asked = 0;
  const job = (state: string, made: string[]) => ({ job: {
    id: "aj_e2e", projectId: film.id, state, total: 2, made, measured: 0, source: "model", notes: [], error: null,
  } });
  await page.route(`${API_BASE}/api/storyboard/projects/${film.id}/ambience`, (route: Route) => route.fulfill({ json: ambience(film.id, film) }));
  await page.route(`${API_BASE}/api/storyboard/projects/${film.id}/ambience/make`, (route: Route) => {
    asked += 1;
    return route.fulfill({ json: job("running", []) });
  });
  await page.route(`${API_BASE}/api/storyboard/projects/${film.id}/ambience/aj_e2e`, (route: Route) =>
    route.fulfill({ json: job("running", [film.shots[0].id]) }));
  await openProject(page, "Sound Ambience Film", "Timeline");
  const card = page.getByTestId("sound-layers-card");
  await card.getByRole("button", { name: "Make the ambience" }).click();
  await expect.poll(() => asked).toBe(1);
  await expect(card.getByText("Making ambience 2 of 2…")).toBeVisible();
  await expect(card.getByRole("button", { name: "Stop" })).toBeVisible();
});

test("Timeline: a clip with music in its sound is listed, and Keep its sound is saved on the shot", async ({ page, request }) => {
  const film = await seed(request, "Sound Music Film");
  await page.route(`${API_BASE}/api/storyboard/projects/${film.id}/ambience`, (route: Route) =>
    route.fulfill({ json: ambience(film.id, film, { how: null, reason: "No sound model is installed.", model: null,
      music: [{ shotId: film.shots[1].id, number: 2, notes: 14 }] }) }));
  await openProject(page, "Sound Music Film", "Timeline");
  const card = page.getByTestId("sound-layers-card");
  // The warning style with the way to get a model, as on the Music card (polish review M4).
  const warning = card.locator(".callout.warning");
  await expect(warning).toContainText("no sound model is installed");
  await expect(warning.getByRole("button", { name: "Open Music and Audio Models" })).toBeVisible();
  await expect(card.getByRole("button", { name: "Make the ambience" })).toBeDisabled();
  const list = card.getByTestId("clip-music-list");
  await expect(list.getByText("Music was found in the sound of shot 2. Its sound is muted in the film.")).toBeVisible();
  await list.getByRole("button", { name: "Keep the sound of shot 2" }).click();
  await expect.poll(async () => (await load(request, film.id)).shots[1].keepClipMusic).toBe(true);
});
