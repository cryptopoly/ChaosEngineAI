import { test, expect } from "./fixtures";
import type { APIRequestContext, Route } from "@playwright/test";
import { API_BASE, TOKEN, openProject } from "./helpers";

// One voice per character (B1489). The run home has no voice model, so the voice list, the suggested voices and the
// speech job are answered here; the edits (a character's voice, a shot's lines) go through the backend's own ops and are
// read back from the project.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Line { id: string; text: string; speaker: string | null; clipId: string | null }
interface Ref { id: string; name: string; voice?: string | null }
interface Film { id: string; name: string; revision: number; references: { characters: Ref[] }; shots: Array<{ id: string; lines?: Line[] }> }

const VOICES = [
  { id: "af_bella", name: "Bella", kind: "builtin", language: "en-US", languageLabel: "English (US)", gender: "female",
    model: "kokoro", models: ["kokoro"], capabilities: { speak: true, style: false, clone: false, design: false }, available: true, grade: "A-" },
  { id: "am_fenrir", name: "Fenrir", kind: "builtin", language: "en-US", languageLabel: "English (US)", gender: "male",
    model: "kokoro", models: ["kokoro"], capabilities: { speak: true, style: false, clone: false, design: false }, available: true, grade: "C+" },
];

async function post(request: APIRequestContext, url: string, data: unknown): Promise<Film> {
  const response = await request.post(`${API_BASE}${url}`, { headers, data });
  expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return ((await response.json()) as { project: Film }).project;
}

async function load(request: APIRequestContext, id: string): Promise<Film> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return ((await response.json()) as { project: Film }).project;
}

async function seed(request: APIRequestContext, name: string) {
  let film = await post(request, "/api/storyboard/projects", { name, defaults: {} });
  const op = async (opName: string, args: Record<string, unknown>) => {
    film = await post(request, `/api/storyboard/projects/${film.id}/ops`, { revision: film.revision, op: opName, args });
    return film;
  };
  await op("set_plan", { brief: "Mara and Tom talk at the harbour." });
  await op("add_characters", { characters: [{ name: "Mara", description: "a young woman" }, { name: "Tom", description: "an old man" }] });
  await op("add_shot", { title: "Harbour", stillPrompt: "a quiet harbour at dusk", seconds: 4 });
  return { film: () => film, op };
}

test("Cast: Pick voices for me gives each character their own voice, and Hear it is offered", async ({ page, request }) => {
  const { film } = await seed(request, "Voices Cast Film");
  const id = film().id;
  const [mara, tom] = film().references.characters;
  await page.route("**/api/voice/voices", (route: Route) => route.fulfill({ json: { voices: VOICES } }));
  await page.route(`${API_BASE}/api/storyboard/projects/${id}/voices/suggest`, (route: Route) =>
    route.fulfill({ json: { voices: { [mara.id]: "af_bella", [tom.id]: "am_fenrir" }, speech: null } }));
  await openProject(page, "Voices Cast Film", "Cast");
  const maraCard = page.getByRole("region", { name: "Mara" });
  await expect(maraCard.getByText("Automatic: picked when the lines are spoken")).toBeVisible();
  await expect(maraCard.getByRole("button", { name: "Hear Mara's voice" })).toBeDisabled();
  await page.getByRole("button", { name: "Pick voices for me" }).click();
  await expect.poll(async () => (await load(request, id)).references.characters.map((c) => c.voice)).toEqual(["af_bella", "am_fenrir"]);
  await expect(maraCard.getByRole("button", { name: "Hear Mara's voice" })).toBeEnabled();
  await expect(page.getByRole("button", { name: "Pick voices for me" })).toBeDisabled();

  // Change Tom's voice by hand from the voice list.
  const tomCard = page.getByRole("region", { name: "Tom" });
  await tomCard.getByRole("button", { name: "Change voice" }).click();
  await tomCard.getByRole("radio", { name: /Bella/ }).click();
  await expect.poll(async () => (await load(request, id)).references.characters[1].voice).toBe("af_bella");
  await expect(page.getByText("Mara, Tom share one voice.")).toBeVisible();
});

test("Shots: a line is written with who says it, and saved by cast id", async ({ page, request }) => {
  const { film } = await seed(request, "Voices Shots Film");
  const id = film().id;
  const mara = film().references.characters[0];
  await openProject(page, "Voices Shots Film", "Shots");
  const lines = page.getByRole("group", { name: "Lines said in shot 1" });
  // A shot with no line shows only "Add a line" (polish review n6).
  await expect(lines.getByRole("textbox")).toHaveCount(0);
  await lines.getByRole("button", { name: "Add a line" }).click();
  await lines.getByRole("textbox", { name: "Line 1 of shot 1" }).fill("Is the boat back yet?");
  await lines.getByRole("combobox", { name: "Who says line 1" }).selectOption({ label: "Mara" });
  await expect.poll(async () => (await load(request, id)).shots[0].lines?.map((l) => [l.speaker, l.text]))
    .toEqual([[mara.id, "Is the boat back yet?"]]);
  await expect(lines.getByText("Not spoken yet")).toBeVisible();
});

test("Timeline: Speak the lines starts the speech job and the card follows it", async ({ page, request }) => {
  const { film, op } = await seed(request, "Voices Timeline Film");
  const id = film().id;
  await op("set_lines", { shotId: film().shots[0].id, lines: [{ speaker: "Mara", text: "Is the boat back?" }, { speaker: "", text: "It was not." }] });
  let asked = 0;
  const job = (state: string, spoken: string[]) => ({ job: {
    id: "sj_e2e", projectId: id, state, total: 2, spoken, picked: {}, notes: [], error: null,
  } });
  await page.route(`${API_BASE}/api/storyboard/projects/${id}/lines`, (route: Route) =>
    route.fulfill({ json: { total: 2, left: 2, speech: null, jobs: [] } }));
  await page.route(`${API_BASE}/api/storyboard/projects/${id}/lines/speak`, (route: Route) => {
    asked += 1;
    return route.fulfill({ json: job("running", []) });
  });
  await page.route(`${API_BASE}/api/storyboard/projects/${id}/lines/sj_e2e`, (route: Route) =>
    route.fulfill({ json: job("running", ["x"]) }));
  await openProject(page, "Voices Timeline Film", "Timeline");
  const card = page.getByTestId("spoken-lines-card");
  await expect(card.getByText("2 lines to speak.")).toBeVisible();
  await card.getByRole("button", { name: "Speak the lines" }).click();
  await expect.poll(() => asked).toBe(1);
  await expect(card.getByText("Speaking line 2 of 2…")).toBeVisible();
  await expect(card.getByRole("button", { name: "Stop" })).toBeVisible();
});
