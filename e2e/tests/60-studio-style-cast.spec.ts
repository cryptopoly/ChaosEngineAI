import { test, expect } from "./fixtures";
import type { APIRequestContext, Page, Route } from "@playwright/test";
import { readFileSync } from "node:fs";
import { API_BASE, TOKEN, openProject, writeFixtureMedia } from "./helpers";

// The Style and Cast steps (D0242, WP3). The run home has no picture or chat model, so the writer's replies and the
// candidate job are answered here; pictures of one's own go through the backend's own upload and ops, so picking and
// Clear the others act on real candidates under media/refs/.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Ref { id: string; name: string; description: string; picked: string | null; images: Array<{ path: string }>; candidates: Array<{ id: string; path: string }> }
interface Film { id: string; revision: number; references: { characters: Ref[]; places: Ref[]; styles: Ref[] } }

async function post(request: APIRequestContext, url: string, data: unknown): Promise<Film> {
  const response = await request.post(`${API_BASE}${url}`, { headers, data });
  expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return ((await response.json()) as { project: Film }).project;
}

async function load(request: APIRequestContext, id: string): Promise<Film> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return ((await response.json()) as { project: Film }).project;
}

async function seed(request: APIRequestContext, name: string, pictures: number, words = "carved wood puppets, amber light") {
  let film = await post(request, "/api/storyboard/projects", { name, defaults: {} });
  const op = async (opName: string, args: Record<string, unknown>) => {
    film = await post(request, `/api/storyboard/projects/${film.id}/ops`, { revision: film.revision, op: opName, args });
  };
  await op("add_reference", { kind: "style", name: "", description: words });
  const style = film.references.styles[0].id;
  const png = readFileSync(writeFixtureMedia().still);
  for (let i = 0; i < pictures; i += 1) {
    const upload = await request.post(`${API_BASE}/api/storyboard/uploads`, {
      headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/octet-stream" }, data: png,
    });
    expect(upload.ok()).toBeTruthy();
    await op("add_own_candidate", { refId: style, source: ((await upload.json()) as { handle: string }).handle });
  }
  return { film, style, op };
}

/** The price as a computer with a picture model gives it: with none, Make is off and says so (05-storyboard, 56). */
async function withPictureModel(page: Page, film: Film): Promise<void> {
  await page.route(`**/api/storyboard/projects/${film.id}/candidates/estimate**`, (route: Route) =>
    route.fulfill({ json: { estimate: null, missing: [], waiting: null } }));
}

test("Style: pick a picture, then Clear the others keeps only the pick", async ({ page, request }) => {
  const { film, style } = await seed(request, "Style Pick Film", 2);
  await openProject(page, "Style Pick Film", "Style");
  const step = page.locator("[data-flow-step=style]");
  await expect(step.getByText("2 made. Click one to pick it.")).toBeVisible();
  await expect(step.getByText("None picked yet.", { exact: false })).toBeVisible();
  await step.getByRole("button", { name: "Picture 2", exact: true }).click();
  await expect(step.getByRole("button", { name: "Picture 2, picked" })).toHaveAttribute("aria-pressed", "true");
  await expect(step.getByText("2 made. Picked: picture 2")).toBeVisible();
  await expect.poll(async () => (await load(request, film.id)).references.styles[0].picked).not.toBeNull();
  const ref = (await load(request, film.id)).references.styles[0];
  expect(ref.images[0].path).toBe(ref.candidates.find((c) => c.id === ref.picked)!.path);
  await step.getByRole("button", { name: "Clear the others" }).click();
  await expect(step.locator(".flow-tile")).toHaveCount(1);
  expect((await load(request, film.id)).references.styles[0].candidates.map((c) => c.id)).toEqual([ref.picked]);
  expect(style).toBe(ref.id);
});

test("Style: the writer fills the words; Make sends the words and the count, and shows Making tiles", async ({ page, request }) => {
  const { film } = await seed(request, "Style Make Film", 0, "");
  await withPictureModel(page, film);
  const asked: Array<Record<string, unknown>> = [];
  await page.route(`${API_BASE}/api/storyboard/projects/${film.id}/flow/style-words`, (route: Route) =>
    route.fulfill({ json: { text: "Felt and wire stop-motion, warm tungsten light.", model: "Writer", seconds: 2 } }));
  await page.route(new RegExp(`/api/storyboard/projects/${film.id}/candidates(\\?.*)?$`), async (route: Route) => {
    if (route.request().method() !== "POST") return route.fulfill({ json: { jobs: [] } });
    const body = route.request().postDataJSON() as Record<string, unknown>;
    asked.push(body);
    await route.fulfill({ json: { job: {
      id: "cj_e2e", projectId: film.id, refId: body.refId, kind: "style", count: body.count, prompt: body.prompt, model: "img",
      references: [], state: "queued", made: [], error: null, createdAt: Date.now() / 1000, finishedAt: null,
    } } });
  });
  await page.route(new RegExp(`/api/storyboard/projects/${film.id}/candidates/cj_e2e$`), (route: Route) =>
    route.fulfill({ json: { job: {
      id: "cj_e2e", projectId: film.id, refId: asked[0]?.refId, kind: "style", count: 6, prompt: "", model: "img",
      references: [], state: "running", made: [], error: null, createdAt: Date.now() / 1000, finishedAt: null,
    } } }));
  await openProject(page, "Style Make Film", "Style");
  const step = page.locator("[data-flow-step=style]");
  await expect(step.getByRole("button", { name: "Make 4 pictures" })).toBeDisabled();
  await step.getByRole("button", { name: "Write it from the brief" }).click();
  await expect(step.getByRole("textbox")).toHaveValue("Felt and wire stop-motion, warm tungsten light.");
  await step.getByRole("radio", { name: "6" }).click();
  await step.getByRole("button", { name: "Make 6 pictures" }).click();
  await expect.poll(() => asked.length).toBe(1);
  expect(asked[0]).toMatchObject({ count: 6, prompt: "Felt and wire stop-motion, warm tungsten light." });
  await expect(step.locator(".flow-tile--making")).toHaveCount(6);
  await expect(step.getByRole("button", { name: "Stop making" })).toBeVisible();
});

test("Cast: the writer's characters arrive in one step, each card made with the picked style picture", async ({ page, request }) => {
  const { film, style, op } = await seed(request, "Cast Suggest Film", 1);
  await withPictureModel(page, film);
  const picked = (await load(request, film.id)).references.styles[0].candidates[0].id;
  await op("pick_candidate", { refId: style, candidateId: picked });
  await page.route(`${API_BASE}/api/storyboard/projects/${film.id}/flow/suggest-cast`, (route: Route) =>
    route.fulfill({ json: { model: "Writer", characters: [
      { name: "Elara", description: "young elf, silver hair, green eyes", inEveryShot: true },
      { name: "Borin", description: "old dwarf smith, soot on his apron", inEveryShot: false },
    ] } }));
  await openProject(page, "Cast Suggest Film", "Cast");
  await page.getByRole("button", { name: "Suggest characters from the brief" }).click();
  const elara = page.getByRole("region", { name: "Elara" });
  await expect(elara).toBeVisible();
  await expect(page.getByRole("region", { name: "Borin" })).toBeVisible();
  await expect(elara.getByText("Made with")).toBeVisible();
  await expect(elara.getByRole("button", { name: "Make 4 pictures" })).toBeEnabled();
  await expect(elara.getByRole("checkbox", { name: "In every shot" })).toBeChecked();
  const chars = (await load(request, film.id)).references.characters;
  expect(chars.map((c) => c.name)).toEqual(["Elara", "Borin"]);
});
