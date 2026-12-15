import { test, expect } from "./fixtures";
import type { APIRequestContext } from "@playwright/test";
import { API_BASE, TOKEN, openProject, writeFixtureMedia } from "./helpers";

// Shot editor, cast and Make fixes from the 2026-12-15 review: Import footage offers this project's own takes
// first and keeps the rest under "Other projects and the galleries"; a character with no name reads "Unnamed
// character" (never its id) with Name it and Remove; an empty character is not a cast; Make leaves out a shot with
// no prompt and says so, with a button that opens it.
// Seeded through the backend's own API; nothing is rendered.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Payload {
  project: {
    id: string;
    revision: number;
    shots: Array<{ id: string; takes: unknown[] }>;
    references: { characters: Array<{ id: string; name: string }> };
  };
}

async function seed(request: APIRequestContext, name: string) {
  const media = writeFixtureMedia();
  const post = async (url: string, data: unknown): Promise<Payload> => {
    const response = await request.post(`${API_BASE}${url}`, { headers, data });
    expect(response.ok(), `${url} -> ${response.status()}`).toBeTruthy();
    return (await response.json()) as Payload;
  };
  let payload = await post("/api/storyboard/projects", { name, defaults: {} });
  const id = payload.project.id;
  const op = async (opName: string, args: Record<string, unknown>) => {
    payload = await post(`/api/storyboard/projects/${id}/ops`, { revision: payload.project.revision, op: opName, args });
  };
  await op("add_shot", { stillPrompt: "a lighthouse at dawn" });
  await op("add_shot", {});
  await op("add_shot", {});
  const [first, second] = payload.project.shots.map((shot) => shot.id);
  await op("import_take", { shotId: second, still: media.still });
  await op("add_reference", { kind: "character", name: "" });
  const empty = payload.project.references.characters[0].id;
  await op("edit_shot", { shotId: first, referenceImages: [empty] });
  return { id, empty };
}

test("Import footage: this project's takes first, a take imports as a new take", async ({ page, request }) => {
  const project = await seed(request, "Import Footage Film");
  await openProject(page, "Import Footage Film", "Pictures");
  await page.locator("[data-shot-row]").first().getByRole("button", { name: "More settings" }).click();
  const editor = page.locator(".shot-editor");
  const own = editor.getByTestId("import-this-project");
  await expect(own.getByText("From this project")).toBeVisible();
  const tile = own.getByRole("button", { name: "Shot 2, take 1: still" });
  await expect(tile).toBeVisible();
  // A fresh run has no gallery files, so there is no "Other projects" group to open.
  await expect(editor.getByTestId("import-other-projects")).toHaveCount(0);
  await tile.click();
  await expect.poll(async () => {
    const response = await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers });
    const body = (await response.json()) as Payload;
    return body.project.shots[0].takes.length;
  }).toBe(1);
});

test("an unnamed character: never its id, and Name it saves a name", async ({ page, request }) => {
  const project = await seed(request, "Unnamed Cast Film");
  await openProject(page, "Unnamed Cast Film", "Pictures");
  await page.locator("[data-shot-row]").first().getByRole("button", { name: "More settings" }).click();
  const editor = page.locator(".shot-editor");
  const refs = editor.locator("fieldset.shot-editor__refs").first();
  await expect(refs.getByText("No name, words or picture yet, so no shot uses it.")).toBeVisible();
  await expect(refs).not.toContainText(project.empty);
  await expect(refs.getByText("Unnamed character").first()).toBeVisible();
  await refs.getByRole("button", { name: "Name it" }).click();
  await refs.getByRole("textbox").fill("Elara");
  await refs.getByRole("button", { name: "Save name" }).click();
  await expect(refs.getByRole("checkbox", { name: "Elara" })).toBeVisible();
  await expect(refs).not.toContainText("Unnamed character");
});

test("an empty character can be removed from the shot editor, and its Cast card says it is empty", async ({ page, request }) => {
  await seed(request, "Empty Cast Film");
  await openProject(page, "Empty Cast Film", "Cast");
  await expect(page.getByText("Empty: give it a name, a few words or a picture, or remove it.")).toBeVisible();
  await openProject(page, "Empty Cast Film", "Pictures");
  await page.locator("[data-shot-row]").first().getByRole("button", { name: "More settings" }).click();
  const refs = page.locator(".shot-editor fieldset.shot-editor__refs").first();
  await refs.getByRole("button", { name: "Remove" }).click();
  await expect(refs).not.toContainText("Unnamed character");
});

test("Make leaves out shots with no prompt, names them and opens the first", async ({ page, request }) => {
  await seed(request, "No Prompt Film");
  await openProject(page, "No Prompt Film", "Pictures");
  // Shot 1 has words and no picture; shot 2 has an imported picture and no words; shot 3 has neither.
  const note = page.getByRole("note").filter({ hasText: "no words yet" });
  await expect(note).toContainText("Shot 3 has no words yet, so Make leaves it out.");
  await expect(page.getByRole("button", { name: "Make a picture for the 1 shot without one" })).toBeVisible();
  // The words are written on Shots: the shot opens there with its words focused (review M6).
  await note.getByRole("button", { name: "Write the words" }).click();
  await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Shots\b/ })).toHaveAttribute("aria-selected", "true");
  await expect(page.locator(".flow-shot").nth(2).locator("textarea:not([disabled])").first()).toBeFocused();
});
