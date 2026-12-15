import type { APIRequestContext, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, openProject } from "./helpers";

// The Shots step (WP4): the shot list edited in place (words saved on blur, length buttons), who is in each shot (cast
// chips), Extend, move and remove; the length bar with "Spread N s over the shots"; Suggest shots landing as the
// film's shots with one Undo; Rewrite offered as Use this / Keep mine; a shot with no words marked. The run's
// backend has no chat model, so the plan status, the proposal and the rewrite are served by route mocks; every edit
// goes to the real backend and is read back from it.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Shot { id: string; title: string; stillPrompt: string; motionPrompt: string; seconds: number; startFrom: string; referenceImages: string[] }
interface Payload { project: { id: string; revision: number; shots: Shot[]; references: { characters: Array<{ id: string; name: string }> } } }

async function seed(request: APIRequestContext, name: string, opts: { seconds?: number[]; film?: number; brief?: string; blank?: boolean } = {}) {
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
  await op("set_plan", { brief: opts.brief ?? "A one-minute fantasy trailer about Mia and a lighthouse.", filmSeconds: opts.film ?? 30 });
  await op("add_reference", { kind: "character", name: "Mia", description: "a keeper in a yellow coat" });
  for (const [i, seconds] of (opts.seconds ?? []).entries()) {
    await op("add_shot", { title: `Shot ${i + 1} title`, stillPrompt: `picture ${i + 1}`, motionPrompt: "slow push in", seconds });
  }
  if (opts.blank) await op("add_shot", {});
  return { id, mia: payload.project.references.characters[0].id };
}

async function read(request: APIRequestContext, id: string): Promise<Payload["project"]> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return ((await response.json()) as Payload).project;
}

/** The plan status with a loaded chat model (the run has none), and the propose and rework answers. */
async function mockWriter(page: Page, mia: string) {
  await page.route("**/plan/status", async (route) => {
    const real = await route.fetch();
    const body = await real.json();
    await route.fulfill({ json: { ...body, chatModel: { name: "Mock Writer 8B", ref: "mock/writer", vision: false }, shotCap: { seconds: 10, reason: "model" } } });
  });
  await page.route("**/plan/propose", (route) => route.fulfill({ json: {
    model: "Mock Writer 8B", seconds: 3.2, sawPictures: false, note: "", shotCap: 10, capReason: "model", total: 30, fitted: 0,
    shots: [
      { title: "The lamp", stillPrompt: "Mia climbs the lighthouse stairs at dusk", motionPrompt: "She climbs; the camera tilts up", seconds: 10, referenceImages: [mia], castOut: [] },
      { title: "The storm", stillPrompt: "Waves break over the rocks below the tower", motionPrompt: "Spray rises", seconds: 10, referenceImages: [], castOut: [] },
      { title: "The light", stillPrompt: "Mia lights the great lamp", motionPrompt: "The beam sweeps the sea", seconds: 10, referenceImages: [mia], castOut: [] },
    ],
  } }));
  await page.route("**/plan/rework", (route) => route.fulfill({ json: {
    model: "Mock Writer 8B", seconds: 1.1, sawPictures: false, why: "A new angle.",
    shot: { title: "Shot 1 title", stillPrompt: "Low and wide: Mia small at the foot of the tower", motionPrompt: "slow push in", seconds: 4, referenceImages: [mia], castOut: [] },
  } }));
}

test("Suggest shots lands the writer's shots as editable shots, and one Undo takes them away", async ({ page, request }) => {
  const film = await seed(request, "Shots Suggest Film");
  await mockWriter(page, film.mia);
  await openProject(page, "Shots Suggest Film", "Shots");
  await expect(page.getByText("The writer: Mock Writer 8B")).toBeVisible({ timeout: 20_000 });  // a cold backend reads the hardware first
  await expect(page.getByText("No shots yet. The writer can suggest them from the brief, the length (30 s)")).toBeVisible();
  await page.getByRole("button", { name: "Suggest shots" }).click();
  await expect(page.locator(".flow-shot")).toHaveCount(3);
  await expect(page.getByText("The writer wrote 3 shots, 30 s.")).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Title of shot 1" })).toHaveValue("The lamp");
  await expect(page.getByRole("textbox", { name: "What we see in shot 1" })).toHaveValue("Mia climbs the lighthouse stairs at dusk");
  await expect(page.locator(".flow-shot").first().getByRole("button", { name: "Mia" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".flow-shot").nth(1).getByRole("button", { name: "Mia" })).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator(".flow-len__status")).toContainText("30 s");
  await expect(page.locator(".flow-len__status")).toContainText("as asked.");
  // No proposal card any more: the shots are the film's.
  await expect(page.getByRole("button", { name: /Use these/ })).toHaveCount(0);
  expect((await read(request, film.id)).shots.map((s) => s.title)).toEqual(["The lamp", "The storm", "The light"]);
  await page.locator(".flow-shots__landed").getByRole("button", { name: "Undo" }).click();
  await expect(page.locator(".flow-shot")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Suggest shots" })).toBeVisible();
  expect((await read(request, film.id)).shots).toHaveLength(0);
});

test("words, length, cast, Extend, move and remove are edited in place", async ({ page, request }) => {
  const film = await seed(request, "Shots Edit Film", { seconds: [4, 5] });
  await openProject(page, "Shots Edit Film", "Shots");
  const see = page.getByRole("textbox", { name: "What we see in shot 1" });
  await see.fill("Mia at the top of the tower, the lamp behind her");
  await see.blur();
  await expect.poll(async () => (await read(request, film.id)).shots[0].stillPrompt).toBe("Mia at the top of the tower, the lamp behind her");
  const first = page.locator(".flow-shot").first();
  await first.getByRole("button", { name: "Longer" }).click();
  await expect.poll(async () => (await read(request, film.id)).shots[0].seconds).toBe(5);
  await first.getByRole("button", { name: "Mia" }).click();
  await expect(first.getByRole("button", { name: "Mia" })).toHaveAttribute("aria-pressed", "true");
  await expect.poll(async () => (await read(request, film.id)).shots[0].referenceImages).toEqual([film.mia]);
  await first.getByRole("button", { name: "Extend" }).click();
  await expect(page.locator(".flow-shot")).toHaveCount(3);
  const extended = page.locator(".flow-shot").nth(1);
  await expect(extended).toContainText("Carries on from the end of shot 1.");
  await expect(extended.getByRole("textbox", { name: "Title of shot 2" })).toHaveValue("Shot 1 title (more)");
  await expect(extended.getByRole("button", { name: "Mia" })).toHaveAttribute("aria-pressed", "true");
  expect((await read(request, film.id)).shots[1].startFrom).toBe("previous-shot");
  await page.getByRole("button", { name: "Move shot 3 up" }).click();
  await expect.poll(async () => (await read(request, film.id)).shots.map((s) => s.title)).toEqual(["Shot 1 title", "Shot 2 title", "Shot 1 title (more)"]);
  await page.getByRole("button", { name: "Remove shot 3" }).click();
  await expect(page.locator(".flow-shot")).toHaveCount(2);
});

test("the length bar spreads the missing seconds over the shots, within the longest clip", async ({ page, request }) => {
  const film = await seed(request, "Shots Length Film", { seconds: [4, 4, 4], film: 30 });
  await openProject(page, "Shots Length Film", "Shots");
  const status = page.locator(".flow-len__status");
  await expect(status).toContainText("12 s of 30 s");
  await expect(status).toContainText("18 s short.");
  await expect(page.locator(".flow-len__seg")).toHaveCount(3);
  await status.getByRole("button", { name: "Spread 18 s over the shots" }).click();
  await expect(status).toContainText("as asked.");
  expect((await read(request, film.id)).shots.map((s) => s.seconds)).toEqual([10, 10, 10]);
  // One Undo brings every length back.
  await page.getByRole("button", { name: "Undo", exact: true }).first().click();
  await expect(status).toContainText("12 s of 30 s");
});

test("Spread says what is still missing when every shot is at its longest", async ({ page, request }) => {
  await seed(request, "Shots Cap Film", { seconds: [4, 4], film: 30 });
  await openProject(page, "Shots Cap Film", "Shots");
  await page.getByRole("button", { name: "Spread 22 s over the shots" }).click();
  await expect(page.getByText("Every shot is at its longest (10 s), and 10 s are still missing.")).toBeVisible();
  await expect(page.locator(".flow-len__status")).toContainText("20 s of 30 s");
});

test("Rewrite is offered as Use this or Keep mine", async ({ page, request }) => {
  const film = await seed(request, "Shots Rewrite Film", { seconds: [4, 4] });
  await mockWriter(page, film.mia);
  await openProject(page, "Shots Rewrite Film", "Shots");
  await expect(page.getByText("The writer: Mock Writer 8B")).toBeVisible({ timeout: 20_000 });  // a cold backend reads the hardware first
  const first = page.locator(".flow-shot").first();
  await first.getByRole("button", { name: "Rewrite" }).click();
  const suggestion = first.locator(".flow-suggestion");
  await expect(suggestion).toContainText("Low and wide: Mia small at the foot of the tower");
  await suggestion.getByRole("button", { name: "Keep mine" }).click();
  await expect(suggestion).toHaveCount(0);
  expect((await read(request, film.id)).shots[0].stillPrompt).toBe("picture 1");
  await first.getByRole("button", { name: "Rewrite" }).click();
  await first.locator(".flow-suggestion").getByRole("button", { name: "Use this" }).click();
  await expect(first.getByRole("textbox", { name: "What we see in shot 1" })).toHaveValue("Low and wide: Mia small at the foot of the tower");
  const after = (await read(request, film.id)).shots[0];
  expect([after.stillPrompt, after.seconds, after.referenceImages]).toEqual(["Low and wide: Mia small at the foot of the tower", 4, [film.mia]]);
});

test("a shot with no words is marked and counted on the bar", async ({ page, request }) => {
  await seed(request, "Shots Blank Film", { seconds: [5], blank: true });
  await openProject(page, "Shots Blank Film", "Shots");
  await expect(page.locator(".flow-shot.is-blank")).toHaveCount(1);
  await expect(page.locator(".flow-shot").nth(1)).toContainText("No words yet, so this shot cannot be made.");
  await expect(page.locator(".flow-len__seg.is-blank")).toHaveCount(1);
  await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Shots\b/ })).toContainText("1 without words");
});

test("with no chat model the writer's buttons are off and say why (review M2)", async ({ page, request }) => {
  await seed(request, "Shots No Writer Film");
  await openProject(page, "Shots No Writer Film", "Shots");
  const suggest = page.getByRole("button", { name: "Suggest shots" });
  await expect(suggest).toBeDisabled({ timeout: 20_000 });  // a cold backend reads the hardware first
  await expect(suggest).toHaveAttribute("title", /^No chat model is (loaded|installed)\./);
  await page.getByRole("button", { name: "Add a shot by hand" }).click();
  const first = page.locator(".flow-shot").first();
  await expect(first.getByRole("button", { name: "Rewrite" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Redo all shots" })).toBeDisabled();
});

test.describe("at 900 px wide", () => {
  test.use({ viewport: { width: 900, height: 900 } });

  test("each row keeps a small picture, and Extend's icon does not touch its word (review m20)", async ({ page, request }) => {
    await seed(request, "Shots 900 Film", { seconds: [4, 5] });
    await openProject(page, "Shots 900 Film", "Shots");
    const first = page.locator(".flow-shot").first();
    await expect(first.locator(".flow-shot__thumb")).toBeVisible();
    const extend = first.getByRole("button", { name: "Extend" });
    expect(await extend.evaluate((el) => getComputedStyle(el).columnGap)).toBe("6px");
  });
});
