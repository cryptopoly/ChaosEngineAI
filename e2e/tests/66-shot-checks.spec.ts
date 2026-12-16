import type { APIRequestContext, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, openProject } from "./helpers";

// Shot list checks (B1488) on the Shots step: a count above the list, each note on its shot with its fix and Keep as
// is. The checks and every edit are the real backend's; the run has no chat model, so the plan status and the
// writer's rewrite are route mocks.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Shot { id: string; stillPrompt: string; seconds: number }
interface Payload { project: { id: string; revision: number; shots: Shot[]; flow: { checksKept?: string[] }; references: { characters: Array<{ id: string }> } } }

async function seed(request: APIRequestContext, name: string) {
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
  await op("set_plan", { brief: "A keeper and a knight at a lighthouse.", filmSeconds: 30 });
  await op("add_reference", { kind: "character", name: "Mia", description: "a keeper in a yellow coat" });
  const mia = payload.project.references.characters[0].id;
  const rows: Array<[string, number, boolean]> = [
    ["Close-up of Mia at the window", 4, true],
    ["A close-up of Mia, eyes wet", 4, true],
    ["The harbour at dawn", 4, false],
    ["Two knights fight on the bridge", 2.5, false],
    ["A wide shot of the sea", 9, false],
  ];
  await op("apply_plan", { mode: "replace", shots: rows.map(([stillPrompt, seconds, cast], i) => ({
    title: `Shot ${i + 1}`, stillPrompt, motionPrompt: "", seconds, referenceImages: cast ? [mia] : [],
  })) });
  return id;
}

async function read(request: APIRequestContext, id: string): Promise<Payload["project"]> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return ((await response.json()) as Payload).project;
}

async function mockWriter(page: Page) {
  await page.route("**/plan/status", async (route) => {
    const real = await route.fetch();
    const body = await real.json();
    await route.fulfill({ json: { ...body, chatModel: { name: "Mock Writer 8B", ref: "mock/writer", vision: false }, shotCap: { seconds: 10, reason: "model" } } });
  });
  await page.route("**/plan/rework", async (route) => {
    const sent = route.request().postDataJSON() as { message: string };
    expect(sent.message).toContain("No fight");
    await route.fulfill({ json: {
      model: "Mock Writer 8B", seconds: 1.1, sawPictures: false, why: "No fight now.",
      shot: { title: "Shot 4", stillPrompt: "Two knights face each other on the bridge, swords lowered", motionPrompt: "", seconds: 2.5, referenceImages: [], castOut: [] },
    } });
  });
}

const row = (page: Page, n: number) => page.locator(".flow-shot").nth(n - 1);

test("the Shots step flags the shot list before anything renders and each fix clears its note", async ({ page, request }) => {
  const id = await seed(request, "Shot Checks Film");
  await mockWriter(page);
  await openProject(page, "Shot Checks Film", "Shots");
  await expect(page.getByText("The writer: Mock Writer 8B")).toBeVisible({ timeout: 20_000 });
  await expect(page.locator("[data-checks]")).toContainText("4 things to look at before the pictures are made.");

  // Equal lengths: shots 1 to 3, all 4 s.
  const equal = row(page, 1).locator('[data-check="equal-run"]');
  await expect(equal).toContainText("Shots 1 to 3 are all 4 s.");
  await equal.getByRole("button", { name: "Vary the lengths" }).click();
  await expect(equal).toHaveCount(0);
  expect((await read(request, id)).shots.slice(0, 3).map((s) => s.seconds)).toEqual([3, 5, 4]);

  // Mia at the same size twice: the size is swapped in the words.
  const same = row(page, 2).locator('[data-check="same-size"]');
  await expect(same).toContainText("Mia again at the same size (close-up)");
  await same.getByRole("button", { name: "Make it a medium shot" }).click();
  await expect(same).toHaveCount(0);
  await expect(page.getByRole("textbox", { name: "What we see in shot 2" })).toHaveValue("A medium shot of Mia, eyes wet");

  // A fight: the writer's rewrite, offered as Use this / Keep mine.
  const fight = row(page, 4).locator('[data-check="fight"]');
  await expect(fight).toContainText('Fights and people carried ("fight")');
  await fight.getByRole("button", { name: "Rewrite with the writer" }).click();
  await row(page, 4).getByRole("button", { name: "Use this" }).click();
  await expect(fight).toHaveCount(0);
  expect((await read(request, id)).shots[3].stillPrompt).toBe("Two knights face each other on the bridge, swords lowered");

  // A long shot, kept as it is: the note goes and the project remembers it.
  const long = row(page, 5).locator('[data-check="long"]');
  await expect(long).toContainText("9 s is long.");
  await expect(long.getByRole("button", { name: "Shorten to 5 s" })).toBeVisible();
  await long.getByRole("button", { name: "Keep as is" }).click();
  await expect(long).toHaveCount(0);
  await expect(page.locator("[data-checks]")).toHaveCount(0);
  expect((await read(request, id)).flow.checksKept).toEqual([`long:${(await read(request, id)).shots[4].id}`]);
});
