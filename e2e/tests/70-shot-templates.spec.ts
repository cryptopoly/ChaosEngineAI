import type { APIRequestContext, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, openProject, openProjectTab } from "./helpers";

// Shot list templates (B1492): Overview's "Shot list" row picks the template (Automatic from the brief, None, or one of
// three) and says what it gives; the Shots step's Suggest shots lands the template's shots with its lengths. The
// templates, the picks and the landed list are the real backend's; the run has no chat model, so the plan status and
// the writer's words are route mocks (the mock fills each slot the backend lays out).

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Slot { beat: string; size: string; seconds: number }
interface Templates { chosen: string; suggested: string; used: string; slots: Slot[] }
interface Payload { project: { id: string; revision: number; plan: { template?: string }; shots: Array<{ seconds: number; stillPrompt: string }> } }

async function seed(request: APIRequestContext, name: string) {
  let payload = (await (await request.post(`${API_BASE}/api/storyboard/projects`, { headers, data: { name, defaults: {} } })).json()) as Payload;
  const id = payload.project.id;
  const response = await request.post(`${API_BASE}/api/storyboard/projects/${id}/ops`, {
    headers, data: { revision: payload.project.revision, op: "set_plan", args: { brief: "A trailer for a ghost story in a lighthouse.", filmSeconds: 30 } },
  });
  expect(response.ok()).toBeTruthy();
  payload = (await response.json()) as Payload;
  return id;
}

async function read(request: APIRequestContext, id: string) {
  return ((await (await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers })).json()) as Payload).project;
}

async function templates(request: APIRequestContext, id: string): Promise<Templates> {
  return (await (await request.get(`${API_BASE}/api/storyboard/projects/${id}/shot-templates`, { headers })).json()) as Templates;
}

async function mockWriter(page: Page, request: APIRequestContext, id: string) {
  await page.route("**/plan/status", async (route) => {
    const body = await (await route.fetch()).json();
    await route.fulfill({ json: { ...body, chatModel: { name: "Mock Writer 8B", ref: "mock/writer", vision: false } } });
  });
  await page.route("**/plan/propose", async (route) => {
    const laid = await templates(request, id);
    const words: Record<string, string> = { wide: "Wide shot", medium: "Medium shot", close: "Close-up" };
    await route.fulfill({ json: {
      model: "Mock Writer 8B", seconds: 2, sawPictures: false, note: "Written from the trailer shot list template.",
      template: laid.used, beats: laid.slots.map((s) => s.beat), checks: 0, total: laid.slots.reduce((a, s) => a + s.seconds, 0),
      shots: laid.slots.map((s, i) => ({ title: `${s.beat} ${i + 1}`, stillPrompt: `${words[s.size] ?? s.size} of the lighthouse, part ${i + 1}`,
        motionPrompt: "Fog drifts.", seconds: s.seconds })),
    } });
  });
}

test("Overview picks the shot list template and Shots lands its shots", async ({ page, request }) => {
  const id = await seed(request, "Template Film");
  await mockWriter(page, request, id);
  await openProject(page, "Template Film", "Overview");
  const group = page.getByRole("group", { name: "Shot list" });
  await expect(group.getByRole("button", { name: "Automatic: Trailer" })).toHaveAttribute("aria-pressed", "true");
  const summary = page.getByTestId("template-summary");
  await expect(summary).toContainText("10 shots: hook, the world, trouble, montage, last surprise.");

  await group.getByRole("button", { name: "Dialogue scene" }).click();
  await expect(summary).toContainText("shots: the place, first lines");
  await expect.poll(async () => (await read(request, id)).plan.template).toBe("dialogue");
  await group.getByRole("button", { name: "None, free" }).click();
  await expect(summary).toContainText("The writer plans the shots freely.");
  await group.getByRole("button", { name: "Trailer", exact: true }).click();
  await expect.poll(async () => (await read(request, id)).plan.template).toBe("trailer");

  const laid = await templates(request, id);
  await openProjectTab(page, "Shots");
  await expect(page.getByText("The writer: Mock Writer 8B")).toBeVisible({ timeout: 20_000 });
  await page.getByRole("button", { name: "Suggest shots" }).click();
  await expect(page.locator(".flow-shot")).toHaveCount(laid.slots.length);
  const shots = (await read(request, id)).shots;
  expect(shots.map((s) => s.seconds)).toEqual(laid.slots.map((s) => s.seconds));
  expect(shots.reduce((a, s) => a + s.seconds, 0)).toBe(30);
  // The template's list passes the shot list checks: no count above the list.
  await expect(page.locator("[data-checks]")).toHaveCount(0);
});
