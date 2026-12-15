import { test, expect } from "./fixtures";
import type { APIRequestContext } from "@playwright/test";
import { API_BASE, TOKEN, openProject } from "./helpers";

// FU-188 item 5, no model needed: Overview, where the brief and the length are set, shows a shot count suggestion from
// the brief's length (the Plan tab had it before the step flow). (Item 2, the shot cards' one roving Tab stop, went with
// the card list when Pictures became one row per shot.)

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Payload {
  project: { id: string; revision: number; shots: Array<{ id: string }> };
}

async function api(request: APIRequestContext, url: string, data: unknown): Promise<Payload> {
  const response = await request.post(`${API_BASE}${url}`, { headers, data });
  expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return (await response.json()) as Payload;
}

test("Overview suggests a shot count from the brief's length", async ({ page, request }) => {
  await api(request, "/api/storyboard/projects", { name: "Suggestion check" });
  await openProject(page, "Suggestion check", "Overview");
  await page.getByRole("textbox", { name: "Brief" }).fill("A 30 s ad for a small tea shop");
  await expect(page.getByText("An ad of 30 s is about 6 to 8 shots.")).toBeVisible();
  await expect(page.getByText("Suggestion:")).toBeVisible();
  await page.getByRole("button", { name: "Use 30 s" }).click();
  await expect(page.getByRole("button", { name: "30 s", exact: true })).toHaveAttribute("aria-pressed", "true");
});
