import { test, expect } from "./fixtures";
import type { APIRequestContext } from "@playwright/test";
import path from "node:path";
import { API_BASE, SHOTS_DIR, TOKEN, openProject } from "./helpers";

// Colour matching and the film's finish (B1490) on the Export step: the Colour group's summary, a look that is saved
// to the project, the before and after frames of a shot (made by the backend's ffmpeg from the sample's clips) and a
// shot set to not match. Nothing is exported.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Project {
  id: string;
  name: string;
  revision: number;
  shots: Array<{ id: string }>;
  export: { colour?: { match: string; look: string; grain: string; shotsOff: string[]; shotRefs: Record<string, string> } };
}

async function sample(request: APIRequestContext, name: string): Promise<Project> {
  const made = await request.post(`${API_BASE}/api/storyboard/sample`, { headers, data: { name } });
  expect(made.ok(), `sample -> ${made.status()}`).toBeTruthy();
  return ((await made.json()) as { project: Project }).project;
}

async function load(request: APIRequestContext, id: string): Promise<Project> {
  return ((await (await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers })).json()) as { project: Project }).project;
}

test.describe("Export's Colour group", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("look, before and after, and a shot left unmatched", async ({ page, request }) => {
    test.setTimeout(90_000);
    const project = await sample(request, "Colour Finish Film");
    expect(project.shots.length).toBeGreaterThan(1);
    await openProject(page, project.name, "Export");
    const summary = page.locator("summary", { hasText: /^Colour/ });
    await expect(summary).toContainText("Match: Medium");
    await expect(summary).toContainText("Grain: Fine");
    await summary.click();
    const group = page.getByRole("region", { name: "Colour" });
    await expect(group.getByRole("radiogroup", { name: "Match each shot to its scene" })).toBeVisible();

    // "Grade", not "Look" (Look was the old name of Style); arrow keys move the choice (polish review n13, n14).
    const grade = group.getByRole("radiogroup", { name: "Grade" });
    await expect(grade.getByRole("radio", { name: "None" })).toHaveAttribute("tabindex", "0");
    await expect(grade.getByRole("radio", { name: "Warm" })).toHaveAttribute("tabindex", "-1");
    await grade.getByRole("radio", { name: "None" }).focus();
    await page.keyboard.press("ArrowRight");
    await expect(summary).toContainText("Grade: Warm");
    await expect.poll(async () => (await load(request, project.id)).export.colour?.look).toBe("warm");

    // The second shot is matched to the first by default, and both frames load.
    const second = project.shots[1].id;
    await group.getByRole("combobox", { name: "Shot" }).selectOption(second);
    const matchTo = group.getByRole("combobox", { name: "Match to" });
    await expect(matchTo.locator("option").first()).toContainText("First of the scene (Shot 1)");
    for (const name of ["The shot as made", "The shot as it will be exported"]) {
      const img = group.getByRole("img", { name });
      await expect(img).toBeVisible({ timeout: 45_000 });
      await expect.poll(() => img.evaluate((el) => (el as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
    }
    await page.screenshot({ path: path.join(SHOTS_DIR, "66-colour-1400.png"), fullPage: true });

    await matchTo.selectOption("off");
    await expect.poll(async () => (await load(request, project.id)).export.colour?.shotsOff).toEqual([second]);
    await expect(group).toContainText("This shot is not matched; the grade and grain still apply.");
    const overview = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}/colour`, { headers })).json() as {
      shots: Array<{ id: string; reference: string | null }>;
    };
    expect(overview.shots.find((s) => s.id === second)?.reference).toBeNull();

    // Reset puts the defaults back.
    await page.getByRole("button", { name: /Reset Colour/ }).click();
    await expect.poll(async () => (await load(request, project.id)).export.colour?.look).toBe("none");
    expect((await load(request, project.id)).export.colour?.shotsOff).toEqual([]);
  });
});
