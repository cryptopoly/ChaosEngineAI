import { test, expect } from "./fixtures";
import type { APIRequestContext, Page } from "@playwright/test";
import path from "node:path";
import { API_BASE, SHOTS_DIR, TOKEN, openProject } from "./helpers";

// Studio flow, step 8 (WP7): Check and Export are one step. One check list, each line marked and with at most one
// fix; draft-size clips are one line with "Make N at full size", which sets those shots' clip size to full and makes
// their clips again at the film's size. The sample film brings clips; the run is stood in for, so nothing renders.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Payload {
  project: { id: string; name: string; revision: number; shots: Array<{ id: string; clipSize?: string }> };
}

async function sample(request: APIRequestContext, name: string): Promise<Payload["project"]> {
  const made = await request.post(`${API_BASE}/api/storyboard/sample`, { headers, data: { name } });
  expect(made.ok(), `sample -> ${made.status()}`).toBeTruthy();
  return ((await made.json()) as Payload).project;
}

/** The project's guide says the first two shots' clips are drafts (the sample's clips are not). */
async function draftsOf(page: Page, projectId: string, ids: string[]) {
  await page.route(`**/api/storyboard/projects/${projectId}`, async (route) => {
    if (route.request().method() !== "GET") return route.fallback();
    const response = await route.fetch();
    const body = await response.json();
    if (body.guide?.quality) {
      body.guide.quality.draftShots = ids;
      body.guide.readiness.worthFixing = [
        ...(body.guide.readiness.worthFixing ?? []),
        { code: "drafts", message: "2 shots are drafts.", shotIds: ids, action: "choose-final", data: {} },
      ];
    }
    await route.fulfill({ response, json: body });
  });
}

const check = (page: Page) => page.getByRole("region", { name: "Check" });

test.describe("Export's check", () => {
  test.use({ viewport: { width: 1400, height: 920 } });

  test("one list with marks and fixes, then the Export button", async ({ page, request }) => {
    const project = await sample(request, "Flow Export Film");
    await openProject(page, project.name, "Export");
    const list = check(page);
    await expect(list.getByRole("heading", { name: "Check" })).toBeVisible();
    // The fine lines and the ones for your information sit under Details, closed until asked for; what is worth
    // fixing shows without it.
    const details = list.locator("#disclosure-export-check-details");
    await expect(details).not.toHaveAttribute("open", "");
    await expect(details.locator("summary")).toContainText(/\d+ checks? (is|are) fine · \d+ notes?/);
    await expect(list.locator('[data-code="clips-ok"]')).toBeHidden();
    for (const line of await list.locator('.flow-check[data-level="warn"]').all()) await expect(line).toBeVisible();
    await expect(details.locator('[data-level="warn"], [data-level="stop"]')).toHaveCount(0);
    await details.locator("summary").click();
    await expect(list.locator('[data-code="clips-ok"]')).toBeVisible();
    // Open or closed is remembered for the session: it is still open after another step and back.
    await page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Timeline\b/ }).click();
    await page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Export\b/ }).click();
    await expect(list.locator('[data-code="clips-ok"]')).toBeVisible();
    await details.locator("summary").press("Enter");
    await expect(list.locator('[data-code="clips-ok"]')).toBeHidden();
    await details.locator("summary").press("Enter");
    await expect(list.locator('[data-code="clips-ok"]')).toHaveAttribute("data-level", "ok");
    await expect(list.locator('[data-code="endTitle"]')).toHaveAttribute("data-level", "info");
    // The lines are in order: stops, worth fixing, fine, for your information.
    const levels = await list.locator(".flow-check").evaluateAll((items) => items.map((item) => item.getAttribute("data-level")));
    const order = ["stop", "warn", "ok", "info"];
    expect(levels.map((level) => order.indexOf(level ?? ""))).toEqual([...levels.map((level) => order.indexOf(level ?? ""))].sort((a, b) => a - b));
    // A fix names the step it goes to; no line names the old tabs.
    await expect(list).not.toContainText("Open in Drafts");
    await expect(list).not.toContainText("Open Sound");
    const exportButton = page.getByRole("button", { name: /^Export (MP4|anyway)$/ });
    expect((await list.boundingBox())!.y).toBeLessThan((await exportButton.boundingBox())!.y);
    await page.screenshot({ path: path.join(SHOTS_DIR, "64-export-1400.png"), fullPage: true });
    // A fix goes to its step.
    const fix = list.locator(".flow-check__fix button").filter({ hasText: /^Go to / }).first();
    if (await fix.count()) {
      const step = ((await fix.textContent()) ?? "").replace(/^Go to /, "");
      await fix.click();
      await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: new RegExp(`^${step}\\b`) })).toHaveAttribute("aria-selected", "true");
    }
  });

  test("draft clips: one line with Make N at full size, which sets the clip size to full and starts the clips at full size", async ({ page, request }) => {
    const project = await sample(request, "Flow Export Drafts");
    const ids = project.shots.slice(0, 2).map((shot) => shot.id);
    await draftsOf(page, project.id, ids);
    const batches: Array<Record<string, unknown>> = [];
    await page.route(`**/api/storyboard/projects/${project.id}/batches`, async (route) => {
      if (route.request().method() !== "POST") return route.fallback();
      const body = route.request().postDataJSON() as Record<string, unknown>;
      batches.push(body);
      await route.fulfill({ json: {
        batchId: "b-full", revision: Number(body.revision) + 1,
        batch: { id: "b-full", what: "clip", state: "queued", shotIds: ids, steps: [], createdAt: 0, finishedAt: null },
      } });
    });
    await openProject(page, project.name, "Export");
    const line = check(page).locator('[data-code="drafts"]');
    await expect(line).toHaveAttribute("data-level", "warn");
    await expect(line).toContainText("2 shots are drafts");
    // The full-size time shows once the backend can price it (a clip model is installed), always marked.
    const text = (await line.textContent()) ?? "";
    if (text.includes("Full size takes")) expect(text).toMatch(/Full size takes about .* \((estimated|measured)\)\./);
    // The backend's own drafts item is not repeated.
    await expect(check(page).locator('[data-code="drafts"]')).toHaveCount(1);
    await line.getByRole("button", { name: "Make 2 at full size" }).click();
    await expect.poll(() => batches.length).toBe(1);
    expect(batches[0]).toMatchObject({ what: "clip", shotIds: ids, force: false });
    expect(batches[0].draft).toBeUndefined();
    const after = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json() as Payload;
    expect(after.project.shots.filter((shot) => ids.includes(shot.id)).map((shot) => shot.clipSize)).toEqual(["full", "full"]);
  });

  test("an empty project: the check stops the export and its fix goes to Shots", async ({ page, request }) => {
    const made = await request.post(`${API_BASE}/api/storyboard/projects`, { headers, data: { name: "Flow Export Empty", defaults: {} } });
    expect(made.ok()).toBeTruthy();
    await openProject(page, "Flow Export Empty", "Export");
    const list = check(page);
    await expect(list).toContainText("Fix the lines marked Stops the export first.");
    const stop = list.locator('[data-level="stop"]').first();
    await expect(stop).toBeVisible();
    await stop.getByRole("button", { name: "Go to Shots" }).click();
    await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Shots\b/ })).toHaveAttribute("aria-selected", "true");
  });

  test("the film's length is what the export writes, with the planned and asked lengths (review M3)", async ({ page, request }) => {
    const project = await sample(request, "Flow Export Length");
    const post = async (url: string, data: unknown) => {
      const response = await request.post(`${API_BASE}${url}`, { headers, data });
      expect(response.ok(), `${url} -> ${response.status()}`).toBeTruthy();
      return (await response.json()) as Payload & { guide: { length: { made: number; planned: number; leftOut: string[] } } };
    };
    let body = await post(`/api/storyboard/projects/${project.id}/ops`, { revision: project.revision, op: "set_plan", args: { brief: "A short film.", filmSeconds: 300 } });
    body = await post(`/api/storyboard/projects/${project.id}/ops`, { revision: body.project.revision, op: "add_shot", args: { stillPrompt: "a shot with no clip", seconds: 6 } });
    const length = body.guide.length;
    expect(length.leftOut).toHaveLength(1);
    expect(length.made).toBeLessThan(length.planned);
    await openProject(page, project.name, "Export");
    const line = check(page).locator('[data-code="length"]');
    await expect(line).toHaveAttribute("data-level", "warn");
    await expect(line).toContainText("planned; 5 min was asked. 1 shot has no clip yet and is left out.");
    await expect(line.getByRole("button", { name: "Go to Clips" })).toBeVisible();
  });

  test("spoken lines that run past the film's end: Export's check warns, with Go to Shots (D0257)", async ({ page, request }) => {
    const project = await sample(request, "Flow Export Late Lines");
    const base = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
    // The backend reads the lines against the film: the sample has no spoken lines, so nothing runs late.
    expect(base.guide.lines).toEqual({ pastShot: [], pastEnd: 0, cutSeconds: 0 });
    // Stand in for a film whose lines were rewritten after the clips: 3 lines past the end, 3.5 s cut off.
    await page.route(`**/api/storyboard/projects/${project.id}`, async (route) => {
      if (route.request().method() !== "GET") return route.fallback();
      const response = await route.fetch();
      const body = await response.json();
      if (body.guide) body.guide.lines = { pastShot: [project.shots[1].id], pastEnd: 3, cutSeconds: 3.5 };
      await route.fulfill({ response, json: body });
    });
    await openProject(page, project.name, "Export");
    const line = check(page).locator('[data-code="linesLate"]');
    await expect(line).toHaveAttribute("data-level", "warn");
    await expect(line).toContainText("3 spoken lines run past the end of the film, so 3.5 s of speech is cut off.");
    await expect(page.getByText("Nothing stops the export. Export the film.")).toHaveCount(0);
    await line.getByRole("button", { name: "Go to Shots" }).click();
    await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Shots\b/ })).toHaveAttribute("aria-selected", "true");
  });
  test("clips made from words alone, with no shot picture: Export's check warns, with Go to Pictures (B1525 fix D)", async ({ page, request }) => {
    const project = await sample(request, "Flow Export No Picture");
    const base = await (await request.get(`${API_BASE}/api/storyboard/projects/${project.id}`, { headers })).json();
    // Every clip in the sample has its picture, so none is listed.
    expect(base.guide.noPicture).toEqual([]);
    // Stand in for a film whose first two clips were made with no shot picture.
    await page.route(`**/api/storyboard/projects/${project.id}`, async (route) => {
      if (route.request().method() !== "GET") return route.fallback();
      const response = await route.fetch();
      const body = await response.json();
      if (body.guide) body.guide.noPicture = [project.shots[0].id, project.shots[1].id];
      await route.fulfill({ response, json: body });
    });
    await openProject(page, project.name, "Export");
    const line = check(page).locator('[data-code="noPicture"]');
    await expect(line).toHaveAttribute("data-level", "warn");
    await expect(line).toContainText("Shots 1, 2 have clips made from words alone, with no shot picture");
    await expect(check(page)).not.toContainText("the look holds in every shot");
    await expect(check(page)).not.toContainText("Every picture uses the picked style picture.");
    await line.getByRole("button", { name: "Go to Pictures" }).click();
    await expect(page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: /^Pictures\b/ })).toHaveAttribute("aria-selected", "true");
  });

  test("a song film's lyric lines get Back to the song alone (B1581)", async ({ page, request }) => {
    const project = await sample(request, "Flow Export Song Lines");
    await page.route(`**/api/storyboard/projects/${project.id}`, async (route) => {
      if (route.request().method() !== "GET") return route.fallback();
      const response = await route.fetch();
      const body = await response.json();
      if (body.guide?.readiness) {
        body.guide.readiness.worthFixing = [
          ...(body.guide.readiness.worthFixing ?? []),
          { code: "song-lines", message: "63 of the song's lines are also spoken lines.", shotIds: [], action: "song-lines-out", data: { lines: 63, voices: 63, beds: 1 } },
        ];
      }
      await route.fulfill({ response, json: body });
    });
    let asked: unknown = null;
    await page.route(`**/api/storyboard/projects/${project.id}/song/lines-out`, async (route) => {
      asked = route.request().postDataJSON();
      const response = await route.fetch({ method: "GET", url: `${API_BASE}/api/storyboard/projects/${project.id}`, postData: undefined });
      await route.fulfill({ response, json: { ...(await response.json()), linesOut: { lines: 63, voices: 63, beds: 1, lengths: 34, total: 211.8 } } });
    });
    await openProject(page, project.name, "Export");
    const line = check(page).locator('[data-code="song-lines"]');
    await expect(line).toContainText("63 of the song's lines are also spoken lines.");
    await line.getByRole("button", { name: "Back to the song alone" }).click();
    await expect.poll(() => asked).toEqual({ revision: project.revision });
  });
});
