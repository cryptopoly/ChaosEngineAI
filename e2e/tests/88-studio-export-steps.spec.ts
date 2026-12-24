import type { APIRequestContext, Locator, Page } from "@playwright/test";
import path from "node:path";
import { readFileSync } from "node:fs";
import { test, expect } from "./fixtures";
import { API_BASE, SHOTS_DIR, TOKEN, goToProjects, openProject, openProjectTab, writeFixtureMedia } from "./helpers";

// The steps around the film say what is true (review findings SF-02 to SF-21): where the focus goes after a main
// action, a paste that was cut, own files that cannot be read, a film of own files at Export, the step bar's counts
// and the letters no font has. The run has no chat or picture model: the writer's answers are served by route mocks.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface Film { id: string; revision: number; shots: Array<{ id: string; seconds: number }>; references: { characters: Array<{ id: string }> } }

async function newFilm(request: APIRequestContext, name: string, body: Record<string, unknown> = {}) {
  const post = async (url: string, data: unknown): Promise<Film> => {
    const response = await request.post(`${API_BASE}${url}`, { headers, data });
    expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
    return ((await response.json()) as { project: Film }).project;
  };
  let film = await post("/api/storyboard/projects", { name, defaults: {}, ...body });
  return {
    get now() { return film; },
    op: async (op: string, args: Record<string, unknown>) => {
      film = await post(`/api/storyboard/projects/${film.id}/ops`, { revision: film.revision, op, args });
      return film;
    },
  };
}

const read = async (request: APIRequestContext, id: string): Promise<Film> =>
  ((await (await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers })).json()) as { project: Film }).project;

const stepLine = (page: Page): Locator => page.locator(".stage-rail__message");

test.describe("the keyboard keeps its place (SF-16)", () => {
  test.use({ reducedMotion: "reduce" });

  test("Start opens the film at its step line, with Next right behind it", async ({ page }) => {
    await goToProjects(page);
    await page.locator(".start-film__brief").fill("A one-minute film about a lighthouse keeper.");
    await page.getByRole("button", { name: "Start", exact: true }).focus();
    await page.keyboard.press("Enter");
    await expect(stepLine(page)).toBeFocused();
    await expect(stepLine(page)).toContainText("Overview");
    await page.keyboard.press("Tab");
    await expect(page.getByRole("button", { name: /^Next: / })).toBeFocused();
  });

  test("a button that is off while it works hands the focus to the step line; one that is off for a save gets it back", async ({ page, request }) => {
    const film = await newFilm(request, "Focus Film");
    await film.op("set_plan", { brief: "A film about Mia and a lighthouse.", filmSeconds: 30 });
    await page.route("**/plan/status", async (route) => {
      const real = await route.fetch();
      await route.fulfill({ json: { ...(await real.json()), chatModel: { name: "Mock Writer 8B", ref: "mock/writer", vision: false } } });
    });
    let answer = () => {};
    const asked = new Promise<void>((resolve) => { answer = resolve; });
    await page.route("**/plan/propose", async (route) => {
      await asked;
      await route.fulfill({ json: { model: "Mock Writer 8B", seconds: 1, sawPictures: false, note: "", shotCap: 10, capReason: "model", total: 9, fitted: 0,
        shots: [{ title: "The lamp", stillPrompt: "A lamp", motionPrompt: "It turns", seconds: 4, referenceImages: [], castOut: [] },
          { title: "The sea", stillPrompt: "The sea", motionPrompt: "Waves roll", seconds: 5, referenceImages: [], castOut: [] }] } });
    });
    await openProject(page, "Focus Film", "Shots");
    const suggest = page.getByRole("button", { name: "Suggest shots" });
    await expect(suggest).toBeEnabled({ timeout: 20_000 });
    await suggest.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("button", { name: "Writing the shots…" })).toBeDisabled();
    await expect(stepLine(page)).toBeFocused();
    answer();
    await expect(page.locator(".flow-shot")).toHaveCount(2);
    await expect(stepLine(page)).toBeFocused();

    // Longer is off while the length is saved, and the next press is on the same button.
    const longer = page.locator(".flow-shot").first().getByRole("button", { name: "Longer" });
    await longer.focus();
    await page.keyboard.press("Enter");
    await expect.poll(async () => (await read(request, film.now.id)).shots[0].seconds).toBe(5);
    await expect(longer).toBeFocused();
    await page.keyboard.press("Enter");
    await expect.poll(async () => (await read(request, film.now.id)).shots[0].seconds).toBe(6);

    // A click on the page itself leaves the control for good: the next save does not pull the focus back.
    await page.locator(".flow-shots").click({ position: { x: 2, y: 2 } });
    await expect(longer).not.toBeFocused();
  });

  test("each Make on Cast is named after its character", async ({ page, request }) => {
    const film = await newFilm(request, "Cast Names Film");
    await film.op("add_reference", { kind: "character", name: "Mia", description: "a keeper" });
    await film.op("add_reference", { kind: "character", name: "Borin", description: "a smith" });
    await openProject(page, "Cast Names Film", "Cast");
    await expect(page.getByRole("button", { name: "Make 4 pictures: Mia" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Make 4 pictures: Borin" })).toBeVisible();
  });
});

test("a paste over the limit says what was left out, and the count shows near the limit (SF-15)", async ({ page }) => {
  await goToProjects(page);
  const brief = page.locator(".start-film__brief");
  const paste = (text: string) => brief.evaluate((el: HTMLTextAreaElement, words) => {
    el.focus();
    const data = new DataTransfer();
    data.setData("text/plain", words);
    if (el.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }))) document.execCommand("insertText", false, words);
  }, text);
  await expect(page.locator(".text-limit")).toHaveCount(0);
  await paste(`A film about a lighthouse. ${"x".repeat(5000)}`);
  await expect(brief).toHaveJSProperty("value.length", 4000);
  await expect(page.locator(".text-limit")).toHaveText("The pasted text was too long: the last 1,027 characters were left out. 4,000 fit here.");
  await brief.press("Backspace");
  await expect(page.locator(".text-limit")).toHaveText("3,999 of 4,000 characters");
});

test("own files: the good ones go in, the unreadable one is named, and Export asks nothing about style (SF-08, SF-18)", async ({ page, request }) => {
  const film = await newFilm(request, "Own Files Film", { editor: true });
  await openProject(page, "Own Files Film", "Editor");
  await page.locator('.project-shell input[type="file"]').first().setInputFiles([
    { name: "harbour.png", mimeType: "image/png", buffer: readFileSync(writeFixtureMedia().still) },
    { name: "broken.mp4", mimeType: "video/mp4", buffer: Buffer.concat([Buffer.from([0, 0, 0, 24]), Buffer.from("ftypisom"), Buffer.alloc(400, 7)]) },
  ]);
  await expect(page.getByText("Could not be read and left out: broken.mp4")).toBeVisible({ timeout: 20_000 });
  await expect.poll(async () => (await read(request, film.now.id)).shots.length).toBe(1);
  await openProjectTab(page, "Export");
  await expect(page.getByRole("region", { name: "Check" })).toBeVisible();
  await expect(page.locator('[data-code="style"]')).toHaveCount(0);
  await expect(page.getByText("The shape of this film is set here.")).toBeVisible();
  await page.screenshot({ path: path.join(SHOTS_DIR, "88-own-files-export.png"), fullPage: true });
});

test("the step bar counts the characters the film has, apart from the name; Style says how the shots get it (SF-19, SF-21)", async ({ page, request }) => {
  const film = await newFilm(request, "Counted Film");
  const upload = async () => ((await (await request.post(`${API_BASE}/api/storyboard/uploads`, {
    headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/octet-stream" }, data: readFileSync(writeFixtureMedia().still),
  })).json()) as { handle: string }).handle;
  const own = async (kind: string, name: string) => {
    const before = film.now.references as unknown as Record<string, Array<{ id: string; candidates: Array<{ id: string }> }>>;
    const group = kind === "style" ? "styles" : "characters";
    const had = new Set(before[group].map((r) => r.id));
    await film.op("add_reference", { kind, name, description: "amber light" });
    const refId = (film.now.references as unknown as typeof before)[group].find((r) => !had.has(r.id))!.id;
    return { refId, picture: async () => {
      await film.op("add_own_candidate", { refId, source: await upload() });
      const ref = (film.now.references as unknown as typeof before)[group].find((r) => r.id === refId)!;
      await film.op("pick_candidate", { refId, candidateId: ref.candidates[0].id });
    } };
  };
  await (await own("style", "")).picture();
  const mia = await own("character", "Mia");
  await own("character", "Borin");
  await film.op("add_shot", { title: "One", stillPrompt: "Mia waits", motionPrompt: "She turns", seconds: 4, referenceImages: [mia.refId] });
  await openProject(page, "Counted Film", "Style");
  const step = page.locator("[data-flow-step=style]");
  await expect(step.getByText("Characters and shots use it as a reference", { exact: false })).toBeVisible();
  await mia.picture();
  await page.reload();
  await openProject(page, "Counted Film", "Style");
  await expect(step.getByText("The shots get the style in words, since a character has a picture", { exact: false })).toBeVisible();
  await expect(page.getByRole("tab", { name: /^Cast\b/ })).toContainText("1 of 2 in the film");
  await page.screenshot({ path: path.join(SHOTS_DIR, "88-style.png"), fullPage: true });
});

test("Export names the letters no font on this computer has, and the text they are in (SF-02)", async ({ page, request }) => {
  const response = await request.post(`${API_BASE}/api/storyboard/sample`, { headers, data: { name: "Letters Film" } });
  const { project } = (await response.json()) as { project: Film };
  await page.route(`**/api/storyboard/projects/${project.id}`, async (route) => {
    if (route.request().method() !== "GET") return route.fallback();
    const real = await route.fetch();
    const body = await real.json();
    body.guide.readiness.worthFixing.push(
      { code: "font-letters", message: "English.", shotIds: [], action: null, data: { letters: "𓀀 𓂀", parts: "title,captions" } },
      { code: "font-order", message: "English.", shotIds: [], action: null, data: { parts: "end" } },
    );
    await route.fulfill({ response: real, json: body });
  });
  await openProject(page, "Letters Film", "Export");
  const check = page.getByRole("region", { name: "Check" });
  await expect(check.locator('[data-code="fontLetters"]')).toContainText("No font on this computer has these letters of the title card and the captions: 𓀀 𓂀.");
  await expect(check.locator('[data-code="fontOrder"]')).toContainText("cannot set the script of the end card");
  await expect(check).not.toContainText("English.");
  await page.screenshot({ path: path.join(SHOTS_DIR, "88-letters.png"), fullPage: true });
});
