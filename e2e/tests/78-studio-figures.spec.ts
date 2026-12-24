import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { APIRequestContext, Page, Route } from "@playwright/test";
import { test, expect as expectSoon } from "./fixtures";
import { API_BASE, RUN_HOME, TOKEN, goToProjects, openProject, openProjectTab, seedProject, writeFixtureMedia } from "./helpers";

// Full review, Studio: typed words save themselves (ST-11), and one job has one time on every screen (ST-12, ST-13,
// ST-20). No model runs: the estimate route is stood in for with a price a picture and a clip.

// A save and the read after it take longer than the usual 5 s on a busy computer.
const expect = expectSoon.configure({ timeout: 30_000 });

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
// Screenshots are kept only when E2E_SHOTS_DIR is set.
const shotsDir = process.env.E2E_SHOTS_DIR;

interface Film {
  id: string; revision: number; name: string; plan?: { brief?: string } | null; undoStack: unknown[];
  shots: Array<{ id: string; title: string; stillPrompt: string; seconds: number; lines?: Array<{ id: string; speaker: string | null; text: string }> }>;
  references: { characters: Array<{ id: string; description: string }>; styles?: Array<{ description: string }> };
  export: { endText?: string; titleText?: string };
}

async function load(request: APIRequestContext, id: string): Promise<Film> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers });
  return ((await response.json()) as { project: Film }).project;
}

async function op(request: APIRequestContext, id: string, name: string, args: Record<string, unknown>): Promise<Film> {
  const { revision } = await load(request, id);
  const response = await request.post(`${API_BASE}/api/storyboard/projects/${id}/ops`, { headers, data: { revision, op: name, args } });
  expect(response.ok(), `${name} -> ${response.status()} ${await response.text()}`).toBeTruthy();
  return ((await response.json()) as { project: Film }).project;
}

/** Both themes at both window widths, for a person to look at. */
async function shoot(page: Page, name: string): Promise<void> {
  if (!shotsDir) return;
  mkdirSync(shotsDir, { recursive: true });
  const before = page.viewportSize()!;
  for (const theme of ["dark", "light"]) {
    await page.evaluate((value) => document.documentElement.setAttribute("data-theme", value), theme);
    for (const width of [1400, 1100]) {
      await page.setViewportSize({ width, height: 920 });
      await page.waitForTimeout(250);
      await page.screenshot({ path: path.join(shotsDir, `${name}-${theme}-${width}.png`), fullPage: true });
    }
  }
  await page.evaluate(() => document.documentElement.setAttribute("data-theme", "dark"));
  await page.setViewportSize(before);
}

test.use({ viewport: { width: 1400, height: 920 }, colorScheme: "dark" });

test.describe("ST-11: typed words save themselves", () => {
  test.slow();
  // The browser sends six requests at a time: the page's slow reads (models, times) would hold the saves up.
  test.beforeEach(async ({ page }) => {
    for (const slow of ["still-models**", "projects/*/estimate", "projects/*/lead/ready"]) {
      await page.route(`**/api/storyboard/${slow}`, (route: Route) => route.fulfill({ status: 503, json: { detail: "Not in this test." } }));
    }
  });

  test("the brief saves two seconds after the typing stops, as one Undo step, with the cursor where it was", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Brief Film" });
    await op(request, film.id, "set_plan", { brief: "A lighthouse in a storm." });
    const before = (await load(request, film.id)).undoStack.length;
    await openProject(page, film.name, "Overview");
    const brief = page.getByRole("textbox", { name: "Brief" });
    await brief.click();
    await brief.evaluate((el: HTMLTextAreaElement) => el.setSelectionRange(2, 2));
    await page.keyboard.type("small white ", { delay: 60 });
    expect((await load(request, film.id)).plan?.brief).toBe("A lighthouse in a storm."); // still typing: nothing sent
    await expect.poll(async () => (await load(request, film.id)).plan?.brief).toBe("A small white lighthouse in a storm.");
    expect((await load(request, film.id)).undoStack.length).toBe(before + 1);
    await expect(brief).toBeFocused();
    expect(await brief.evaluate((el: HTMLTextAreaElement) => el.selectionStart)).toBe("A small white ".length);
    // Leaving the field adds no second step, and one Undo takes the whole burst back.
    await brief.blur();
    await page.waitForTimeout(400);
    expect((await load(request, film.id)).undoStack.length).toBe(before + 1);
    await page.getByRole("button", { name: /^Undo/ }).first().click();
    await expect(brief).toHaveValue("A lighthouse in a storm.");
  });

  test("a save on its way does not touch what is typed meanwhile", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Late Film", shots: 1, prompt: "a gate" });
    await openProject(page, film.name, "Shots");
    let slow = true;
    await page.route(`**/api/storyboard/projects/${film.id}/ops`, async (route: Route) => {
      if (slow) await new Promise((done) => setTimeout(done, 1500));
      await route.continue();
    });
    const see = page.getByLabel("What we see in shot 1");
    await see.click();
    await page.keyboard.press("End");
    const first = page.waitForRequest((r) => r.url().endsWith("/ops"));
    await page.keyboard.type(" in fog");
    await first;
    await page.keyboard.type(", a lamp over it", { delay: 120 }); // longer than the slow answer takes
    await expect(see).toHaveValue("a gate in fog, a lamp over it");
    slow = false;
    await expect.poll(async () => (await load(request, film.id)).shots[0].stillPrompt).toBe("a gate in fog, a lamp over it");
    await expect(see).toBeFocused();
    await expect(page.locator(".unsaved-text")).toHaveCount(0);
  });

  test("a brief typed the moment its field is drawn is saved, also while the project is read again", async ({ page, request }) => {
    const project = await seedProject(request, { name: "First Letters" });
    // The first letters come right after the field is drawn, before the page does anything else (a busy computer).
    await page.addInitScript(() => {
      const watch = new MutationObserver(() => {
        const box = document.querySelector<HTMLTextAreaElement>('textarea[placeholder^="What the film is about"]');
        if (!box) return;
        watch.disconnect();
        Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(box, "A fox ");
        box.dispatchEvent(new InputEvent("input", { bubbles: true }));
      });
      watch.observe(document, { childList: true, subtree: true });
    });
    let hold: () => void = () => undefined;
    const held = new Promise<void>((resolve) => { hold = resolve; });
    await page.route(`**/api/storyboard/projects/${project.id}/ops`, async (route: Route) => {
      await held;
      await route.continue();
    });
    await openProject(page, project.name, "Overview");
    const brief = page.getByRole("textbox", { name: "Brief" });
    await expect(brief).toHaveValue("A fox ");
    // Another change, which the page reads before the words are saved: their save is refused and sent again.
    await op(request, project.id, "edit_project", { name: "First Letters 2" });
    hold();
    await brief.press("End");
    await page.keyboard.type("crosses a frozen lake.");
    await expect.poll(async () => (await load(request, project.id)).plan?.brief).toBe("A fox crosses a frozen lake.");
    await expect(brief).toHaveValue("A fox crosses a frozen lake.");
  });

  test("a project left for the list opens again while its save is on its way, with the words in their field", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Left Film" });
    await openProject(page, film.name, "Overview");
    let answer: () => void = () => undefined;
    const held = new Promise<void>((resolve) => { answer = resolve; });
    let sent = 0;
    await page.route(`**/api/storyboard/projects/${film.id}/ops`, async (route: Route) => {
      sent += 1;
      await held;
      await route.continue();
    });
    const brief = page.getByRole("textbox", { name: "Brief" });
    await brief.fill("A fox crosses a frozen lake.");
    await page.locator(".project-shell__back").click();
    await page.getByRole("button", { name: `Open ${film.name}`, exact: true }).click();
    await openProjectTab(page, "Overview");
    await expect(brief).toHaveValue("A fox crosses a frozen lake.");
    expect((await load(request, film.id)).plan?.brief ?? "").toBe("");
    answer();
    await expect.poll(async () => (await load(request, film.id)).plan?.brief).toBe("A fox crosses a frozen lake.");
    await expect(brief).toHaveValue("A fox crosses a frozen lake.");
    await expect(page.locator(".unsaved-text")).toHaveCount(0);
    expect(sent).toBe(1);
  });

  test("the style's words typed and Make clicked at once, twice: one style with the words, and its pictures asked for once", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Style Film" });
    const asked: Array<{ refId: string; prompt: string }> = [];
    await page.route(new RegExp(`/projects/${film.id}/candidates$`), async (route: Route) => {
      if (route.request().method() !== "POST") return route.fulfill({ json: { jobs: [] } });
      asked.push(route.request().postDataJSON());
      await route.fulfill({ json: { job: { id: "cj_e2e", projectId: film.id, ...asked[0], kind: "style", state: "queued", made: [], references: [], error: null, createdAt: 1, finishedAt: null } } });
    });
    await page.route(`**/api/storyboard/projects/${film.id}/ops`, async (route: Route) => {
      await new Promise((done) => setTimeout(done, 500)); // the style is not there yet at the second click
      await route.continue();
    });
    await openProject(page, film.name, "Style");
    await page.getByLabel("The style in words").click();
    await page.keyboard.type("Felt puppets, soft light.");
    await page.getByRole("button", { name: "Make 4 pictures" }).dblclick();
    await expect(page.getByRole("button", { name: "Stop making" })).toBeVisible();
    const styles = (await load(request, film.id)).references.styles as unknown as Array<{ id: string; description: string }>;
    expect(styles.map((style) => style.description)).toEqual(["Felt puppets, soft light."]);
    expect(asked).toEqual([{ refId: styles[0].id, count: 4, prompt: "Felt puppets, soft light." }]);
  });

  test("words typed just before a reload are there after it", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Reload Film", shots: 1, prompt: "a gate" });
    await openProject(page, film.name, "Shots");
    await page.getByLabel("What we see in shot 1").click();
    await page.keyboard.press("End");
    await page.keyboard.type(" in fog");
    // A first pause saves; what is typed after it leaves with the page (the browser has checked the address by then).
    await expect.poll(async () => (await load(request, film.id)).shots[0].stillPrompt).toBe("a gate in fog");
    await page.keyboard.type(", at night");
    await page.reload();
    await expect.poll(async () => (await load(request, film.id)).shots[0].stillPrompt).toBe("a gate in fog, at night");
  });

  test("another window changed the same text twice: the typed words stay and are saved, the others wait, Undo has all", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Windows Film", shots: 1, prompt: "a gate" });
    await openProject(page, film.name, "Shots");
    const shotId = (await load(request, film.id)).shots[0].id;
    const words = async () => (await load(request, film.id)).shots[0].stillPrompt;
    const see = page.getByLabel("What we see in shot 1");
    const other = page.locator(".unsaved-text");
    await see.click();
    await page.keyboard.press("End");
    await op(request, film.id, "edit_shot", { shotId, stillPrompt: "a red gate" });
    await page.keyboard.type(" in fog");
    await expect(other).toContainText("a red gate");
    await expect(see).toHaveValue("a gate in fog");
    await expect.poll(words).toBe("a gate in fog");
    await op(request, film.id, "edit_shot", { shotId, stillPrompt: "a blue gate" });
    await page.keyboard.type(" at dawn");
    await expect(other).toContainText("a blue gate");
    await expect(other).toContainText("a red gate");
    await expect(see).toHaveValue("a gate in fog at dawn");
    await expect(see).toBeFocused();
    await expect.poll(words).toBe("a gate in fog at dawn");
    await shoot(page, "typed-elsewhere");
    // They wait while another step is open.
    await openProjectTab(page, "Overview");
    await openProjectTab(page, "Shots");
    await expect(see).toHaveValue("a gate in fog at dawn");
    await other.getByRole("button", { name: "Use this text" }).first().click();
    await expect(see).toHaveValue("a blue gate");
    await expect(other).toHaveCount(0);
    await expect.poll(words).toBe("a blue gate");
    // Every text is an Undo step.
    const undo = page.getByRole("button", { name: /^Undo/ }).first();
    for (const text of ["a gate in fog at dawn", "a blue gate", "a gate in fog", "a red gate", "a gate"]) {
      await undo.click();
      await expect(see).toHaveValue(text);
    }
  });

  test("a field whose words are saved shows another window's text, with the cursor by the same words", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Saved Film", shots: 1, prompt: "a gate" });
    await openProject(page, film.name, "Shots");
    const shotId = (await load(request, film.id)).shots[0].id;
    const words = async () => (await load(request, film.id)).shots[0].stillPrompt;
    const see = page.getByLabel("What we see in shot 1");
    await see.click();
    await page.keyboard.press("End");
    await page.keyboard.type(" in fog");
    await expect.poll(words).toBe("a gate in fog");
    await op(request, film.id, "edit_shot", { shotId, stillPrompt: "a tall red gate in fog" });
    await op(request, film.id, "set_flow", { styleSkipped: true }); // the page reads the project when the steps left change
    await expect(see).toHaveValue("a tall red gate in fog");
    await expect(see).toBeFocused();
    await page.keyboard.type(" at dawn");
    await expect(see).toHaveValue("a tall red gate in fog at dawn");
    await expect.poll(words).toBe("a tall red gate in fog at dawn");
    await expect(page.locator(".unsaved-text")).toHaveCount(0);
  });

  test("a newer text that replaces the saved words takes the notice about an older one away", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Newest Film", shots: 1, prompt: "a gate" });
    await openProject(page, film.name, "Shots");
    const shotId = (await load(request, film.id)).shots[0].id;
    const see = page.getByLabel("What we see in shot 1");
    await see.click();
    await page.keyboard.press("End");
    await op(request, film.id, "edit_shot", { shotId, stillPrompt: "a red gate" });
    await page.keyboard.type(" in fog");
    await expect(page.locator(".unsaved-text")).toContainText("a red gate");
    await expect.poll(async () => (await load(request, film.id)).shots[0].stillPrompt).toBe("a gate in fog");
    await op(request, film.id, "edit_shot", { shotId, stillPrompt: "the newest gate" });
    await op(request, film.id, "set_flow", { styleSkipped: true }); // the page reads the project when the steps left change
    await expect(see).toHaveValue("the newest gate");
    await expect(page.locator(".unsaved-text")).toHaveCount(0);
  });

  test("a page that closed before its save: a text changed since stays, and the typed words are offered", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Offered Film", shots: 1, prompt: "a gate" });
    const shotId = (await load(request, film.id)).shots[0].id;
    await op(request, film.id, "set_lines", { shotId, lines: [{ id: "l1", speaker: "", text: "Who is there?" }] });
    await openProject(page, film.name, "Shots");
    let closed = false; // no save of the first page gets through, also not one it tries again just before it goes
    await page.route(`**/api/storyboard/projects/${film.id}/ops`, (route: Route) => (closed ? route.continue() : route.abort()));
    const see = page.getByLabel("What we see in shot 1");
    const lines = page.getByTestId("shot-lines");
    await see.fill("a gate in fog");
    await lines.getByRole("textbox", { name: "Line 1 of shot 1" }).fill("Who is there? Speak up.");
    await page.evaluate(() => {
      const real = window.fetch;
      window.fetch = (input, init) => (init?.keepalive ? Promise.reject(new Error("away")) : real(input, init));
    });
    await op(request, film.id, "edit_shot", { shotId, stillPrompt: "a blue gate" });
    const { revision } = await op(request, film.id, "set_lines", { shotId, lines: [] });
    page.once("framenavigated", () => { closed = true; });
    await page.reload();
    const kept = page.locator(".unsaved-text");
    await expect(kept).toHaveCount(2);
    await expect(see).toHaveValue("a blue gate");
    await expect(kept.first()).toContainText("The text has changed since you typed yours.");
    await expect(kept.first()).toContainText("a gate in fog");
    await expect(lines.locator(".unsaved-text")).toContainText("Who is there? Speak up.");
    await expect(lines.getByRole("textbox")).toHaveCount(0);
    await shoot(page, "typed-offered");
    await page.waitForTimeout(3000);
    expect((await load(request, film.id)).revision).toBe(revision); // nothing is written by itself
    await kept.first().getByRole("button", { name: "Put it back" }).click();
    await expect(see).toHaveValue("a gate in fog");
    await lines.getByRole("button", { name: "Keep the latest" }).click();
    await expect(kept).toHaveCount(0);
    await expect.poll(async () => (await load(request, film.id)).shots[0]).toMatchObject({ stillPrompt: "a gate in fog", lines: [] });
  });

  test("a change to something else does not stop a save, also when the step is left at once", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Busy Film", shots: 1, prompt: "a gate" });
    await openProject(page, film.name, "Shots");
    const see = page.getByLabel("What we see in shot 1");
    await see.click();
    await page.keyboard.press("End");
    await op(request, film.id, "set_plan", { brief: "Gates of the old town." }); // this page has not read it
    await page.keyboard.type(" in fog");
    await openProjectTab(page, "Overview");
    await expect.poll(async () => (await load(request, film.id)).shots[0].stillPrompt).toBe("a gate in fog");
    await expect(page.getByRole("textbox", { name: "Brief" })).toHaveValue("Gates of the old town.");
    await openProjectTab(page, "Shots");
    await expect(see).toHaveValue("a gate in fog");
    await expect(page.locator(".unsaved-text")).toHaveCount(0);
    expect((await load(request, film.id)).plan?.brief).toBe("Gates of the old town.");
  });

  test("the style's words and a character's look are saved when the step is left at once, over another change", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Look Film", shots: 1, prompt: "a gate" });
    await op(request, film.id, "add_reference", { kind: "character", name: "Mara", description: "a keeper" });
    await openProject(page, film.name, "Style");
    const style = page.getByLabel("The style in words");
    await style.click();
    await op(request, film.id, "set_plan", { brief: "Gates." }); // this page has not read it
    await page.keyboard.type("carved wood");
    await openProjectTab(page, "Cast");
    await expect.poll(async () => (await load(request, film.id)).references.styles?.map((ref) => ref.description)).toEqual(["carved wood"]);
    const look = page.getByLabel("How they look");
    await look.click();
    await page.keyboard.press("End");
    await op(request, film.id, "set_plan", { brief: "Gates of the old town." });
    await page.keyboard.type(" in a red coat");
    await openProjectTab(page, "Style");
    await expect(style).toHaveValue("carved wood");
    await expect.poll(async () => (await load(request, film.id)).references.characters[0].description).toBe("a keeper in a red coat");
    await openProjectTab(page, "Cast");
    await expect(look).toHaveValue("a keeper in a red coat");
    expect((await load(request, film.id)).references.styles).toHaveLength(1);
  });

  test("the backend away: the words outlive the step and a reload, and are saved once it answers", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Away Film", shots: 1, prompt: "a gate" });
    await openProject(page, film.name, "Shots");
    let away = true;
    await page.route(`**/api/storyboard/projects/${film.id}/ops`, (route: Route) => (away ? route.abort() : route.continue()));
    const see = page.getByLabel("What we see in shot 1");
    await see.click();
    await page.keyboard.press("End");
    await page.keyboard.type(" in fog");
    await openProjectTab(page, "Overview");
    await openProjectTab(page, "Shots");
    await expect(see).toHaveValue("a gate in fog");
    await expect(page.locator(".unsaved-text")).toContainText("Your text was not saved");
    expect((await load(request, film.id)).shots[0].stillPrompt).toBe("a gate");
    await page.reload();
    await expect(see).toHaveValue("a gate in fog");
    away = false;
    await expect.poll(async () => (await load(request, film.id)).shots[0].stillPrompt).toBe("a gate in fog");
    await expect(page.locator(".unsaved-text")).toHaveCount(0);
  });

  test("spoken lines: a refused save is sent again, and leaves another window's line as it is", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Lines Film", shots: 1, prompt: "a gate" });
    const shotId = (await load(request, film.id)).shots[0].id;
    const mara = (await op(request, film.id, "add_reference", { kind: "character", name: "Mara", description: "a keeper" })).references.characters[0].id;
    await op(request, film.id, "set_lines", { shotId, lines: [{ id: "l1", speaker: mara, text: "Who is there?" }] });
    const said = async () => (await load(request, film.id)).shots[0].lines?.map((line) => [line.speaker, line.text]);
    await openProject(page, film.name, "Shots");
    const lines = page.getByTestId("shot-lines");
    await lines.getByRole("textbox", { name: "Line 1 of shot 1" }).click();
    await page.keyboard.press("End");
    // This page has not read the other window's new line.
    await op(request, film.id, "set_lines", { shotId, lines: [{ id: "l1", speaker: mara, text: "Who is there?" }, { id: "l2", speaker: "", text: "Only me." }] });
    await page.keyboard.type(" Speak up.");
    await openProjectTab(page, "Overview");
    await expect.poll(said).toEqual([[mara, "Who is there? Speak up."], [null, "Only me."]]);
    await openProjectTab(page, "Shots");
    await expect(lines.getByRole("textbox")).toHaveCount(2);
    await expect(page.locator(".unsaved-text")).toHaveCount(0);

    // The same line changed in both: the typed one is saved, the other waits by name, and removing is a save too.
    const second = lines.getByRole("textbox", { name: "Line 2 of shot 1" });
    await second.click();
    await page.keyboard.press("End");
    await op(request, film.id, "set_lines", { shotId, lines: [{ id: "l1", speaker: mara, text: "Hello?" }, { id: "l2", speaker: mara, text: "It is me." }] });
    await page.keyboard.type(" Open up.");
    await page.keyboard.press("Enter");
    await expect(page.locator(".unsaved-text")).toContainText("Mara: It is me.");
    await expect.poll(said).toEqual([[mara, "Hello?"], [null, "Only me. Open up."]]);
    await expect(second).toBeFocused();
    await shoot(page, "lines-elsewhere");
    await page.getByRole("button", { name: "Keep mine" }).click();
    await op(request, film.id, "set_plan", { brief: "Gates." });
    await lines.getByRole("button", { name: "Remove line 1" }).click();
    await expect.poll(said).toEqual([[null, "Only me. Open up."]]);
    await expect(lines.getByRole("textbox")).toHaveCount(1);
  });

  test("spoken lines and the end title: the backend away, they outlive the step and a reload, with who says it", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Lines Away Film", shots: 1, prompt: "a gate" });
    const mara = (await op(request, film.id, "add_reference", { kind: "character", name: "Mara", description: "a keeper" })).references.characters[0].id;
    await op(request, film.id, "edit_project", { export: { endCard: true } });
    await openProject(page, film.name, "Shots");
    let away = true;
    await page.route(`**/api/storyboard/projects/${film.id}/ops`, (route: Route) => (away ? route.abort() : route.continue()));
    const lines = page.getByTestId("shot-lines");
    const words = lines.getByRole("textbox", { name: "Line 1 of shot 1" });
    const who = lines.getByRole("combobox", { name: "Who says line 1" });
    await lines.getByRole("button", { name: "Add a line" }).click();
    await words.fill("Is the boat back?");
    await who.selectOption({ label: "Mara" });
    await openProjectTab(page, "Timeline");
    const title = page.getByRole("region", { name: "Picture and sound together" }).getByRole("textbox", { name: "Title" });
    await title.fill("The Gate");
    await openProjectTab(page, "Shots");
    await expect(words).toHaveValue("Is the boat back?");
    await expect(who).toHaveValue(mara);
    await expect(lines.locator(".unsaved-text")).toContainText("Mara: Is the boat back?");
    await shoot(page, "lines-away");
    // The request a closing page sends passes the route above by, so it is turned off here.
    await page.evaluate(() => {
      const real = window.fetch;
      window.fetch = (input, init) => (init?.keepalive ? Promise.reject(new Error("away")) : real(input, init));
    });
    await page.reload();
    await expect(words).toHaveValue("Is the boat back?");
    await expect(who).toHaveValue(mara);
    await openProjectTab(page, "Timeline");
    await expect(title).toHaveValue("The Gate");
    await title.scrollIntoViewIfNeeded();
    await shoot(page, "end-title-away");
    expect((await load(request, film.id)).shots[0].lines).toEqual([]);
    away = false;
    await expect.poll(async () => {
      const now = await load(request, film.id);
      return [now.export.endText, ...(now.shots[0].lines ?? []).map((line) => [line.speaker, line.text])];
    }).toEqual(["The Gate", [mara, "Is the boat back?"]]);
    await expect(page.locator(".unsaved-text")).toHaveCount(0);
  });

  test("a title card's words, which save on leaving the field: a reload while they are typed offers them again", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Card Film", shots: 1, prompt: "a gate" });
    await op(request, film.id, "edit_project", { export: { titleCard: true } });
    await openProject(page, film.name, "Export");
    const cards = page.locator("#disclosure-export-brand");
    const open = async () => {
      if ((await cards.getAttribute("open")) === null) await cards.locator("summary").click();
    };
    const title = page.getByRole("textbox", { name: "Title card text" });
    await open();
    await title.fill("The Gate");
    await page.reload();
    await open();
    const kept = page.locator(".unsaved-text");
    await expect(kept).toContainText("The Gate");
    await kept.getByRole("button", { name: "Retry" }).click();
    await expect(title).toHaveValue("The Gate");
    await expect(kept).toHaveCount(0);
    await expect.poll(async () => (await load(request, film.id)).export.titleText).toBe("The Gate");
    await page.reload();
    await open();
    await expect(title).toHaveValue("The Gate");
    await expect(kept).toHaveCount(0);
  });

  test("lyrics with only a line break moved: a save that fails says so, and they are offered after a reload", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Lyrics Film", shots: 1, prompt: "a gate" });
    // A song is 5 s or longer: the 2 s tone three times.
    const tone = readFileSync(writeFixtureMedia().tone);
    const wav = Buffer.concat([tone, tone.subarray(44), tone.subarray(44)]);
    wav.writeUInt32LE(wav.length - 8, 4);
    wav.writeUInt32LE(wav.length - 44, 40);
    const file = path.join(RUN_HOME, "e2e-song.wav");
    writeFileSync(file, wav);
    const { revision } = await load(request, film.id);
    const song = await request.post(`${API_BASE}/api/storyboard/projects/${film.id}/song`, { headers, data: { revision, path: file } });
    expect(song.ok(), await song.text()).toBeTruthy();
    await op(request, film.id, "edit_song", { lyrics: ["over the hill we go", "home"] });
    const saved = async () => ((await load(request, film.id)) as unknown as { song: { lyrics: string[] } }).song.lyrics;
    await openProject(page, film.name, "Shots");
    let away = true;
    await page.route(`**/api/storyboard/projects/${film.id}/ops`, (route: Route) => (away ? route.abort() : route.continue()));
    const lyrics = page.getByLabel("Lyrics", { exact: true });
    const kept = page.locator(".song-lyrics .unsaved-text");
    await lyrics.fill("over the hill\nwe go home");
    await lyrics.blur();
    await expect(kept).toBeVisible();
    await page.reload();
    await expect(kept).toContainText("we go home");
    expect(await saved()).toEqual(["over the hill we go", "home"]);
    away = false;
    await kept.getByRole("button", { name: /^(Put it back|Retry)$/ }).click();
    await expect.poll(saved).toEqual(["over the hill", "we go home"]);
    await expect(kept).toHaveCount(0);
  });

  test("a save that fails leaves the words in the field and says so", async ({ page, request }) => {
    const film = await seedProject(request, { name: "Typed Failed Film", shots: 1, prompt: "a gate" });
    await openProject(page, film.name, "Shots");
    await page.route(`**/api/storyboard/projects/${film.id}/ops`, (route: Route) => route.fulfill({ status: 500, json: { detail: "The disk is full." } }));
    const see = page.getByLabel("What we see in shot 1");
    await see.click();
    await page.keyboard.press("End");
    await page.keyboard.type(" in fog");
    await expect(page.locator(".unsaved-text")).toContainText("Your text was not saved");
    await expect(see).toHaveValue("a gate in fog");
  });
});

/** 30 s a picture, 60 s a draft clip, 200 s a full one. */
async function mockPrices(page: Page, id: string) {
  await page.route(`**/api/storyboard/projects/${id}/estimate`, async (route: Route) => {
    const body = route.request().postDataJSON() as { what: string; draft?: boolean; shotIds?: string[]; planned?: { shots: number } };
    const n = body.planned?.shots ?? body.shotIds?.length ?? 0;
    const still = body.what === "still" || body.what === "more-stills";
    const seconds = n * (still ? 30 : body.draft ? 60 : 200);
    await route.fulfill({ json: {
      what: body.what, shots: n, stills: still ? n : 0, clips: still ? 0 : n, seconds, stillSeconds: still ? seconds : null,
      clipSeconds: still ? null : seconds, peakGb: 12, totalGb: 48, diskMb: 40, basis: "estimated", missing: [], imageModel: "Img",
      videoModel: "Vid", room: "fits", tooLong: null, draft: body.draft ?? false, count: 1, refusal: null,
    } });
  });
}

test.describe("ST-12: one time for one job", () => {
  test("the same full-size clips cost the same on Overview, Clips and Export", async ({ page, request }) => {
    const made = await request.post(`${API_BASE}/api/storyboard/sample`, { headers, data: { name: "One Price Film" } });
    const film = ((await made.json()) as { project: Film }).project;
    const ids = film.shots.map((shot) => shot.id);
    await op(request, film.id, "set_clip_size", { size: "full", shotIds: null });
    await mockPrices(page, film.id);
    // The guide says every clip in the film is a draft.
    await page.route(`**/api/storyboard/projects/${film.id}`, async (route) => {
      if (route.request().method() !== "GET") return route.fallback();
      const response = await route.fetch();
      const body = await response.json();
      if (body.guide?.quality) body.guide.quality.draftShots = ids;
      await route.fulfill({ response, json: body });
    });
    const minutes = `${Math.floor((ids.length * 200) / 60)} min`;
    await openProject(page, film.name, "Export");
    await expect(page.getByRole("region", { name: "Check" }).locator('[data-code="drafts"]')).toContainText(`Full size takes about ${minutes}`);
    await shoot(page, "export");
    await openProjectTab(page, "Overview");
    await expect(page.getByRole("region", { name: "What it takes" }).locator('[data-row="fullClips"]')).toContainText(new RegExp(minutes, "i"));
    await shoot(page, "overview-written");
    await openProjectTab(page, "Clips");
    // Clips prices "2 more" of one shot: 2 of the same 200 s clips.
    await expect(page.locator("#project-panel-clips")).toContainText("about 6 min 40 s");
    await shoot(page, "clips");
  });

  test("a film with no shot written costs the same on Overview and in Do the rest, and both say what is not counted", async ({ page, request }) => {
    const film = await seedProject(request, { name: "A 20 second trailer about bees" });
    await op(request, film.id, "set_plan", { brief: "A 20 second trailer about bees. End on a title card.", filmSeconds: 20 });
    await mockPrices(page, film.id);
    await openProject(page, film.name, "Overview");
    const time = page.getByRole("region", { name: "What it takes" });
    // The trailer template lays out 7 shots: 3 min 30 s of pictures, 7 min of draft clips. No music model is
    // installed here, so the total says "at least".
    await expect(time.locator('[data-row="pictures"]')).toContainText("7 pictures, one a shot3 min 30 s");
    await expect(time.locator('[data-row="draftClips"]')).toContainText("7 min");
    await expect(time.locator('[data-row="total-draft"]')).toContainText(/at least/i);
    await expect(page.getByTestId("title-ask")).toBeVisible();
    await shoot(page, "overview-planned");
    await page.locator(".project-shell__actions").getByRole("button", { name: /Do the rest for me/ }).click();
    const dialog = page.getByTestId("rest-dialog");
    await expect(dialog.locator('[data-step="pictures"]')).toContainText(/3 min 30 s/);
    await expect(dialog.locator('[data-step="clips"]')).toContainText(/7 min/);
    // It makes the style picture too (30 s), and no music: no model for it is installed.
    await expect(dialog).toContainText("All of it about 11 min, plus the writing");
    await shoot(page, "rest");
  });
});

test("Start takes a Chinese or a Japanese brief, which has no spaces, and waits on a single word", async ({ page, request }) => {
  await goToProjects(page);
  const brief = page.locator(".start-film__brief");
  const start = page.locator(".start-film").getByRole("button", { name: "Start", exact: true });
  for (const text of ["预告片", "預告片", "予告編", "。。。！？"]) {
    await brief.fill(text);
    await expect(start).toBeDisabled();
  }
  for (const text of ["一只狐狸穿过结冰的湖面。", "一隻狐狸穿過結冰的湖面。", "キツネが凍った湖を渡る。30秒の広告"]) {
    await brief.fill(text);
    await expect(start).toBeEnabled();
  }
  await start.click();
  await expect(page.getByRole("textbox", { name: "Brief" })).toHaveValue("キツネが凍った湖を渡る。30秒の広告");
  const list = (await (await request.get(`${API_BASE}/api/storyboard/projects`, { headers })).json()).projects as Array<{ id: string; name: string }>;
  const films = await Promise.all(list.map((item) => load(request, item.id)));
  const made = films.find((film) => film.plan?.brief?.startsWith("キツネ")) as (Film & { plan: { filmSeconds?: number } }) | undefined;
  expect(made?.plan.filmSeconds).toBe(30);
});

// ---- the picture tiles ----

interface RefFilm { references: Record<"characters" | "places" | "styles", Array<{ id: string; candidates: Array<{ id: string }> }>> }

/** A film of this size with a style, a character and a place of two own pictures each (the first picked), and a shot with a picture. */
async function tileFilm(request: APIRequestContext, name: string, defaults: Record<string, unknown>) {
  const created = await request.post(`${API_BASE}/api/storyboard/projects`, { headers, data: { name, defaults } });
  const { id } = ((await created.json()) as { project: Film }).project;
  await op(request, id, "set_plan", { brief: "A keeper keeps the light on." });
  await op(request, id, "add_reference", { kind: "style", name: "", description: "foggy blue dawn" });
  await op(request, id, "add_reference", { kind: "character", name: "Elara", description: "a keeper in a yellow coat" });
  let film = await op(request, id, "add_reference", { kind: "place", name: "Harbour", description: "a stone harbour" }) as Film & RefFilm;
  const media = writeFixtureMedia();
  const picks: string[] = [];
  for (const kind of ["styles", "characters", "places"] as const) {
    const refId = film.references[kind][0].id;
    for (let i = 0; i < 2; i += 1) {
      const upload = await request.post(`${API_BASE}/api/storyboard/uploads`, {
        headers: { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/octet-stream" }, data: readFileSync(media.still),
      });
      film = await op(request, id, "add_own_candidate", { refId, source: ((await upload.json()) as { handle: string }).handle }) as Film & RefFilm;
    }
    const candidateId = film.references[kind][0].candidates[0].id;
    picks.push(candidateId);
    film = await op(request, id, "pick_candidate", { refId, candidateId }) as Film & RefFilm;
  }
  film = await op(request, id, "add_shot", { stillPrompt: "a lighthouse at dawn" }) as Film & RefFilm;
  await op(request, id, "import_take", { shotId: film.shots[0].id, still: media.still });
  return { id, picks };
}

test.describe("FE-2, ST-23: picture tiles", () => {
  test("a very wide film's small tiles keep all three badges off the picture's name", async ({ page, request }) => {
    const film = await tileFilm(request, "Tiles very wide Film", { width: 1680, height: 720, exportPreset: "16:9", resolution: "720p" });
    await page.route(`**/api/storyboard/projects/${film.id}`, async (route: Route) => {
      if (route.request().method() !== "GET") return route.fallback();
      const response = await route.fetch();
      const body = (await response.json()) as { project: Record<string, unknown> };
      body.project.flow = { ...((body.project.flow as object) ?? {}), writerPicks: film.picks };
      await route.fulfill({ response, json: body });
    });
    await openProject(page, "Tiles very wide Film", "Style");
    const tile = page.locator("[data-flow-step=style] .flow-tile[data-candidate]").first();
    await expect(tile.locator(".flow-tile__badges > *")).toHaveCount(3);
    const clear = async () => {
      const name = await tile.locator(".flow-tile__label").evaluate((el) => {
        const range = document.createRange();
        range.selectNodeContents(el);
        return range.getBoundingClientRect().top;
      });
      const lowest = await tile.locator(".flow-tile__badges > *").evaluateAll((all) => Math.max(...all.map((el) => el.getBoundingClientRect().bottom)));
      expect(lowest, "the badges end above the name").toBeLessThanOrEqual(name + 0.5);
    };
    for (const width of [1400, 1100, 940, 700]) {
      await page.setViewportSize({ width, height: 920 });
      await clear();
    }
    await page.setViewportSize({ width: 1100, height: 920 });
    await shoot(page, "tiles-very-wide-style");
    // The longest wording in the app's languages.
    await tile.getByTestId("writer-pick").evaluate((el) => { el.lastChild!.textContent = "Escolha do roteirista"; });
    for (const width of [1400, 1100, 940]) {
      await page.setViewportSize({ width, height: 920 });
      await clear();
    }
  });

  const shapes = [
    { name: "tall", defaults: { width: 720, height: 1280, exportPreset: "9:16", resolution: "720p" }, ratio: 9 / 16 },
    { name: "square", defaults: { width: 720, height: 720, exportPreset: "1:1", resolution: "720p" }, ratio: 1 },
    { name: "wide", defaults: { width: 1280, height: 720, exportPreset: "16:9", resolution: "720p" }, ratio: 16 / 9 },
  ];
  for (const { name, defaults, ratio } of shapes) {
    test(`a ${name} film's tiles have its shape on Style, Cast and Pictures, with the badges inside and clear of Open`, async ({ page, request }) => {
      const film = await tileFilm(request, `Tiles ${name} Film`, defaults);
      // The project as a Do the rest run leaves it: its first pictures picked and marked.
      await page.route(`**/api/storyboard/projects/${film.id}`, async (route: Route) => {
        if (route.request().method() !== "GET") return route.fallback();
        const response = await route.fetch();
        const body = (await response.json()) as { project: Record<string, unknown> };
        body.project.flow = { ...((body.project.flow as object) ?? {}), writerPicks: film.picks };
        await route.fulfill({ response, json: body });
      });
      const box = async (locator: ReturnType<Page["locator"]>) => (await locator.boundingBox())!;
      const check = async (tile: ReturnType<Page["locator"]>, want: number) => {
        const t = await box(tile);
        expect(t.width / t.height).toBeGreaterThan(want * 0.97);
        expect(t.width / t.height).toBeLessThan(want * 1.03);
        const open = tile.locator(".flow-tile__open");
        const button = (await open.count()) ? await box(open) : null;
        for (const badge of await tile.locator(".flow-tile__badges > *").all()) {
          const b = await box(badge);
          expect(b.x + b.width, "a badge stays inside its picture").toBeLessThanOrEqual(t.x + t.width + 0.5);
          expect(b.y + b.height).toBeLessThanOrEqual(t.y + t.height + 0.5);
          if (button) {
            const apart = b.x + b.width <= button.x + 0.5 || b.y >= button.y + button.height - 0.5;
            expect(apart, "a badge stays clear of Open").toBe(true);
          }
        }
      };
      await openProject(page, `Tiles ${name} Film`, "Style");
      const style = page.locator("[data-flow-step=style] .flow-tile[data-candidate]");
      await expect(style).toHaveCount(2);
      await expect(style.first().getByTestId("writer-pick")).toBeVisible();
      for (const width of [1400, 1100]) {
        await page.setViewportSize({ width, height: 920 });
        await check(style.first(), ratio);
      }
      await shoot(page, `tiles-${name}-style`);
      await openProjectTab(page, "Cast");
      const cast = page.locator("[data-flow-step=cast]");
      const character = cast.locator(".flow-tiles--portrait .flow-tile[data-candidate]");
      const place = cast.locator(".flow-tiles:not(.flow-tiles--portrait) .flow-tile[data-candidate]");
      await expect(character).toHaveCount(2);
      await expect(place).toHaveCount(2);
      for (const width of [1400, 1100]) {
        await page.setViewportSize({ width, height: 920 });
        await check(character.first(), 3 / 4); // a face, whatever the film's shape
        await check(place.first(), ratio);
      }
      // The longest wording of the badge in the app's languages wraps inside the picture too.
      await character.first().getByTestId("writer-pick").evaluate((el) => { el.lastChild!.textContent = "Escolha do roteirista"; });
      await check(character.first(), 3 / 4);
      await shoot(page, `tiles-${name}-cast`);
      await openProjectTab(page, "Pictures");
      await check(page.locator("#project-panel-pictures .flow-tile").first(), ratio);
      await shoot(page, `tiles-${name}-pictures`);
    });
  }
});
