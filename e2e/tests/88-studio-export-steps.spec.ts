import type { APIRequestContext, Locator, Page } from "@playwright/test";
import path from "node:path";
import { readFileSync } from "node:fs";
import { test, expect } from "./fixtures";
import { API_BASE, SHOTS_DIR, TOKEN, goToProjects, openProject, openProjectTab, seedProject, writeFixtureMedia } from "./helpers";
import { addVariations, loadFilm, mockVariationRuns, op, sampleFilm } from "./variationsMocks";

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

/** The next question to the writer finds no chat model; how its bar is scrolled into view is written on the body. */
async function writerGone(page: Page) {
  await page.evaluate(() => {
    const real = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function (how) {
      document.body.dataset.scrolled = (how as ScrollIntoViewOptions).behavior;
      real.call(this, how);
    };
  });
  await page.route("**/plan/rework", (route) => route.fulfill({ status: 409, json: { detail: { code: "no-model", message: "No chat model is loaded." } } }));
}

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

    // The writer has gone: its bar comes into view at once, without a glide.
    await writerGone(page);
    await page.locator(".flow-shot").first().getByRole("button", { name: "Rewrite" }).click();
    await expect(page.locator("body")).toHaveAttribute("data-scrolled", "auto");
    await longer.focus();

    // A click on the page itself leaves the control for good: the next save does not pull the focus back.
    await page.locator(".flow-shots").click({ position: { x: 2, y: 2 } });
    await expect(longer).not.toBeFocused();
  });

  test("Make a clip leads to the step line; a dialog whose own button went away with it hands on inside the same shot", async ({ page, request }) => {
    const film = await sampleFilm(request, "Focus Clips Film");
    await addVariations(request, film, 2, 1, true);
    // Shot 1 gets another picture, so it needs a clip.
    const latest = await op(request, film, "import_take", { shotId: film.shots[0].id, still: film.shots[1].takes[0].still });
    const runs = await mockVariationRuns(page, latest);
    await openProject(page, film.name, "Clips");

    const third = page.locator("[data-shot-row]").nth(2);
    await third.getByRole("button", { name: "All pictures and clips (2)" }).focus();
    await page.keyboard.press("Enter");
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("button", { name: "Discard the others" }).click();
    await expect.poll(async () => (await loadFilm(request, film.id)).shots[2].takes.length).toBe(1);
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);
    await expect(third.getByRole("button", { name: /^All pictures and clips/ })).toHaveCount(0);
    await expect.poll(() => page.evaluate(() => [...document.querySelectorAll("[data-shot-row]")].findIndex((row) => row.contains(document.activeElement)))).toBe(2);

    const make = page.getByRole("button", { name: "Make a clip for the 1 shot without one" });
    await expect(make).toBeEnabled();
    await make.focus();
    await page.keyboard.press("Enter");
    await expect.poll(() => runs.starts.length).toBe(1);
    await expect(make).toHaveCount(0);
    await expect(stepLine(page)).toBeFocused();
  });

  const focused = (page: Page) => page.evaluate(() => {
    const el = document.activeElement as HTMLElement;
    return { name: el.getAttribute("aria-label") ?? el.textContent?.trim(), shot: el.closest("li.flow-shot")?.querySelector("input")?.value };
  });
  test("a small control at its end hands the focus to the one beside it, and a long list keeps its place", async ({ page, request }) => {
    const film = await newFilm(request, "Long List Film");
    for (let n = 1; n <= 8; n += 1) {
      await film.op("add_shot", { title: `Shot number ${n}`, stillPrompt: "The sea", motionPrompt: "Waves roll", seconds: n === 7 ? 2 : 4, referenceImages: [] });
    }
    await openProject(page, "Long List Film", "Shots");
    const seconds = async () => (await read(request, film.now.id)).shots[6].seconds;
    const seventh = page.locator(".flow-shot").nth(6);
    const shorter = seventh.getByRole("button", { name: "Shorter" });
    const longer = seventh.getByRole("button", { name: "Longer" });
    await shorter.focus();
    const place = async () => Math.round((await longer.boundingBox())!.y);
    const before = await place();
    // Held down: the key does not go on to work the button that took over; let go and pressed again, it does.
    await page.keyboard.down("Enter");
    await expect(shorter).toBeDisabled();
    await expect(longer).toBeFocused();
    expect(Math.abs(await place() - before)).toBeLessThan(120); // the length card above may grow by a line
    await page.evaluate(() => document.addEventListener("click", () => { document.body.dataset.clicked = "yes"; }, { once: true }));
    await page.keyboard.down("Enter");
    expect(await page.evaluate(() => document.body.dataset.clicked)).toBeUndefined();
    await page.keyboard.up("Enter");
    expect(await seconds()).toBe(1);
    await page.keyboard.press("Enter");
    await expect.poll(seconds).toBe(2);
    await expect(longer).toBeFocused();

    // By mouse to the longest a clip may be: no other control gets the focus, and Tab goes on in the same shot.
    while (await longer.isEnabled()) {
      const had = await seconds();
      await longer.click();
      await expect.poll(seconds).toBe(had + 1);
      await expect(shorter).toBeEnabled();
    }
    await expect(page.locator("body")).toBeFocused();
    await page.keyboard.press("Tab");
    expect((await focused(page)).shot).toBe("Shot number 7");

    // The first shot cannot go up any more: Down is beside it. The shot taken out hands on to the next one's Remove.
    const second = page.locator(".flow-shot").nth(1);
    await second.getByRole("button", { name: "Move shot 2 up" }).focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("button", { name: "Move shot 1 down" })).toBeFocused();
    await page.getByRole("button", { name: "Remove shot 5" }).focus();
    await page.keyboard.press("Enter");
    await expect(page.locator(".flow-shot")).toHaveCount(7);
    await expect(page.getByRole("button", { name: "Remove shot 5" })).toBeFocused();
    expect(await focused(page)).toEqual({ name: "Remove shot 5", shot: "Shot number 6" });
    await page.getByRole("button", { name: "Remove shot 7" }).focus();
    await page.keyboard.press("Enter");
    await expect(page.getByRole("button", { name: "Remove shot 6" })).toBeFocused();
  });

  const shotCount = async (request: APIRequestContext, id: string) => (await read(request, id)).shots.length;
  /** Every change asked for has been answered: a deletion that nobody asked for would show by now. */
  const quiet = async (page: Page, film: { now: Film }, request: APIRequestContext) => {
    await expect(page.locator(".flow-shot")).toHaveCount(await shotCount(request, film.now.id));
    await page.waitForLoadState("networkidle");
  };

  test("one key press too many at the end of a control takes nothing out", async ({ page, request }) => {
    const film = await newFilm(request, "One Press Film");
    for (let n = 1; n <= 5; n += 1) {
      await film.op("add_shot", { title: `Shot number ${n}`, stillPrompt: "The sea", motionPrompt: "Waves roll", seconds: 4, referenceImages: [] });
    }
    await openProject(page, "One Press Film", "Shots");
    const order = async () => ((await read(request, film.now.id)).shots as unknown as Array<{ title: string }>).map((s) => s.title.slice(-1)).join("");
    await page.getByRole("button", { name: "Move shot 3 down" }).focus();
    await page.keyboard.press("Enter");
    await expect.poll(order).toBe("12435");
    await expect(page.getByRole("button", { name: "Move shot 4 down" })).toBeFocused();
    await page.keyboard.press("Enter");
    await expect.poll(order).toBe("12453");
    await expect(page.getByRole("button", { name: "Move shot 5 up" })).toBeFocused();
    await page.keyboard.press("Enter"); // once more: back up by one, and all five are there
    await expect.poll(order).toBe("12435");

    // By mouse: Space goes on scrolling the page and presses nothing.
    const presses = await page.evaluateHandle(() => {
      const seen: string[] = [];
      document.addEventListener("click", (event) => seen.push((event.target as HTMLElement).closest("button")?.getAttribute("aria-label") ?? "page"), true);
      return seen;
    });
    await page.getByRole("button", { name: "Move shot 4 down" }).click();
    await expect.poll(order).toBe("12453");
    await expect(page.getByRole("button", { name: "Move shot 5 down" })).toBeDisabled();
    await page.keyboard.press("Space");
    await page.getByRole("button", { name: "Remove shot 2" }).click();
    await expect.poll(order).toBe("1453");
    await expect(page.locator(".flow-shot")).toHaveCount(4);
    await page.keyboard.press("Space");
    await quiet(page, film, request);
    expect(await presses.jsonValue()).toEqual(["Move shot 4 down", "Remove shot 2"]);
    expect(await order()).toBe("1453");

    // Undo until nothing is left leads to the step line, not to Redo.
    const undo = page.getByRole("button", { name: "Undo", exact: true });
    await undo.focus();
    while (await undo.isEnabled()) {
      const left = (await read(request, film.now.id) as unknown as { undoStack: unknown[] }).undoStack.length;
      await page.keyboard.press("Enter");
      await expect.poll(async () => (await read(request, film.now.id) as unknown as { undoStack: unknown[] }).undoStack.length).toBe(left - 1);
      if (left > 1) await expect(undo).toBeFocused();
      else await expect(undo).toBeDisabled();
    }
    await expect(stepLine(page)).toBeFocused();
  });

  test("Remove in the captions goes on to the next caption, then to the one before, then to the captions' own frame", async ({ page, request }) => {
    const film = await newFilm(request, "Captions Film");
    await film.op("add_shot", { title: "One", stillPrompt: "The sea", motionPrompt: "Waves roll", seconds: 8, referenceImages: [] });
    await film.op("set_captions", { cues: [1, 2, 3].map((n) => ({ start: n, end: n + 0.8, text: `Line ${n}` })) });
    await openProject(page, "Captions Film", "Timeline");
    const panel = page.locator(".captions-panel");
    await panel.locator("summary").click();
    const remove = panel.getByRole("button", { name: "Remove" });
    // Typed, then Tab: the row is drawn anew once its words are saved, and the keyboard is still on its Remove.
    await panel.getByRole("textbox", { name: "Caption text" }).first().fill("First line");
    await page.keyboard.press("Tab");
    await expect.poll(async () => ((await read(request, film.now.id)) as unknown as { captions: Array<{ text: string }> }).captions[0].text).toBe("First line");
    await expect(remove.first()).toBeFocused();
    await remove.nth(1).focus();
    await page.keyboard.press("Enter");
    await expect(remove).toHaveCount(2);
    await expect(remove.nth(1)).toBeFocused(); // the third line's
    await page.keyboard.press("Enter");
    await expect(remove).toHaveCount(1);
    await expect(remove.first()).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(remove).toHaveCount(0);
    await expect(panel).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(panel).toHaveAttribute("open", ""); // the frame is no button
  });

  test("on the Timeline Space plays the film after a caption or a sound was taken out", async ({ page, request }) => {
    const seeded = await seedProject(request, { name: "Space Film", shots: 2, takes: 1, clonedVoice: true });
    await request.post(`${API_BASE}/api/storyboard/projects/${seeded.id}/ops`, { headers, data: {
      revision: (await read(request, seeded.id)).revision, op: "set_captions",
      args: { cues: [0, 1, 2].map((n) => ({ start: n, end: n + 0.8, text: `Line ${n}` })) } } });
    await openProject(page, "Space Film", "Timeline");
    const panel = page.locator(".captions-panel");
    await panel.locator("summary").click();
    const remove = panel.getByRole("button", { name: "Remove" });
    await expect(remove).toHaveCount(3);
    const timeline = page.locator("#project-panel-timeline");
    const playing = timeline.getByRole("button", { name: /^Pause/ });
    const spaceTwice = async () => {
      await page.keyboard.press("Space");
      await expect(playing).toBeVisible();
      await page.keyboard.press("Space");
      await expect(playing).toHaveCount(0);
    };
    await remove.nth(1).click();
    await expect(remove).toHaveCount(2);
    await spaceTwice();
    await expect(remove).toHaveCount(2);

    // The lane's only sound, picked by mouse and taken out by key: not the lane's Add button.
    const sound = page.locator('.timeline__clip[data-clip-type="audio"]');
    await sound.click();
    await page.keyboard.press("Delete");
    await expect(sound).toHaveCount(0);
    await spaceTwice();
  });

  test("on the Board the writer's bar comes into view without a glide", async ({ page, request }) => {
    const film = await newFilm(request, "Calm Board Film");
    await film.op("add_shot", { title: "The lamp", stillPrompt: "A lamp", motionPrompt: "It turns", seconds: 4, referenceImages: [] });
    await openProject(page, "Calm Board Film", "Board");
    await page.locator(".board-card", { hasText: "The lamp" }).click();
    await writerGone(page);
    await page.getByRole("textbox", { name: "What should change in shot 1?" }).fill("Warmer light");
    await page.keyboard.press("Enter");
    await expect(page.locator("body")).toHaveAttribute("data-scrolled", "auto");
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
  await brief.press("x"); // typed up to the limit: nothing was left out this time
  await expect(page.locator(".text-limit")).toHaveText("4,000 of 4,000 characters");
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

  // A point about a clip leads to the Editor: this film has no Clips step.
  await page.route(`**/api/storyboard/projects/${film.now.id}`, async (route) => {
    if (route.request().method() !== "GET") return route.fallback();
    const real = await route.fetch();
    const body = await real.json();
    body.guide.readiness.worthFixing.push({ code: "failed-shots", message: "1 clip did not render.", shotIds: [], action: "make-clips", data: {} });
    await route.fulfill({ response: real, json: body });
  });
  await page.reload();
  await openProject(page, "Own Files Film", "Export");
  await page.locator('[data-code="failed-shots"]').getByRole("button", { name: "Go to Editor" }).click();
  await expect(page.getByRole("tab", { name: "Editor" })).toHaveAttribute("aria-selected", "true");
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
