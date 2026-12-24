import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { APIRequestContext, Page } from "@playwright/test";
import { PC_LIBRARY, loadedModel } from "./chatMocks";
import { test, expect } from "./fixtures";
import { API_BASE, RUN_HOME, SHOTS_DIR, TOKEN, openApp, openMenuIfCompact, openProject, openProjectTab, primaryNav, writeFixtureMedia } from "./helpers";

// The clip editor leaves a person's own clips as they are (VID-04, VID-05, VID-06, VID-14), and the Server page and
// Agent access say what is true (AA-21, AA-22, AA-25). The export that fails is a real one (the backend's own ffmpeg);
// no model is loaded: the Server page gets its models from the workspace answer.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };
const shot = (page: Page, name: string) => page.screenshot({ path: path.join(SHOTS_DIR, `93-${name}.png`), fullPage: true });
const look = (page: Page, theme: "dark" | "light") => page.evaluate((value) => { document.documentElement.dataset.theme = value; }, theme);

interface Film { id: string; revision: number; shots: Array<{ id: string; title: string; trimIn: number; trimOut: number | null; takes: Array<{ clip: string | null }> }>; export: { colour?: { match: string } } }

/** Clips a person filmed: the sample film's, without the app's mark in them. */
function ownClips(): string[] {
  const media = path.resolve(__dirname, "../../backend_service/storyboard/sample/film/media");
  return readdirSync(media).sort().slice(0, 2).map((folder, i) => {
    const take = path.join(media, folder, readdirSync(path.join(media, folder))[0], "clip.mp4");
    const bytes = readFileSync(take);
    for (let at = bytes.indexOf("chaosengine"); at >= 0; at = bytes.indexOf("chaosengine", at + 1)) bytes.write("my-holidays", at, "latin1");
    const file = path.join(RUN_HOME, ["harbour.mp4", "beach.mp4"][i]);
    writeFileSync(file, bytes);
    return file;
  });
}

async function ownFilm(request: APIRequestContext, name: string): Promise<Film> {
  writeFixtureMedia(); // makes the run's home
  const post = async (url: string, data: unknown) => {
    const response = await request.post(`${API_BASE}${url}`, { headers, data });
    expect(response.ok(), `${url} -> ${response.status()} ${await response.text()}`).toBeTruthy();
    return ((await response.json()) as { project: Film }).project;
  };
  const film = await post("/api/storyboard/projects", { name, editor: true });
  return await post(`/api/storyboard/projects/${film.id}/ops`, { revision: film.revision, op: "add_media", args: { paths: ownClips() } });
}

const load = async (request: APIRequestContext, id: string): Promise<Film> =>
  ((await (await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers })).json()) as { project: Film }).project;

test.describe("a film of a person's own clips", () => {
  test("starts with colour matching off and exports without an AI tag; a clip cannot end before it starts", async ({ page, request }) => {
    const film = await ownFilm(request, "Own Clips Film");
    expect(film.export.colour?.match).toBe("off");
    await openProject(page, "Own Clips Film", "Export");
    await expect(page.locator("summary", { hasText: /^Colour/ })).toContainText("No matching");
    const extras = page.locator("#disclosure-export-extras");
    await expect(extras.locator(".disclosure__values")).toHaveText("No AI tag · No captions");
    await extras.locator("summary").click();
    const none = "Nothing in this film was generated, so no AI tag is written.";
    await expect(extras.getByText(none)).toBeVisible();
    const check = page.getByRole("region", { name: "Check" });
    await check.locator("#disclosure-export-check-details summary").click();
    await expect(check.getByText(none)).toBeVisible();
    await shot(page, "export-own-clips");

    await openProjectTab(page, "Editor");
    await page.getByRole("button", { name: /harbour/i }).first().click();
    const panel = page.getByRole("region", { name: "Selected clip" });
    const [start, end] = [panel.getByLabel("Starts at (s)"), panel.getByLabel("Ends at (s)")];
    await start.fill("1");
    await start.press("Enter");
    await expect.poll(async () => (await load(request, film.id)).shots[0].trimIn).toBe(1);
    await end.fill("0.5"); // before the start: the nearest possible end is taken, and the field says so
    await end.press("Enter");
    await expect(panel.getByRole("status").filter({ hasText: "Possible here: 1.1 to" })).toBeVisible();
    await expect(end).toHaveValue("1.1");
    await expect.poll(async () => (await load(request, film.id)).shots[0].trimOut).toBe(1.1);
    await shot(page, "editor-trim");
    const now = await load(request, film.id);
    const crossed = await request.post(`${API_BASE}/api/storyboard/projects/${film.id}/ops`, {
      headers, data: { revision: now.revision, op: "edit_shot", args: { shotId: now.shots[0].id, trimIn: 3 } },
    });
    expect(crossed.ok()).toBeFalsy();
    expect(await crossed.text()).toContain("A clip has to start before it ends");
  });

  test("an export that stops at a clip whose file is broken names the clip", async ({ page, request }) => {
    test.setTimeout(150_000);
    const film = await ownFilm(request, "Broken Clip Film");
    const folder = path.join(RUN_HOME, ".chaosengine", "storyboards");
    const clip = path.normalize(film.shots[1].takes[0].clip!); // its ids are in no other project
    const file = readdirSync(folder, { recursive: true }).map(String).filter((name) => name.endsWith(clip));
    expect(file).toHaveLength(1);
    writeFileSync(path.join(folder, file[0]), "not a film");
    await openProject(page, "Broken Clip Film", "Editor");
    await page.getByRole("button", { name: "Export MP4" }).click();
    const finish = page.getByRole("region", { name: "Finish" });
    const said = new RegExp(`The export stopped at "Shot 2: ${film.shots[1].title}": its file cannot be read\\.`);
    await expect(finish.getByText(said)).toBeVisible({ timeout: 120_000 });
    await expect(finish.locator("pre")).toBeHidden();
    await finish.getByText("Technical details").click();
    await expect(finish.locator("pre")).toBeVisible();
    await shot(page, "export-failed");
  });
});

/** The Server page of a computer with one model active and one kept warm; `keyless`: the key is not asked for. */
async function openServer(page: Page, world: { keyless?: boolean; loaded?: boolean; locale?: string } = {}) {
  await page.route("**/api/workspace", async (route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.library = PC_LIBRARY;
    body.libraryStatus = "ready";
    body.settings.requireApiAuth = !world.keyless;
    if (world.locale) body.settings.locale = world.locale;
    if (world.loaded !== false) {
      const runtime = loadedModel("pc");
      body.runtime = {
        ...body.runtime,
        ...runtime,
        warmModels: [
          { ref: runtime.loadedModel.ref, name: "Mock Chat 8B Instruct", engine: "llama.cpp", warm: true, active: true },
          { ref: "/Users/someone/models/holiday-3b.gguf", name: "Holiday 3B", engine: "llama.cpp", warm: true, active: false },
        ],
      };
    }
    await route.fulfill({ response, json: body });
  });
  await openApp(page);
  if (world.locale) await expect(page.locator("html")).toHaveAttribute("lang", world.locale);
  await openMenuIfCompact(page);
  await page.locator("aside.sidebar .nav-button", { hasText: /^Server/ }).click();
  await expect(page.locator(".server-network-card")).toBeVisible();
}

const row = (page: Page, name: string) => page.locator(".warm-pool-row", { hasText: name });

/** The buttons of a model's card are under its name, and nothing of the card lies over anything else of it. */
async function wrapped(page: Page) {
  const card = row(page, "Mock Chat 8B Instruct");
  const [text, buttons, whole] = await Promise.all([card.locator(".row-meta"), card.locator(".row-actions"), card].map(async (part) => (await part.boundingBox())!));
  expect(buttons.y).toBeGreaterThanOrEqual(text.y + text.height);
  expect(buttons.x + buttons.width).toBeLessThanOrEqual(whole.x + whole.width);
  const name = card.locator("h4");
  const oneLine = await name.evaluate((el) => el.getClientRects().length === 1 && el.scrollWidth <= el.clientWidth + 1 && el.clientHeight < 30);
  expect(oneLine).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
}

test.describe("the Server page", () => {
  test.use({ viewport: { width: 1100, height: 900 } });

  test("says whether the key is needed, counts the warm models, and copies the name a client sends", async ({ page }) => {
    await openServer(page, { keyless: true });
    const key = page.locator(".server-api-token-label");
    await expect(key).toContainText("Not required at the moment");
    await expect(key).not.toContainText("Required as Authorization");
    await expect(page.locator(".stat-card", { hasText: "Warm pool" })).toContainText("1 warm");
    await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
    const copied = async (name: string) => {
      await row(page, name).getByRole("button", { name: "Copy" }).click();
      return await page.evaluate(() => navigator.clipboard.readText());
    };
    expect(await copied("Mock Chat 8B Instruct")).toBe(PC_LIBRARY[0].name);
    expect(await copied("Holiday 3B")).toBe("Holiday 3B");
    await expect(page.locator(".warm-pool-list")).not.toContainText("/Users/someone");
    for (const theme of ["dark", "light"] as const) {
      await look(page, theme);
      await shot(page, `server-1100-${theme}`);
    }
  });

  test("the port field keeps what is typed; only a port the server can use is saved", async ({ page }) => {
    const sent: Array<Record<string, unknown>> = [];
    await page.route("**/api/settings", async (route) => {
      if (route.request().method() !== "PATCH") return route.fallback();
      sent.push(route.request().postDataJSON() as Record<string, unknown>);
      await route.fulfill({ status: 500, json: { detail: "Not saved in this check." } });
    });
    await openServer(page);
    const card = page.locator(".server-network-card");
    const port = card.getByRole("spinbutton");
    const save = card.getByRole("button", { name: "Save network settings" });
    await port.focus();
    await page.keyboard.press("End");
    for (let i = 0; i < 5; i += 1) await page.keyboard.press("Backspace");
    await expect(port).toHaveValue("");
    await page.keyboard.type("99");
    await expect(port).toHaveValue("99");
    await expect(card.getByText("A port from 1024 to 65535.")).toBeVisible();
    await expect(save).toBeDisabled();
    await shot(page, "port-too-small");
    await page.keyboard.type("45");
    await expect(port).toHaveValue("9945");
    await expect(card.getByText("A port from 1024 to 65535.")).toHaveCount(0);
    await save.click();
    await expect.poll(() => sent.length).toBe(1);
    expect(sent[0]).toMatchObject({ preferredServerPort: 9945 });
  });

  test("LAN access without the key is warned of before it is saved", async ({ page }) => {
    await openServer(page);
    const card = page.locator(".server-network-card");
    const callout = page.locator(".server-warning-callout", { hasText: "Open to your network" });
    await card.getByLabel("LAN access").check();
    await expect(callout).toBeVisible();
    await expect(callout).not.toContainText("without");
    await card.getByLabel("Require the API key").uncheck();
    await expect(callout).toContainText("With the network settings below, anyone on your network can use this server without the API key.");
    await expect(page.locator(".server-api-token-label")).toContainText("Required as Authorization"); // still true: nothing is saved
    await shot(page, "lan-without-key");
    await card.getByLabel("Require the API key").check();
    await expect(callout).not.toContainText("without");
  });

  test("after a model is chosen with the keyboard, the load button has it", async ({ page }) => {
    await openServer(page, { loaded: false });
    await page.locator(".server-actions").getByRole("button", { name: "Load model" }).click();
    const dialog = page.getByRole("dialog");
    const second = dialog.locator(".model-select-item").nth(1);
    if (!(await second.isVisible())) await dialog.getByRole("button", { name: "Change" }).click();
    await second.focus();
    await page.keyboard.press("Enter");
    await expect(dialog.locator(".modal-footer .primary-button")).toBeFocused();
  });

  test.describe("on a phone", () => {
    test.use({ viewport: { width: 390, height: 844 } });

    for (const locale of ["en", "de"]) {
      test(`a model's buttons go under its name (${locale})`, async ({ page }) => {
        await openServer(page, { keyless: true, locale });
        await wrapped(page);
        await shot(page, `server-390-dark-${locale}`);
        await look(page, "light");
        await shot(page, `server-390-light-${locale}`);
        const card = page.locator(".server-network-card");
        await card.getByRole("spinbutton").fill("99");
        await expect(card.getByText(/1024.*65535/)).toBeVisible();
        const [note, whole] = [(await card.getByText(/1024.*65535/).boundingBox())!, (await card.boundingBox())!];
        expect(note.x + note.width).toBeLessThanOrEqual(whole.x + whole.width);
        await card.screenshot({ path: path.join(SHOTS_DIR, `93-network-390-${locale}.png`) });
      });
    }
  });
});

test("Agent access says that other computers can use it while they can reach the server (AA-21)", async ({ page }) => {
  let remote = false;
  await page.route("**/api/agent/access", async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...(await response.json()), remoteAccess: remote } });
  });
  const card = page.locator(".settings-integrations-panel", { hasText: "Agent access" }).first();
  const open = async () => {
    await openApp(page);
    await (await primaryNav(page)).locator(".nav-button", { hasText: /^Settings/ }).click();
    await page.getByRole("tab", { name: "Integrations" }).click();
    await expect(card).toBeVisible();
  };
  await open();
  await expect(card).toContainText("only on this computer");
  remote = true;
  await open();
  await expect(card).toContainText("This server is open to other computers");
  await expect(card).not.toContainText("only on this computer");
  await shot(page, "agent-access-lan");
});
