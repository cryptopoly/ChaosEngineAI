import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, openProject, seedProject } from "./helpers";

// The Timeline step (WP6): the monitor and lanes (Clips, Clip sound, Voice, Effects, Music, Title), the end title on
// its own lane, the clips' own sound switch, and the cards under the lanes: Music made in the project (a model it
// can run, or the one it needs; the words; 1, 2 or 4 takes with an honest time; play a take, Use this), Voice lines as
// today, Effects at the playhead. The run has no music model, so the takes list comes from a mocked GET /score and
// "Use this" is checked by the request it sends; the rest goes through the backend's own API.

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

test("the lanes, the end title and the clips' own sound", async ({ page, request }) => {
  const film = await seedProject(request, { name: "Timeline Lanes Film", shots: 2, takes: 1, prompt: "a gate in fog" });
  await openProject(page, film.name, "Timeline");
  const timeline = page.locator(".timeline");
  await expect(timeline.getByText("Clips", { exact: true })).toBeVisible();
  await expect(timeline.getByText("Title", { exact: true })).toBeVisible();
  await expect(timeline.getByText("No title.")).toBeVisible();

  // Clip sound: the level and its dB reading sit above the waveform, not under it (review m11).
  const native = timeline.locator(".timeline__clip--native").first();
  if (await native.locator(".timeline__wave").count()) {
    const level = (await native.locator(".timeline__level").boundingBox())!;
    const wave = (await native.locator(".timeline__wave").boundingBox())!;
    expect(wave.y).toBeGreaterThanOrEqual(level.y + level.height - 1);
  }

  const together = page.getByRole("region", { name: "Picture and sound together" });
  // The box follows the project, so it turns on once the op has saved.
  const endTitle = together.getByRole("checkbox", { name: "Show the title at the end" });
  await endTitle.click();
  await expect(endTitle).toBeChecked();
  await expect(timeline.locator(".timeline__clip--title")).toContainText(film.name);
  await expect(together.getByText(/Shown for 2 s after the last shot/)).toBeVisible();

  const clipSound = together.getByRole("checkbox", { name: "The clips keep their own sound" });
  await expect(clipSound).toBeChecked();
  await clipSound.click();
  await expect(clipSound).not.toBeChecked();
  await expect.poll(async () => {
    const response = await request.get(`${API_BASE}/api/storyboard/projects/${film.id}`, { headers });
    const body = (await response.json()) as { project: { shots: Array<{ nativeSoundDb: number }>; export: { endCard?: boolean } } };
    return { muted: body.project.shots.every((shot) => shot.nativeSoundDb <= -40), endCard: body.project.export.endCard };
  }).toEqual({ muted: true, endCard: true });

  await expect(page.getByRole("region", { name: "Voice" }).getByRole("button", { name: /^Add a line at / })).toBeVisible();
  const effects = page.getByRole("region", { name: "Effects" });
  await expect(effects.getByRole("textbox", { name: "Describe a sound" })).toBeVisible();
});

test("music: the model it needs, the takes, and Use this", async ({ page, request }) => {
  const film = await seedProject(request, { name: "Timeline Music Film", shots: 1, takes: 1, prompt: "a gate in fog" });
  const real = await request.get(`${API_BASE}/api/storyboard/projects/${film.id}/score`, { headers });
  expect(real.ok()).toBeTruthy();
  const info = (await real.json()) as Record<string, unknown>;
  // A fresh run has no music model that can run: the card says so and names what to get, never a blank card.
  await openProject(page, film.name, "Timeline");
  const card = page.locator("#flow-music-card");
  if (!info.model) {
    // One sentence and a way to get a model (review m12).
    await expect(card.getByText(/^No music model (is installed yet\. Get .+ under Music and Audio > Models\.|can run here\. .+)$/)).toBeVisible();
    await expect(card.getByRole("button", { name: "Open Music and Audio Models" })).toBeVisible();
  }

  const take = (id: string, onLane: boolean, createdAt: number) => ({
    id, title: "Timeline Music Film score", caption: "Low strings under fog", seconds: 15, jobSeconds: 21, model: "m1",
    modelName: "Score Maker", seed: 1, createdAt, onLane, missing: false,
  });
  const mocked = {
    ...info, model: { id: "m1", name: "Score Maker" }, needed: null, reason: null, choice: null,
    models: [{ id: "m1", name: "Score Maker", ready: true, reason: null }],
    takes: [take("1765800000_aaaaaaaa", false, 1), take("1765800001_bbbbbbbb", true, 2)],
    estimate: { seconds: 21, basis: "measured", runs: 2 },
  };
  await page.route(/\/api\/storyboard\/projects\/[^/]+\/score$/, (route) =>
    route.request().method() === "GET" ? route.fulfill({ json: mocked }) : route.continue());
  const picks: unknown[] = [];
  await page.route(/\/api\/storyboard\/projects\/[^/]+\/score\/pick$/, async (route) => {
    picks.push(route.request().postDataJSON());
    const current = await request.get(`${API_BASE}/api/storyboard/projects/${film.id}`, { headers });
    await route.fulfill({ json: await current.json() });
  });
  await page.reload();
  await openProject(page, film.name, "Timeline");

  await expect(card.getByRole("combobox", { name: "Model" })).toContainText("Automatic (Score Maker)");
  await expect(card.getByRole("textbox", { name: "The music in words" })).toHaveValue("Low strings under fog");
  await expect(card.getByRole("button", { name: "Write it from the brief" })).toBeVisible();
  await expect(card.getByRole("button", { name: "Make 2 more takes" })).toBeVisible();
  await expect(card.getByText("Measured")).toBeVisible();
  const takes = card.getByRole("list", { name: "Music takes" });
  await expect(takes.getByRole("listitem")).toHaveCount(2);
  await expect(takes.getByRole("button", { name: "In the film" })).toHaveAttribute("aria-pressed", "true");
  await expect(takes.getByRole("button", { name: "Play Take 1" })).toBeVisible();
  await takes.getByRole("button", { name: "Use this" }).click();
  await expect.poll(() => picks.length).toBe(1);
  expect(picks[0]).toMatchObject({ itemId: "1765800000_aaaaaaaa" });
  await card.getByRole("button", { name: "Take the music out of the film" }).click();
  await expect.poll(() => picks.length).toBe(2);
  expect(picks[1]).toMatchObject({ itemId: null });
});

test("clips that did not load are named, and are asked for again once the backend answers", async ({ page, request }) => {
  // The sample film has clips of its own, so its monitor loads real files.
  const made = await request.post(`${API_BASE}/api/storyboard/sample`, { headers, data: { name: "Timeline Outage Film" } });
  expect(made.ok(), `sample -> ${made.status()}`).toBeTruthy();
  let down = true;
  await page.route(/\/files\?path=[^&]+\.mp4$/, (route) => (down ? route.abort("connectionrefused") : route.continue()));
  await openProject(page, "Timeline Outage Film", "Timeline");
  const named = page.getByRole("alert").filter({ hasText: /could not be read; / });
  await expect(named).toBeVisible();
  await expect(page.locator(".rough-cut__stage video[src]")).toHaveCount(0);

  down = false;
  const ruler = page.getByRole("slider", { name: /^Timeline ruler/ });
  await expect(async () => {
    await ruler.press("ArrowRight"); // a second after the last loss a seek asks again
    await expect(named).toHaveCount(0, { timeout: 500 });
  }).toPass();
  await expect(page.locator(".rough-cut__stage video[src]").first()).toBeAttached();
});

test("a level changed by keys keeps every press and the focus", async ({ page, request }) => {
  const film = await seedProject(request, { name: "Timeline Level Film", shots: 1, takes: 1, clonedVoice: true });
  const line = async () => {
    const response = await request.get(`${API_BASE}/api/storyboard/projects/${film.id}`, { headers });
    return ((await response.json()) as { project: { audio: Array<{ gainDb: number }> } }).project.audio[0].gainDb;
  };
  const before = await line();
  await openProject(page, film.name, "Timeline");
  await page.locator(".timeline__clip--voice").press("Enter");
  const level = page.getByRole("slider", { name: "Gain" });
  await level.focus();
  const shown = Number(await level.inputValue());
  for (let i = 0; i < 5; i++) await page.keyboard.press("ArrowLeft");
  await expect(level).toHaveValue(String(shown - 2.5));
  await expect.poll(line).toBe(shown - 2.5);
  expect(before).not.toBe(shown - 2.5);
  await expect(level).toBeFocused();
  await expect(page.getByRole("slider", { name: /^Timeline ruler/ })).toHaveAttribute("aria-valuenow", "0");
});
