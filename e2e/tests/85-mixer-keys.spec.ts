import type { APIRequestContext, Page } from "@playwright/test";
import { test, expect } from "./fixtures";
import { API_BASE, TOKEN, openProject } from "./helpers";
import { deleteSeededProjects, seedProject } from "./seededProjects";

// The Mixer's keys on a clip of the sound lanes: an arrow key moves it by 0.1 s, and the moves wait a moment so that a
// run of presses is saved as one. A move that still waits is saved before an undo, and when the page is left.

deleteSeededProjects();

interface Clip { id: string; start: number | null; anchor: { offset: number } | null }

async function voiceClip(request: APIRequestContext, id: string): Promise<Clip | null> {
  const response = await request.get(`${API_BASE}/api/storyboard/projects/${id}`, { headers: { Authorization: `Bearer ${TOKEN}` } });
  return ((await response.json()) as { project: { audio: Clip[] } }).project.audio[0] ?? null;
}

const at = (clip: Clip | null) => (clip ? clip.anchor?.offset ?? clip.start : null);

/** A film with one voice clip, open on Timeline with the clip chosen and in focus. */
async function openClip(page: Page, request: APIRequestContext, name: string) {
  const film = await seedProject(request, { name, shots: 1, clonedVoice: true });
  await openProject(page, film.name, "Timeline");
  const clip = page.locator('.timeline__clip[data-clip-type="audio"]');
  await clip.click();
  await expect(clip).toHaveAttribute("aria-current", "true");
  await expect(clip).toBeFocused();
  const sent: string[] = [];
  page.on("request", (made) => {
    if (made.method() === "POST" && made.url().includes(`/projects/${film.id}/`)) sent.push(made.url().endsWith("/ops") ? made.postDataJSON().op : made.url().split("/").pop()!);
  });
  return { film, before: at(await voiceClip(request, film.id))!, sent };
}

/** The keys in one go, so the second finds the move of the first still waiting, on a slow computer too. */
const pressAtOnce = (page: Page, keys: Array<{ key: string; ctrlKey?: boolean }>, thenClick?: string) =>
  page.evaluate(([presses, tab]) => {
    for (const press of presses) document.activeElement!.dispatchEvent(new KeyboardEvent("keydown", { ...press, bubbles: true, cancelable: true }));
    if (tab) [...document.querySelectorAll<HTMLElement>('[role="tab"]')].find((el) => el.textContent?.includes(tab))!.click();
  }, [keys, thenClick] as const);

test("arrow keys move the chosen clip, and a run of presses is saved as one move", async ({ page, request }) => {
  const { film, before, sent } = await openClip(page, request, "Mixer Nudge Film");
  await page.keyboard.press("ArrowRight");
  await expect.poll(async () => at(await voiceClip(request, film.id))).toBeCloseTo(before + 0.1, 3);
  await pressAtOnce(page, [{ key: "ArrowRight" }, { key: "ArrowRight" }, { key: "ArrowRight" }]);
  await expect.poll(async () => at(await voiceClip(request, film.id))).toBeCloseTo(before + 0.4, 3);
  expect(sent.filter((name) => name === "edit_audio")).toHaveLength(2);
});

test("undo right after a move takes back that move, not the edit before it", async ({ page, request }) => {
  const { film, before, sent } = await openClip(page, request, "Mixer Undo Film");
  await pressAtOnce(page, [{ key: "ArrowRight" }, { key: "z", ctrlKey: true }]);
  await expect.poll(() => sent.slice(0, 2)).toEqual(["edit_audio", "undo"]);
  // The edit before it put the clip there: undone instead, the clip would be gone.
  await expect(page.getByRole("button", { name: "Redo" }).first()).toBeEnabled();
  expect(at(await voiceClip(request, film.id))).toBe(before);
});

test("a move that still waits is saved when the page is left", async ({ page, request }) => {
  const { film, before, sent } = await openClip(page, request, "Mixer Leave Film");
  await pressAtOnce(page, [{ key: "ArrowRight" }], "Export");
  await expect(page.locator("#project-panel-export")).toBeVisible();
  await expect.poll(async () => at(await voiceClip(request, film.id))).toBeCloseTo(before + 0.1, 3);
  expect(sent.filter((name) => name === "edit_audio")).toHaveLength(1);
});
