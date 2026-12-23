import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { APIRequestContext, Locator, Page } from "@playwright/test";
import { expect } from "./fixtures";

/** Same values as playwright.config.ts; the backend is loopback-only with a dummy token. */
export const API_BASE = `http://127.0.0.1:${process.env.E2E_API_PORT ?? 8910}`;
export const TOKEN = "e2e-dummy-token";
/** The throwaway HOME the backend runs in; fixture files for seeded projects live under it. */
export const RUN_HOME = path.resolve(__dirname, "..", ".run", "home");
export const SHOTS_DIR = path.resolve(__dirname, "..", "screenshots");

/** Open the app and accept the terms if the shared backend has not had them accepted yet. */
export async function openApp(page: Page): Promise<void> {
  await page.goto("/");
  await expect(page.locator("aside.sidebar")).toBeVisible();
  // The sidebar paints before the workspace has loaded; the terms dialog comes with the loaded workspace, in the
  // same render that removes the startup panel. Waiting for that panel to go tells at once whether the terms are
  // up, where a fixed 5 s wait for the dialog cost every test 5 s once they were accepted (15 minutes a run).
  await expect(page.locator(".loading-state")).toHaveCount(0, { timeout: 60_000 });
  const agree = page.getByRole("dialog", { name: "Terms of use" }).getByRole("button", { name: "I agree" });
  if (await agree.isVisible()) await agree.click();
  await expect(page.getByRole("dialog", { name: "Terms of use" })).toBeHidden();
}

/**
 * The sidebar's nav. Below 1180 px it sits in a drawer behind the top bar's menu button, which this opens first;
 * choosing a tab closes the drawer again.
 */
export async function primaryNav(page: Page) {
  await openMenuIfCompact(page);
  return page.getByRole("navigation", { name: "Primary" });
}

/** Opens the compact layout's nav drawer; does nothing at 1180 px and wider, or when it is already open. */
export async function openMenuIfCompact(page: Page): Promise<void> {
  const menu = page.locator(".sidebar-menu-button");
  if ((await menu.isVisible()) && (await menu.getAttribute("aria-expanded")) !== "true") await menu.click();
}

/** The tab chosen last is on the page: its file may have to be fetched first (PF-10). */
async function tabArrived(page: Page): Promise<void> {
  await expect(page.locator("#main-content > p[role=status]")).toHaveCount(0);
}

/** Click a sidebar group (when closed) and then one of its children. */
export async function openTab(page: Page, group: string, child: string): Promise<void> {
  const nav = await primaryNav(page);
  const header = nav.locator(".nav-group-header", { hasText: group });
  if ((await header.getAttribute("aria-expanded")) !== "true") await header.click();
  await nav.locator(".nav-child-button", { hasText: new RegExp(`^${child}$`) }).click();
  await tabArrived(page);
}

/** Opens the Chat composer's Settings popover (Tools, Skills, Prompts, temperature, samplers, KV cache). */
export async function openChatSettings(page: Page): Promise<void> {
  const button = page.locator(".composer .chat-settings__button");
  if ((await button.getAttribute("aria-expanded")) !== "true") await button.click();
  await expect(page.getByRole("dialog", { name: "Chat settings" })).toBeVisible();
}

/** Turns on Settings > "Show experimental tabs" before the page loads, keeping the other sidebar preferences. */
export async function showExperimentalTabs(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const key = "chaosengine.sidebar.prefs.v1";
    let prefs: Record<string, unknown> = {};
    try {
      prefs = JSON.parse(window.localStorage.getItem(key) ?? "{}") ?? {};
    } catch {
      prefs = {};
    }
    window.localStorage.setItem(key, JSON.stringify({ ...prefs, showExperimentalTabs: true }));
  });
}

/** An action in a Models row's "More actions" menu (D0179: a row shows one action, the others open from the menu).
 * Opens the menu when it is closed and returns the item. */
export async function rowMenuItem(row: Locator, name: string | RegExp): Promise<Locator> {
  const menu = row.locator(".model-action-menu").first();
  if ((await menu.getAttribute("open")) === null) await menu.locator("summary").click();
  return menu.getByRole("menuitem", { name });
}

export async function goTo(page: Page, group: string, child: string): Promise<void> {
  await openApp(page);
  await openTab(page, group, child);
}

/** The sidebar's Studio Projects entry (D0230): its name is followed by an italic "beta". */
export function projectsNavButton(nav: Locator): Locator {
  return nav.locator(".nav-button", { hasText: /^Studio Projects/ });
}

/** The one Studio Projects entry (D-65, D0230): opens the project list, leaving a project that was still open. */
export async function goToProjects(page: Page): Promise<void> {
  await openApp(page);
  await projectsNavButton(await primaryNav(page)).click();
  await tabArrived(page);
  const back = page.locator(".project-shell__back");
  if (await back.isVisible()) await back.click();
  await expect(page.getByRole("heading", { name: "Studio Projects (beta)", exact: true }).last()).toBeVisible();
}

/** The New project dialog, from the start card's "Blank or template" (D0230). */
export async function openNewProjectDialog(page: Page): Promise<Locator> {
  await page.getByRole("main").getByRole("button", { name: "Blank or template", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "New project" });
  await expect(dialog).toBeVisible();
  return dialog;
}

export type ProjectTab = "Overview" | "Style" | "Cast" | "Shots" | "Pictures" | "Clips" | "Timeline" | "Export" | "Board" | "Editor";

/** Open a project from the list by its card, then one of its steps. */
export async function openProject(page: Page, name: string, tab?: ProjectTab): Promise<void> {
  await goToProjects(page);
  await page.getByRole("button", { name: `Open ${name}`, exact: true }).click();
  // The workspace header names the open project once (D0176); the project's own header no longer repeats it (D0178).
  await expect(page.locator(".workspace-header").getByRole("heading", { name, exact: true })).toBeVisible();
  await expect(page.locator(".project-shell")).toBeVisible();
  if (tab) await openProjectTab(page, tab);
}

/**
 * The step bar (the step flow, schema 4): each step's item starts with its name (then its short status line, such as
 * "3 of 8"); the Board and the Editor are views after the steps.
 */
export async function openProjectTab(page: Page, tab: ProjectTab): Promise<void> {
  const button = page.getByRole("tablist", { name: "Project" }).getByRole("tab", { name: new RegExp(`^${tab}\\b`) });
  await button.click();
  await expect(button).toHaveAttribute("aria-selected", "true");
}

const PNG_1X1 = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
  "base64",
);

function wav(seconds: number): Buffer {
  const rate = 16000;
  const n = rate * seconds;
  const data = Buffer.alloc(n * 2);
  for (let i = 0; i < n; i++) data.writeInt16LE(Math.round(3000 * ((i % 80) - 40) / 40), i * 2);
  const head = Buffer.alloc(44);
  head.write("RIFF", 0);
  head.writeUInt32LE(36 + data.length, 4);
  head.write("WAVEfmt ", 8);
  head.writeUInt32LE(16, 16);
  head.writeUInt16LE(1, 20);
  head.writeUInt16LE(1, 22);
  head.writeUInt32LE(rate, 24);
  head.writeUInt32LE(rate * 2, 28);
  head.writeUInt16LE(2, 32);
  head.writeUInt16LE(16, 34);
  head.write("data", 36);
  head.writeUInt32LE(data.length, 40);
  return Buffer.concat([head, data]);
}

/** Write a tiny still and a two-second tone into the run's HOME; returns their paths. */
export function writeFixtureMedia(): { still: string; tone: string } {
  mkdirSync(RUN_HOME, { recursive: true });
  const still = path.join(RUN_HOME, "e2e-still.png");
  const tone = path.join(RUN_HOME, "e2e-tone.wav");
  writeFileSync(still, PNG_1X1);
  writeFileSync(tone, wav(2));
  return { still, tone };
}

const headers = { Authorization: `Bearer ${TOKEN}`, "Content-Type": "application/json" };

interface ProjectPayload {
  project: { id: string; revision: number; shots: Array<{ id: string }> };
}

/**
 * Seed a Storyboard project through the backend's own API (no model needed): `shots` empty shots,
 * `takes` still takes on the first shot, optionally a still prompt on every shot (a shot with none is left out of
 * Make), and optionally a cloned-voice clip on the voice lane.
 */
export async function seedProject(
  request: APIRequestContext,
  opts: { name: string; shots?: number; takes?: number; clonedVoice?: boolean; prompt?: string },
): Promise<{ id: string; name: string }> {
  const media = writeFixtureMedia();
  const post = async (url: string, data: unknown): Promise<ProjectPayload> => {
    const response = await request.post(`${API_BASE}${url}`, { headers, data });
    expect(response.ok(), `${url} -> ${response.status()}`).toBeTruthy();
    return (await response.json()) as ProjectPayload;
  };
  let payload = await post("/api/storyboard/projects", { name: opts.name, defaults: {} });
  const id = payload.project.id;
  const op = async (name: string, args: Record<string, unknown>) => {
    payload = await post(`/api/storyboard/projects/${id}/ops`, { revision: payload.project.revision, op: name, args });
  };
  for (let i = 0; i < (opts.shots ?? 0); i++) await op("add_shot", opts.prompt ? { stillPrompt: opts.prompt } : {});
  const first = payload.project.shots[0]?.id;
  for (let i = 0; i < (opts.takes ?? 0); i++) await op("import_take", { shotId: first, still: media.still });
  if (opts.clonedVoice) await op("add_audio", { kind: "voice", path: media.tone, clonedVoice: true, label: "Narration" });
  return { id, name: opts.name };
}

/** Answer the app's own confirm dialog (it replaced window.confirm): returns the message it showed. The confirm
 * button's label depends on the ask (Delete, Remove, Stop...), so it is the footer's last button. */
export async function answerAppConfirm(page: Page, accept: boolean): Promise<string> {
  const dialog = page.getByRole("alertdialog");
  await expect(dialog).toBeVisible();
  const message = (await dialog.locator(".app-confirm__message").innerText()).trim();
  const footer = dialog.locator(".modal-footer button");
  await (accept ? footer.last() : footer.first()).click();
  await expect(dialog).toHaveCount(0);
  return message;
}
