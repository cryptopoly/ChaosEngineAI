import { isRequestTimeout } from "./api/requestErrors";
import { check, type Update } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { message } from "@tauri-apps/plugin-dialog";
import i18next from "i18next";
import { confirmRestart } from "./features/server/restartConfirm";
import { errorText } from "./utils/errorText";

/**
 * Updates from the GitHub releases endpoint in tauri.conf.json. The person says yes twice: to the download, which runs
 * while they go on working, and to the restart that installs it. `UpdateNotice` shows each step and has the buttons.
 */
export type UpdateState =
  | { step: "offered"; version: string; current: string; notes: string[] }
  | { step: "downloading"; version: string; percent: number | null }
  /** Downloaded. `later`: the person chose so, and only Settings still offers it. */
  | { step: "ready"; version: string; later: boolean }
  | { step: "installing"; version: string }
  /** Seen only when the app does not restart by itself. */
  | { step: "installed"; version: string }
  | { step: "failed"; at: "check" | "download" | "install"; version: string; current: string; offline: boolean; raw: string };

const CHECK_MS = 30_000;
/** A download that brings nothing for this long counts as failed: the updater itself waits for ever. */
const SILENT_MS = 90_000;
const SKIPPED = "updater.skippedVersion";

let state: UpdateState | null = null;
const followers = new Set<() => void>();
/** The version that was offered last, and the one that is downloaded: kept for this session only. */
let offered: Update | null = null;
let downloaded: Update | null = null;
let checking: Promise<Update | null> | null = null;

function tell(next: UpdateState | null): void {
  state = next;
  followers.forEach((follow) => follow());
}

export const updateState = {
  get: (): UpdateState | null => state,
  subscribe: (follow: () => void) => {
    followers.add(follow);
    return () => void followers.delete(follow);
  },
};

function fail(at: "check" | "download" | "install", error: unknown, update: Update | null): void {
  const raw = errorText(error);
  const offline = at !== "install" && (isRequestTimeout(error) || /error sending request|timed out|connection/i.test(raw) || navigator.onLine === false);
  tell({ step: "failed", at, version: update?.version ?? "", current: update?.currentVersion ?? "", offline, raw });
}

/** A download, or a version that only waits for the restart, is not started over. The start never replaces a notice. */
function checkHasNoSay(silent: boolean): boolean {
  return state !== null && (silent || state.step !== "offered" && state.step !== "failed");
}

/** `silent`: the check at the start. It says nothing when there is no news, no connection or a version that was skipped. */
export async function checkForUpdates({ silent = false }: { silent?: boolean } = {}): Promise<void> {
  if (checkHasNoSay(silent)) return;
  let update: Update | null;
  try {
    checking ??= check({ timeout: CHECK_MS }).finally(() => { checking = null; });
    update = await checking;
  } catch (error) {
    // eslint-disable-next-line no-console
    if (silent) console.warn("[updater] silent check failed", error);
    else if (!checkHasNoSay(silent)) fail("check", error, null);
    return;
  }
  if (checkHasNoSay(silent)) return; // the person went on while it ran
  if (!update) {
    if (silent) return;
    if (state) tell(null); // what was offered is gone
    await message(
      i18next.t("common:updater.noUpdatesMessage", { defaultValue: "You're on the latest version of ChaosEngineAI." }),
      { title: i18next.t("common:updater.noUpdatesTitle", { defaultValue: "No updates" }), kind: "info" },
    );
    return;
  }
  if (silent && skippedVersion() === update.version) return;
  offered = update;
  tell({ step: "offered", version: update.version, current: update.currentVersion, notes: firstLines(update.body) });
}

function skippedVersion(): string | null {
  try {
    return window.localStorage.getItem(SKIPPED);
  } catch {
    return null;
  }
}

/** The start does not offer this version again; Check for updates does. */
export function skipUpdate(): void {
  if (state?.step !== "offered") return;
  try {
    window.localStorage.setItem(SKIPPED, state.version);
  } catch {
    // No storage: the next start asks again.
  }
  tell(null);
}

/** Later, or Dismiss after a failure. What is downloaded stays; an offer comes again at the next start. */
export function dismissUpdate(): void {
  tell(downloaded ? { step: "ready", version: downloaded.version, later: true } : null);
}

export async function downloadUpdate(): Promise<void> {
  const update = offered;
  if (!update || state?.step === "downloading") return;
  const { version } = update;
  tell({ step: "downloading", version, percent: null });
  try {
    await download(update, (percent) => tell({ step: "downloading", version, percent }));
  } catch (error) {
    fail("download", error, update);
    return;
  }
  downloaded = update;
  tell({ step: "ready", version, later: false });
}

function download(update: Update, show: (percent: number) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    let over = false;
    let total = 0;
    let done = 0;
    let shown = 0;
    let silence: ReturnType<typeof setTimeout>;
    const end = (settle: () => void) => {
      over = true;
      clearTimeout(silence);
      settle();
    };
    const heard = () => {
      clearTimeout(silence);
      silence = setTimeout(() => end(() => reject(Object.assign(new Error(i18next.t("common:updater.silent", { defaultValue: "The connection brought nothing for {seconds} s", seconds: String(SILENT_MS / 1000) })), { name: "RequestTimeoutError" }))), SILENT_MS);
    };
    heard();
    update.download((event) => {
      if (over) return;
      heard();
      if (event.event === "Started") total = event.data.contentLength ?? 0;
      if (event.event !== "Progress" || !total) return;
      done += event.data.chunkLength;
      const percent = Math.min(100, Math.floor((done / total) * 100));
      if (percent === shown) return; // there are thousands of chunks
      shown = percent;
      show(percent);
    }).then(() => end(resolve), (error) => end(() => reject(error)));
  });
}

/** Installs what is downloaded and restarts the app, after the question when that would end work. */
export async function installUpdate(): Promise<void> {
  const update = downloaded;
  if (!update || !(await confirmRestart(update.version))) return;
  const { version } = update;
  tell({ step: "installing", version });
  try {
    await update.install(); // on Windows the app ends here and the installer starts it again
  } catch (error) {
    fail("install", error, update);
    return;
  }
  downloaded = null;
  tell({ step: "installed", version });
  await relaunch();
}

const NOTE_LINES = 5;
const NOTE_LENGTH = 160;

/** The first lines of a release's notes as plain text: without Markdown's marks, headings and empty lines left in. */
export function firstLines(notes: string | undefined): string[] {
  return (notes ?? "")
    .split(/\r?\n/)
    .map((line) => line
      .replace(/^\s*(#+|[-*+>]|\d+\.)\s+/, "")
      .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
      .replace(/\*\*|__|`/g, "")
      .trim())
    .filter(Boolean)
    .slice(0, NOTE_LINES)
    .map((line) => (line.length > NOTE_LENGTH ? `${line.slice(0, NOTE_LENGTH).trimEnd()}…` : line));
}
