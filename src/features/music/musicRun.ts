/**
 * The track and sound runs this window started (IMG-02, SND-11). Every run has an id of the page's own, sent with the
 * request and with Cancel, so Cancel stops that run and no other. It is kept until the run ends: a page that is loaded
 * again in the middle of a run still knows its own. Like the form it is kept for this window alone: with one list for
 * all of them a window would take over, and cancel, another one's track.
 */
import type { MusicProgressSnapshot } from "../../types";

/** The Studio's two modes: they share one worker queue and one progress answer. */
export type MusicRunMode = "music" | "sounds";

export interface MusicRun {
  id: string;
  mode: MusicRunMode;
  /** When it was asked for, ms. */
  at: number;
}

const KEY = "chaosengine.musicRun.v1";
/** Of runs whose end this window never saw (the backend went away) no more than this many stay. */
const KEPT = 5;

export function keptRuns(mode?: MusicRunMode): MusicRun[] {
  try {
    const kept: unknown = JSON.parse(window.sessionStorage.getItem(KEY) ?? "[]");
    return Array.isArray(kept) ? (kept as MusicRun[]).filter((run) => typeof run?.id === "string" && (!mode || run.mode === mode)) : [];
  } catch {
    return [];
  }
}

function keep(runs: MusicRun[]): void {
  try {
    if (runs.length > 0) window.sessionStorage.setItem(KEY, JSON.stringify(runs.slice(-KEPT)));
    else window.sessionStorage.removeItem(KEY);
  } catch {
    // Without storage only a reload in the middle of a run forgets it.
  }
}

/** A new run, kept from now on. Not ``crypto.randomUUID``, which a page opened over plain http lacks. */
export function beginRun(mode: MusicRunMode, at: number): MusicRun {
  const id = Array.from(crypto.getRandomValues(new Uint32Array(4)), (part) => part.toString(16).padStart(8, "0")).join("");
  const run = { id, mode, at };
  keep([...keptRuns(), run]);
  return run;
}

/** These runs are over; the others, started since or in the other mode, stay. */
export function endRuns(ids: string[]): void {
  keep(keptRuns().filter((run) => !ids.includes(run.id)));
}

/**
 * What the run with this id may show of the backend's progress, which is that of whatever music job is at work: its own
 * steps once it is that job, before that only that it waits. A backend that names no run leaves nothing to tell apart.
 */
export function ownRunView(snapshot: MusicProgressSnapshot | null, runId: string | null): MusicProgressSnapshot | null {
  if (!snapshot || !runId || snapshot.runId === undefined) return snapshot;
  if (snapshot.runId === runId) return { ...snapshot, queue: undefined };
  return snapshot.queue?.waiting ? { ...snapshot, active: false } : null;
}
