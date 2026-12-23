/**
 * Pure helpers for the Storyboard Projects and Board screens: shot card state and class names, the
 * takes strip keyboard model, batch progress, reorder, which shots a batch should make, and project
 * summaries. No React here so the rules are unit-tested directly.
 *
 * Which pass button is primary in the run bar (`primaryPass`, FU-188 item 3), one primary at a time:
 * - nothing is missing: no primary (only the deliberate "Make all unlocked" remains);
 * - a fresh planned film (shots, and no shot has a take yet) whose still model is slow, at least
 *   `SLOW_STILL_SECONDS` per still by the estimate for Make missing: "Make drafts" is primary, "Make N missing"
 *   steps back, so the first look at the film costs minutes, not hours;
 * - otherwise (a fast still model, an unknown time, or a film that already has takes): "Make N missing".
 */
import { StoryboardRevisionConflict, type StoryboardEstimate, type StoryboardStillModel } from "../../api/storyboard";
import type {
  StoryboardBatchRecord,
  StoryboardProject,
  StoryboardShot,
  StoryboardShotStatus,
  StoryboardTake,
  StoryboardTimeline,
} from "../../types";
import { CAST_OUT } from "../../types/storyboard";
import { castOutOf } from "./castLock";
import { roundSeconds, shotSeconds } from "./planLogic";
import { noModelText, waitingBothText, waitingText } from "./WaitingModelHelp";

// The open project now lives in the Projects route (D-65); these stay importable from here for one release.
export { readOpenProjectId, writeOpenProjectId } from "./projectRoute";

// ---- failed requests ----
export type FailureOutcome =
  | { kind: "conflict"; project: StoryboardProject }
  | { kind: "error"; message: string };

/**
 * What the screen does with a failed change: a stale revision adopts the project the server sent and
 * shows the short "Changed elsewhere" notice; anything else is an error message in the server's words.
 */
export function classifyFailure(err: unknown): FailureOutcome {
  if (err instanceof StoryboardRevisionConflict) return { kind: "conflict", project: err.project };
  return { kind: "error", message: err instanceof Error ? err.message : String(err) };
}

// ---- shot card state ----
export type ShotLiveState = "queued" | "running";

/** A run that makes more pictures or more clips of shots: its takes never replace the ones the film uses. */
export function isVariationBatch(batch: Pick<StoryboardBatchRecord, "what"> | null | undefined): boolean {
  return batch?.what === "more-stills" || batch?.what === "more-clips";
}

/**
 * Live batch state per shot id: the furthest-along unfinished result wins ("running" over "queued"). A variations
 * run leaves the shots' own status alone (their take in use does not change): its progress is `liveVariations`.
 */
export function liveShotStates(batch: StoryboardBatchRecord | null): Map<string, ShotLiveState> {
  const live = new Map<string, ShotLiveState>();
  if (!batch || (batch.state !== "queued" && batch.state !== "running") || isVariationBatch(batch)) return live;
  for (const result of batch.results) {
    if (result.state === "running") live.set(result.shotId, "running");
    else if (result.state === "queued" && live.get(result.shotId) !== "running") live.set(result.shotId, "queued");
  }
  return live;
}

/**
 * What the card shows: the batch's live state wins over the stored status. A shot with no prompt and no clip
 * (a picture imported into an empty shot) is not done: its clip cannot be made until the prompt is written.
 */
export function effectiveShotStatus(shot: StoryboardShot, live: ShotLiveState | undefined): StoryboardShotStatus {
  if (live) return live;
  if (shot.status === "done" && !activeTakeOf(shot)?.clip && hasNoPrompt(shot)) return "idle";
  return shot.status;
}

/** `shot-card shot-card--<status>` plus `shot-card--locked` for a locked shot. */
export function shotCardClassName(status: StoryboardShotStatus, locked: boolean): string {
  return `shot-card shot-card--${status}${locked ? " shot-card--locked" : ""}`;
}

/** Zero-based position of the shot a stale shot continues from, or null. */
export function staleAfterShot(shots: StoryboardShot[], index: number): number | null {
  const shot = shots[index];
  if (!shot || shot.status !== "stale") return null;
  if (shot.startFrom === "previous-shot" && index > 0) return index - 1;
  return null;
}

export function activeTakeOf(shot: StoryboardShot) {
  return shot.takes.find((take) => take.id === shot.activeTake) ?? null;
}

/** Why a project card has no thumbnails: no shots at all, shots nobody has made a picture for, or neither. */
export function emptyThumbState(project: Pick<StoryboardProject, "shots">): "noShots" | "noTakes" | "noPreview" {
  if (project.shots.length === 0) return "noShots";
  return project.shots.some((shot) => shot.takes.length > 0) ? "noPreview" : "noTakes";
}

/** The file to show as the card thumbnail: the still when there is one, else the clip. */
export function thumbnailOf(shot: StoryboardShot): { kind: "still" | "clip"; path: string } | null {
  const take = activeTakeOf(shot);
  if (!take) return null;
  if (take.still) return { kind: "still", path: take.still };
  if (take.clip) return { kind: "clip", path: take.clip };
  return null;
}

// ---- takes strip keyboard model (roving tabindex) ----
export type TakesKey = "ArrowLeft" | "ArrowRight" | "ArrowUp" | "ArrowDown" | "Home" | "End";

/** The index to focus after a key, or null when the key is not handled. */
export function nextTakeIndex(current: number, count: number, key: string): number | null {
  if (count <= 0) return null;
  switch (key) {
    case "ArrowRight":
    case "ArrowDown":
      return Math.min(count - 1, current + 1);
    case "ArrowLeft":
    case "ArrowUp":
      return Math.max(0, current - 1);
    case "Home":
      return 0;
    case "End":
      return count - 1;
    default:
      return null;
  }
}

/** Which take is tabbable: the focused one, else the active one, else the first. */
export function rovingTakeIndex(takeIds: string[], activeId: string | null, focused: number | null): number {
  if (focused != null && focused >= 0 && focused < takeIds.length) return focused;
  const active = activeId ? takeIds.indexOf(activeId) : -1;
  return active >= 0 ? active : 0;
}

// ---- batches ----
export interface BatchProgress {
  kind: "stills" | "clips";
  done: number;
  total: number;
  /** One-based number of the shot being made, of `shotCount`. */
  shotNumber: number;
  shotCount: number;
  /** True when clips follow the stills. */
  thenClips: boolean;
  /** A variations run: its steps are pictures or clips of the same shots, counted per shot ("Picture 2 of 4"). */
  variation?: boolean;
  /** A variations run: the variation of the current shot being made (or next), and how many that shot gets. */
  variationNumber?: number;
  variationTotal?: number;
}

const FINISHED = new Set(["done", "failed", "skipped", "cancelled"]);

export function isBatchRunning(batch: StoryboardBatchRecord | null | undefined): boolean {
  return !!batch && (batch.state === "queued" || batch.state === "running");
}

/** A batch stopped between steps (Pause, or the app closed while it ran) that can carry on (S-M1). */
export function isBatchPaused(batch: StoryboardBatchRecord | null | undefined): boolean {
  return !!batch && batch.state === "paused";
}

/**
 * The run the page follows among a project's runs. Several can be live: a second request waits as `queued` until the
 * first ends. The one making steps wins (the one shown keeps its place while it runs), then the next in turn, then a
 * paused run that can carry on; otherwise the one shown stays, read fresh from the list.
 */
export function followedBatch(
  batches: readonly StoryboardBatchRecord[],
  current: StoryboardBatchRecord | null,
  shots?: readonly Pick<StoryboardShot, "id" | "takes" | "startFrom" | "status">[],
): StoryboardBatchRecord | null {
  const same = current ? batches.find((b) => b.id === current.id) : undefined;
  if (same?.state === "running") return same;
  // Not in the list yet (a read that left before the start): keep following it.
  if (current && !same && isBatchRunning(current)) return current;
  const running = batches.filter((b) => b.state === "running");
  if (running.length > 0) return running.find((b) => b.results.some((r) => r.state === "running")) ?? running[0];
  const waiting = batches.find((b) => b.state === "queued");
  if (waiting) return waiting;
  const latest = batches[batches.length - 1] ?? null;
  const gone = (b: StoryboardBatchRecord | null | undefined) =>
    !!b && !!shots && isBatchPaused(b) && variationSourcesGone(b, shots) && !runLostFiles(b, shots);
  if (isBatchPaused(latest) && !gone(latest)) return latest;
  const kept = same ?? current;
  return gone(kept) ? null : kept;
}

/**
 * A paused variations run with nothing left to make: every waiting step's shot is gone, the picture it starts from
 * (`fromTake`) was discarded (B1505), or the shot no longer makes a picture of its own for More pictures or is now
 * an upload (B1506), or has lost its files (status `missing`, as the backend's `superseded` reads it, B1512). Resume
 * would cancel or skip those steps, so it is not offered as resumable.
 */
export function variationSourcesGone(
  batch: StoryboardBatchRecord,
  shots: readonly Pick<StoryboardShot, "id" | "takes" | "startFrom" | "status">[],
): boolean {
  if (!isVariationBatch(batch)) return false;
  return batch.results
    .filter((r) => r.state === "queued")
    .every((r) => {
      const shot = shots.find((s) => s.id === r.shotId);
      if (!shot || shot.startFrom === "upload" || shot.status === "missing") return true;
      if (batch.what === "more-stills" && shot.startFrom !== "generate") return true;
      if (!r.fromTake) return false;
      const source = shot.takes.find((t) => t.id === r.fromTake);
      return !source?.still;
    });
}

/**
 * A paused run that cannot carry on because the files of its shots are lost (ST-7): every shot it still has to make is
 * gone or lost its files, as the backend's `superseded` reads it, and at least one lost them. Its bar says so and
 * offers to clear it; once the files are back it can be resumed again.
 */
export function runLostFiles(
  batch: StoryboardBatchRecord | null | undefined,
  shots: readonly Pick<StoryboardShot, "id" | "takes" | "startFrom" | "status">[],
): boolean {
  if (!batch || !isBatchPaused(batch)) return false;
  const left = batch.results.filter((r) => r.state === "queued").map((r) => shots.find((s) => s.id === r.shotId));
  return left.some((s) => s?.status === "missing")
    && (variationSourcesGone(batch, shots) || left.every((s) => !s || s.startFrom === "upload" || s.status === "missing"));
}

/** Live runs of the project other than the one followed: they wait their turn ("1 more run waiting"). */
export function waitingBatchCount(batches: readonly StoryboardBatchRecord[] | null | undefined, followedId: string | null | undefined): number {
  return (batches ?? []).filter((b) => isBatchRunning(b) && b.id !== followedId).length;
}

/** The runs waiting behind the followed one, less those already asked to cancel (`dropped`). */
export function waitingRuns(
  batches: readonly StoryboardBatchRecord[] | null | undefined,
  followedId: string | null | undefined,
  dropped: ReadonlySet<string> = new Set(),
): StoryboardBatchRecord[] {
  return (batches ?? []).filter((b) => isBatchRunning(b) && b.id !== followedId && !dropped.has(b.id));
}

/** Progress of a batch for the sticky bar: stills first, then clips. Null for an empty batch. */
export function batchProgress(batch: StoryboardBatchRecord): BatchProgress | null {
  const stills = batch.results.filter((r) => r.kind === "still");
  const clips = batch.results.filter((r) => r.kind === "clip");
  if (stills.length === 0 && clips.length === 0) return null;
  const stillsOpen = stills.some((r) => !FINISHED.has(r.state));
  const kind: "stills" | "clips" = stills.length > 0 && (stillsOpen || clips.length === 0) ? "stills" : "clips";
  const group = kind === "stills" ? stills : clips;
  const done = group.filter((r) => FINISHED.has(r.state)).length;
  const shotCount = new Set(batch.results.map((r) => r.shotId)).size;
  const ids: string[] = [];
  for (const r of batch.results) if (!ids.includes(r.shotId)) ids.push(r.shotId);
  const current = group.find((r) => !FINISHED.has(r.state));
  const shotNumber = Math.min(shotCount, current ? ids.indexOf(current.shotId) + 1 : ids.indexOf(group[group.length - 1].shotId) + 1);
  const progress: BatchProgress = { kind, done, total: group.length, shotNumber, shotCount, thenClips: stills.length > 0 && clips.length > 0 };
  if (!isVariationBatch(batch)) return progress;
  const step = current ?? group[group.length - 1];
  const mine = group.filter((r) => r.shotId === step.shotId);
  const variationTotal = Math.max(mine.length, ...mine.map((r) => r.variation ?? 0));
  const variationNumber = step.variation ?? Math.max(1, mine.indexOf(step) + 1);
  return { ...progress, variation: true, variationNumber, variationTotal };
}

/** The active take has a still and no clip yet. Mirrors `still_only` in batch.py. */
export function isStillOnly(shot: StoryboardShot): boolean {
  const take = activeTakeOf(shot);
  return Boolean(take && take.still && !take.clip);
}

/** A shot a batch would work on if the user did not name it. Mirrors `needs_work` in batch.py. */
export function shotNeedsWork(shot: StoryboardShot): boolean {
  if (shot.startFrom === "upload" || shot.status === "missing") return false;
  return isStillOnly(shot) || shot.redo || activeTakeOf(shot) === null || ["idle", "stale", "failed"].includes(shot.status);
}

/**
 * The shot has nothing to make what it still needs from: no words at all, or a new still to make and no still
 * prompt or title. Mirrors the "has no still prompt" / "has no motion prompt" checks in generators.py.
 */
export function hasNoPrompt(shot: StoryboardShot): boolean {
  const still = Boolean(shot.stillPrompt.trim() || shot.title.trim());
  if (!still && !shot.motionPrompt.trim()) return true;
  return shot.startFrom === "generate" && !activeTakeOf(shot)?.still && !still;
}

function needsTake(s: StoryboardShot): boolean {
  return !s.locked && s.startFrom !== "upload" && s.status !== "missing" && (activeTakeOf(s) === null || isStillOnly(s));
}

/**
 * "Make missing": unlocked shots a batch can make that have no take, or a still with no clip (the batch then
 * makes only the clip, from that still). A shot with no prompt is left out: its batch could only fail.
 */
export function missingShotIds(shots: StoryboardShot[]): string[] {
  return shots.filter((s) => needsTake(s) && !hasNoPrompt(s)).map((s) => s.id);
}

/** Shots Make missing leaves out because they have no prompt yet: the run bar names them. */
export function unwrittenShotIds(shots: StoryboardShot[]): string[] {
  return shots.filter((s) => needsTake(s) && hasNoPrompt(s)).map((s) => s.id);
}

/** "Make all unlocked": every unlocked shot a batch can work on (one with no prompt could only fail). */
export function unlockedShotIds(shots: StoryboardShot[]): string[] {
  return shots.filter((s) => !s.locked && s.startFrom !== "upload" && s.status !== "missing" && !hasNoPrompt(s)).map((s) => s.id);
}

// ---- draft and final passes (S6) ----
/** A take made by Make drafts. A take with no pass (an older project) is final. */
export function isDraftTake(take: StoryboardTake | null | undefined): boolean {
  return take?.renderPass === "draft";
}

/** Shots whose active take is a draft: Export warns before such a film goes out. */
export function draftShotIds(shots: StoryboardShot[]): string[] {
  return shots.filter((s) => isDraftTake(activeTakeOf(s))).map((s) => s.id);
}

/** Shots chosen for the final pass. */
export function keptShotIds(shots: StoryboardShot[]): string[] {
  return shots.filter((s) => s.kept).map((s) => s.id);
}

/** What "Final pass on chosen shots" would redo. Mirrors `needs_final` in batch.py (locked shots left out). */
export function finalPassShotIds(shots: StoryboardShot[]): string[] {
  return shots
    .filter((s) => {
      if (!s.kept || s.locked || s.startFrom === "upload" || s.status === "missing") return false;
      const take = activeTakeOf(s);
      const finished = take != null && !isDraftTake(take) && Boolean(take.clip);
      return !finished || s.redo || s.status === "stale" || s.status === "failed";
    })
    .map((s) => s.id);
}

/** A still model at or above this many seconds per still is slow: a fresh film starts with drafts. */
export const SLOW_STILL_SECONDS = 60;

export type PrimaryPass = "make" | "drafts" | null;

/** Seconds per still the Make missing estimate gives, or null when it does not know. */
export function secondsPerStill(estimate: { stills: number; stillSeconds?: number | null } | null | undefined): number | null {
  if (!estimate || estimate.stills <= 0 || estimate.stillSeconds == null) return null;
  return estimate.stillSeconds / estimate.stills;
}

/** The estimate's ``missing`` sentences. One about a model that is on the disk (``waiting``) or a kind with no model at all
 * (``noModel``) is said in the app's language, and once for pictures and clips that wait for the same program. */
export function missingLines(estimate: Pick<Partial<StoryboardEstimate>, "missing" | "noModel" | "waiting"> | null | undefined): string[] {
  const { image, video } = estimate?.waiting ?? {};
  const lines = (estimate?.missing ?? [])
    .map((line, i) => {
      const kind = estimate?.noModel?.[i];
      return kind && !estimate?.waiting?.[kind] ? noModelText(kind) : line;
    })
    .filter((line) => line.trim().length > 0);
  const models = lines.map((line) => [image, video].find((entry) => entry && line.includes(entry.name)));
  const both = image && video && models.includes(image) && models.includes(video) ? waitingBothText(image, video) : null;
  return [...new Set(lines.map((line, i) => (models[i] ? both ?? waitingText(models[i]) : line)))];
}

/**
 * FU-474: why Make cannot run, or null. The estimate's ``missing`` holds one plain sentence per model kind the
 * work needs and that is not installed ("No image model is installed. Install one under Images > Models ...");
 * while it has any, Make, Make all and Make drafts stay off with that sentence as the reason.
 */
export function modelsMissingReason(estimate: Parameters<typeof missingLines>[0]): string | null {
  const lines = missingLines(estimate);
  return lines.length > 0 ? lines.join(" ") : null;
}

/** The one primary pass button (see the rule in the file header). */
export function primaryPass(
  shots: readonly StoryboardShot[],
  missing: number,
  estimate: { stills: number; stillSeconds?: number | null } | null | undefined,
): PrimaryPass {
  if (missing <= 0) return null;
  const fresh = shots.length > 0 && shots.every((shot) => shot.takes.length === 0);
  const perStill = secondsPerStill(estimate);
  return fresh && perStill != null && perStill >= SLOW_STILL_SECONDS ? "drafts" : "make";
}

export interface StillModelPick {
  id: string | null;
  name: string | null;
  /** Catalogue seconds for one still at the project size; null when unknown. */
  seconds: number | null;
  automatic: boolean;
}

/** The still model a project setting resolves to: the saved one, else what Automatic picks (`autoId`). */
export function stillModelPick(
  models: StoryboardStillModel[],
  saved: string | null | undefined,
  autoId: string | null,
): StillModelPick {
  const id = saved || autoId;
  const row = id ? models.find((m) => m.id === id) : undefined;
  return { id: id ?? null, name: row?.name ?? id ?? null, seconds: row?.secondsPerStill ?? null, automatic: !saved };
}

// ---- reorder ----
/** Move the item at `from` to position `to` (both clamped); returns a new array. */
export function moveItem<T>(items: T[], from: number, to: number): T[] {
  if (from < 0 || from >= items.length) return items;
  const target = Math.max(0, Math.min(items.length - 1, to));
  if (target === from) return items;
  const next = items.slice();
  const [item] = next.splice(from, 1);
  next.splice(target, 0, item);
  return next;
}

/** New shot id order after moving `shotId` one step; null when it cannot move that way. */
export function reorderByStep(ids: string[], shotId: string, step: -1 | 1): string[] | null {
  const from = ids.indexOf(shotId);
  const to = from + step;
  if (from < 0 || to < 0 || to >= ids.length) return null;
  return moveItem(ids, from, to);
}

/** New order after dropping the dragged shot on the shot at `overId`; null when nothing changes. */
export function reorderByDrop(ids: string[], dragId: string, overId: string): string[] | null {
  const from = ids.indexOf(dragId);
  const to = ids.indexOf(overId);
  if (from < 0 || to < 0 || from === to) return null;
  return moveItem(ids, from, to);
}

// ---- transitions ----
export const DEFAULT_CROSSFADE_SECONDS = 0.5;

/** The transition after the user changes its type or its seconds. A cut has no length; a crossfade has 0.1 to 5 s. */
export function transitionWith(
  current: { type: "cut" | "crossfade"; seconds: number },
  patch: { type?: "cut" | "crossfade"; seconds?: number },
): { type: "cut" | "crossfade"; seconds: number } {
  const type = patch.type ?? current.type;
  if (type === "cut") return { type: "cut", seconds: 0 };
  const raw = patch.seconds ?? (current.seconds > 0 ? current.seconds : DEFAULT_CROSSFADE_SECONDS);
  const clamped = Math.min(5, Math.max(0.1, Number.isFinite(raw) ? raw : DEFAULT_CROSSFADE_SECONDS));
  return { type: "crossfade", seconds: Math.round(clamped * 10) / 10 };
}

// ---- shot editor draft ----
export interface ShotDraft {
  stillPrompt: string;
  motionPrompt: string;
  startFrom: StoryboardShot["startFrom"];
  /** Numbers are kept as typed so a half-typed value is not rewritten under the cursor. */
  seconds: string;
  seed: string;
  trimIn: string;
  trimOut: string;
  speed: string;
  nativeSoundDb: string;
  referenceImages: string[];
  /** In-every-shot characters this shot leaves out. */
  leftOut: string[];
}

export function draftFromShot(shot: StoryboardShot): ShotDraft {
  return {
    stillPrompt: shot.stillPrompt,
    motionPrompt: shot.motionPrompt,
    startFrom: shot.startFrom,
    seconds: shotSeconds(shot.seconds),
    seed: shot.seed == null ? "" : String(shot.seed),
    trimIn: String(shot.trimIn),
    trimOut: shot.trimOut == null ? "" : String(shot.trimOut),
    speed: String(shot.speed),
    nativeSoundDb: String(shot.nativeSoundDb),
    referenceImages: shot.referenceImages,
    leftOut: castOutOf(shot),
  };
}

function numberOr(text: string, fallback: number): number {
  const value = Number(text);
  return text.trim() !== "" && Number.isFinite(value) ? value : fallback;
}

/** Only the fields the user changed, ready for `edit_shot`. Empty seed or trim-out means "none". */
export function shotPatchFromDraft(shot: StoryboardShot, draft: ShotDraft): Record<string, unknown> {
  const patch: Record<string, unknown> = {};
  if (draft.stillPrompt !== shot.stillPrompt) patch.stillPrompt = draft.stillPrompt;
  if (draft.motionPrompt !== shot.motionPrompt) patch.motionPrompt = draft.motionPrompt;
  if (draft.startFrom !== shot.startFrom) patch.startFrom = draft.startFrom;
  const seconds = numberOr(draft.seconds, shot.seconds);
  // The draft shows one decimal, so an untouched length (3.431) is not a change.
  if (seconds !== roundSeconds(shot.seconds)) patch.seconds = seconds;
  const seed = draft.seed.trim() === "" ? null : Math.trunc(numberOr(draft.seed, shot.seed ?? 0));
  if (seed !== shot.seed) patch.seed = seed;
  const trimIn = numberOr(draft.trimIn, shot.trimIn);
  if (trimIn !== shot.trimIn) patch.trimIn = trimIn;
  const trimOut = draft.trimOut.trim() === "" ? null : numberOr(draft.trimOut, shot.trimOut ?? 0);
  if (trimOut !== shot.trimOut) patch.trimOut = trimOut;
  const speed = numberOr(draft.speed, shot.speed);
  if (speed !== shot.speed) patch.speed = speed;
  const sound = numberOr(draft.nativeSoundDb, shot.nativeSoundDb);
  if (sound !== shot.nativeSoundDb) patch.nativeSoundDb = sound;
  const sameRefs =
    draft.referenceImages.length === shot.referenceImages.length &&
    draft.referenceImages.every((id, i) => id === shot.referenceImages[i]);
  if (!sameRefs) patch.referenceImages = draft.referenceImages;
  const leftOut = castOutOf(shot);
  const sameLeftOut = draft.leftOut.length === leftOut.length && draft.leftOut.every((id) => leftOut.includes(id));
  if (!sameLeftOut) patch[CAST_OUT] = draft.leftOut;
  return patch;
}

/** Toggle one reference, keeping the model's limit of 8. */
export function toggleReference(ids: string[], refId: string): string[] {
  if (ids.includes(refId)) return ids.filter((id) => id !== refId);
  return ids.length >= 8 ? ids : [...ids, refId];
}

const IMAGE_EXT = /\.(png|jpe?g|webp)$/i;
const VIDEO_EXT = /\.(mp4|mov|m4v|webm)$/i;

/** Which `import_take` argument a file path belongs to, from its extension. */
export function importKindOf(path: string): "still" | "clip" | null {
  if (IMAGE_EXT.test(path)) return "still";
  if (VIDEO_EXT.test(path)) return "clip";
  return null;
}

// ---- summaries ----
export function staleCount(project: StoryboardProject): number {
  return project.shots.filter((s) => s.status === "stale").length;
}

export function filmSeconds(timeline: StoryboardTimeline | null | undefined): number {
  return timeline ? Math.round(timeline.total * 10) / 10 : 0;
}

/** The newest sign of activity in a project (epoch seconds): its creation, a take or a finished batch. */
export function projectRecency(project: StoryboardProject): number {
  let latest = project.createdAt;
  for (const shot of project.shots) for (const take of shot.takes) latest = Math.max(latest, take.createdAt);
  for (const batch of project.batches) latest = Math.max(latest, batch.finishedAt ?? batch.createdAt);
  return latest;
}

export function sortByRecent<T extends { recency: number }>(items: T[]): T[] {
  return items.slice().sort((a, b) => b.recency - a.recency);
}

/** A short relative time ("2 hours ago") in the given locale. */
export function relativeTime(epochSeconds: number, nowMs: number, locale?: string): string {
  const diff = Math.round(epochSeconds - nowMs / 1000);
  const fmt = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
  const abs = Math.abs(diff);
  if (abs < 60) return fmt.format(0, "second");
  if (abs < 3600) return fmt.format(Math.round(diff / 60), "minute");
  if (abs < 86400) return fmt.format(Math.round(diff / 3600), "hour");
  return fmt.format(Math.round(diff / 86400), "day");
}

// ---- keys and focus in the Board's drawers and cards ----

/** Plain keys only: a shortcut with Cmd, Ctrl or Alt held belongs to the app or the browser (Cmd+R reloads). */
export function isBareKey(event: { metaKey: boolean; ctrlKey: boolean; altKey: boolean }): boolean {
  return !event.metaKey && !event.ctrlKey && !event.altKey;
}

export type DrawerEscape = "close" | "ask" | "none";

/**
 * What Escape does in the shot editor: nothing inside an input-method composition (it cancels the
 * composition) or while the discard question is open, otherwise it closes, asking first when there are
 * unsaved edits.
 */
export function drawerEscapeAction(input: {
  key: string;
  isComposing: boolean;
  dirty: boolean;
  confirming: boolean;
}): DrawerEscape {
  if (input.key !== "Escape" || input.isComposing || input.confirming) return "none";
  return input.dirty ? "ask" : "close";
}

/**
 * Where Tab goes in a focus trap of `count` stops when focus is on stop `active` (-1 = the container
 * itself): the stop to move to when Tab would leave the trap, or null to let the browser move on.
 */
export function trapTabTarget(count: number, active: number, shift: boolean): number | null {
  if (count <= 0) return null;
  if (active < 0) return shift ? count - 1 : 0;
  if (shift && active === 0) return count - 1;
  if (!shift && active === count - 1) return 0;
  return null;
}

/** `fn` over `items` with at most `limit` running at once; results keep the order of `items`. */
export async function mapWithLimit<T, R>(items: readonly T[], limit: number, fn: (item: T, index: number) => Promise<R>): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let next = 0;
  const worker = async () => {
    for (;;) {
      const index = next;
      next += 1;
      if (index >= items.length) return;
      results[index] = await fn(items[index], index);
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, worker));
  return results;
}

/** Shots a change of size, shape or frame rate puts out of date: made by the app (not imported) and current now. */
export function shotsFormatOutdates(project: Pick<StoryboardProject, "shots">): number {
  return project.shots.filter((shot) => {
    const take = activeTakeOf(shot);
    return Boolean(take?.basis) && shot.status !== "stale";
  }).length;
}
