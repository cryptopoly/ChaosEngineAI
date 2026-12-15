/**
 * Pure rules for the Shots step (WP4): the film's length against the shots, "Spread N s over the shots" within the
 * longest shot this computer renders at the film's size, who is in each shot (the cast chips), the order after a move,
 * and what a Rewrite changes. No React here, so the rules are unit-tested directly.
 */
import type { StoryboardPlannedShot, StoryboardProject, StoryboardReference, StoryboardShot } from "../../../../types";
import { castInShot, castOutOf, isEmptyReference } from "../../castLock";
import { CLIP_MAX_SECONDS, reworkEdit } from "../../planLogic";
import { hasNoPrompt } from "../../storyboardLogic";

/** Spreading never makes a shot shorter than this (planner.MIN_FIT_SECONDS). */
export const MIN_SHOT_SECONDS = 2;
/** The shots match the film when they are within this of its length (stages.LENGTH_SLACK). */
export const LENGTH_SLACK = 1;
/** One step of the length buttons and of the spread. */
export const STEP_SECONDS = 0.5;

const tenth = (value: number) => Math.round(value * 10) / 10;

/** A shot with no words yet, as the step bar counts them (`stages.has_no_words`, review m7): the owner's own footage
 * needs none. */
export function noWordsYet(shot: StoryboardShot): boolean {
  return shot.startFrom !== "upload" && hasNoPrompt(shot);
}

export function filmTotal(shots: readonly Pick<StoryboardShot, "seconds">[]): number {
  return tenth(shots.reduce((sum, shot) => sum + (Number.isFinite(shot.seconds) ? shot.seconds : 0), 0));
}

export interface LengthState {
  total: number;
  target: number | null;
  /** Seconds to add (positive) or take off (negative) to reach the target; 0 with no target. */
  diff: number;
  verdict: "none" | "match" | "short" | "long";
}

/** The shots' total against the film's length: a match within `LENGTH_SLACK`, as the step bar judges it. */
export function lengthState(shots: readonly Pick<StoryboardShot, "seconds">[], target: number | null | undefined): LengthState {
  const total = filmTotal(shots);
  if (!target) return { total, target: null, diff: 0, verdict: "none" };
  const diff = tenth(target - total);
  if (Math.abs(diff) < LENGTH_SLACK) return { total, target, diff, verdict: "match" };
  return { total, target, diff, verdict: diff > 0 ? "short" : "long" };
}

/** The longest shot to plan: the plan status's cap (memory at the film's size), else the clip model's limit. */
export function shotCapOf(cap: { seconds: number } | null | undefined): number {
  const value = cap?.seconds;
  return value && Number.isFinite(value) && value > 0 ? Math.min(value, CLIP_MAX_SECONDS) : CLIP_MAX_SECONDS;
}

/**
 * New lengths that bring the shots to `target`, half a second at a time: the shortest first when adding (none past
 * `cap`), the longest first when taking off (none under `MIN_SHOT_SECONDS`). Locked shots keep their length. Returns
 * only the shots that change (`set_lengths` takes them in one Undo) and the seconds that could not be placed
 * (positive: still short; negative: still long).
 */
export function spreadLengths(
  shots: readonly Pick<StoryboardShot, "id" | "seconds" | "locked">[],
  target: number,
  cap: number,
): { seconds: Record<string, number>; left: number } {
  const lengths = new Map(shots.map((shot) => [shot.id, shot.seconds]));
  const free = shots.filter((shot) => !shot.locked).map((shot) => shot.id);
  let left = tenth(target - filmTotal(shots));
  for (let guard = 0; guard < 5000 && Math.abs(left) >= 0.05; guard += 1) {
    const adding = left > 0;
    const step = Math.min(STEP_SECONDS, Math.abs(left));
    const room = free.filter((id) => {
      const now = lengths.get(id) as number;
      return adding ? now + step <= cap + 1e-9 : now - step >= MIN_SHOT_SECONDS - 1e-9;
    });
    if (room.length === 0) break;
    const pick = room.reduce((best, id) => {
      const a = lengths.get(id) as number;
      const b = lengths.get(best) as number;
      return adding ? (a < b ? id : best) : a > b ? id : best;
    });
    lengths.set(pick, tenth((lengths.get(pick) as number) + (adding ? step : -step)));
    left = tenth(left + (adding ? -step : step));
  }
  const seconds: Record<string, number> = {};
  for (const shot of shots) {
    const now = lengths.get(shot.id) as number;
    if (Math.abs(now - shot.seconds) > 1e-9) seconds[shot.id] = now;
  }
  return { seconds, left };
}

/** The characters the chips offer: the film's cast, without cards never filled in. */
export function castChoices(project: Pick<StoryboardProject, "references">): StoryboardReference[] {
  return project.references.characters.filter((reference) => !isEmptyReference(reference));
}

/** The ids of the characters in a shot (ticked, or in every shot and not left out). */
export function castIdsOf(project: Pick<StoryboardProject, "references">, shot: Pick<StoryboardShot, "referenceImages" | "castOut">): string[] {
  return castInShot(project.references.characters, { referenceImages: shot.referenceImages, leftOut: castOutOf(shot) }).map((r) => r.id);
}

/** `set_shot_cast`'s list after a chip is pressed: that character in or out, the others as they are. */
export function toggledCast(current: string[], refId: string): string[] {
  return current.includes(refId) ? current.filter((id) => id !== refId) : [...current, refId];
}

/** The shot order after moving one shot up (-1) or down (+1); the same order when it cannot move. */
export function movedOrder(ids: readonly string[], id: string, by: -1 | 1): string[] {
  const from = ids.indexOf(id);
  const to = from + by;
  if (from < 0 || to < 0 || to >= ids.length) return [...ids];
  const next = [...ids];
  next.splice(from, 1);
  next.splice(to, 0, id);
  return next;
}

/**
 * `edit_shot` arguments for "Use this" on a Rewrite: the words that changed (title, picture, movement; the length
 * stays the owner's) and the cast the writer named, when that differs. Null when nothing changes.
 */
export function rewriteEdit(
  shot: Pick<StoryboardShot, "id" | "title" | "stillPrompt" | "motionPrompt" | "seconds" | "referenceImages" | "castOut">,
  suggestion: Pick<StoryboardPlannedShot, "title" | "stillPrompt" | "motionPrompt" | "referenceImages" | "castOut">,
): Record<string, unknown> | null {
  const words = reworkEdit(shot, { ...suggestion, seconds: shot.seconds });
  const args: Record<string, unknown> = { ...words };
  const same = (a: readonly string[] | undefined, b: readonly string[] | undefined) => JSON.stringify(a ?? []) === JSON.stringify(b ?? []);
  if (suggestion.referenceImages && !same(suggestion.referenceImages, shot.referenceImages)) args.referenceImages = suggestion.referenceImages;
  if (suggestion.castOut && !same(suggestion.castOut, castOutOf(shot))) args.castOut = suggestion.castOut;
  return Object.keys(args).length > 1 ? args : null;
}

/** The character is in at least one shot: ticked, or in every shot and not left out (`stages.in_a_shot`). */
export function inAnyShot(project: Pick<StoryboardProject, "references" | "shots">, refId: string): boolean {
  return project.shots.some((shot) => castIdsOf(project, { referenceImages: shot.referenceImages ?? [], castOut: shot.castOut }).includes(refId));
}

/**
 * The characters in none of the shots, once some character is in one (`stages._cast`, review M5): they do not hold the
 * film up. Before the shots, or while no character is ticked in any shot yet, every character counts: empty.
 */
export function castOutOfShots(project: Pick<StoryboardProject, "references" | "shots">): Set<string> {
  const cast = project.references.characters.filter((ref) => ref.name.trim() || ref.description.trim() || ref.images.length > 0);
  const out = cast.filter((ref) => !inAnyShot(project, ref.id));
  return new Set(project.shots.length > 0 && out.length < cast.length ? out.map((ref) => ref.id) : []);
}
