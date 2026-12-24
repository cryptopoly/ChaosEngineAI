/**
 * Pure rules shared by the Style and Cast steps (WP3): a reference's candidates and pick, a running job's
 * placeholders, the picked style picture a character is made with, and the time line's words.
 */
import type {
  StoryboardCandidate,
  StoryboardCandidateEstimate,
  StoryboardCandidateJob,
  StoryboardProject,
  StoryboardRefImage,
  StoryboardReference,
} from "../../../../types";
import { brandOf } from "../../planLogic";

/** How many pictures one go makes (D0243: 4 a go, up to 10). */
export const COUNTS = [4, 6, 8, 10] as const;
export type CandidateCount = (typeof COUNTS)[number];
export const DEFAULT_COUNT: CandidateCount = 4;
/** Candidates kept per reference (`MAX_CANDIDATES` in models.py). */
export const MAX_CANDIDATES = 40;

export function candidatesOf(ref: StoryboardReference | null | undefined): StoryboardCandidate[] {
  return ref?.candidates ?? [];
}

export function pickedOf(ref: StoryboardReference | null | undefined): StoryboardCandidate | null {
  if (!ref?.picked) return null;
  return candidatesOf(ref).find((c) => c.id === ref.picked) ?? null;
}

/** A picture the owner added (no model and no seed). */
export function isOwn(candidate: StoryboardCandidate): boolean {
  return candidate.model === null && candidate.seed === null;
}

export function jobActive(job: StoryboardCandidateJob | null | undefined): boolean {
  return !!job && (job.state === "queued" || job.state === "running");
}

/** Pictures a running job has still to make (the tiles shown as "Making..."). */
export function pendingCount(job: StoryboardCandidateJob | null | undefined): number {
  return jobActive(job) ? Math.max(0, job!.count - job!.made.length) : 0;
}

/** How many more fit before "Clear the others" is needed. */
export function roomFor(ref: StoryboardReference | null | undefined): number {
  return Math.max(0, MAX_CANDIDATES - candidatesOf(ref).length);
}

/** The style the film follows: the first style reference (the Style step edits this one). */
export function filmStyle(project: StoryboardProject): StoryboardReference | null {
  return project.references.styles?.[0] ?? null;
}

/**
 * How the shots get the style (`style.style_mode` in the backend): from the style's picture; in words, since a
 * character's picture carries the look from then on ("cast"); in words as chosen; or not at all.
 */
export function styleReach(project: Pick<StoryboardProject, "brand" | "references">): "picture" | "cast" | "words" | "off" {
  const use = brandOf(project).styleUse;
  if (use !== "auto") return use;
  return project.references.characters.some((ref) => ref.images.length > 0) ? "cast" : "picture";
}

/** The picture a character or place is made with: the first style picture (as the backend reads it). */
export function stylePicture(project: StoryboardProject): { path: string; hash: string | null } | null {
  for (const style of project.references.styles ?? []) {
    const image = style.images[0];
    if (image) return { path: image.path, hash: image.hash ?? null };
  }
  return null;
}

/** "45 s", "2 min", "2 min 10 s". */
export function formatSeconds(total: number): string {
  const s = Math.max(1, Math.round(total));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  const rest = s % 60;
  return rest ? `${m} min ${rest} s` : `${m} min`;
}

/** The numbers the time line shows, or null when no time is known. */
export function timeFacts(estimate: StoryboardCandidateEstimate | null | undefined): { time: string; measured: boolean } | null {
  if (!estimate || !(estimate.seconds > 0)) return null;
  return { time: formatSeconds(estimate.seconds), measured: estimate.basis === "measured" };
}

/** The newest job of this reference that is still queued or running, from a project's job list. */
export function activeJobFor(jobs: StoryboardCandidateJob[], refId: string): StoryboardCandidateJob | null {
  const mine = jobs.filter((job) => job.refId === refId && jobActive(job));
  return mine.length ? mine[mine.length - 1] : null;
}

/** The reference's first picture when it is not one of its candidates (a shot still used as the reference, or a
 * picture from before the step flow): later stills take it, so the card shows it first, in use. */
export function inUseImage(ref: StoryboardReference | null | undefined): StoryboardRefImage | null {
  const first = ref?.images[0];
  if (!first) return null;
  return candidatesOf(ref).some((c) => c.path === first.path) ? null : first;
}
