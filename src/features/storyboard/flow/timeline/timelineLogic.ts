/**
 * The Timeline step's rules, without React: the time a run of takes will take, the words a new take starts from,
 * the model picker's value, the end title, and the clip-sound switch's state for a film with or without a song.
 */
import type { StoryboardProject } from "../../../../types";
import type { AudioModelRow, MusicTake, ScoreInfo, TimeEstimate } from "./timelineApi";

/** The picker's value for Automatic (the project stores null). */
export const AUTOMATIC = "";
export const NO_MODEL = "none";

/** Seconds `count` takes will take: the load once, then each take. Null when the model has no figures. */
export function runSeconds(estimate: TimeEstimate | null | undefined, count: number): number | null {
  if (!estimate || estimate.seconds === null || estimate.seconds === undefined) return null;
  const cold = estimate.coldSeconds ?? 0;
  return Math.round(cold + Math.max(0, estimate.seconds - cold) * Math.max(1, count));
}

/** The words a new take starts from: the newest take's, else the brief's music sentences. */
export function startingWords(info: Pick<ScoreInfo, "caption" | "takes"> | null): string {
  if (!info) return "";
  const last = [...info.takes].reverse().find((take) => take.caption.trim());
  return last ? last.caption : info.caption;
}

/** The value the model picker shows for the project's choice (null is Automatic). */
export function pickerValue(choice: string | null | undefined): string {
  return choice ?? AUTOMATIC;
}

/** What the picker writes to `defaults` for a value it shows. */
export function choiceOf(value: string): string | null {
  return value === AUTOMATIC ? null : value;
}

/** The row of the model the music is made with now, for its licence line. */
export function rowOf(rows: AudioModelRow[], id: string | null | undefined): AudioModelRow | null {
  return rows.find((row) => row.id === id) ?? null;
}

/** The take that is the film's music now, if one is. */
export function takeOnLane(takes: MusicTake[]): MusicTake | null {
  return takes.find((take) => take.onLane) ?? null;
}

/** The end title's words: the Export text, else the film's name. */
export function endTitleText(project: Pick<StoryboardProject, "name" | "export">): string {
  return project.export.endText?.trim() || project.name;
}

/** The end title on the timeline: after the last shot, for the card's length; null when it is off. */
export function endTitleSpan(
  project: Pick<StoryboardProject, "name" | "export">,
  total: number,
): { text: string; start: number; seconds: number } | null {
  if (!project.export.endCard) return null;
  return { text: endTitleText(project), start: total, seconds: project.export.cardSeconds ?? 2 };
}

/** Whole seconds as "1:05". */
export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** An effect's length inside the model's range (the backend refuses outside it). */
export function effectSeconds(value: number, model: { minSeconds?: number | null; maxSeconds?: number | null } | null): number {
  const low = model?.minSeconds ?? 1;
  const high = model?.maxSeconds ?? 120;
  if (!Number.isFinite(value)) return Math.min(high, Math.max(low, 4));
  return Math.min(high, Math.max(low, Math.round(value * 10) / 10));
}
