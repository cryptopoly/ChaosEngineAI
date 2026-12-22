/**
 * Overview's pure rules (studio flow, WP1): the length choices and their words, and "What it takes", the time table
 * built from the honest estimates the backend already makes (`estimate.py` through `/estimate`, music through
 * `/api/music/estimate`). A line is Measured only when every time in it came from this project's own takes on this
 * computer; music is always Estimated (its figures were timed on another computer). A line with no figure says why.
 */
import type { StoryboardEstimate } from "../../../../api/storyboard";
import type { StoryboardQuality, WaitingModel } from "../../../../types";
import { LENGTH_CHOICES, lengthLabel } from "../../planLogic";

/** A film's length, as `Plan.filmSeconds` allows it. */
export const MIN_FILM_SECONDS = 5;
export const MAX_FILM_SECONDS = 600;
/** The music is made this much longer than the film and faded out at the end (D0243, question 8). */
export const MUSIC_TAIL_SECONDS = 10;

/**
 * How long the film's music is: the shots' total (else the length asked) plus the tail, 10 s to 10 min. The same rule
 * as the backend's `score.score_seconds`, which the Timeline's Music card and the step line use.
 */
export function musicSecondsFor(shotSeconds: readonly number[], asked: number | null | undefined): number {
  const film = shotSeconds.reduce((sum, n) => sum + (Number.isFinite(n) ? n : 0), 0) || (asked ?? 0);
  return Math.max(10, Math.min(600, Math.round(film) + MUSIC_TAIL_SECONDS));
}

/** Whether the film's music model can run here: the chosen row, or (Automatic) any row. Null while the rows load. */
export function musicModelReady(rows: readonly { id: string; ready?: boolean; availableLocally?: boolean }[] | null, choice: string | null | undefined): boolean | null {
  if (rows === null) return null;
  const ready = (row: { ready?: boolean; availableLocally?: boolean }) => row.ready ?? Boolean(row.availableLocally);
  return choice ? rows.some((row) => row.id === choice && ready(row)) : rows.some(ready);
}

type TFn = (key: string, options: Record<string, unknown>) => string;

/** "15 s", "1 min", "1 min 30 s". */
export function lengthText(t: TFn | ((key: string, options: Record<string, unknown>) => unknown), seconds: number): string {
  const tf = t as TFn;
  const { minutes, seconds: rest } = lengthLabel(seconds);
  if (minutes === 0) return tf("board.plan.length.seconds", { defaultValue: "{n} s", n: rest });
  if (rest === 0) return tf("board.plan.length.minutes", { defaultValue: "{n} min", n: minutes });
  return tf("board.plan.length.minutesSeconds", { defaultValue: "{m} min {s} s", m: minutes, s: rest });
}

/** The film's length when it is not one of the offered choices (Other shows it), else null. */
export function otherLength(filmSeconds: number | null | undefined): number | null {
  if (filmSeconds == null) return null;
  return (LENGTH_CHOICES as readonly number[]).includes(filmSeconds) ? null : Math.round(filmSeconds);
}

/** One figure of the table: seconds (null: not known), and whether it was measured here. */
export interface TimeFigure {
  /** With no model to run: the one on the disk that waits for its engine, if there is one. */
  waiting?: WaitingModel;
  seconds: number | null;
  measured: boolean;
  /** Why there is no figure. */
  why?: "no-shots" | "no-model" | "none";
}

export type TimeRowId = "pictures" | "draftClips" | "fullClips" | "music";

export interface TimeRow {
  id: TimeRowId;
  figure: TimeFigure;
  /** How many pictures, or the seconds of clips or music the line is for. */
  count: number;
}

export interface TimeTableInput {
  shots: number;
  /** The shots' total length, else the asked length. */
  seconds: number;
  pictures: StoryboardEstimate | null;
  draftClips: StoryboardEstimate | null;
  fullClips: StoryboardEstimate | null;
  /** The music estimate in seconds; "none" when the film has no music; "no-model" when no music model can run here;
   *  null when it is not known. */
  music: { seconds: number } | "none" | "no-model" | null;
  musicSeconds: number;
  /** Before any shot is written: the shots the shot list template will give, for the pictures' count (polish review n16). */
  plannedShots?: number;
}

function fromEstimate(estimate: StoryboardEstimate | null, part: "stillSeconds" | "clipSeconds", shots: number): TimeFigure {
  if (shots === 0) return { seconds: null, measured: false, why: "no-shots" };
  if (!estimate) return { seconds: null, measured: false };
  const seconds = estimate[part] ?? null;
  if (seconds == null) return { seconds: null, measured: false, why: estimate.missing.length ? "no-model" : undefined, waiting: estimate.waiting?.[part === "stillSeconds" ? "image" : "video"] };
  return { seconds, measured: estimate.basis === "measured" };
}

export function timeRows(input: TimeTableInput): TimeRow[] {
  const music: TimeFigure = input.music === "none"
    ? { seconds: 0, measured: false, why: "none" }
    : input.music === "no-model"
      ? { seconds: null, measured: false, why: "no-model" }
      : { seconds: input.music?.seconds ?? null, measured: false };
  return [
    { id: "pictures", figure: fromEstimate(input.pictures, "stillSeconds", input.shots), count: input.pictures?.stills ?? (input.shots || input.plannedShots || 0) },
    { id: "draftClips", figure: fromEstimate(input.draftClips, "clipSeconds", input.shots), count: input.seconds },
    { id: "fullClips", figure: fromEstimate(input.fullClips, "clipSeconds", input.shots), count: input.seconds },
    { id: "music", figure: music, count: input.musicSeconds },
  ];
}

/** The sum of some lines: unknown when any is unknown, measured only when all are. */
export function sumFigures(figures: TimeFigure[]): TimeFigure {
  let seconds = 0;
  for (const figure of figures) {
    if (figure.seconds == null) return { seconds: null, measured: false };
    seconds += figure.seconds;
  }
  return { seconds, measured: figures.every((figure) => figure.measured || figure.why === "none") && figures.some((f) => f.measured) };
}

/** "All of it" with draft clips and with full-size clips. */
export function timeTotals(rows: TimeRow[]): { draft: TimeFigure; full: TimeFigure } {
  const by = (id: TimeRowId) => rows.find((row) => row.id === id)!.figure;
  return {
    draft: sumFigures([by("pictures"), by("draftClips"), by("music")]),
    full: sumFigures([by("pictures"), by("fullClips"), by("music")]),
  };
}

/**
 * The size draft clips are made at: the clip model's own (the draft estimate's `clipWidth` / `clipHeight`, on the
 * chosen model's grid), else the project's draft clip size. Run 2: "What it takes" named the draft picture size,
 * 640 x 368, while the clips came out 576 x 320.
 */
export function draftClipSize(
  draftClips: StoryboardEstimate | null,
  quality: Pick<StoryboardQuality, "draftSize" | "draftClipSize"> | null | undefined,
): { width: number; height: number } | null {
  const pass = draftClips?.passes?.draft;
  if (pass?.clipWidth && pass.clipHeight) return { width: pass.clipWidth, height: pass.clipHeight };
  return quality?.draftClipSize ?? quality?.draftSize ?? null;
}
