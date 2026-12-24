/**
 * The film's length from one place (STUDIO-5). Two numbers are both true and are told apart rather than mixed: the
 * planned length (the shots' own seconds, what the Shots step edits) and the made length (the timeline over the made
 * clips, what an export writes). The made length is the film's length; where the two differ the text says both,
 * "8 s planned, 6.8 s made", so no screen shows one number while another shows the other unexplained.
 */
import type { TFunction } from "i18next";
import type { StoryboardProject, StoryboardTimeline } from "../../types";
import { roundSeconds } from "./planLogic";

export interface FilmLength {
  /** The sum of the shots' seconds; for a film cut to its song the timeline's length, since its clips overlap the cuts
   *  and add up to more than the film (SF-21). */
  planned: number;
  /** The timeline's length over the made clips; null while no shot has a measured clip. */
  made: number | null;
}

export function filmLength(project: Pick<StoryboardProject, "shots"> & Partial<Pick<StoryboardProject, "song">>, timeline: StoryboardTimeline | null | undefined): FilmLength {
  const planned = roundSeconds(project.song && timeline
    ? timeline.total
    : project.shots.reduce((sum, shot) => sum + (Number.isFinite(shot.seconds) ? shot.seconds : 0), 0));
  const measured = Boolean(timeline?.shots?.some((span) => span.measured));
  return { planned, made: measured && timeline ? roundSeconds(timeline.total) : null };
}

/** True when the made length is known and is not the planned one (to the 0.1 s shown). */
export function lengthsDiffer(length: FilmLength): boolean {
  return length.made !== null && Math.abs(length.made - length.planned) >= 0.05;
}

/** "6.8 s", or "8 s planned, 6.8 s made" when they differ. */
export function lengthWords(t: TFunction<"studio">, length: FilmLength): string {
  if (lengthsDiffer(length)) {
    return t("length.both", { defaultValue: "{planned} s planned, {made} s made", planned: length.planned, made: length.made });
  }
  return t("length.one", { defaultValue: "{seconds} s", seconds: length.made ?? length.planned });
}

/** One shot's made clip length on the timeline, when it is measured and differs from its planned seconds. */
export function shotMadeSeconds(timeline: StoryboardTimeline | null | undefined, shotId: string, planned: number): number | null {
  const span = timeline?.shots?.find((s) => s.id === shotId);
  if (!span || !span.measured) return null;
  const made = roundSeconds(span.duration);
  return Math.abs(made - roundSeconds(planned)) >= 0.05 ? made : null;
}
