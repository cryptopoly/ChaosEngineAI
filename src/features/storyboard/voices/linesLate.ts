/**
 * The words for spoken lines that still do not fit (D0257, `guide.lines`): lines that run past the film's end are cut
 * off there; lines that run on past their shot are heard over the next one. Timeline's Voice card and Export's check
 * say the same sentence.
 */
import type { StoryboardLinesLate } from "../../../types";

type TFn = (key: string, options: Record<string, unknown>) => string;

export function linesLate(late: StoryboardLinesLate | null | undefined): boolean {
  return Boolean(late && (late.pastEnd > 0 || late.pastShot.length > 0));
}

export function linesLateText(t: TFn, late: StoryboardLinesLate): string {
  if (late.pastEnd > 0) {
    return t("flow.lines.late.pastEnd", {
      defaultValue: "{n, plural, one {# spoken line runs} other {# spoken lines run}} past the end of the film, so {seconds} s of speech is cut off. Shorten the lines on Shots, or make those clips again: a clip made again grows to fit its lines, up to 8 s.",
      n: late.pastEnd,
      seconds: late.cutSeconds,
    });
  }
  return t("flow.lines.late.pastShot", {
    defaultValue: "The lines of {n, plural, one {# shot run on past its end} other {# shots run on past their end}} and are heard over the next shot. Shorten the lines on Shots, or make those clips again: a clip made again grows to fit its lines, up to 8 s.",
    n: late.pastShot.length,
  });
}
