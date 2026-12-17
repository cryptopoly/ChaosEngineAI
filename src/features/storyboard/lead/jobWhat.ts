/**
 * What a run's render is making, in the step's words (run 2: the run card read "Making storyboard b_83dd46f7" and
 * "Making load", the job's own label and phase). Pure: `jobWhat` reads the snapshot, `jobWhatText` words it.
 */
import type { LeadSnapshot, RestStepId } from "../../../api/storyboardLead";

export interface JobWhat {
  step: RestStepId;
  /** A storyboard batch: the picture or clip it is on, of how many. */
  n?: number;
  total?: number;
  /** The sound step's job is the music, not the spoken lines or the ambience. */
  music?: boolean;
}

const COUNT = /^(still|picture|clip)s?\s+(\d+)\s+of\s+(\d+)/i;

/** The step the running job makes: from a batch's progress, the job's kind, else the step "Do the rest" is on. */
export function jobWhat(lead: Pick<LeadSnapshot, "job" | "run" | "rest"> | null): JobWhat | null {
  if (!lead) return null;
  const progress = lead.job?.progress;
  if (progress?.kind && progress.kindIndex && progress.kindTotal) {
    return { step: progress.kind === "clip" ? "clips" : "pictures", n: progress.kindIndex, total: progress.kindTotal };
  }
  const count = COUNT.exec(progress?.phase ?? "");
  if (count) return { step: count[1].toLowerCase() === "clip" ? "clips" : "pictures", n: Number(count[2]), total: Number(count[3]) };
  const kind = lead.job?.kind;
  if (kind === "music") return { step: "timeline", music: true };
  if (kind === "image") return { step: "pictures" };
  if (kind === "video") return { step: "clips" };
  const step = lead.run?.job === "rest" ? lead.rest?.current ?? null : null;
  return step && step !== "shots" ? { step } : null;
}

type T = (key: string, options?: Record<string, unknown>) => string;

/** "the pictures", "clip 2 of 4", "the music", "the sound"; null for a step that makes nothing. */
export function jobWhatText(t: T, what: JobWhat | null | undefined): string | null {
  if (!what) return null;
  const { n, total } = what;
  switch (what.step) {
    case "pictures":
      return n && total
        ? t("lead.what.pictureCount", { defaultValue: "picture {n} of {total}", n, total })
        : t("lead.what.pictures", { defaultValue: "the pictures" });
    case "clips":
      return n && total
        ? t("lead.what.clipCount", { defaultValue: "clip {n} of {total}", n, total })
        : t("lead.what.clips", { defaultValue: "the clips" });
    case "timeline":
      // The sound step also speaks the lines and makes the ambience (real run 17 Dec: "Making the music" during both).
      return what.music
        ? t("lead.what.music", { defaultValue: "the music" })
        : t("lead.what.sound", { defaultValue: "the sound" });
    case "style":
      return t("lead.what.style", { defaultValue: "the style picture" });
    case "cast":
      return t("lead.what.cast", { defaultValue: "the cast pictures" });
    default:
      return null;
  }
}
