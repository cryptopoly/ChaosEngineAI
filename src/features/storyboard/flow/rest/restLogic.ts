/**
 * "Do the rest for me" in the project header (WP9), pure: what the control shows, read from the lead's snapshot (its
 * run, and the backend's own reading of the steps left, `rest`), the hours its renders are approved for, and whether
 * a pick is the writer's ("Writer's pick", `flow.writerPicks`).
 */
import type { LeadSnapshot, RestStepId } from "../../../../api/storyboardLead";
import type { StoryboardProject } from "../../../../types";
import { KEEP_GOING_DEFAULT_HOURS, clampHours } from "../../../chat/keepGoing";

export type RestControl =
  /** Nothing read yet: the button shows and starts. */
  | { kind: "start"; step: RestStepId | null }
  /** The rest's run is going on: the step it is at, and Stop. */
  | { kind: "running"; step: RestStepId | null }
  /** Every step before Export is done or skipped. */
  | { kind: "done" }
  /** The lead is at work on the whole film: one run at a time. */
  | { kind: "lead" };

export function restControl(lead: LeadSnapshot | null): RestControl {
  const run = lead?.run ?? null;
  const step = lead?.rest?.current ?? null;
  const going = Boolean(run && run.state !== "stopped");
  if (going && run?.job === "rest") return { kind: "running", step };
  if (going || lead?.turn.running) return { kind: "lead" };
  if (lead?.rest && lead.rest.current === null) return { kind: "done" };
  return { kind: "start", step };
}

/** The hours the rest's renders are approved for: how the last run worked, else the owner's last choice for the
 * lead, else the lead's default. The same limit as the lead's (`clampHours`). */
export function restHours(lead: LeadSnapshot | null, remembered: number | null | undefined): number {
  const last = lead?.run?.lastGrant?.mode === "auto" ? lead.run.lastGrant.hours : null;
  return clampHours(last ?? remembered ?? KEEP_GOING_DEFAULT_HOURS);
}

/** The run picked this candidate, take or music clip by itself. */
export function isWriterPick(project: Pick<StoryboardProject, "flow"> | null | undefined, id: string | null | undefined): boolean {
  return Boolean(id && project?.flow?.writerPicks?.includes(id));
}
