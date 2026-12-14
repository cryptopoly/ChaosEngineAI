/**
 * What the lead's state means for the rest of the project (D0230), pure: whether a lead exists yet, and whether it
 * holds the project so that nothing else heavy may start.
 */
import type { LeadSnapshot } from "../../../api/storyboardLead";
import type { LeadStatus } from "./leadStatus";

/** The lead has been started at least once: it has a thread, a run or a turn. */
export function leadStarted(lead: LeadSnapshot | null): boolean {
  return Boolean(lead && (lead.messageCount > 0 || lead.run !== null || lead.turn.running));
}

/** Overview shows the lead's setup (brief, film size, the ready list and Start) instead of its conversation. */
export function setupShown(lead: LeadSnapshot | null, status: LeadStatus, messages: number): boolean {
  return !(messages > 0 || leadStarted(lead)) || (status.state === "idle" && messages === 0);
}

/**
 * Before the lead has a run, the line under the tabs is the lead's while the lead is the one acting: it writes the
 * shot list, offers it, or (on Overview, where its setup is on screen) waits for a new film's setup to be checked.
 * Null: the stage's own sentence and button, which speak to an owner who does the work by hand.
 */
export type LeadBefore = "writing" | "shots" | "setup";

export function leadBefore(input: {
  status: LeadStatus;
  started: boolean;
  byHand: boolean;
  /** The lead's Start is writing the shot list. */
  writing: boolean;
  /** A shot list is kept with the project, waiting to be used or discarded. */
  proposal: boolean;
  onOverview: boolean;
}): LeadBefore | null {
  if (input.started) return null;
  if (input.writing) return "writing";
  if (input.byHand) return null;
  if (input.proposal) return "shots";
  return input.status.state === "setup" && input.onOverview ? "setup" : null;
}

/**
 * The lead is working or has a render running: a second render, an export or a chat model load in this project would
 * fight it for memory. `what` is the job's own words ("clip 2 of 4") when a render runs.
 */
export interface LeadHold {
  what: string | null;
  rendering: boolean;
  /** The lead waits for the owner's OK on a plan. */
  waiting: boolean;
}

export function leadHold(status: LeadStatus): LeadHold | null {
  if (status.state === "rendering") return { what: status.jobPhase ?? null, rendering: true, waiting: false };
  if (status.state === "thinking") return { what: null, rendering: false, waiting: false };
  if (status.state === "approval") return { what: null, rendering: false, waiting: true };
  return null;
}
