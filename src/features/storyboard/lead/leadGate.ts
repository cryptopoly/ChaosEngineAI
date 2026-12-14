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

/**
 * The lead is working or has a render running: a second render, an export or a chat model load in this project would
 * fight it for memory. `what` is the job's own words ("clip 2 of 4") when a render runs.
 */
export interface LeadHold {
  what: string | null;
}

export function leadHold(status: LeadStatus): LeadHold | null {
  if (status.state === "rendering") return { what: status.jobPhase ?? null };
  if (status.state === "thinking" || status.state === "approval") return { what: null };
  return null;
}
