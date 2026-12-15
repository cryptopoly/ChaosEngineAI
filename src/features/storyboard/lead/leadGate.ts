/**
 * What the lead's state means for the rest of the project (D0230), pure: whether its run ("Do the rest for me") holds
 * the project so that nothing else heavy may start.
 */
import type { JobWhat } from "./jobWhat";
import type { LeadStatus } from "./leadStatus";

/**
 * The lead is working or has a render running: a second render, an export or a chat model load in this project would
 * fight it for memory. `what` is what the render makes ("clip 2 of 4") when a render runs.
 */
export interface LeadHold {
  what: JobWhat | null;
  rendering: boolean;
  /** The lead waits for the owner's OK on a plan. */
  waiting: boolean;
}

export function leadHold(status: LeadStatus): LeadHold | null {
  if (status.state === "rendering") return { what: status.jobWhat ?? null, rendering: true, waiting: false };
  if (status.state === "thinking") return { what: null, rendering: false, waiting: false };
  if (status.state === "approval") return { what: null, rendering: false, waiting: true };
  return null;
}
