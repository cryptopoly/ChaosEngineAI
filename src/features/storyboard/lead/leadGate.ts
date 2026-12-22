/**
 * What the lead's state means for the rest of the project (D0230), pure: whether its run ("Do the rest for me") holds
 * the project so that nothing else heavy may start.
 */
import type { KeepGoingRun, StoryboardBatchRecord } from "../../../types";
import type { JobWhat } from "./jobWhat";
import type { LeadPause } from "./leadPause";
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

/** Seconds after Stop in which the step or the writer's call under way can still start a batch; it is stopped too. */
const STILL_STARTING = 5;

/**
 * The batch is the stopped run's own and its card's Carry on goes on with it (ST-24): the card is then the one place
 * to go on, so the batch's bar has no buttons. Not for a batch started after the run stopped, and not while the card
 * offers something else (a smaller size, a chat model to load).
 */
export function runKeepsBatch(
  status: LeadStatus, run: KeepGoingRun | null | undefined, pause: LeadPause | null, batch: StoryboardBatchRecord | null | undefined,
): boolean {
  if (!batch || !run?.stoppedAt || !["question", "paused", "blocked"].includes(status.state)) return false;
  if (batch.state !== "paused" && !status.finishing) return false;
  if (pause?.fix !== "carryOn" && pause?.fix !== "fresh") return false;
  return (batch.resumedAt ?? batch.createdAt) <= run.stoppedAt + STILL_STARTING;
}
