/**
 * The lead's one status line (D0230), worked out by the app from the run, the turn and the job queue, never by the
 * model. Pure: `leadStatus` gives the state, and the screens word it.
 */
import type { LeadSnapshot } from "../../../api/storyboardLead";
import { jobWhat, type JobWhat } from "./jobWhat";

export type LeadState =
  | "idle"        // no lead at work: the stage's own sentence and button show
  | "setup"       // a new project: the setup has not been checked
  | "thinking"    // a turn is running
  | "approval"    // a plan card waits for the owner
  | "rendering"   // a job is running
  | "question"    // the lead asked the owner something
  | "paused"      // stopped, can be carried on
  | "blocked"     // stopped, and Carry on will not help (the thread is full)
  | "finished";

export interface LeadStatus {
  state: LeadState;
  /** rendering: what the job makes, in the step's words ("clip 2 of 4"), and the time left when it is known. */
  jobWhat?: JobWhat | null;
  etaSeconds?: number | null;
  /** The chat model is unloaded while the render runs. */
  resting: boolean;
  /** approval: how many things the plan would make. */
  planItems?: number;
  stopCode?: string | null;
  /** paused: Stop was pressed and what was being made is still being finished (ST-4). */
  finishing?: boolean;
  /** The lead has a run going (Stop applies). */
  active: boolean;
}

const NOT_RESUMABLE = new Set(["context_full"]);

export function leadStatus(lead: LeadSnapshot | null, hasShots: boolean): LeadStatus {
  if (!lead) return { state: "idle", resting: false, active: false };
  const run = lead.run;
  const resting = lead.resting || run?.phase === "gpu_swap";
  const active = Boolean(run && run.state !== "stopped");
  const working = active || lead.turn.running;
  if (lead.turn.plans.length > 0) {
    return { state: "approval", resting, active, planItems: lead.turn.plans.reduce((n, p) => n + p.items.length, 0) };
  }
  // "Do the rest" waiting with nothing being made (the writer coming back, say) is working out its next step, not
  // making the sound (re-run 17 Dec: "Making the sound" through a two-minute wait).
  const idle = !lead.job && run?.job === "rest" && lead.rest?.making === false;
  if (working && !idle && (lead.job || resting || run?.phase === "waiting_job")) {
    return {
      state: "rendering", resting, active,
      jobWhat: jobWhat(lead),
      etaSeconds: lead.job?.progress?.etaSeconds ?? null,
    };
  }
  if (working) return { state: "thinking", resting, active };
  if (run?.state === "stopped") {
    // Every step before Export is done by now, by hand for example: what stopped the run is over (SF-20).
    const done = run.job === "rest" && !lead.finishing && lead.rest?.current === null && lead.rest.steps.length > 0;
    const code = done ? "complete_rest" : run.stopCode;
    if (code === "complete" || code === "complete_no_project" || code === "complete_rest") return { state: "finished", resting: false, active: false, stopCode: code };
    if (code === "asked_owner") return { state: "question", resting: false, active: false, stopCode: code };
    return { state: NOT_RESUMABLE.has(code ?? "") ? "blocked" : "paused", resting: false, active: false, stopCode: code, finishing: lead.finishing === true };
  }
  if (!run && lead.messageCount === 0 && !hasShots) return { state: "setup", resting: false, active: false };
  return { state: "idle", resting: false, active: false };
}

/** Whole minutes left, at least one, or null when unknown. */
export function minutesLeft(seconds: number | null | undefined): number | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) return null;
  return Math.max(1, Math.round(seconds / 60));
}
