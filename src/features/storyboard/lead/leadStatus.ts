/**
 * The lead's one status line (D0230), worked out by the app from the run, the turn and the job queue, never by the
 * model. Pure: `leadStatus` gives the state, and the screens word it.
 */
import type { LeadSnapshot } from "../../../api/storyboardLead";
import type { ChatMessage } from "../../../types";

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
  /** rendering: the job's own words for where it is ("clip 2 of 4"), and the time left when it is known. */
  jobPhase?: string | null;
  etaSeconds?: number | null;
  /** The chat model is unloaded while the render runs. */
  resting: boolean;
  /** approval: how many things the plan would make. */
  planItems?: number;
  stopCode?: string | null;
  /** The lead has a run going (Stop applies). */
  active: boolean;
}

const NOT_RESUMABLE = new Set(["context_full"]);

export function leadStatus(lead: LeadSnapshot | null, hasShots: boolean): LeadStatus {
  if (!lead) return { state: "idle", resting: false, active: false };
  const run = lead.run;
  const resting = lead.resting || run?.phase === "gpu_swap";
  const active = Boolean(run && run.state !== "stopped");
  // A message kept for the lead while its model is out for a render: an open question is answered.
  const working = active || lead.turn.running || Boolean(resting && lead.kept?.length);
  if (lead.turn.plans.length > 0) {
    return { state: "approval", resting, active, planItems: lead.turn.plans.reduce((n, p) => n + p.items.length, 0) };
  }
  if (working && (lead.job || resting || run?.phase === "waiting_job")) {
    return {
      state: "rendering", resting, active,
      jobPhase: lead.job?.progress?.phase ?? lead.job?.label ?? run?.waitingOn?.label ?? null,
      etaSeconds: lead.job?.progress?.etaSeconds ?? null,
    };
  }
  if (working) return { state: "thinking", resting, active };
  if (run?.state === "stopped") {
    const code = run.stopCode;
    if (code === "complete" || code === "complete_no_project" || code === "complete_rest") return { state: "finished", resting: false, active: false, stopCode: code };
    if (code === "asked_owner") return { state: "question", resting: false, active: false, stopCode: code };
    return { state: NOT_RESUMABLE.has(code ?? "") ? "blocked" : "paused", resting: false, active: false, stopCode: code };
  }
  if (!run && lead.messageCount === 0 && !hasShots) return { state: "setup", resting: false, active: false };
  return { state: "idle", resting: false, active: false };
}

/** Whole minutes left, at least one, or null when unknown. */
export function minutesLeft(seconds: number | null | undefined): number | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) return null;
  return Math.max(1, Math.round(seconds / 60));
}

/** Calls that only read or keep the books: folded into one closed line per reply. */
export const QUIET_TOOLS = new Set([
  "list_models", "list_voices", "list_jobs", "job_status", "system_status", "wait_for_job", "storyboard_project",
  "storyboard_shot", "storyboard_references", "music_library",
]);

/** The lead's last words, for the small card on Plan and the Board: the newest reply that says something. */
export function lastLeadLine(messages: ChatMessage[]): string | null {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i];
    if (message.role === "assistant" && message.text.trim()) {
      const text = message.text.trim().replace(/\s+/g, " ");
      return text.length > 220 ? `${text.slice(0, 217)}…` : text;
    }
  }
  return null;
}

/** The thread as the lead column shows it: app steps become thin dividers, the owner's and the lead's words stay. */
export type LeadRow =
  | { kind: "owner"; message: ChatMessage; index: number }
  | { kind: "lead"; message: ChatMessage; index: number; question: boolean }
  | { kind: "step"; message: ChatMessage; index: number };

export function leadRows(messages: ChatMessage[], questionOpen: boolean): LeadRow[] {
  const rows: LeadRow[] = messages.map((message, index) =>
    message.role === "assistant"
      ? { kind: "lead", message, index, question: false }
      : message.keepGoing
        ? { kind: "step", message, index }
        : { kind: "owner", message, index });
  const last = rows[rows.length - 1];
  if (questionOpen && last?.kind === "lead") last.question = true;
  return rows;
}
