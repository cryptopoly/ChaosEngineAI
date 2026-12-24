/**
 * Why the lead is paused, in the owner's terms (D0230), pure. One reason, one button that solves it: a smaller size
 * when the film's size does not fit, loading the chat model when it did not come back, a fresh thread when the
 * conversation is full, else Carry on. The run's own text (written for the log and the model) is never the
 * sentence: a raw error or the writer's question goes under it (ST-9), and words meant for the model are left out.
 */
import type { LeadReady, RestPlan } from "../../../api/storyboardLead";
import type { KeepGoingRun } from "../../../types";

export type PauseKind =
  | "size" | "reload" | "full" | "stopped" | "message" | "restart" | "time" | "declined" | "unanswered"
  | "long" | "stuck" | "owner" | "stalled" | "failed" | "step" | "length" | "solved" | "noModel" | "notLoaded" | "other";
export type PauseFix = "useSize" | "reload" | "fresh" | "carryOn" | "get";

export interface LeadPause {
  kind: PauseKind;
  fix: PauseFix;
  /** What went wrong as the app or the model's runtime said it, or the writer's question: the card's second line. */
  details: string | null;
  /** size: the clips model and the largest size that fits. */
  model?: string | null;
  fitsAt?: string | null;
}

const KINDS: Record<string, PauseKind> = {
  context_full: "full",
  gpu_reload_failed: "reload",
  model_unavailable: "notLoaded",  // no render unloaded it: never "after the render" (design review B1)
  user_stopped: "stopped",
  user_message: "message",
  app_restart: "restart",
  approval_expired: "time",
  plan_declined: "declined",
  plan_edit: "unanswered",
  plan_unanswered: "unanswered",
  cap_reached: "long",
  no_progress: "stuck",
  call_refused: "stuck",
  calls_unreadable: "stuck",
  repeated_error: "stuck",
  needs_owner: "owner",
  job_stalled: "stalled",
  turn_failed: "failed",
  length_off: "length",
  step_failed: "step",  // "Do the rest for me": a step the app does itself (candidate pictures) could not be done
};
/** Stops that a size that does not fit can be behind: Carry on would only repeat them. */
const SIZE_KINDS = new Set<PauseKind>(["owner", "stuck", "long"]);
/** Stops about the step the run was on: over once that step is done, by hand for example (SF-20). */
const STEP_KINDS = new Set<PauseKind>(["step", "length", "stuck", "stalled"]);
/** Stops whose detail is an error of the app or the model's runtime, or a question, not words for the model. */
const RAW_DETAIL = new Set(["asked_owner", "gpu_reload_failed", "model_unavailable", "turn_failed", "repeated_error", "calls_unreadable", "context_full", "job_stalled", "step_failed"]);

export function leadPause(run: KeepGoingRun | null, ready: LeadReady | null, modelLoaded: boolean, chatInstalled = 1, rest: RestPlan | null = null): LeadPause | null {
  if (!run || run.state !== "stopped") return null;
  const code = run.stopCode ?? "";
  const kind = KINDS[code] ?? "other";
  const details = RAW_DETAIL.has(code) && run.stopDetail?.trim() ? run.stopDetail.trim() : null;
  const step = rest?.steps.find((one) => one.id === run.step);
  if (STEP_KINDS.has(kind) && step && step.state !== "todo") return { kind: "solved", fix: "carryOn", details: null };
  const clips = ready?.lines.find((line) => line.id === "clips");
  if (SIZE_KINDS.has(kind) && clips?.code === "wontfit" && clips.fitsAt) {
    return { kind: "size", fix: "useSize", details, model: clips.model ?? null, fitsAt: clips.fitsAt };
  }
  if (kind === "full") return { kind, fix: "fresh", details };
  if (kind === "reload") return { kind, fix: modelLoaded ? "carryOn" : "reload", details };
  if (kind === "notLoaded") {
    if (modelLoaded) return { kind: "reload", fix: "carryOn", details };
    return chatInstalled > 0 ? { kind, fix: "reload", details } : { kind: "noModel", fix: "get", details };
  }
  return { kind, fix: "carryOn", details };
}
