/**
 * D-60, D0230: the plan card's decision bodies and the small helpers the plan and job cards use, in a lead's
 * thread and in an old Studio thread in Chat. Pure functions so vitest covers them.
 */
import { decideStudioPlan, type StudioPlanDecisionBody } from "../../api";
import type { ChatMessage, StudioJob, StudioPlan, StudioTier, TabId, ToolCallInfo } from "../../types";

/** Asks the app shell to switch tab (the job card's "Open in Library"). */
export const OPEN_TAB_EVENT = "chaosengine:open-tab";

export type PlanAction = { type: "approveAll" } | { type: "approveOne"; callId: string } | { type: "deny" } | { type: "edit" };

/** Expert fields as the card holds them (text boxes) to the numbers and ids the backend checks; blank boxes drop out. */
export function expertOverrides(fields: Record<string, string> | undefined): Record<string, string | number> {
  const out: Record<string, string | number> = {};
  for (const [key, raw] of Object.entries(fields ?? {})) {
    const text = raw.trim();
    if (!text) continue;
    out[key] = key === "model" ? text : Number(text);
  }
  return out;
}

/** The decision body for a plan card button. "Approve this" runs that call only and declines the rest. */
export function planDecision(plan: StudioPlan, action: PlanAction, quality?: { tier: StudioTier; keep: boolean }, overrides?: Record<string, Record<string, string | number>>) {
  const decisions: Record<string, "approve" | "deny"> = {};
  for (const item of plan.items) {
    const approve = action.type === "approveAll" || (action.type === "approveOne" && action.callId === item.callId);
    decisions[item.callId] = approve ? "approve" : "deny";
  }
  const anyApproved = Object.values(decisions).includes("approve");
  const body: StudioPlanDecisionBody = { decisions, edit: action.type === "edit" };
  if (quality && anyApproved && action.type !== "edit") {
    body.tier = quality.tier;
    if (quality.keep) body.keepTier = true;
  }
  if (overrides && action.type !== "edit") {
    const kept = Object.fromEntries(Object.entries(overrides).filter(([id, v]) => decisions[id] === "approve" && Object.keys(v).length));
    if (Object.keys(kept).length) body.overrides = kept;
  }
  return body;
}

/** Send a plan card click to the backend. Throws the backend's error (for example a plan that timed out). */
export async function submitPlanDecision(
  plan: StudioPlan,
  action: PlanAction,
  quality?: { tier: StudioTier; keep: boolean },
  overrides?: Record<string, Record<string, string | number>>,
): Promise<ReturnType<typeof planDecision>> {
  const body = planDecision(plan, action, quality, overrides);
  await decideStudioPlan(plan.planId, body);
  return body;
}

/** Insert or replace a plan by id (the resolved event replaces the pending one). */
export function upsertPlan(plans: StudioPlan[] | undefined, plan: StudioPlan): StudioPlan[] {
  const list = plans ?? [];
  const index = list.findIndex((p) => p.planId === plan.planId);
  if (index < 0) return [...list, plan];
  const next = [...list];
  next[index] = plan;
  return next;
}

/**
 * Insert or replace a tool call by id (the running card, then its result, then the done payload). The result
 * keeps the start time the running card had when the result itself carries none.
 */
export function upsertToolCall(calls: ToolCallInfo[] | undefined, call: ToolCallInfo): ToolCallInfo[] {
  const list = calls ?? [];
  const index = list.findIndex((c) => c.id === call.id);
  if (index < 0) return [...list, call];
  const next = [...list];
  const startedAt = call.startedAt ?? list[index].startedAt;
  next[index] = startedAt == null ? call : { ...call, startedAt };
  return next;
}

/** A progress snapshot of a long wait lands on its running card (state, progress with elapsed and time left). */
export function applyToolProgress(
  calls: ToolCallInfo[] | undefined,
  progress: { id: string; data: Record<string, unknown> },
): ToolCallInfo[] {
  const list = calls ?? [];
  const index = list.findIndex((c) => c.id === progress.id);
  if (index < 0 || !list[index].running) return list;
  const next = [...list];
  next[index] = { ...list[index], renderAs: "studio", data: { ...(list[index].data ?? {}), ...progress.data } };
  return next;
}

/** A tool card, possibly standing for several polls of one job. */
export type DisplayToolCall = ToolCallInfo & { polls?: number };

/**
 * One card per job for repeated wait_for_job calls: the models poll the same job again and again, and the
 * thread showed N near-identical lines. The first call's position and start time stay, the newest answer
 * wins, and the elapsed times add up. Other tools pass through unchanged.
 */
export function mergeToolCalls(calls: ToolCallInfo[] | undefined): DisplayToolCall[] {
  const merged: DisplayToolCall[] = [];
  const byJob = new Map<string, number>();
  for (const call of calls ?? []) {
    const jobId = call.name === "wait_for_job" ? call.arguments?.job_id : null;
    if (typeof jobId !== "string" || !jobId) {
      merged.push(call);
      continue;
    }
    const at = byJob.get(jobId);
    if (at === undefined) {
      byJob.set(jobId, merged.length);
      merged.push({ ...call, polls: 1 });
      continue;
    }
    const first = merged[at];
    merged[at] = {
      ...call,
      id: first.id,
      startedAt: first.startedAt ?? call.startedAt ?? null,
      elapsed: (first.elapsed || 0) + (call.elapsed || 0),
      polls: (first.polls ?? 1) + 1,
    };
  }
  return merged;
}

/** Studio tools that start a job; their answer gets a live job card (wait_for_job answers do not). */
export const JOB_STARTING_TOOLS = new Set([
  "generate_image",
  "generate_video",
  "speak",
  "make_music",
  "make_sound",
  "storyboard_generate",
  "storyboard_batch",
  "storyboard_render",
  "storyboard_captions",
]);

const TOOL_KINDS: Record<string, string> = {
  generate_image: "image",
  generate_video: "video",
  speak: "speech",
  speak_cloned: "speech",
  make_music: "music",
  make_sound: "sound",
  storyboard_render: "film",
  storyboard_captions: "captions",
};

/** The kind word a job card is titled with (Image, Speech, ...) in place of the tool's name (`generate_image`). */
export function toolKind(name: string): string | null {
  if (TOOL_KINDS[name]) return TOOL_KINDS[name];
  return name.startsWith("storyboard_") ? "storyboard" : null;
}

/** A tool name a person can read: its kind's word, or the name with spaces for a tool that has none. */
export function toolTitle(t: (key: string, options: { defaultValue: string }) => string, name: string): string {
  const kind = toolKind(name);
  const plain = name.replace(/_/g, " ");
  const fallback = plain.charAt(0).toUpperCase() + plain.slice(1);
  if (!kind) return fallback;
  return t(`studioChat.kind.${kind}`, { defaultValue: kind.charAt(0).toUpperCase() + kind.slice(1) });
}

/**
 * An old Studio thread in Chat (D0230): it has a plan card or a Studio tool call from before the tools moved to the
 * project lead. Returns the last project it worked on (null when it made no project), or null for a plain chat.
 */
export function oldStudioThread(messages: Pick<ChatMessage, "toolCalls" | "studioPlans">[] | undefined): { projectId: string | null } | null {
  let studio = false;
  let projectId: string | null = null;
  for (const message of messages ?? []) {
    if (message.studioPlans?.length) studio = true;
    for (const call of message.toolCalls ?? []) {
      if (call.renderAs !== "studio" && !call.name.startsWith("storyboard_") && !JOB_STARTING_TOOLS.has(call.name)) continue;
      studio = true;
      const id = call.arguments?.project_id ?? call.data?.projectId;
      if (typeof id === "string" && id) projectId = id;
    }
  }
  return studio ? { projectId } : null;
}

/** The job id a job-starting studio tool answer carries, or null. */
export function studioJobId(toolCall: ToolCallInfo): string | null {
  const data = toolCall.data ?? {};
  if (!JOB_STARTING_TOOLS.has(toolCall.name) || data.declined || data.error) return null;
  const id = data.jobId;
  return typeof id === "string" && id ? id : null;
}

/** The reason a studio call was refused before it started (the pre-check, or the tool's own refusal), or null. */
export function refusalReason(toolCall: ToolCallInfo): string | null {
  const error = toolCall.data?.error;
  return toolCall.renderAs === "studio" && !toolCall.running && typeof error === "string" && error ? error : null;
}

export function isFinished(job: Pick<StudioJob, "state">): boolean {
  return ["done", "failed", "cancelled", "interrupted"].includes(job.state);
}

export type MediaKind = "image" | "video" | "audio" | "none";

export function mediaKind(job: Pick<StudioJob, "kind" | "output">): MediaKind {
  if (!job.output || (!job.output.path && !Array.isArray(job.output.tracks))) return "none";
  if (job.kind === "image") return "image";
  if (job.kind === "video") return "video";
  if (job.kind === "voice" || job.kind === "music") return "audio";
  return "none";
}

/** Where "Open in Library" goes for a job. Storyboard jobs open the Projects entry. */
export function libraryTab(job: Pick<StudioJob, "kind" | "output">, toolName?: string): TabId | null {
  if (toolName?.startsWith("storyboard_")) return "storyboard";
  switch (job.kind) {
    case "image":
      return "image-gallery";
    case "video":
      return "video-gallery";
    case "voice":
      return "voice-gallery";
    case "music":
      return "music-library";
    default:
      return null;
  }
}

/** Percent done from the job's own progress, or null when it reports none. */
export function jobPercent(job: Pick<StudioJob, "progress">): number | null {
  const step = job.progress?.step;
  const total = job.progress?.totalSteps;
  if (typeof step !== "number" || typeof total !== "number" || total <= 0) return null;
  return Math.max(0, Math.min(100, Math.round((step / total) * 100)));
}

export function formatSeconds(seconds: number | null | undefined): string | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) return null;
  if (seconds < 90) return `${Math.round(seconds)} s`;
  return `${Math.round(seconds / 60)} min`;
}

export function openAppTab(tab: TabId): void {
  window.dispatchEvent(new CustomEvent(OPEN_TAB_EVENT, { detail: tab }));
}
