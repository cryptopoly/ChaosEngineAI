/**
 * Chat-domain API endpoints.
 *
 * Sessions CRUD, message variants (Phase 2.5), Delve critique
 * (Phase 3.6), thread fork (Phase 2.4), generate + cancel +
 * generateChatStream (with phase / panic / thermal / logprobs
 * callbacks), session document upload / list / delete.
 *
 * Re-exported from ``./index`` so existing
 * ``import { generateChatStream } from "../api"`` paths keep working.
 *
 * Extracted from ``api.ts`` as part of the v0.8.0 refactor.
 */

import i18next from "i18next";
import { apiFetch, fetchJson, patchJson, postJson, readErrorDetail } from "./index";
import { requestFailedText } from "./requestErrors";
import { WHOLE_REPLY_MS, watchForSilence } from "./replySilence";
import type {
  BusyAdvice,
  ChatSession,
  CreateSessionResponse,
  GeneratePayload,
  GenerateResponse,
  StudioJob,
  StudioPlan,
  ToolCallInfo,
  UpdateSessionPayload,
} from "../types";

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

export async function createSession(title?: string): Promise<ChatSession> {
  const result = await postJson<CreateSessionResponse>("/api/chat/sessions", { title });
  return result.session;
}

/** A chat with all its messages: the workspace lists chats without them. */
export async function getChat(sessionId: string): Promise<ChatSession> {
  return (await fetchJson<CreateSessionResponse>(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, 60000)).session;
}

/** The ids of the chats with these words in the title, a message or its reasoning, whatever the case. */
export async function searchChats(words: string): Promise<string[]> {
  return (await postJson<{ ids: string[] }>("/api/chat/search", { words })).ids;
}

/**
 * Phase 2.5: generate a sibling variant for an assistant message
 * using a different (currently-loaded) model. Returns the updated
 * session payload with `messages[messageIndex].variants` populated.
 */
export async function addMessageVariant(
  sessionId: string,
  payload: {
    messageIndex: number;
    /** Goes before the position: more may be saved than this window shows. The same for a review and a fork. */
    messageId: string;
    modelRef: string;
    modelName: string;
    canonicalRepo?: string | null;
    source?: string;
    path?: string;
    backend?: string;
    maxTokens?: number;
    temperature?: number;
  },
): Promise<ChatSession> {
  const result = await postJson<CreateSessionResponse>(
    `/api/chat/sessions/${encodeURIComponent(sessionId)}/variants`,
    payload,
    WHOLE_REPLY_MS,
  );
  return result.session;
}

/**
 * Phase 3.6: ask the loaded model to re-read an assistant message
 * with a critic's framing and produce a Critique / Revised answer
 * pair. Result attaches as a "Delve critique" variant on the
 * message so the frontend's existing variant card surfaces it.
 */
export async function delveMessage(
  sessionId: string,
  messageIndex: number,
  messageId: string,
): Promise<ChatSession> {
  const result = await postJson<CreateSessionResponse>(
    `/api/chat/sessions/${encodeURIComponent(sessionId)}/delve/${messageIndex}`,
    { messageId },
    WHOLE_REPLY_MS,
  );
  return result.session;
}

/**
 * Phase 2.4: fork an existing thread at a specific message index.
 * Returns the new session, which the caller swaps active to so the
 * user can continue divergently. Parent linkage is preserved on
 * `parentSessionId` + `forkedAtMessageIndex`.
 */
export async function forkChatSession(
  sourceSessionId: string,
  forkAtMessageIndex: number,
  messageId: string,
  title?: string,
): Promise<ChatSession> {
  const result = await postJson<CreateSessionResponse>(
    `/api/chat/sessions/${encodeURIComponent(sourceSessionId)}/fork`,
    { forkAtMessageIndex, messageId, title },
  );
  return result.session;
}

export async function updateSession(sessionId: string, payload: UpdateSessionPayload): Promise<ChatSession> {
  const result = await patchJson<CreateSessionResponse>(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, payload);
  return result.session;
}

export async function deleteSession(sessionId: string): Promise<void> {
  const response = await apiFetch(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response, i18next.t("errors:request.deleteFailed", { defaultValue: "Delete failed with status {status}", status: String(response.status) })));
  }
}

// ---------------------------------------------------------------------------
// Generate / cancel / streaming
// ---------------------------------------------------------------------------

export type ChatStreamPhase = "prompt_eval" | "finishing_stopped" | "generating";

/** Why a streamed reply failed, for what the page does next. */
export interface ReplyFailure {
  /**
   * "refused": the message was not taken, nothing of it is saved. "failed": the backend says why. "cut": the stream
   * closed before the reply ended. "silent": nothing came for too long.
   */
  kind: "refused" | "failed" | "cut" | "silent";
  /** The model whose engine ended by itself, so it is no longer loaded. */
  modelStopped?: string;
  /** The thread and the runtime as they are now, when the backend could still say. */
  session?: ChatSession;
  runtime?: GenerateResponse["runtime"];
}

export interface StreamCallbacks {
  onToken: (token: string) => void;
  onReasoning?: (reasoning: string) => void;
  onReasoningDone?: () => void;
  onCancelled?: () => void;
  /**
   * Phase transition signal (Phase 2.0). Backend emits `prompt_eval`
   * immediately when generation begins, then `generating` (with a
   * `ttftSeconds` measurement) the moment the model produces its first
   * token or reasoning fragment. Use this to render an explicit
   * "Processing prompt..." indicator instead of a blank flashing cursor.
   * `finishing_stopped` comes while the model still ends a stopped reply,
   * and the phase from before it again when that is over.
   */
  onPhase?: (phase: ChatStreamPhase, ttftSeconds?: number) => void;
  /**
   * Phase 2.0.5-G: mid-stream panic signal. Backend emits at most once
   * per turn when memory crosses critical floors (free < 0.5 GB OR
   * pressure > 96%). Stream continues; user decides whether to cancel.
   */
  onPanic?: (signal: { message: string; availableGb?: number; pressurePercent?: number }) => void;
  /**
   * Phase 2.0.5-I: mid-stream thermal warning. Backend emits when host
   * is actively thermally throttling. Stream continues.
   */
  onThermalWarning?: (signal: { state: "moderate" | "critical"; message: string }) => void;
  /**
   * Phase 3.3: per-token logprob batches. The backend forwards
   * llama-server's `logprobs.content` shape verbatim — each entry has
   * the chosen token + top-k alternatives. Only fires when the request
   * had `logprobs: N` set.
   */
  onTokenLogprobs?: (entries: Array<{
    token: string | null;
    logprob: number | null;
    alternatives: Array<{ token: string | null; logprob: number | null }>;
  }>) => void;
  /** The machine is busy or tight on memory: emitted once, before the first token, only when not "ok". */
  onAdvice?: (advice: BusyAdvice) => void;
  /** A tool finished (streamed as it happens, so studio job cards show before the turn ends). */
  onToolCallResult?: (toolCall: ToolCallInfo) => void;
  /** A tool began (a running card with its start time) and, for a long wait, a progress snapshot of its job. */
  onToolCallStart?: (toolCall: ToolCallInfo) => void;
  onToolCallProgress?: (progress: { id: string; name: string; data: Record<string, unknown> }) => void;
  /** D-60: the model asked for renders; the plan card waits for the user's click. */
  onStudioPlan?: (plan: StudioPlan) => void;
  onStudioPlanResolved?: (plan: StudioPlan) => void;
  /** The chats cannot be written to disk (it may be full). Said once, with the reply that met it first. */
  onNotSaved?: () => void;
  onDone: (response: GenerateResponse) => void;
  onError: (error: string, failure: ReplyFailure) => void;
}

/** Busy-machine advice for loading a model of this size (or starting a Studio job); null when unreadable.
 * ``replacesChat``: a chat model load, which unloads the chat models loaded now, so their memory is not in use. */
export async function fetchBusyAdvice(
  footprintGb?: number | null,
  { replacesChat = false }: { replacesChat?: boolean } = {},
): Promise<BusyAdvice | null> {
  const search = new URLSearchParams();
  if (footprintGb != null && footprintGb > 0) search.set("footprintGb", String(footprintGb));
  if (replacesChat) search.set("replacesChat", "true");
  const query = search.toString() ? `?${search.toString()}` : "";
  try {
    const result = await fetchJson<{ advice: BusyAdvice | null }>(`/api/busy-advice${query}`, 5000);
    return result.advice ?? null;
  } catch {
    return null;
  }
}

/**
 * Ask the backend to cancel an in-flight chat generation. The streaming loop
 * checks this flag between events and stops within ~one tick, persisting
 * whatever output has accumulated. Safe to call when no generation is active.
 */
export async function cancelChatGeneration(sessionId: string): Promise<{ sessionId: string; cancelled: boolean; wasActive: boolean }> {
  return await postJson<{ sessionId: string; cancelled: boolean; wasActive: boolean }>(
    `/api/chat/generate/${encodeURIComponent(sessionId)}/cancel`,
    {},
    10000,
  );
}

export async function generateChatStream(
  payload: GeneratePayload,
  callbacks: StreamCallbacks,
  abortSignal?: AbortController,
): Promise<void> {
  const controller = abortSignal ?? new AbortController();
  // The Stop button aborts this same controller, so an abort alone does not mean the time ran out.
  let timedOut = false;
  const silence = watchForSilence(() => {
    timedOut = true;
    controller.abort();
  });
  let taken = false; // the backend took the message
  let ended = false; // the reply said how it ended

  try {
    const response = await apiFetch("/api/chat/generate/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!response.ok) {
      callbacks.onError(await readErrorDetail(response, requestFailedText(response.status)), { kind: "refused" });
      return;
    }
    taken = true;
    silence.heard(false);

    const reader = response.body?.getReader();
    if (!reader) {
      callbacks.onError(i18next.t("errors:request.streamNotSupported", { defaultValue: "Streaming not supported" }), { kind: "cut" });
      return;
    }

    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const line of lines) {
        if (line.startsWith(":")) silence.stillWorking();
        if (!line.startsWith("data: ")) continue;
        const jsonStr = line.slice(6).trim();
        if (!jsonStr) continue;

        try {
          const event = JSON.parse(jsonStr);
          silence.heard(Boolean(event.token || event.reasoning || event.reasoningDone || event.tokenLogprobs));
          if (event.notSaved) callbacks.onNotSaved?.();
          if (event.error) {
            const errDetail = typeof event.error === "string"
              ? event.error
              : event.error?.detail ?? event.error?.message ?? JSON.stringify(event.error);
            ended = true;
            callbacks.onError(errDetail, {
              kind: "failed",
              modelStopped: typeof event.modelStopped === "string" ? event.modelStopped : undefined,
              session: event.session ?? undefined,
              runtime: event.runtime ?? undefined,
            });
            return;
          }
          if (event.token) {
            callbacks.onToken(event.token);
          }
          if (event.reasoning) {
            callbacks.onReasoning?.(event.reasoning);
          }
          if (event.reasoningDone) {
            callbacks.onReasoningDone?.();
          }
          if (event.advice && typeof event.advice === "object" && typeof event.advice.message === "string") {
            callbacks.onAdvice?.(event.advice as BusyAdvice);
          }
          if (event.cancelled) {
            ended = true;
            callbacks.onCancelled?.();
          }
          if (event.toolCallStart && typeof event.toolCallStart === "object") {
            const tc = event.toolCallStart;
            callbacks.onToolCallStart?.({
              id: String(tc.id ?? ""),
              name: String(tc.name ?? "tool"),
              arguments: coerceToolArguments(tc.arguments),
              result: "",
              elapsed: 0,
              startedAt: typeof tc.startedAt === "number" ? tc.startedAt : null,
              running: true,
            });
          }
          if (event.toolCallProgress && typeof event.toolCallProgress === "object" && event.toolCallProgress.data) {
            const tp = event.toolCallProgress;
            callbacks.onToolCallProgress?.({ id: String(tp.id ?? ""), name: String(tp.name ?? "tool"), data: tp.data });
          }
          if (event.toolCallResult && typeof event.toolCallResult === "object") {
            const tc = event.toolCallResult;
            callbacks.onToolCallResult?.({
              id: String(tc.id ?? ""),
              name: String(tc.name ?? "tool"),
              arguments: tc.arguments && typeof tc.arguments === "object" ? tc.arguments : {},
              result: String(tc.result ?? ""),
              elapsed: typeof tc.elapsed === "number" ? tc.elapsed : 0,
              startedAt: typeof tc.startedAt === "number" ? tc.startedAt : null,
              renderAs: tc.renderAs ?? null,
              data: tc.data ?? null,
            });
          }
          if (event.studioPlan && Array.isArray(event.studioPlan.items)) {
            callbacks.onStudioPlan?.(event.studioPlan as StudioPlan);
          }
          if (event.studioPlanResolved && Array.isArray(event.studioPlanResolved.items)) {
            callbacks.onStudioPlanResolved?.(event.studioPlanResolved as StudioPlan);
          }
          if (event.phase === "prompt_eval" || event.phase === "finishing_stopped" || event.phase === "generating") {
            const ttft = typeof event.ttftSeconds === "number" ? event.ttftSeconds : undefined;
            callbacks.onPhase?.(event.phase, ttft);
          }
          if (event.panic === true && typeof event.message === "string") {
            callbacks.onPanic?.({
              message: event.message,
              availableGb: typeof event.availableGb === "number" ? event.availableGb : undefined,
              pressurePercent: typeof event.pressurePercent === "number" ? event.pressurePercent : undefined,
            });
          }
          if (event.thermalWarning === true && typeof event.message === "string"
              && (event.state === "moderate" || event.state === "critical")) {
            callbacks.onThermalWarning?.({
              state: event.state,
              message: event.message,
            });
          }
          if (Array.isArray(event.tokenLogprobs) && event.tokenLogprobs.length > 0) {
            callbacks.onTokenLogprobs?.(event.tokenLogprobs);
          }
          if (event.done) {
            ended = true;
            callbacks.onDone({
              session: event.session,
              assistant: event.assistant,
              runtime: event.runtime,
            });
          }
        } catch {
          // Malformed JSON chunk, skip
        }
      }
    }
    // A backend that dies, or a proxy that gives up, closes the stream like this: the reply is not whole (SC-5).
    if (!ended) callbacks.onError(i18next.t("errors:request.streamClosed", { defaultValue: "The stream closed early" }), { kind: "cut" });
  } catch (err) {
    if (ended) return; // the connection broke after the reply had ended
    if (err instanceof DOMException && err.name === "AbortError") {
      // Stop used to land here too and every stopped reply raised "Chat error: Streaming timed out".
      if (timedOut) callbacks.onError(i18next.t("errors:request.streamTimeout", { defaultValue: "Streaming timed out" }), { kind: "silent" });
      else callbacks.onCancelled?.();
    } else {
      callbacks.onError(err instanceof Error ? err.message : i18next.t("errors:request.streamUnknown", { defaultValue: "Unknown streaming error" }), { kind: taken ? "cut" : "refused" });
    }
  } finally {
    silence.stop();
  }
}

// ---------------------------------------------------------------------------
// D-60: studio tools in Chat (plan decisions, job cards)
// ---------------------------------------------------------------------------

export interface StudioPlanDecisionBody {
  decisions: Record<string, "approve" | "deny">;
  edit?: boolean;
  /** FU-241: the quality picked on the card, and whether it stays for the rest of this chat. */
  tier?: "draft" | "standard" | "final";
  keepTier?: boolean;
  /** Expert fields per call id: width, height, steps, seed, fps, model. */
  overrides?: Record<string, Record<string, string | number>>;
}

/** What a single render would run and cost with these Expert fields typed in (size, frames, fps, steps, time). */
export interface StudioPrice {
  model?: string | null;
  size?: string | null;
  frames?: number | null;
  fps?: number | null;
  steps?: number | null;
  estimatedSeconds?: number | null;
}

export async function priceStudioRender(tool: string, args: Record<string, unknown>): Promise<StudioPrice> {
  return postJson<StudioPrice>("/api/chat/studio/price", { tool, arguments: args }, 10000);
}

export async function decideStudioPlan(planId: string, body: StudioPlanDecisionBody): Promise<void> {
  await postJson(`/api/chat/studio/plans/${encodeURIComponent(planId)}/decision`, body, 10000);
}

/** S-J: whether a chat's studio turn still runs (it goes on after a window reload) and the cards it waits on. */
export interface StudioTurn {
  sessionId: string;
  running: boolean;
  plans: StudioPlan[];
  /** FU-208: the reply so far while the turn runs (the same events the stream carries, folded). */
  partial?: { text: string; reasoning: string; toolCalls: ToolCallInfo[] } | null;
}

export async function fetchStudioTurn(sessionId: string): Promise<StudioTurn> {
  return fetchJson<StudioTurn>(`/api/chat/studio/sessions/${encodeURIComponent(sessionId)}/turn`, 10000);
}

export async function fetchStudioJob(jobId: string): Promise<StudioJob> {
  const result = await fetchJson<{ job: StudioJob }>(`/api/chat/studio/jobs/${encodeURIComponent(jobId)}`, 10000);
  return result.job;
}

export async function cancelStudioJob(jobId: string): Promise<StudioJob> {
  const result = await postJson<{ job: StudioJob }>(`/api/chat/studio/jobs/${encodeURIComponent(jobId)}/cancel`, {}, 10000);
  return result.job;
}

/** The file a finished chat job made, as a Blob (the route needs the bearer token). */
export async function fetchStudioJobMedia(jobId: string, track = 0): Promise<Blob> {
  const response = await apiFetch(`/api/chat/studio/jobs/${encodeURIComponent(jobId)}/media?track=${track}`);
  if (!response.ok) {
    throw new Error(await readErrorDetail(response, i18next.t("errors:request.fileFailed", { defaultValue: "Loading the file failed with status {status}", status: String(response.status) })));
  }
  return await response.blob();
}

// ---------------------------------------------------------------------------
// Session documents (RAG attachments)
// ---------------------------------------------------------------------------

export interface SessionDocument {
  id: string;
  filename: string;
  originalName: string;
  sizeBytes: number;
  chunkCount: number;
  uploadedAt: string;
}

/** The document has no text the model could read: it is empty, or a scan. */
export class DocumentWithoutText extends Error {}

export async function uploadSessionDocument(sessionId: string, file: File): Promise<SessionDocument> {
  const formData = new FormData();
  formData.append("file", file);
  const response = await apiFetch(`/api/chat/sessions/${encodeURIComponent(sessionId)}/documents`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    const refused = await response.clone().json().catch(() => null);
    if (refused?.detail?.code === "noText") throw new DocumentWithoutText(refused.detail.message);
    throw new Error(await readErrorDetail(response, i18next.t("errors:request.uploadFailed", { defaultValue: "Upload failed with status {status}", status: String(response.status) })));
  }
  const result = await response.json();
  return result.document;
}

export async function deleteSessionDocument(sessionId: string, docId: string): Promise<void> {
  const response = await apiFetch(`/api/chat/sessions/${encodeURIComponent(sessionId)}/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(await readErrorDetail(response, i18next.t("errors:request.deleteFailed", { defaultValue: "Delete failed with status {status}", status: String(response.status) })));
  }
}

/** A start event carries the arguments as the model wrote them: a JSON string or an object. */
function coerceToolArguments(raw: unknown): Record<string, unknown> {
  if (raw && typeof raw === "object" && !Array.isArray(raw)) return raw as Record<string, unknown>;
  if (typeof raw === "string" && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as Record<string, unknown>;
    } catch {
      // not JSON: shown as no arguments until the result arrives
    }
  }
  return {};
}
