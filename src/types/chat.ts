import type { AppSettings } from "./settings";
import type { ModelCapabilities, RuntimeStatus } from "./server";


/**
 * Phase 2.8: rendering hint for tool-call output. Tools that opt in
 * to structured output set this on their result so the UI knows
 * whether to render a table, code block, markdown body, image, or a
 * chart. Tools that don't override `execute_structured` send `null`
 * and the frontend falls back to the legacy collapsible-JSON view.
 */
export type ToolRenderAs = "table" | "code" | "markdown" | "image" | "chart" | "json" | "studio";

/** D-60: one render the chat model asked for, as the plan card lists it. */
export interface StudioPlanItem {
  callId: string;
  tool: string;
  kind: string;
  prompt: string;
  /** The whole prompt when the short one was cut. */
  promptFull?: string | null;
  model?: string | null;
  size?: string | null;
  estimatedSeconds?: number | null;
  /** The time was measured at the model's recommended size, not the size or length asked for. */
  estimateAtRecommended?: boolean;
  peakGb?: number | null;
  /** Input images by file name (or upload: handle). */
  inputs?: string[];
  variations?: number;
  frames?: number;
  steps?: number;
  fps?: number;
  lyrics?: string;
  instrumental?: boolean;
  project?: string | null;
  what?: string;
  force?: boolean;
  preview?: boolean;
  /** Storyboard: shots this generate will work on, or a render will join. */
  shots?: number | null;
  /** S7: a storyboard generate's time per shot and in total, from the Storyboard estimate. */
  estimate?: StudioPlanEstimate | null;
  /** FU-241: the quality tier a single image or clip runs at, what each tier would run, and what was brought down. */
  tier?: StudioTier;
  tierOptions?: Record<StudioTier, { size?: string | null; estimatedSeconds?: number | null }>;
  qualityNotes?: string[];
  /** FU-241 Expert: the installed models the user may pick instead, and the one planned. */
  modelOptions?: { id: string; name: string }[];
  modelId?: string;
}

export type StudioTier = "draft" | "standard" | "final";

/** Seconds are null when unknown (no catalogue time, or a model that is not installed). */
export interface StudioPlanEstimate {
  seconds: number | null;
  basis: "measured" | "estimated" | null;
  peakGb?: number | null;
  totalGb?: number | null;
  /** Plain sentences about models that are not installed. */
  missing: string[];
  imageModel?: string | null;
  videoModel?: string | null;
  shots: { id: string; title: string; still?: number | null; clip?: number | null }[];
  /** Shots past the listed ones (the list stops at 24). */
  moreShots?: number;
}

/** D-60: the plan card. Approval is a click in the app, never chat text. */
export interface StudioPlan {
  planId: string;
  sessionId?: string | null;
  items: StudioPlanItem[];
  memory?: {
    chatModel?: string | null;
    freeGb?: number;
    /** Free memory on the graphics card; null without a card that has its own. */
    gpuFreeGb?: number | null;
    totalGb?: number;
    peakGb?: number | null;
    level?: "ok" | "slower" | "risky";
    advice?: string | null;
    /** The render fits only without the chat model, which the app unloads for it and loads again afterwards. */
    chatUnloads?: boolean;
  } | null;
  status: "pending" | "decided" | "edit" | "unanswered";
  decisions?: Record<string, "approve" | "deny">;
  alwaysAllow?: boolean;
}

/** Where a running job is. `etaSeconds` only when the backend had a basis (`etaBasis`); otherwise elapsed only. */
export interface JobProgress {
  phase?: string | null;
  step?: number | null;
  totalSteps?: number | null;
  elapsedSeconds?: number | null;
  etaSeconds?: number | null;
  /** "project": a paused storyboard batch priced from this project's other takes (S-M1). */
  etaBasis?: "clips" | "steps" | "catalog" | "project" | null;
  /** A storyboard batch: which kind of step is running and its place among that kind ("clip 2 of 4"). */
  kind?: "still" | "clip" | null;
  kindIndex?: number | null;
  kindTotal?: number | null;
  /** A still or clip in a storyboard batch: the denoise step it is on, between the batch's own steps. */
  innerStep?: number | null;
  innerTotal?: number | null;
}

/** D-60: a chat job as the job card polls it (trimmed: paths and short notes). */
export interface StudioJob {
  jobId: string;
  kind: string;
  label: string;
  state: "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted";
  queuePosition?: number;
  progress?: JobProgress;
  /** Seconds a finished job ran. */
  durationSeconds?: number;
  output?: Record<string, unknown>;
  error?: string;
  notes?: string[];
}

export interface ToolCallInfo {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  result: string;
  elapsed: number;
  /** Epoch milliseconds when the call began; absent on sessions saved before this field existed. */
  startedAt?: number | null;
  /** True between the call starting and its result arriving (streamed, never saved). */
  running?: boolean;
  /** Phase 2.8: rendering hint. Null/undefined → JSON fallback. */
  renderAs?: ToolRenderAs | null;
  /** Phase 2.8: structured payload matching the renderAs shape. */
  data?: Record<string, unknown> | null;
}

export interface CitationInfo {
  docId: string;
  docName: string;
  chunkIndex: number;
  page?: number | null;
  preview: string;
}

export type ChatStreamPhase = "prompt_eval" | "finishing_stopped" | "generating";

/**
 * Phase 2.5: one alternate response generated by a different model
 * for the same prompt. Stored on the assistant message it siblings
 * so the chat thread can render primary + variants together.
 */
export interface ChatMessageVariant {
  modelRef: string;
  modelName: string;
  text: string;
  reasoning?: string | null;
  // Forward declare to avoid a circular ../types import; the consumer of
  // this field always has the full GenerationMetrics shape on hand.
  metrics?: import("../types").GenerationMetrics | null;
  generatedAt?: string;
}

/**
 * Phase 3.3: per-token logprob entry. Mirrors the OpenAI-spec
 * `logprobs.content[]` shape. Top-k alternatives let the hover
 * popover show what the model nearly said instead.
 */
export interface TokenLogprob {
  token: string | null;
  logprob: number | null;
  alternatives: Array<{ token: string | null; logprob: number | null }>;
}

export interface ChatPanicSignal {
  /** User-visible panic message from the backend. */
  message: string;
  /** Available RAM (GB) sampled at panic emission. */
  availableGb?: number;
  /** Combined memory pressure percentage at panic emission. */
  pressurePercent?: number;
}

export interface ChatThermalWarning {
  /** Reported thermal state from backend ("moderate" | "critical"). */
  state: "moderate" | "critical";
  /** User-visible thermal message from backend. */
  message: string;
}

/** Advice about a busy machine (a heavy job is running, or memory would run short). Never a refusal. */
export interface BusyAdvice {
  level: "ok" | "slower" | "risky";
  /** Plain-English sentence naming the running job and the numbers; empty at "ok". */
  message: string;
  /** The same sentence as a key and its figures (`busyText` words it); an older backend sends none. */
  say?: import("../utils/saidText").Say;
  jobs: Array<{ kind: string | null; label: string; source: string }>;
  combinedPeakGb: number;
  totalGb: number;
  availableGb: number;
  footprintGb: number;
}

export interface ChatMessage {
  /** Unique in its thread; a reply's is its message's with "-reply". Absent when the backend never had the message. */
  id?: string;
  role: "user" | "assistant";
  text: string;
  /** Epoch milliseconds when the message was sent (assistant: when it finished); absent on old sessions. */
  createdAt?: number | null;
  /** Its pictures: the names of their files beside the chat, or `data:` addresses while only this window has them. */
  images?: string[];
  reasoning?: string;
  reasoningDone?: boolean | null;
  metrics?: import("../types").GenerationMetrics | null;
  toolCalls?: ToolCallInfo[];
  citations?: CitationInfo[];
  /** The reply is not whole: the user stopped it, it failed, or it ran on and was ended. Absent on a finished one. */
  cut?: { reason: "stopped" | "failed" | "runaway"; detail?: string } | null;
  /** D-60: plan cards shown in this turn (studio tools). */
  studioPlans?: StudioPlan[];
  /** FU-191: a message the app wrote for a Keep going run (shown apart from the user's own messages). */
  keepGoing?: { runId?: string | null; nudge?: number | null; cap?: number | null; why?: string | null } | null;
  /**
   * Live phase tracker for the streaming assistant message (Phase 2.0).
   * Cleared once the message finalises via the backend's done event. Used
   * to render an explicit prompt-processing indicator before the first
   * token arrives instead of a blank flashing cursor.
   */
  streamPhase?: ChatStreamPhase | null;
  /**
   * Phase 2.0.5-G: panic signal emitted mid-stream when system memory
   * crosses critical thresholds. Renders a non-blocking warning banner
   * so the user can decide whether to cancel before the host wedges.
   */
  panic?: ChatPanicSignal | null;
  /**
   * Phase 2.0.5-I: thermal pressure warning emitted mid-stream when
   * the host is throttling. Renders a non-blocking warning banner.
   */
  thermalWarning?: ChatThermalWarning | null;
  /** A heavy job was running (or memory was tight) when this turn started; shown above the composer. */
  busyAdvice?: BusyAdvice | null;
  /** Phase 2.5: alternate responses from other models for the same prompt. */
  variants?: ChatMessageVariant[];
  /**
   * Phase 3.3: cumulative per-token logprobs captured during streaming
   * when the request had `logprobs: N` set. Only populated for
   * llama-server; MLX worker passthrough is a follow-up.
   */
  tokenLogprobs?: TokenLogprob[];
}

export interface SessionDocument {
  id: string;
  filename: string;
  originalName: string;
  sizeBytes: number;
  chunkCount: number;
  uploadedAt: string;
}

export type ChatThinkingMode = "off" | "auto";
export type ChatReasoningEffort = "low" | "medium" | "high";

export interface ChatSession {
  id: string;
  title: string;
  documents?: SessionDocument[];
  updatedAt: string;
  pinned?: boolean;
  model: string;
  modelRef?: string | null;
  canonicalRepo?: string | null;
  modelSource?: string | null;
  modelPath?: string | null;
  modelBackend?: string | null;
  thinkingMode?: ChatThinkingMode | null;
  reasoningEffort?: ChatReasoningEffort | null;
  cacheLabel: string;
  cacheStrategy?: string | null;
  cacheBits?: number | null;
  fp16Layers?: number | null;
  fusedAttention?: boolean | null;
  fitModelInMemory?: boolean | null;
  contextTokens?: number | null;
  speculativeDecoding?: boolean | null;
  dflashDraftModel?: string | null;
  treeBudget?: number | null;
  /**
   * Phase 2.4: when this session was forked from another, the source
   * session's id. Sidebar reads this to render a fork-relationship
   * hint and the future merge/diff features key off it.
   */
  parentSessionId?: string | null;
  /** Phase 2.4: index of the last message copied from the parent. */
  forkedAtMessageIndex?: number | null;
  messages: ChatMessage[];
  /** How many messages the backend has. It lists a chat without them (PF-5); this and the next two are not saved. */
  messageCount?: number;
  /** Another value after each change of the chat. `shownRev`: the one that `messages` was read at. */
  rev?: string;
  shownRev?: string;
  /** The saved messages were not read yet: `messages` has only what this window added since. */
  unread?: boolean;
}

export interface CreateSessionResponse {
  session: ChatSession;
}

export interface UpdateSessionPayload {
  title?: string;
  model?: string | null;
  modelRef?: string | null;
  canonicalRepo?: string | null;
  modelSource?: string | null;
  modelPath?: string | null;
  modelBackend?: string | null;
  thinkingMode?: ChatThinkingMode | null;
  reasoningEffort?: ChatReasoningEffort | null;
  pinned?: boolean | null;
  cacheStrategy?: string | null;
  cacheBits?: number | null;
  fp16Layers?: number | null;
  fusedAttention?: boolean | null;
  fitModelInMemory?: boolean | null;
  contextTokens?: number | null;
  speculativeDecoding?: boolean | null;
  dflashDraftModel?: string | null;
  treeBudget?: number | null;
  /** The id of one message to delete. The whole thread is never sent: more may be saved than this window shows. */
  deleteMessage?: string;
  /** Undo of deleteMessage: the message as it was, and the ids of those before it, in order. */
  restoreMessage?: { message: ChatMessage; before: string[] };
}

export interface GeneratePayload {
  sessionId?: string;
  title?: string;
  prompt: string;
  /** The new message's id. */
  messageId?: string;
  /** Retry: the id of the message this one is sent instead of, then those of the ones after it that this window
   * shows. They stay saved until the new reply has words; a message not listed stays for good. */
  replaces?: string[];
  images?: string[];
  modelRef?: string;
  modelName?: string;
  canonicalRepo?: string;
  source?: string;
  path?: string;
  backend?: string;
  thinkingMode?: ChatThinkingMode;
  reasoningEffort?: ChatReasoningEffort;
  systemPrompt?: string;
  temperature?: number;
  maxTokens?: number;
  // Phase 2.2: full sampler chain. None means "use backend default".
  // llama-server applies all of these natively; mlx-lm uses what its
  // make_sampler signature supports (top_p, top_k, min_p) and silently
  // ignores the rest.
  topP?: number;
  topK?: number;
  minP?: number;
  repeatPenalty?: number;
  seed?: number;
  mirostatMode?: 0 | 1 | 2;
  mirostatTau?: number;
  mirostatEta?: number;
  // Modern anti-repetition / variety samplers (tier 2). llama-server
  // applies all; mlx-lm applies XTC via make_sampler and ignores DRY.
  xtcProbability?: number;
  xtcThreshold?: number;
  dryMultiplier?: number;
  jsonSchema?: Record<string, unknown>;
  /**
   * Phase 3.3: when set, asks llama-server to return top-k logprobs
   * per token. Bandwidth cost is non-trivial — gate via the advanced
   * mode setting, not a per-turn chip.
   */
  logprobs?: number;
  cacheBits?: number;
  fp16Layers?: number;
  fusedAttention?: boolean;
  cacheStrategy?: string;
  fitModelInMemory?: boolean;
  contextTokens?: number;
  speculativeDecoding?: boolean;
  /** llama.cpp: the Vision launch setting a reload for this turn keeps. */
  vision?: boolean;
  // Agent tool-use
  enableTools?: boolean;
  availableTools?: string[];
  /** D-62: offer the skills switched on in Settings (names in the prompt, load_skill for the text). */
  skills?: boolean;
  /**
   * Phase 2.12: when true, the model selectors in this payload override
   * the loaded runtime for THIS turn only — the session's stored
   * `modelRef` / `model` / `modelSource` etc. are not updated, so the
   * thread reverts to its default model on the next plain message.
   */
  oneTurnOverride?: boolean;
  /** Sent from a voice call; its Thinking Off is not saved to the thread. */
  voiceTurn?: boolean;
}

/**
 * Phase 2.2: per-thread sampler override blob. Stored in localStorage
 * keyed by session id. useChat reads it when assembling stream payloads;
 * the SamplerPanel writes it back when the user adjusts a slider.
 */
export interface SamplerOverrides {
  topP?: number | null;
  topK?: number | null;
  minP?: number | null;
  repeatPenalty?: number | null;
  seed?: number | null;
  mirostatMode?: 0 | 1 | 2 | null;
  mirostatTau?: number | null;
  mirostatEta?: number | null;
  xtcProbability?: number | null;
  xtcThreshold?: number | null;
  dryMultiplier?: number | null;
  /**
   * Phase 2.2: opt-in constrained decoding. Raw JSON-schema text the
   * user typed in the SamplerPanel. Parsed at send-time and forwarded
   * as `jsonSchema` on the GenerateRequest. Stored as raw text rather
   * than a parsed object so we can round-trip user edits even when
   * the schema is mid-type and not valid JSON yet.
   */
  jsonSchemaText?: string | null;
}

export interface GenerateResponse {
  session: ChatSession;
  assistant: ChatMessage;
  runtime: RuntimeStatus;
  advice?: BusyAdvice | null;
}


// ---------------------------------------------------------------------------
// UI-helper types — not API payload shapes, kept here so the chat domain
// owns its complete vocabulary (server payload + UI representation).
// ---------------------------------------------------------------------------

export interface ChatModelOption {
  key: string;
  label: string;
  detail: string;
  group: string;
  model: string;
  modelRef: string;
  canonicalRepo?: string | null;
  source: string;
  path?: string | null;
  backend: string;
  paramsB?: number;
  sizeGb?: number;
  contextWindow?: string;
  format?: string;
  quantization?: string;
  maxContext?: number | null;
  /** From the library scan: false when an MLX checkpoint has no MTP weights (MTPLX cannot run it). */
  mtpHeads?: boolean | null;
  /** GGUF: a vision projector (mmproj) is on disk beside it, so the Vision launch setting applies. */
  visionProjector?: boolean | null;
  /** Phase 2.11: typed capabilities resolved from catalog tags + ref. */
  capabilities?: ModelCapabilities | null;
}

export interface DataDirRestartPrompt {
  migration: {
    copied: string[];
    skipped: string[];
    kept?: string[];
    leftBehind?: string[];
    from: string;
    to: string;
  } | null;
}

export type SettingsDraft = {
  modelDirectories: AppSettings["modelDirectories"];
  preferredServerPort: number;
  allowRemoteConnections: boolean;
  requireApiAuth: boolean;
  remoteProviders: AppSettings["remoteProviders"];
  huggingFaceToken: string;
  hasHuggingFaceToken: boolean;
  huggingFaceTokenMasked: string;
  dataDirectory: string;
  imageOutputsDirectory: string;
  videoOutputsDirectory: string;
  // FU-042 — persisted UI locale. ``"system"`` (default) auto-detects.
  locale: string;
  // FU-042 — clock format override. ``"system"`` honours locale default.
  clockFormat: "system" | "12h" | "24h";
};

/** FU-191: a chat's Keep going run as the backend reports it. */
export type KeepGoingState = "armed" | "running" | "waiting" | "stopped";
export type KeepGoingPhase = KeepGoingState | "turn" | "awaiting_approval" | "nudging" | "waiting_job" | "gpu_swap";

export type KeepGoingGpuMode = "auto" | "always" | "never";

export interface KeepGoingRun {
  runId: string;
  sessionId: string;
  state: KeepGoingState;
  phase: KeepGoingPhase;
  nudges: number;
  cap: number;
  goal: string;
  projectId: string | null;
  startedAt: number;
  updatedAt: number;
  noProgress: number;
  stopCode: string | null;
  stopReason: string | null;
  stopDetail: string | null;
  stoppedAt: number | null;
  resumable: boolean;
  grant: { mode: "auto" | "manual"; until: number | null; secondsLeft: number | null } | null;
  /** How a stopped run worked (its grant ends when it stops); null once the app was closed since. */
  lastGrant?: { mode: "auto" | "manual"; hours: number | null } | null;
  gpuMode: KeepGoingGpuMode;
  /** The run's job: the lead's whole film, or "Do the rest for me" (the steps not done, a stop before Export). */
  job?: "lead" | "rest";
  /** "Do the rest for me": the step it was on when it stopped, to see when that is done (SF-20). */
  step?: string | null;
  /** Phase 2: the chat model is unloaded around a render (unloading, rendering, reloading). */
  swapPhase?: "unloading" | "rendering" | "reloading" | null;
  /** FU-207: a waited job with no progress for this many minutes stops the run (job_stalled). */
  stallMinutes?: number;
  /** FU-207: the job a turn or the run waits on now, and for how long it has shown no progress. */
  waitingOn?: { jobId: string; label: string; since: number; minutes: number } | null;
  turnRunning: boolean;
  pendingPlans: number;
  messageCount: number;
}
