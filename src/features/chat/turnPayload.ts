/**
 * What a chat message asks of the backend: the model it needs, how that is loaded, and the request of its reply. Nothing
 * here reads or changes the page: `useChat` hands in what it has.
 */
import type {
  ChatMessage, ChatReasoningEffort, ChatSession, ChatThinkingMode, GeneratePayload, LaunchPreferences, LoadedModel,
  ModelVariant, SamplerOverrides, TabId, WarmModel,
} from "../../types";
import type { ChatRuntimeProfile } from "../../utils/chatRuntime";
import type { KvStrategyOverride } from "./kvStrategyOverride";
import { samplerPayload } from "./samplerOverrides";

/** A model load as a page asks for it. What is left out comes from the launch settings. */
export interface LoadModelRequest {
  modelRef: string;
  modelName?: string;
  canonicalRepo?: string | null;
  source?: string;
  backend?: string;
  path?: string;
  /** The page to open once it is loaded. */
  nextTab?: TabId;
  busyLabel?: string;
  cacheBits?: number;
  fp16Layers?: number;
  fusedAttention?: boolean;
  cacheStrategy?: string;
  fitModelInMemory?: boolean;
  contextTokens?: number;
  speculativeDecoding?: boolean;
  treeBudget?: number;
  kvBudget?: number;
  vision?: boolean;
}

export const VOICE_CALL_PROMPT =
  "You are talking with the user by voice and your reply will be read aloud. " +
  "Answer in short, natural spoken sentences. Do not use markdown, lists, tables, code blocks or emoji " +
  "unless the user asks for them.";

/** The model a chat's messages go to. */
export interface TurnModel {
  modelRef: string;
  modelName: string;
  canonicalRepo?: string;
  source: string;
  path?: string;
  backend: string;
}

/** The chat's own model, else the loaded one, else the first of the catalogue. */
export function turnModel(
  chat: ChatSession | null | undefined, loaded: LoadedModel | null, first: ModelVariant | null,
): TurnModel | null {
  if (chat?.modelRef) {
    return {
      modelRef: chat.modelRef,
      modelName: chat.model,
      canonicalRepo: chat.canonicalRepo ?? undefined,
      source: chat.modelSource ?? "catalog",
      path: chat.modelPath ?? undefined,
      backend: chat.modelBackend ?? "auto",
    };
  }
  if (loaded) {
    return {
      modelRef: loaded.ref,
      modelName: loaded.name,
      canonicalRepo: loaded.canonicalRepo ?? undefined,
      source: loaded.source,
      path: loaded.path ?? undefined,
      backend: loaded.backend,
    };
  }
  return first && { modelRef: first.id, modelName: first.name, canonicalRepo: first.repo, source: "catalog", backend: first.backend };
}

/** A chat may name the loaded model by another of its names. */
export function isLoaded(model: TurnModel | null, loaded: LoadedModel | null): boolean {
  const names = [loaded?.ref, loaded?.canonicalRepo, loaded?.runtimeTarget, loaded?.path];
  return [model?.modelRef, model?.canonicalRepo, model?.path].some((name) => name && names.includes(name));
}

/** The launch settings that a load and a reply both name. */
function runtimeSettings(profile: ChatRuntimeProfile) {
  return {
    cacheBits: profile.cacheBits,
    fp16Layers: profile.fp16Layers,
    fusedAttention: profile.fusedAttention,
    cacheStrategy: profile.cacheStrategy,
    fitModelInMemory: profile.fitModelInMemory,
    contextTokens: profile.contextTokens,
    speculativeDecoding: profile.speculativeDecoding,
    treeBudget: profile.treeBudget,
    vision: profile.vision,
  };
}

export function loadRequest(model: TurnModel, profile: ChatRuntimeProfile): LoadModelRequest {
  return { ...model, ...runtimeSettings(profile) };
}

/** What a chat has of its own, kept in this browser. */
export interface ChatOverrides {
  temperature: number | null;
  reasoningEffort: ChatReasoningEffort | undefined;
  samplers: SamplerOverrides;
  kvStrategy: KvStrategyOverride | null;
  skills: boolean;
}

export interface Turn {
  sessionId: string;
  title: string | undefined;
  prompt: string;
  messageId: string;
  /** Retry: the message sent once more, and those after it. */
  replaces: ChatMessage[] | undefined;
  images: string[];
  /** From a voice call: a spoken-style answer without a thinking pass, so speech starts quickly. */
  voice: boolean;
  model: TurnModel | null;
  /** Another loaded model for this message only. */
  oneTurnModel: WarmModel | null;
  thinkingMode: ChatThinkingMode;
  profile: ChatRuntimeProfile;
  launch: Pick<LaunchPreferences, "temperature" | "maxTokens">;
  overrides: ChatOverrides;
  logprobs: boolean;
  tools: boolean;
}

export function streamPayload(turn: Turn): GeneratePayload & { treeBudget: number } {
  const { oneTurnModel, model, voice, overrides } = turn;
  return {
    sessionId: turn.sessionId,
    title: turn.title,
    prompt: turn.prompt,
    messageId: turn.messageId,
    replaces: turn.replaces?.flatMap((message) => message.id ?? []),
    images: turn.images.length > 0 ? turn.images : undefined,
    // `oneTurnOverride` tells the backend not to keep that model for the chat, whose next message has its own again.
    ...(oneTurnModel && oneTurnModel.ref !== model?.modelRef
      ? { modelRef: oneTurnModel.ref, modelName: oneTurnModel.name, backend: oneTurnModel.engine, oneTurnOverride: true }
      : model),
    thinkingMode: voice ? "off" : turn.thinkingMode,
    voiceTurn: voice || undefined,
    reasoningEffort: turn.thinkingMode === "auto" && !voice ? overrides.reasoningEffort : undefined,
    temperature: overrides.temperature ?? turn.launch.temperature,
    maxTokens: turn.launch.maxTokens,
    ...samplerPayload(overrides.samplers),
    logprobs: turn.logprobs ? 5 : undefined, // so many other choices for each token
    systemPrompt: voice ? VOICE_CALL_PROMPT : undefined,
    ...runtimeSettings(turn.profile),
    ...(overrides.kvStrategy && { cacheBits: overrides.kvStrategy.bits, cacheStrategy: overrides.kvStrategy.strategy }),
    enableTools: turn.tools || undefined,
    skills: overrides.skills || undefined,
  };
}
