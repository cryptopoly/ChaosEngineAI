/**
 * `threadPatchFromVariant`: turn a catalog variant into the chat-
 * session metadata patch (model fields + cache settings) used when
 * applying a variant to an existing thread or starting a new one.
 *
 * Pulled out of ``App.tsx`` as part of the v0.8.0 Phase 2c-9 refactor.
 * The helper is pure given a few deps, so the variant flow is
 * unit-testable in isolation.
 */

import type {
  ChatSession,
  LaunchPreferences,
  LibraryItem,
  ModelVariant,
} from "../../types";
import {
  findLibraryItemForVariant,
  libraryItemBackend,
} from "../../utils";


type SanitizeSpeculativeFn = (params: {
  backend: string;
  modelRef: string;
  canonicalRepo: string | null | undefined;
  modelName: string;
  speculativeDecoding: boolean;
  treeBudget: number;
}) => { speculativeDecoding: boolean; treeBudget: number };



export function threadPatchFromVariant(
  variant: ModelVariant,
  deps: {
    chatLibrary: LibraryItem[];
    launchSettings: LaunchPreferences;
    launchCacheLabel: string;
    sanitizeSpeculativeForModel: SanitizeSpeculativeFn;
  },
): Pick<
  ChatSession,
  "model" | "modelRef" | "canonicalRepo" | "modelSource" | "modelPath" | "modelBackend" | "cacheLabel" | "updatedAt"
  | "cacheStrategy" | "cacheBits" | "fp16Layers" | "fusedAttention" | "fitModelInMemory"
  | "contextTokens" | "speculativeDecoding" | "dflashDraftModel" | "treeBudget"
> {
  const { chatLibrary, launchSettings, launchCacheLabel, sanitizeSpeculativeForModel } = deps;
  const localItem = findLibraryItemForVariant(chatLibrary, variant);
  const modelRef = localItem?.name ?? variant.id;
  const modelName = localItem?.name ?? variant.name;
  const modelBackend = localItem ? libraryItemBackend(localItem, variant) : variant.backend;
  const sanitizedSpeculative = sanitizeSpeculativeForModel({
    backend: modelBackend,
    modelRef,
    canonicalRepo: variant.repo,
    modelName,
    speculativeDecoding: launchSettings.speculativeDecoding,
    treeBudget: launchSettings.treeBudget,
  });
  return {
    model: modelName,
    modelRef,
    canonicalRepo: variant.repo,
    modelSource: localItem ? "library" : "catalog",
    modelPath: localItem?.path ?? null,
    modelBackend,
    cacheLabel: launchCacheLabel,
    cacheStrategy: launchSettings.cacheStrategy,
    cacheBits: launchSettings.cacheBits,
    fp16Layers: launchSettings.fp16Layers,
    fusedAttention: launchSettings.fusedAttention,
    fitModelInMemory: launchSettings.fitModelInMemory,
    contextTokens: launchSettings.contextTokens,
    speculativeDecoding: sanitizedSpeculative.speculativeDecoding,
    dflashDraftModel: null,
    treeBudget: sanitizedSpeculative.treeBudget,
    updatedAt: new Date().toLocaleString(),
  };
}

/**
 * The same thread fields for a local model that is not a catalogue row. The picker's option already
 * names the exact file and repo, so nothing is looked up.
 */
export function threadPatchFromOption(
  option: { model: string; modelRef: string; canonicalRepo?: string | null; source: string; path?: string | null; backend: string },
  deps: {
    launchSettings: LaunchPreferences;
    launchCacheLabel: string;
    sanitizeSpeculativeForModel: SanitizeSpeculativeFn;
  },
): ReturnType<typeof threadPatchFromVariant> {
  const { launchSettings, launchCacheLabel, sanitizeSpeculativeForModel } = deps;
  const sanitizedSpeculative = sanitizeSpeculativeForModel({
    backend: option.backend,
    modelRef: option.modelRef,
    canonicalRepo: option.canonicalRepo ?? null,
    modelName: option.model,
    speculativeDecoding: launchSettings.speculativeDecoding,
    treeBudget: launchSettings.treeBudget,
  });
  return {
    model: option.model,
    modelRef: option.modelRef,
    canonicalRepo: option.canonicalRepo ?? null,
    modelSource: option.source,
    modelPath: option.path ?? null,
    modelBackend: option.backend,
    cacheLabel: launchCacheLabel,
    cacheStrategy: launchSettings.cacheStrategy,
    cacheBits: launchSettings.cacheBits,
    fp16Layers: launchSettings.fp16Layers,
    fusedAttention: launchSettings.fusedAttention,
    fitModelInMemory: launchSettings.fitModelInMemory,
    contextTokens: launchSettings.contextTokens,
    speculativeDecoding: sanitizedSpeculative.speculativeDecoding,
    dflashDraftModel: null,
    treeBudget: sanitizedSpeculative.treeBudget,
    updatedAt: new Date().toLocaleString(),
  };
}
