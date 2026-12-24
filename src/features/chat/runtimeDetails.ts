import i18next from "i18next";
import type { GenerationMetrics } from "../../types";

export const LEGACY_MESSAGE_VALUE = "Unknown (older turn)";
const MORE_MEMORY = "TensorFold needs more memory at this window, ran standard MLX";
const NOT_STARTED = "TensorFold could not start, ran standard MLX";
const NO_DRAFT = "Requested, no compatible draft";

/** The values below are compared, so they stay as they are and are translated where they are shown. */
const VALUE_TEXTS: Record<string, () => string> = {
  [LEGACY_MESSAGE_VALUE]: () => i18next.t("chat:runtimeValue.olderTurn", { defaultValue: "Unknown (older turn)" }),
  [MORE_MEMORY]: () => i18next.t("chat:runtimeValue.tensorfoldMemory", { defaultValue: "TensorFold needs more memory at this window, ran standard MLX" }),
  [NOT_STARTED]: () => i18next.t("chat:runtimeValue.tensorfoldFailed", { defaultValue: "TensorFold could not start, ran standard MLX" }),
  [NO_DRAFT]: () => i18next.t("chat:runtimeValue.noDraft", { defaultValue: "Requested, no compatible draft" }),
  Off: () => i18next.t("chat:runtimeValue.off", { defaultValue: "Off" }),
  "Speculative decoding": () => i18next.t("chat:runtimeValue.speculative", { defaultValue: "Speculative decoding" }),
  "N-gram drafts": () => i18next.t("chat:runtimeValue.ngram", { defaultValue: "N-gram drafts" }),
  "DDTree requested, fell back to DFlash": () => i18next.t("chat:runtimeValue.ddtreeFellBack", { defaultValue: "DDTree requested, fell back to DFlash" }),
};

export function runtimeValueText(value: string): string {
  return VALUE_TEXTS[value]?.() ?? value;
}

function parseTreeBudget(runtimeNote: string | null | undefined): number | null {
  const match = (runtimeNote ?? "").match(/budget=(\d+)/i);
  return match ? parseInt(match[1], 10) : null;
}

function parseDraftModel(runtimeNote: string | null | undefined): string | null {
  const match = (runtimeNote ?? "").match(/draft:\s*([^\s).,]+)/i);
  return match ? match[1] : null;
}

/** TensorFold was asked for but could not start, and the load fell back to standard MLX (it shares the speculative
 * flag with DFlash, so the "DFlash requested" wording hid the real reason). */
export function tensorfoldFellBack(runtimeNote: string | null | undefined): boolean {
  return /tensorfold startup failed/i.test(runtimeNote ?? "");
}

function tensorfoldFallbackReason(runtimeNote: string | null | undefined): string {
  const note = runtimeNote ?? "";
  if (/needs [\d.]+ GiB/i.test(note)) {
    return MORE_MEMORY;
  }
  return NOT_STARTED;
}

/** The "Requested, ..." mode line repeats what the warning already says; show only the warning then. */
export function modeCoveredByWarning(mode: string | null, warning: string | null): boolean {
  if (!mode || !warning) return false;
  return mode === NO_DRAFT || mode === MORE_MEMORY || mode === NOT_STARTED;
}

function noteHasNoCompatibleDraft(runtimeNote: string | null | undefined): boolean {
  const note = runtimeNote ?? "";
  return (
    /requested but no compatible draft model found/i.test(note)
    || /no compatible draft model (?:is )?(?:registered|found)/i.test(note)
    || (/dflash unavailable/i.test(note) && /draft model/i.test(note))
  );
}

function cacheFellBackToNative(metrics: GenerationMetrics): boolean {
  return /fell back to native f16 cache/i.test(metrics.runtimeNote ?? "");
}

function parseLegacyCacheQuant(cacheLabel: string | null | undefined): { bits: number | null; fp16Layers: number | null } {
  const match = (cacheLabel ?? "").match(/(\d+)-bit\s+(\d+)\+\d+/i);
  if (!match) {
    return { bits: null, fp16Layers: null };
  }
  return {
    bits: parseInt(match[1], 10),
    fp16Layers: parseInt(match[2], 10),
  };
}

export function resolvedCacheLabel(metrics: GenerationMetrics): string {
  if (cacheFellBackToNative(metrics)) {
    return "Native f16 cache";
  }
  return metrics.cacheLabel ?? LEGACY_MESSAGE_VALUE;
}

export function resolvedCacheStrategy(metrics: GenerationMetrics): string {
  if (cacheFellBackToNative(metrics)) {
    return "native";
  }
  return metrics.cacheStrategy ?? LEGACY_MESSAGE_VALUE;
}

export function resolvedCacheBits(metrics: GenerationMetrics): string {
  if (cacheFellBackToNative(metrics)) {
    return "0-bit";
  }
  if (metrics.cacheBits != null) {
    return `${metrics.cacheBits}-bit`;
  }
  const parsed = parseLegacyCacheQuant(metrics.cacheLabel);
  if (parsed.bits != null) {
    return `${parsed.bits}-bit`;
  }
  if ((metrics.cacheLabel ?? "").toLowerCase().includes("f16")) {
    return "0-bit";
  }
  return LEGACY_MESSAGE_VALUE;
}

export function resolvedFp16Layers(metrics: GenerationMetrics): string {
  if (cacheFellBackToNative(metrics)) {
    return "0";
  }
  if (metrics.fp16Layers != null) {
    return String(metrics.fp16Layers);
  }
  const parsed = parseLegacyCacheQuant(metrics.cacheLabel);
  if (parsed.fp16Layers != null) {
    return String(parsed.fp16Layers);
  }
  return LEGACY_MESSAGE_VALUE;
}

/** The drafting method a reply really used, read from the engine's load note; null when the note names none. */
export function speculativeKind(metrics: GenerationMetrics): string | null {
  const note = metrics.runtimeNote ?? "";
  if (/\(ngram-mod:/.test(note)) return "N-gram drafts";
  if (/DFlash 2 speculative decoding/.test(note)) return "DFlash 2";
  const type = /\((draft-[a-z0-9]+)[ ,]/.exec(note)?.[1];
  if (type === "draft-mtp") return "MTP";
  if (type === "draft-dspark") return "DSpark";
  if (type === "draft-eagle3") return "EAGLE-3";
  return type === "draft-dflash" ? "DFlash" : null;
}

export function resolvedSpeculativeMode(metrics: GenerationMetrics): string {
  const runtimeNote = metrics.runtimeNote ?? "";
  const runtimeBudget = parseTreeBudget(runtimeNote);
  if (metrics.speculativeDecoding) {
    return (metrics.treeBudget ?? 0) > 0 ? `DDTree (${metrics.treeBudget})` : speculativeKind(metrics) ?? "DFlash";
  }
  if (tensorfoldFellBack(runtimeNote)) {
    return tensorfoldFallbackReason(runtimeNote);
  }
  if (noteHasNoCompatibleDraft(runtimeNote)) {
    return NO_DRAFT;
  }
  if (runtimeBudget != null) {
    return `DDTree (${runtimeBudget})`;
  }
  if (/ddtree init failed/i.test(runtimeNote)) {
    return "DDTree requested, fell back to DFlash";
  }
  if (/dflash speculative decoding/i.test(runtimeNote)) {
    return "DFlash";
  }
  return "Off";
}

export function resolvedTreeBudget(metrics: GenerationMetrics): string {
  if (metrics.treeBudget != null) {
    return String(metrics.treeBudget);
  }
  const runtimeBudget = parseTreeBudget(metrics.runtimeNote);
  if (runtimeBudget != null) {
    return String(runtimeBudget);
  }
  const specMode = resolvedSpeculativeMode(metrics);
  if (specMode === "Off" || specMode === "DFlash") {
    return "0";
  }
  return LEGACY_MESSAGE_VALUE;
}

export function resolvedDraftModel(metrics: GenerationMetrics): string | null {
  if (metrics.dflashDraftModel) {
    return metrics.dflashDraftModel.split("/").pop() ?? metrics.dflashDraftModel;
  }
  const parsed = parseDraftModel(metrics.runtimeNote);
  if (!parsed) {
    return null;
  }
  return parsed.split("/").pop() ?? parsed;
}

export function requestedCacheLabel(metrics: GenerationMetrics): string | null {
  return metrics.requestedCacheLabel ?? null;
}

export function requestedSpeculativeMode(metrics: GenerationMetrics): string | null {
  if (metrics.requestedSpeculativeDecoding == null) {
    return null;
  }
  if (!metrics.requestedSpeculativeDecoding) {
    return "Off";
  }
  if ((metrics.requestedTreeBudget ?? 0) > 0) return `DDTree (${metrics.requestedTreeBudget})`;
  // llama.cpp and Splash are asked for speculative decoding in general and pick the method themselves.
  return /llama|splash/i.test(`${metrics.backend ?? ""} ${metrics.engineLabel ?? ""}`) ? "Speculative decoding" : "DFlash";
}

export function runtimeOutcomeWarning(metrics: GenerationMetrics): string | null {
  const requestedSpecMode = requestedSpeculativeMode(metrics);
  const actualSpecMode = resolvedSpeculativeMode(metrics);

  if (requestedSpecMode && requestedSpecMode !== "Off") {
    if (tensorfoldFellBack(metrics.runtimeNote)) {
      return runtimeValueText(tensorfoldFallbackReason(metrics.runtimeNote));
    }
    if (noteHasNoCompatibleDraft(metrics.runtimeNote)) {
      return i18next.t("chat:runtimeWarning.noDraft", { defaultValue: "{requested} requested, no compatible draft", requested: runtimeValueText(requestedSpecMode) });
    }
    if (/ddtree init failed/i.test(metrics.runtimeNote ?? "")) {
      return i18next.t("chat:runtimeWarning.ran", { defaultValue: "{requested} requested, ran {actual}", requested: runtimeValueText(requestedSpecMode), actual: "DFlash" });
    }
    if (actualSpecMode !== "Off" && actualSpecMode !== requestedSpecMode && requestedSpecMode !== "Speculative decoding") {
      return i18next.t("chat:runtimeWarning.ran", { defaultValue: "{requested} requested, ran {actual}", requested: runtimeValueText(requestedSpecMode), actual: runtimeValueText(actualSpecMode) });
    }
    if (actualSpecMode === "Off") {
      return i18next.t("chat:runtimeWarning.ranStandard", { defaultValue: "{requested} requested, ran standard decoding", requested: runtimeValueText(requestedSpecMode) });
    }
  }

  const requestedCache = requestedCacheLabel(metrics);
  const actualCache = resolvedCacheLabel(metrics);
  if (requestedCache && requestedCache !== actualCache) {
    return i18next.t("chat:runtimeWarning.ran", { defaultValue: "{requested} requested, ran {actual}", requested: runtimeValueText(requestedCache), actual: runtimeValueText(actualCache) });
  }

  return null;
}

/**
 * Whether a turn measured its decode speed. Tool-using turns (the agent loop) report 0 because the speed of their
 * several generate calls is not passed on, so the panel leaves the figure out rather than print "0.0 tok/s".
 */
export function hasDecodeSpeed(tokS: number | null | undefined): tokS is number {
  return typeof tokS === "number" && tokS > 0;
}
