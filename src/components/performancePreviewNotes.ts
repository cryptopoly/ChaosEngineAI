/**
 * What the launch dialog's speed preview says beside its numbers: the settings a measured speed was taken at, and
 * how much of the model the current settings put on the CPU. Pure, so the preview stays a view.
 */
import type { MeasuredSettings, PreviewMetrics } from "../types";
import { usableCardGb } from "../utils/cache";

/** A note from this share of expert layers in system RAM, a warning from the second. Qwen4-35B-A3B Q4_K_M on an RTX
 * 4090 (40 layers, MTP, no projector), with the layers this preview's Automatic estimate puts in RAM: 32K, 2 layers,
 * 175 tok/s; 64K, 3, 147-157; 128K q8_0, 4, 140-143; 128K f16, 7, 135; 256K q8_0, 7, 119-123. From a tenth of the
 * layers decode was already about 20 % slower, and past a sixth about 25-30 %, so a quarter warns. */
export const EXPERT_RAM_NOTE_SHARE = 0.1;
export const EXPERT_RAM_WARN_SHARE = 0.25;

export type MeasuredSpeedState = "match" | "differs" | "unknown";

/** "match": the measured speed was taken at these settings; "differs": at others (named in the label); "unknown":
 * by runs saved before the settings were kept. Null for an estimate. */
export function measuredSpeedState(preview: Pick<PreviewMetrics, "speedSource" | "measuredSettings" | "measuredSettingsMatch">): MeasuredSpeedState | null {
  if (preview.speedSource !== "measured") return null;
  if (!preview.measuredSettings) return "unknown";
  return preview.measuredSettingsMatch ? "match" : "differs";
}

export function kvTypeLabel(bits: number | null | undefined): string | null {
  if (bits == null) return null;
  if (bits <= 0) return "f16";
  if (bits === 8) return "q8_0";
  if (bits === 4) return "q4_0";
  return `${bits}-bit`;
}

function contextLabel(tokens: number): string {
  return tokens >= 1024 ? `${Math.round(tokens / 1024)}K` : String(tokens);
}

/** The parts of "measured at 8K, f16, Vision on": context, KV type, speculative decoding when on, Vision when the
 * run knew it, and experts in system RAM when some were. Words come from ``words`` so they can be translated. */
export function measuredSettingsParts(
  settings: MeasuredSettings,
  words: { speculative: string; visionOn: string; visionOff: string; expertsInRam: (count: number) => string },
): string[] {
  const parts = [contextLabel(settings.contextTokens)];
  const kv = kvTypeLabel(settings.cacheBits);
  if (kv) parts.push(kv);
  if (settings.speculativeDecoding) parts.push(words.speculative);
  if (settings.vision === true) parts.push(words.visionOn);
  else if (settings.vision === false) parts.push(words.visionOff);
  if (settings.moeCpuLayers != null && settings.moeCpuLayers > 0) parts.push(words.expertsInRam(settings.moeCpuLayers));
  return parts;
}

export type OffloadWarning =
  | { kind: "experts"; level: "note" | "warn"; layers: number; total: number }
  | { kind: "dense"; level: "warn" };

/**
 * How much of the model the settings put on the CPU, from the same split the experts-in-RAM control uses: the
 * chosen count, or Automatic's estimate from the card's free memory, the weights, the cache at this context and KV
 * type, and the projector when Vision is on. A dense GGUF warns when the card cannot hold all of it. Null when it
 * all fits, off a discrete card, or when the split is not known.
 */
export function offloadWarning(
  preview: Pick<PreviewMetrics, "memory" | "moeOffload" | "cardNeed">,
  moeCpuLayers: number | null,
  fitEnabled = true,
): OffloadWarning | null {
  if (preview.memory?.kind !== "vram") return null;
  const moe = preview.moeOffload;
  if (moe) {
    const layers = effectiveCpuLayers(moe, moeCpuLayers, fitEnabled);
    const total = moe.blocks;
    if (layers == null || total <= 0 || layers <= 0) return null;
    const share = layers / total;
    if (share >= EXPERT_RAM_WARN_SHARE) return { kind: "experts", level: "warn", layers, total };
    if (share >= EXPERT_RAM_NOTE_SHARE) return { kind: "experts", level: "note", layers, total };
    return null;
  }
  const usable = usableCardGb(preview);
  if (preview.cardNeed && usable != null && preview.cardNeed.gpuGb > usable) {
    return { kind: "dense", level: "warn" };
  }
  return null;
}

/**
 * The expert layers a load really keeps in system RAM. Automatic: its estimate. A picked count with Fit in memory
 * on: at least what the card needs moved, since llama.cpp's own ``--fit`` moves more experts when the picked count
 * leaves too much on the card ("None, all on the GPU" still loaded Qwen4 with 2 of 40 layers in RAM at 32K with
 * speculative decoding). With Fit in memory off nothing moves them, so the picked count stands.
 */
export function effectiveCpuLayers(
  moe: { autoCpuLayers: number | null },
  moeCpuLayers: number | null,
  fitEnabled = true,
): number | null {
  if (moeCpuLayers == null) return moe.autoCpuLayers;
  if (fitEnabled && moe.autoCpuLayers != null) return Math.max(moeCpuLayers, moe.autoCpuLayers);
  return moeCpuLayers;
}
