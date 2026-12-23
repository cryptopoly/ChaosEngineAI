/**
 * The launch presets, cache strategy descriptions and context-slider ticks the launch settings (RuntimeControls)
 * show, and the option shapes it is given.
 */
import type { TFunction } from "i18next";
import type { LaunchPreferences, PreviewMetrics } from "../types";

export interface LaunchPreset {
  id: string;
  labelKey: string;
  labelFallback: string;
  hintKey: string;
  hintFallback: string;
  /** Set as they are. */
  values: Partial<LaunchPreferences>;
  /** llama.cpp's native KV type (cacheBits 0 / 8 / 4). */
  kvBits: 0 | 8 | 4;
  /** Context windows to try, largest first: the first that fits the memory left after the weights is used. */
  contexts: number[];
  /** Speculative decoding: "on" turns it on where the model has a lane for it (and leaves it alone where it has
   * none), "off" turns it off; omitted leaves it as it is. */
  speculative?: "on" | "off";
  /** Vision (image input): false turns it off; omitted leaves it as it is. */
  vision?: false;
}

// Each preset moves every dial it can (context, KV type, max tokens, temperature, speculative decoding, Vision;
// experts back to Automatic). Measured on Qwen4-35B-A3B (RTX 4090): speculative decoding (MTP) gave 163 -> 176-181
// tok/s at 8K, the vision projector cost 10-30 %, and a 32K window decoded within 1 % of 8K with MTP, so Max Speed
// keeps 32K and both speed-minded presets turn speculative decoding on. A value a preset leaves out stays as it is.
export const LAUNCH_PRESETS: LaunchPreset[] = [
  { id: "quality", labelKey: "presets.quality.label", labelFallback: "Max quality", hintKey: "presets.quality.hint", hintFallback: "Long context, f16 cache", values: { fusedAttention: true, fitModelInMemory: true, maxTokens: 16384, temperature: 0.6 }, kvBits: 0, contexts: [131072, 65536, 32768, 16384] },
  { id: "balanced", labelKey: "presets.balanced.label", labelFallback: "Balanced", hintKey: "presets.balanced.hint", hintFallback: "General chat, q8_0 cache", values: { fusedAttention: true, fitModelInMemory: true, maxTokens: 4096, temperature: 0.7 }, kvBits: 8, contexts: [65536, 32768, 16384], speculative: "on" },
  { id: "speed", labelKey: "presets.speed.label", labelFallback: "Max speed", hintKey: "presets.speed.hint", hintFallback: "32K, speculative, no vision", values: { fusedAttention: true, fitModelInMemory: true, maxTokens: 2048 }, kvBits: 0, contexts: [32768, 16384], speculative: "on", vision: false },
  { id: "memory", labelKey: "presets.memory.label", labelFallback: "Min memory", hintKey: "presets.memory.hint", hintFallback: "Small q4_0 cache", values: { fusedAttention: true, fitModelInMemory: true }, kvBits: 4, contexts: [16384, 8192, 4096], speculative: "off", vision: false },
];

/**
 * The share of a mixture of experts' expert weights a preset lets wait in system RAM when it picks its window. A few
 * cost little (Qwen4-35B-A3B on an RTX 4090: 2 of 40 layers at 32K decoded 175 tok/s, as fast as none), so every
 * preset allows that much; Max Quality trades more for its long window, staying under the preview's warning (a
 * quarter of the layers, ``EXPERT_RAM_WARN_SHARE``). Without it, a model larger than the card always got the
 * preset's smallest window.
 */
export function presetExpertShare(preset: LaunchPreset): number {
  return preset.id === "quality" ? 0.2 : 0.075;
}

/** The speculative decoding value a preset sets, given whether the model has a lane for it; null: left as it is. */
export function presetSpeculative(preset: LaunchPreset, speculativeSupported: boolean): boolean | null {
  if (preset.speculative === "off") return false;
  if (preset.speculative === "on") return speculativeSupported ? true : null;
  return null;
}

const KV_FACTOR: Record<number, number> = { 0: 1, 8: 0.5, 4: 0.25 };

/** The preset's context windows, none above the model's own. */
export function presetContexts(preset: LaunchPreset, maxContext: number): number[] {
  return [...new Set(preset.contexts.map((value) => Math.min(value, maxContext)))];
}

/**
 * The largest of the preset's windows whose cache fits ``budgetGb`` (the memory left once the weights are placed),
 * at ``f16CacheGbPerToken`` times the KV type's share. Without a budget it takes 32K or the preset's largest below
 * that, so an unknown machine never gets a 128K window it cannot hold.
 */
export function presetContext(
  preset: LaunchPreset,
  { maxContext, f16CacheGbPerToken, budgetGb, kvBits }: {
    maxContext: number; f16CacheGbPerToken: number | null; budgetGb: number | null; kvBits: number;
  },
): number {
  const windows = presetContexts(preset, maxContext);
  const smallest = windows[windows.length - 1];
  if (f16CacheGbPerToken == null || !(f16CacheGbPerToken > 0) || budgetGb == null) {
    return windows.find((value) => value <= 32768) ?? smallest;
  }
  const perToken = f16CacheGbPerToken * (KV_FACTOR[kvBits] ?? 1);
  return windows.find((value) => value * perToken <= budgetGb) ?? smallest;
}

export type StrategyInfo = { description: string; install: string; requires: string; installHint?: string; autoInstallPackage?: string };

// Retired strategy ids (FU-030): the registry no longer lists them, so their
// text is left as plain English.
const STRATEGY_INFO: Record<string, StrategyInfo> = {
  rotorquant: {
    description: "IsoQuant/PlanarQuant KV cache compression using 4D quaternion or 2D Givens rotations. 3-4 bit quantisation with minimal quality loss.",
    install: "./scripts/build-llama-turbo.sh && ./.venv/bin/python3 -m pip install turboquant",
    requires: "llama-server-turbo (TurboQuant fork) + CUDA/Metal GPU",
    installHint: "Run scripts/build-llama-turbo.sh to build the forked llama-server, then install the Python marker package and restart ChaosEngineAI.",
    autoInstallPackage: "turboquant",
  },
  chaosengine: {
    description: "PCA-based decorrelation + channel truncation + hybrid quantization. Achieves ~3.7x KV cache compression with minimal quality loss (0.034 avg attention error). Supports 2-8 bit compression tiers.",
    install: "Bundled automatically in desktop builds when vendor/ChaosEngine is present; otherwise ./.venv/bin/python3 -m pip install -e /path/to/ChaosEngine",
    requires: "PyTorch 2.2+ (CUDA recommended, MPS/CPU supported). llama.cpp or vLLM backend.",
    installHint: "Desktop builds can bundle a vendored ChaosEngine checkout automatically. For source/dev installs, clone the repo, pip install it into ChaosEngineAI's backend Python, then restart.",
  },
};

export function strategyInfoFor(id: string, t: TFunction<"runtime">): StrategyInfo | undefined {
  switch (id) {
    case "native":
      return {
        description: t("strategyInfo.native.description", {
          defaultValue: "Full-precision FP16 KV cache. No compression, so it is the fastest and highest-quality choice, and it works with speculative decoding. It uses the most memory at long context. Works with all backends.",
        }),
        install: "",
        requires: t("strategyInfo.native.requires", { defaultValue: "Built-in" }),
      };
    case "triattention":
      return {
        description: t("strategyInfo.triattention.description", {
          defaultValue: "KV cache compression for long replies. It patches vLLM 0.18 or older inside the backend's own Python (Linux with an NVIDIA GPU), so it does not run with the vLLM that the app installs, which is newer and runs as a separate server. Not supported on macOS.",
        }),
        // No install button: in the shared packages folder it cannot run, and its PyTorch would replace the GPU runtime's.
        install: "python -m pip install -e '.[desktop,triattention]'",
        requires: t("strategyInfo.triattention.requires", {
          defaultValue: "A separate environment with vLLM 0.18 or older, and a stats file for the model.",
        }),
        installHint: t("strategyInfo.triattention.installHint", {
          defaultValue: "Run it in a Python environment of its own, not the app's, then start the backend from there.",
        }),
      };
    case "turboquant":
      return {
        description: t("strategyInfo.turboquant.description", {
          defaultValue: "Memory saver. Stores the KV cache in 1-4 bits (about 4-5x smaller at 3-bit) so long conversations fit in far less RAM. The trade is speed: expect slower generation than Native, and on MLX it turns off chat-history cache reuse and cannot be combined with speculative decoding. Pick it when a long context will not fit in memory; otherwise stay on Native. On MLX it uses Hadamard rotation + Lloyd-Max codebooks; on GGUF it uses llama-server-turbo.",
        }),
        install: "turboquant-mlx-full + llama-server-turbo",
        requires: t("strategyInfo.turboquant.requires", {
          defaultValue: "Apple Silicon + MLX for MLX path; llama-server-turbo for GGUF path.",
        }),
        installHint: t("strategyInfo.turboquant.installHint", {
          defaultValue: "Install now installs turboquant-mlx-full (MLX) and builds llama-server-turbo (GGUF). Then restart ChaosEngineAI.",
        }),
        autoInstallPackage: "turboquant-mlx",
      };
    default:
      return STRATEGY_INFO[id];
  }
}

/**
 * Memory left for the cache once the weights are placed, for a preset's window: on an NVIDIA card the free memory
 * (with what a loaded chat model gives back) less the engine's 1 GB margin and the card part of the weights with
 * every expert on the card; ``expertShare`` of a mixture of experts' experts may wait in system RAM instead (Max
 * Quality takes a quarter for a longer window). Elsewhere the usable memory less the file. Null when unknown.
 */
export function cacheBudgetGb(
  preview: Pick<PreviewMetrics, "memory" | "moeOffload" | "cardNeed" | "optimizedCacheGb" | "diskSizeGb">,
  { diskSizeGb, availableMemoryGb, expertShare = 0 }: { diskSizeGb?: number; availableMemoryGb: number; expertShare?: number },
): number | null {
  const memory = preview.memory;
  const weightsFileGb = diskSizeGb ?? preview.diskSizeGb;
  if (!memory) return null;
  if (memory.kind === "vram") {
    if (memory.freeGb == null) return null;
    const free = memory.freeGb + (memory.reclaimableGb ?? 0) - 1;
    const moe = preview.moeOffload;
    const cardWeights = moe?.allGpuGb != null
      ? moe.allGpuGb - preview.optimizedCacheGb - expertShare * moe.expertGb
      : preview.cardNeed
        ? preview.cardNeed.gpuGb - preview.optimizedCacheGb
        : weightsFileGb;
    return free - cardWeights;
  }
  const usable = memory.kind === "metal" ? Math.min(memory.limitGb, availableMemoryGb) : availableMemoryGb;
  return usable - weightsFileGb;
}

/** The preset the settings match: its fixed values, one of its windows, and its KV type where llama.cpp's native
 * cache takes one (``nativeKv``). */
export function activePresetId(
  settings: LaunchPreferences,
  { maxContext = Number.MAX_SAFE_INTEGER, nativeKv = false, speculativeSupported = false }: {
    maxContext?: number; nativeKv?: boolean; speculativeSupported?: boolean;
  } = {},
): string | null {
  for (const preset of LAUNCH_PRESETS) {
    const speculative = presetSpeculative(preset, speculativeSupported);
    const match = Object.entries(preset.values).every(
      ([key, value]) => settings[key as keyof LaunchPreferences] === value,
    )
      && presetContexts(preset, maxContext).includes(settings.contextTokens)
      && (!nativeKv || settings.cacheBits === preset.kvBits)
      && (speculative == null || settings.speculativeDecoding === speculative)
      && (preset.vision !== false || !(settings.vision ?? false));
    if (match) return preset.id;
  }
  return null;
}

export function formatContextK(tokens: number): string {
  return tokens >= 1024 ? `${(tokens / 1024).toFixed(0)}K` : String(tokens);
}

export function contextTicksFor(max: number): Array<{ value: number; label: string; minor?: boolean }> {
  const fmt = (v: number) =>
    v >= 1_000_000 ? `${(v / 1_048_576).toFixed(0)}M` : v >= 1024 ? `${Math.round(v / 1024)}K` : String(v);
  let raw: number[];
  if (max >= 524288) raw = [8192, 32768, 131072, 524288, max];
  else if (max >= 131072) raw = [2048, 8192, 32768, 131072, max];
  else if (max >= 32768) raw = [2048, 8192, 16384, max];
  else if (max >= 8192) raw = [1024, 2048, 4096, max];
  else if (max >= 2048) raw = [512, 1024, 2048, max];
  else raw = [256, max];
  const seen = new Set<number>();
  const out: Array<{ value: number; label: string; minor?: boolean }> = [];
  for (const v of raw) {
    if (v > max || seen.has(v)) continue;
    seen.add(v);
    // Within 5 % of the start (32K on a 1M window, 8K on 256K) a label runs into the first one on a narrow slider.
    out.push(out.length === 1 && v / max < 0.05 ? { value: v, label: fmt(v), minor: true } : { value: v, label: fmt(v) });
  }
  return out;
}

export interface CacheStrategyOption {
  id: string;
  name: string;
  available: boolean;
  bitRange: number[] | null;
  defaultBits: number | null;
  supportsFp16Layers: boolean;
  availabilityBadge?: string | null;
  availabilityTone?: string | null;
  availabilityReason?: string | null;
  requiredLlamaBinary?: string | null;
  appliesTo?: string[];
  /** llama-server-turbo lists no GPU device on a machine with an NVIDIA GPU (built without CUDA). */
  turboCpuOnly?: boolean;
}

export interface DFlashInfo {
  available: boolean;
  mlxAvailable: boolean;
  vllmAvailable: boolean;
  ddtreeAvailable?: boolean;
  supportedModels: string[];
}
