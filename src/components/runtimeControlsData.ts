/**
 * The launch presets, cache strategy descriptions and context-slider ticks the launch settings (RuntimeControls)
 * show, and the option shapes it is given.
 */
import type { TFunction } from "i18next";
import type { LaunchPreferences } from "../types";

export const LAUNCH_PRESETS: Array<{
  id: string;
  labelKey: string;
  labelFallback: string;
  hintKey: string;
  hintFallback: string;
  values: Partial<LaunchPreferences>;
}> = [
  { id: "quality", labelKey: "presets.quality.label", labelFallback: "Max Quality", hintKey: "presets.quality.hint", hintFallback: "Coding & reasoning", values: { contextTokens: 32768, fusedAttention: false, fitModelInMemory: true, maxTokens: 8192 } },
  { id: "balanced", labelKey: "presets.balanced.label", labelFallback: "Balanced", hintKey: "presets.balanced.hint", hintFallback: "General chat", values: { contextTokens: 16384, fusedAttention: false, fitModelInMemory: true, maxTokens: 4096 } },
  { id: "speed", labelKey: "presets.speed.label", labelFallback: "Max Speed", hintKey: "presets.speed.hint", hintFallback: "Fast iteration", values: { contextTokens: 8192, fusedAttention: true, fitModelInMemory: true, maxTokens: 2048 } },
  { id: "memory", labelKey: "presets.memory.label", labelFallback: "Min Memory", hintKey: "presets.memory.hint", hintFallback: "Tight RAM", values: { contextTokens: 4096, fusedAttention: true, fitModelInMemory: false, maxTokens: 2048 } },
];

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
          defaultValue: "Transparent KV cache compression integrated via vLLM. Linux + CUDA only; ChaosEngineAI does not support TriAttention on macOS.",
        }),
        install: "./.venv/bin/python3 -m pip install triattention vllm",
        requires: t("strategyInfo.triattention.requires", {
          defaultValue: "Linux + CUDA GPU + vLLM backend. Not supported on macOS.",
        }),
        installHint: t("strategyInfo.triattention.installHint", {
          defaultValue: "Use this only in a Linux/CUDA environment used by ChaosEngineAI, then restart the app.",
        }),
        autoInstallPackage: "triattention",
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

export function activePresetId(settings: LaunchPreferences): string | null {
  for (const preset of LAUNCH_PRESETS) {
    const match = Object.entries(preset.values).every(
      ([key, value]) => settings[key as keyof LaunchPreferences] === value,
    );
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
}

export interface DFlashInfo {
  available: boolean;
  mlxAvailable: boolean;
  vllmAvailable: boolean;
  ddtreeAvailable?: boolean;
  supportedModels: string[];
}
