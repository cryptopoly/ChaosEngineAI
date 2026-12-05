import { useEffect, useState, type ReactNode } from "react";
import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import type { LaunchPreferences, PreviewMetrics, StrategyInstallLog } from "../types";
import type { MtplxJobState, TensorfoldExtra, TensorfoldJobState } from "../api";
import { InstallLogPanel } from "./InstallLogPanel";
import { TensorfoldLaunchControl } from "./TensorfoldLaunchControl";
import { tensorfoldContextFit, tensorfoldEngaged, TENSORFOLD_CACHE_FACTOR, TENSORFOLD_MARGIN_GB, type TensorfoldLaunchInfo } from "./tensorfoldSupport";
import { NativeKvTypeField } from "./NativeKvTypeField";
import { MoeOffloadField, moeCpuLayersForLoad } from "./MoeOffloadField";
import { SliderField } from "./SliderField";
import { PerformancePreview } from "./PerformancePreview";
import { TURBO_UPDATE_REQUEST } from "../constants/installRequests";
import {
  dflashPackageFor,
  isMemorySaverStrategy,
  isMtpGgufRepo,
  isStrategyCompatible,
  resolveDflashSupport,
  strategyIncompatReason,
} from "./runtimeSupport";

const LAUNCH_PRESETS: Array<{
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

type StrategyInfo = { description: string; install: string; requires: string; installHint?: string; autoInstallPackage?: string };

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

function strategyInfoFor(id: string, t: TFunction<"runtime">): StrategyInfo | undefined {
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

function activePresetId(settings: LaunchPreferences): string | null {
  for (const preset of LAUNCH_PRESETS) {
    const match = Object.entries(preset.values).every(
      ([key, value]) => settings[key as keyof LaunchPreferences] === value,
    );
    if (match) return preset.id;
  }
  return null;
}

function formatContextK(tokens: number): string {
  return tokens >= 1024 ? `${(tokens / 1024).toFixed(0)}K` : String(tokens);
}

function contextTicksFor(max: number): Array<{ value: number; label: string }> {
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
  const out: Array<{ value: number; label: string }> = [];
  for (const v of raw) {
    if (v > max || seen.has(v)) continue;
    seen.add(v);
    out.push({ value: v, label: fmt(v) });
  }
  return out;
}

interface CacheStrategyOption {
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

interface DFlashInfo {
  available: boolean;
  mlxAvailable: boolean;
  vllmAvailable: boolean;
  ddtreeAvailable?: boolean;
  supportedModels: string[];
}

interface RuntimeControlsProps {
  settings: LaunchPreferences;
  onChange: <K extends keyof LaunchPreferences>(key: K, value: LaunchPreferences[K]) => void;
  maxContext?: number | null;
  diskSizeGb?: number;
  preview: PreviewMetrics;
  availableMemoryGb: number;
  totalMemoryGb: number;
  gpuVramTotalGb?: number | null;
  compact?: boolean;
  showTemperature?: boolean;
  showPreview?: boolean;
  availableCacheStrategies?: CacheStrategyOption[];
  onInstallPackage?: (strategyId: string) => void;
  installingPackage?: string | null;
  installLogs?: Record<string, StrategyInstallLog>;
  dflashInfo?: DFlashInfo;
  /** Backend of the selected model (e.g. "mlx", "gguf", "vllm", "auto"). Used for compatibility validation. */
  selectedBackend?: string | null;
  selectedModelRef?: string | null;
  selectedCanonicalRepo?: string | null;
  selectedModelName?: string | null;
  /** Whether llama-server-turbo is installed (for RotorQuant/TurboQuant GGUF support). */
  turboInstalled?: boolean;
  /** Whether an update is available for llama-server-turbo. */
  turboUpdateAvailable?: boolean;
  /** MTPLX install state + model compatibility for the current selection. */
  mtplxInfo?: {
    /** A venv from before MTPLX 2.12 exists: reinstall to update it. */
    outdated?: boolean;
    available: boolean;
    modelSupported: boolean;
  };
  onInstallMtplx?: () => void;
  installingMtplx?: boolean;
  mtplxJob?: MtplxJobState | null;
  /** TensorFold engine state for the selected checkpoint; ``null`` /
   * omitted when the model is not one TensorFold serves (no control is
   * shown — there is nothing an install could do for it). */
  tensorfoldInfo?: TensorfoldLaunchInfo | null;
  onInstallTensorfold?: (extras?: TensorfoldExtra[]) => void;
  installingTensorfold?: boolean;
  tensorfoldJob?: TensorfoldJobState | null;
  /** FU-056 follow-up: pass ``isAppleSilicon=true`` to surface the
   * MTPLX block (Apple-Silicon-only). Defaults to ``false`` (hidden)
   * on Windows / Linux where MTPLX can't run — the install button
   * would error and the checkbox would render disabled with no path
   * to recovery. Pass true on Darwin arm64 hosts only. */
  isAppleSilicon?: boolean;
  /** Show the mixture-of-experts "Experts in system RAM" control (FU-550); only the model launch dialog's loads
   * send it. */
  showMoeOffload?: boolean;
  /** Wraps the sliders and switches (not the cache strategy cards or the preset row), e.g. in an Expert
   * disclosure (Benchmarks, UX declutter phase 8). Omitted: they render in place, as before. */
  renderTuning?: (tuning: ReactNode) => ReactNode;
}

/** The sliders and switches, through `renderTuning` when one is given. */
function TuningSlot({ render, children }: { render?: (tuning: ReactNode) => ReactNode; children: ReactNode }) {
  return <>{render ? render(children) : children}</>;
}

function StrategyInstallTerminal({
  label,
  log,
}: {
  label: string;
  log?: StrategyInstallLog;
}) {
  const { t } = useTranslation("runtime");
  const status = log?.status ?? "idle";
  const summaryStatus =
    status === "running" ? t("installTerminal.statusRunning", { defaultValue: "running" }) :
    status === "success" ? t("installTerminal.statusComplete", { defaultValue: "complete" }) :
    status === "failed" ? t("installTerminal.statusFailed", { defaultValue: "failed" }) :
    t("installTerminal.statusReady", { defaultValue: "ready" });
  const lines = log?.steps.length
    ? log.steps.map((step) => [
      `$ ${step.command}`,
      `[${step.status.toUpperCase()}] ${step.label}`,
      formatStrategyInstallOutput(step.output, step.status),
    ].join("\n")).join("\n\n")
    : t("installTerminal.noOutputYet", { defaultValue: "No install output yet. Run the installer to capture stdout and stderr here." });

  return (
    <details className={`strategy-install-terminal strategy-install-terminal--${status}`}>
      <summary className="strategy-install-terminal-summary">
        <span>{t("installTerminal.title", { label, defaultValue: "{label} install terminal" })}</span>
        <span className={`strategy-install-terminal-status strategy-install-terminal-status--${status}`}>
          {summaryStatus}
        </span>
      </summary>
      <div className="strategy-install-terminal-meta">
        {log?.startedAt
          ? <span>{t("installTerminal.startedAt", { time: log.startedAt, defaultValue: "Started {time}" })}</span>
          : <span>{t("installTerminal.collapsedHint", { defaultValue: "Collapsed by default. Open after an install attempt to inspect failures." })}</span>}
        {log?.finishedAt ? <span>{t("installTerminal.finishedAt", { time: log.finishedAt, defaultValue: "Finished {time}" })}</span> : null}
      </div>
      <pre className="strategy-install-terminal-output">{lines}</pre>
    </details>
  );
}

function formatStrategyInstallOutput(output: string, status: string): string {
  const trimmed = output.trim();
  if (!trimmed || status !== "success") return trimmed || "(no output)";

  const lines = trimmed.split(/\r?\n/);
  const filtered: string[] = [];
  let omittedResolverWarning = false;
  let inResolverWarning = false;
  for (const line of lines) {
    const text = line.trim();
    if (/^ERROR: pip's dependency resolver does not currently take into account/i.test(text)) {
      omittedResolverWarning = true;
      inResolverWarning = true;
      continue;
    }
    if (inResolverWarning) {
      if (
        text === "" ||
        /^\S+\s+\S+\s+requires\s+.+which is not installed\.$/i.test(text) ||
        /^\S+\s+\S+\s+requires\s+.+but you have .+ which is incompatible\.$/i.test(text)
      ) {
        continue;
      }
      inResolverWarning = false;
    }
    filtered.push(line);
  }
  if (omittedResolverWarning) {
    filtered.push("[pip resolver warnings omitted; install command exited successfully]");
  }
  return filtered.join("\n").trim() || "(no output)";
}

export function RuntimeControls({
  settings,
  onChange,
  maxContext,
  diskSizeGb,
  preview,
  availableMemoryGb,
  totalMemoryGb,
  gpuVramTotalGb,
  compact,
  showTemperature = true,
  showPreview = true,
  availableCacheStrategies,
  onInstallPackage,
  installingPackage,
  installLogs,
  dflashInfo,
  selectedBackend,
  selectedModelRef,
  selectedCanonicalRepo,
  selectedModelName,
  turboInstalled,
  turboUpdateAvailable,
  mtplxInfo,
  onInstallMtplx,
  installingMtplx,
  mtplxJob,
  tensorfoldInfo,
  onInstallTensorfold,
  installingTensorfold,
  tensorfoldJob,
  isAppleSilicon = false,
  showMoeOffload = false,
  renderTuning,
}: RuntimeControlsProps) {
  const { t } = useTranslation("runtime");
  const effectiveMaxContext = Math.max(2048, maxContext ?? 262144);
  const contextMin = Math.min(2048, Math.max(256, Math.floor(effectiveMaxContext / 4)));
  const clampedContext = Math.max(contextMin, Math.min(settings.contextTokens, effectiveMaxContext));
  const contextStep = effectiveMaxContext >= 131072 ? 2048 : effectiveMaxContext >= 16384 ? 1024 : 256;
  const currentPreset = activePresetId(settings);
  const isGgufBackend = selectedBackend ? (selectedBackend.includes("gguf") || selectedBackend.includes("llama")) : false;
  const dflashInstalled = dflashInfo?.available ?? false;
  const dflashSupport = resolveDflashSupport({
    dflashInfo,
    selectedBackend,
    modelRef: selectedModelRef,
    canonicalRepo: selectedCanonicalRepo,
    modelName: selectedModelName,
  });
  const dflashAvailable = dflashSupport.enabled;
  const dflashUnavailableReason = dflashSupport.reason;
  const ddtreeAvailable = dflashSupport.ddtreeAvailable;
  const canInstallDflashForModel = dflashSupport.modelSupported === true;
  const dflashInstallLog = installLogs?.["dflash-mlx"] ?? installLogs?.dflash;
  const showDflashInstallTerminal = Boolean(dflashInstallLog || (!dflashInstalled && !isGgufBackend && canInstallDflashForModel && onInstallPackage));
  // Backend `_select_engine` routes to MtplxEngine whenever the model has MTP
  // heads AND the MTPLX venv is installed — regardless of which checkbox the
  // user clicked. Both toggles bind to the same speculativeDecoding flag, so
  // showing DFlash alongside an installed MTPLX is confusing (it appears
  // "ticked" even though MTPLX is what actually runs). Hide DFlash in that
  // case; MTPLX takes precedence.
  // TensorFold outranks both (``RuntimeController._select_tensorfold`` runs
  // first), so once it is installed for a checkpoint it serves, neither
  // DFlash nor MTPLX is offered for it.
  // The native 1.x binary serves CUDA hosts, so the box is shown there too, not only on Apple Silicon.
  const tensorfoldShown = Boolean(tensorfoldInfo) && (isAppleSilicon || tensorfoldInfo?.native === true);
  const tensorfoldActive = tensorfoldShown && (tensorfoldInfo?.available ?? false);
  const tensorfoldRuns = tensorfoldShown && tensorfoldEngaged(tensorfoldInfo, settings.speculativeDecoding);
  const mtplxSupersedesDflash =
    tensorfoldActive || ((mtplxInfo?.modelSupported ?? false) && (mtplxInfo?.available ?? false));
  // FU-074: GGUF MTP speculative decoding (FU-047 backend, --spec-type
  // draft-mtp). Separate lane from MLX DFlash/MTPLX — applies only to a
  // llama.cpp model whose repo carries baked-in MTP heads. The backend
  // gates `--spec-type` on the same `speculativeDecoding` flag, so this
  // toggle binds to it too. Shown only for applicable models (FU-034).
  const ggufMtpModelSupported = isGgufBackend && isMtpGgufRepo(selectedCanonicalRepo ?? selectedModelRef);
  // FU-089: every llama.cpp model has a speculative lane now — baked-in
  // MTP heads, a drafter file beside the GGUF (mtp- / dflash- / dspark- /
  // eagle3-; DFlash 2 drafters are dflash- files), or the draft-free
  // ngram-mod lookup. The backend picks one and notes a fallback.
  const ggufSpecSupported = isGgufBackend;
  const specActive = (settings.speculativeDecoding && dflashAvailable) || tensorfoldRuns;
  // TensorFold refuses to start when its own caches do not fit, and the app then runs standard MLX without it. Cap the
  // window before launch instead, so the setting the user sees is the one that runs. A Mac is sized against Metal's
  // own limit (sent by the backend); an NVIDIA card against the free VRAM, with the backend's measured figures.
  const tensorfoldFitInputs = tensorfoldRuns && !tensorfoldInfo?.native && preview.contextTokens > 0
    ? {
        cacheGbPerToken: preview.optimizedCacheGb / preview.contextTokens,
        weightsGb: diskSizeGb ?? preview.diskSizeGb,
        totalMemoryGb,
        limitGb: preview.memory?.kind === "metal" ? preview.memory.limitGb : null,
      }
    : null;
  const tensorfoldFullWindow = tensorfoldFitInputs
    ? tensorfoldContextFit({ ...tensorfoldFitInputs, contextTokens: effectiveMaxContext })
    : null;
  const nativeFit = tensorfoldRuns && tensorfoldInfo?.native ? preview.tensorfoldFit ?? null : null;
  const tensorfoldCap = tensorfoldFullWindow && !tensorfoldFullWindow.fits
    ? tensorfoldFullWindow.maxContext
    : nativeFit && !nativeFit.fits
      ? nativeFit.maxContext
      : null;
  // Cache TensorFold really holds: the backend's measured need (less the weights) on a card, else the Mac factor.
  const tensorfoldCacheGb = nativeFit
    ? Math.max(0, nativeFit.needGb - (diskSizeGb ?? preview.diskSizeGb))
    : preview.optimizedCacheGb * TENSORFOLD_CACHE_FACTOR;
  const sliderMaxContext = tensorfoldCap != null ? Math.min(effectiveMaxContext, tensorfoldCap) : effectiveMaxContext;
  useEffect(() => {
    if (tensorfoldCap != null && tensorfoldCap < settings.contextTokens) onChange("contextTokens", tensorfoldCap);
  }, [onChange, settings.contextTokens, tensorfoldCap]);
  const strategies = (availableCacheStrategies ?? [{id: "native", name: "Native f16", available: true, bitRange: null, defaultBits: null, supportsFp16Layers: false}])
    .filter((s) => !s.appliesTo || s.appliesTo.length === 0 || s.appliesTo.includes("text"));
  const hasSelectedStrategy = strategies.some((strategy) => strategy.id === settings.cacheStrategy);
  const selectedStrategy = strategies.find(s => s.id === settings.cacheStrategy) ?? strategies[0];
  const fp16LayersSupported = Boolean(selectedStrategy?.supportsFp16Layers) && !isGgufBackend;
  const [expandedInfo, setExpandedInfo] = useState<string | null>(null);
  const isStrategyRuntimeAvailable = (strategy: CacheStrategyOption) => {
    if (strategy.requiredLlamaBinary === "turbo" && isGgufBackend) {
      return Boolean(turboInstalled);
    }
    return strategy.available;
  };
  const selectedStrategyRuntimeAvailable = selectedStrategy ? isStrategyRuntimeAvailable(selectedStrategy) : false;

  // Native's q8_0 / q4_0 KV (cacheBits 8 / 4) exists only on llama.cpp.
  useEffect(() => {
    if ((!isGgufBackend || tensorfoldRuns) && settings.cacheStrategy === "native" && settings.cacheBits !== 0) {
      onChange("cacheBits", 0);
    }
  }, [isGgufBackend, onChange, settings.cacheBits, settings.cacheStrategy, tensorfoldRuns]);

  useEffect(() => {
    if (isGgufBackend && settings.fp16Layers !== 0) {
      onChange("fp16Layers", 0);
    }
  }, [isGgufBackend, onChange, settings.fp16Layers]);

  useEffect(() => {
    if (settings.cacheStrategy === "native") return;
    if (hasSelectedStrategy && selectedStrategyRuntimeAvailable && isStrategyCompatible(settings.cacheStrategy, selectedBackend)) return;
    onChange("cacheStrategy", "native");
    if (settings.cacheBits !== 0) onChange("cacheBits", 0);
    if (settings.fp16Layers !== 0) onChange("fp16Layers", 0);
  }, [
    hasSelectedStrategy,
    onChange,
    selectedBackend,
    selectedStrategyRuntimeAvailable,
    settings.cacheBits,
    settings.cacheStrategy,
    settings.fp16Layers,
  ]);

  useEffect(() => {
    if (!settings.speculativeDecoding) return;
    // FU-074: GGUF MTP keeps speculativeDecoding on via its own lane —
    // don't let the DFlash-availability guard clear it for those models.
    // A checkpoint TensorFold serves keeps it on for the same reason: the
    // backend routes it to TensorFold or falls back to standard decoding.
    // MTPLX has no DFlash drafter either (it uses the model's own MTP head),
    // so a model it serves keeps the flag on or the MTPLX box can never stay ticked.
    const mtplxServes = (mtplxInfo?.modelSupported ?? false) && (mtplxInfo?.available ?? false);
    if (!dflashAvailable && !ggufSpecSupported && !tensorfoldShown && !mtplxServes) {
      onChange("speculativeDecoding", false);
    }
  }, [dflashAvailable, ggufSpecSupported, mtplxInfo?.available, mtplxInfo?.modelSupported, onChange, settings.speculativeDecoding, tensorfoldShown]);

  // TensorFold manages its own KV caches, so whatever strategy was selected
  // for another model must not ride along into the request.
  useEffect(() => {
    if (!tensorfoldRuns || settings.cacheStrategy === "native") return;
    onChange("cacheStrategy", "native");
    if (settings.cacheBits !== 0) onChange("cacheBits", 0);
    if (settings.fp16Layers !== 0) onChange("fp16Layers", 0);
  }, [onChange, settings.cacheBits, settings.cacheStrategy, settings.fp16Layers, tensorfoldRuns]);

  useEffect(() => {
    if (!ddtreeAvailable && (settings.treeBudget ?? 0) !== 0) {
      onChange("treeBudget", 0);
    }
  }, [ddtreeAvailable, onChange, settings.treeBudget]);

  function applyPreset(presetId: string) {
    const preset = LAUNCH_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    for (const [key, value] of Object.entries(preset.values)) {
      onChange(key as keyof LaunchPreferences, value as any);
    }
    // Set strategy-appropriate cache parameters based on preset intent.
    // The currently selected strategy is preserved — only bits/fp16 are tuned.
    if (selectedStrategy.bitRange != null && selectedStrategy.defaultBits != null) {
      const minBits = selectedStrategy.bitRange[0];
      const maxBits = selectedStrategy.bitRange[selectedStrategy.bitRange.length - 1];
      const midBits = selectedStrategy.defaultBits;
      // Gradual steps: quality → balanced → speed → memory
      const bits =
        presetId === "quality" ? maxBits :
        presetId === "balanced" ? Math.min(maxBits, Math.max(minBits, midBits + 1)) :
        presetId === "speed" ? midBits :
        minBits;
      onChange("cacheBits", bits);
      if (selectedStrategy.supportsFp16Layers && !isGgufBackend) {
        const fp16 =
          presetId === "quality" ? 8 :
          presetId === "balanced" ? 6 :
          presetId === "speed" ? 2 :
          0;
        onChange("fp16Layers", fp16);
      }
    } else {
      // Native strategy: no compression
      onChange("cacheBits", 0);
    }
    if (isGgufBackend || !selectedStrategy.supportsFp16Layers) {
      onChange("fp16Layers", 0);
    }
  }

  function selectStrategy(strategy: CacheStrategyOption) {
    if (!isStrategyRuntimeAvailable(strategy) || !isStrategyCompatible(strategy.id, selectedBackend)) return;
    onChange("cacheStrategy", strategy.id);
    if (strategy.defaultBits != null) {
      onChange("cacheBits", strategy.defaultBits);
    } else {
      onChange("cacheBits", 0);
    }
    if (strategy.supportsFp16Layers && !isGgufBackend) {
      if (settings.fp16Layers === 0) onChange("fp16Layers", 4);
    } else {
      onChange("fp16Layers", 0);
    }
    // Re-apply the active preset with this strategy's parameters so the
    // preview updates immediately (fixes stale preview after strategy switch).
    const active = currentPreset;
    if (active) {
      // Defer so the strategy change propagates first
      setTimeout(() => applyPreset(active), 0);
    }
  }

  return (
    <>
      <span className="eyebrow">{t("controls.cacheStrategy")} {specActive ? <small style={{ fontWeight: "normal", opacity: 0.6 }}> {tensorfoldRuns ? t("controls.cacheStrategyTensorfoldNote", { defaultValue: "(TensorFold manages its own KV cache)" }) : t("controls.cacheStrategyLockedNote", { defaultValue: "(locked to Native during speculative decoding)" })}</small> : null}</span>
      <div className="cache-strategy-cards">
        {strategies.map((strategy) => {
          const info = strategyInfoFor(strategy.id, t);
          const isSelected = specActive ? strategy.id === "native" : settings.cacheStrategy === strategy.id;
          const isExpanded = expandedInfo === strategy.id;
          const incompatReason = strategyIncompatReason(strategy.id, selectedBackend);
          const isIncompat = incompatReason != null;
          const needsTurbo = strategy.requiredLlamaBinary === "turbo";
          const turboMissing = needsTurbo && isGgufBackend && !turboInstalled;
          const runtimeAvailable = isStrategyRuntimeAvailable(strategy);
          const isDisabled = !runtimeAvailable || (specActive && strategy.id !== "native") || isIncompat || turboMissing;

          // FU-034 (2026-05-10): hide cards the user has no in-app path to
          // recover. ``isIncompat`` is a hard engine mismatch (e.g.
          // TriAttention selected on MLX) — there's no install button that
          // fixes that, so showing a disabled card with an "N/A" badge just
          // teaches the user the wrong thing. A missing turbo binary on GGUF
          // STAYS visible: this card's Install now builds it (D0167), as do
          // strategies whose backing pip package isn't installed. ``native``
          // always survives (the f16 fallback every engine speaks).
          if (strategy.id !== "native" && isIncompat) {
            return null;
          }

          return (
            <div key={strategy.id} className={`cache-strategy-card${isSelected ? " cache-strategy-card--active" : ""}${isDisabled ? " cache-strategy-card--disabled" : ""}`} title={incompatReason ?? (turboMissing ? t("strategyCard.turboMissingTooltip", { defaultValue: "Requires the llama-server-turbo binary, which is not installed." }) : undefined)}>
              <div className="cache-strategy-card-header">
                <button
                  type="button"
                  className="cache-strategy-card-select"
                  disabled={isDisabled}
                  onClick={() => selectStrategy(strategy)}
                >
                  <span className={`cache-strategy-radio${isSelected ? " cache-strategy-radio--checked" : ""}`} />
                  <span className="cache-strategy-card-name">
                    {strategy.name}
                    {isMemorySaverStrategy(strategy.id) ? (
                      <span
                        className="cache-strategy-role"
                        title={t("strategyRole.memorySaverTitle", {
                          defaultValue: "Shrinks the KV cache so long contexts fit in less memory. Generation is slower than Native.",
                        })}
                      >
                        {t("strategyRole.memorySaver", { defaultValue: "Memory saver" })}
                      </span>
                    ) : null}
                  </span>
                  <span
                    className={`cache-strategy-badge cache-strategy-badge--${
                      isIncompat ? "warning" : turboMissing ? "warning" : runtimeAvailable ? "ready" : strategy.availabilityTone ?? "install"
                    }`}
                  >
                    {isIncompat
                      ? t("strategyCard.badgeNotApplicable", { defaultValue: "N/A" })
                      : turboMissing
                        ? t("strategyCard.badgeNoTurbo", { defaultValue: "No turbo binary" })
                        : runtimeAvailable
                          ? t("strategyCard.badgeReady", { defaultValue: "Ready" })
                          : strategy.availabilityBadge ?? t("strategyCard.badgeInstall", { defaultValue: "Install" })}
                  </span>
                </button>
                {info ? (
                  <button
                    type="button"
                    className="cache-strategy-info-btn"
                    onClick={() => setExpandedInfo(isExpanded ? null : strategy.id)}
                    title={t("controls.moreInfo", { defaultValue: "More info" })}
                  >
                    i
                  </button>
                ) : null}
              </div>
              {isExpanded && info ? (
                <div className="cache-strategy-info-panel">
                  <p>{info.description}</p>
                  {!runtimeAvailable && strategy.availabilityReason ? (
                    <p className="cache-strategy-status-note">{strategy.availabilityReason}</p>
                  ) : null}
                  <div className="cache-strategy-meta">
                    <span className="cache-strategy-meta-label">{t("controls.requiresLabel", { defaultValue: "Requires:" })}</span>
                    <span>{info.requires}</span>
                  </div>
                  {info.install ? (
                    <div className="cache-strategy-install">
                      <span className="cache-strategy-meta-label">{t("controls.installLabel", { defaultValue: "Install:" })}</span>
                      <code>{info.install}</code>
                      {info.autoInstallPackage && onInstallPackage && !runtimeAvailable ? (
                        <button
                          type="button"
                          className="cache-strategy-install-btn"
                          disabled={installingPackage != null}
                          onClick={() => onInstallPackage(strategy.id)}
                        >
                          {installingPackage === strategy.id
                            ? strategy.requiredLlamaBinary === "turbo" && isGgufBackend && !turboInstalled
                              ? t("strategyCard.buildingTurbo", { defaultValue: "Building llama-server-turbo..." })
                              : t("strategyCard.installing", { defaultValue: "Installing..." })
                            : t("strategyCard.installNow", { defaultValue: "Install now" })}
                        </button>
                      ) : (
                        <p className="cache-strategy-install-hint">{info.installHint ?? t("strategyCard.runInTerminal", { defaultValue: "Run in your terminal, then restart ChaosEngineAI." })}</p>
                      )}
                      {strategy.available && strategy.requiredLlamaBinary === "turbo" && isGgufBackend && turboUpdateAvailable && onInstallPackage ? (
                        <button
                          type="button"
                          className="cache-strategy-install-btn"
                          disabled={installingPackage != null}
                          onClick={() => onInstallPackage(TURBO_UPDATE_REQUEST)}
                        >
                          {installingPackage === strategy.id
                            ? t("strategyCard.updating", { defaultValue: "Updating..." })
                            : t("strategyCard.updateAvailable", { defaultValue: "Update available" })}
                        </button>
                      ) : null}
                      {info.autoInstallPackage || installLogs?.[strategy.id] ? (
                        <StrategyInstallTerminal
                          label={strategy.name}
                          log={installLogs?.[strategy.id]}
                        />
                      ) : null}
                    </div>
                  ) : null}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>

      <div className="preset-row">
        {LAUNCH_PRESETS.map((preset) => (
          <button
            key={preset.id}
            className={`preset-button${currentPreset === preset.id ? " preset-button--active" : ""}`}
            type="button"
            onClick={() => applyPreset(preset.id)}
          >
            <strong>{t(preset.labelKey, { defaultValue: preset.labelFallback })}</strong>
            <small>{t(preset.hintKey, { defaultValue: preset.hintFallback })}</small>
          </button>
        ))}
      </div>

      <TuningSlot render={renderTuning}>
      <div className="slider-grid">
        {selectedStrategy?.bitRange != null ? (
          <SliderField
            label={t("controls.cacheType", { defaultValue: "Cache bits" })}
            value={settings.cacheBits}
            min={selectedStrategy.bitRange[0]} max={selectedStrategy.bitRange[selectedStrategy.bitRange.length - 1]} step={1}
            ticks={selectedStrategy.bitRange.map((v) => ({ value: v, label: String(v) }))}
            formatValue={(v) => `${v}-bit`}
            onChange={(v) => onChange("cacheBits", v)}
          />
        ) : null}
        {isGgufBackend && selectedStrategy?.id === "native" && !tensorfoldRuns ? (
          <NativeKvTypeField cacheBits={settings.cacheBits} onChange={(bits) => onChange("cacheBits", bits)} />
        ) : null}
        {showMoeOffload && isGgufBackend && preview.moeOffload && selectedModelRef ? (
          <MoeOffloadField
            offload={preview.moeOffload}
            modelRef={selectedModelRef}
            value={moeCpuLayersForLoad(settings, selectedModelRef)}
            onChange={(layers) => {
              onChange("moeCpuLayers", layers);
              onChange("moeCpuLayersFor", layers === null ? null : selectedModelRef);
            }}
          />
        ) : null}
        {fp16LayersSupported ? (
          <SliderField
            label={t("sliders.fp16Layers", { defaultValue: "FP16 layers" })}
            value={settings.fp16Layers}
            min={0} max={16} step={1}
            ticks={[{ value: 0, label: "0" }, { value: 4, label: "4" }, { value: 8, label: "8" }, { value: 12, label: "12" }, { value: 16, label: "16" }]}
            onChange={(v) => onChange("fp16Layers", v)}
          />
        ) : null}
        <SliderField
          label={t("sliders.context", { defaultValue: "Context" })}
          value={Math.min(clampedContext, sliderMaxContext)}
          min={contextMin} max={sliderMaxContext} step={contextStep}
          ticks={contextTicksFor(sliderMaxContext)}
          formatValue={(v) => v >= 1_000_000 ? `${(v / 1_048_576).toFixed(1)}M` : v >= 1024 ? `${(v / 1024).toFixed(0)}K` : String(v)}
          onChange={(v) => onChange("contextTokens", Math.min(v, sliderMaxContext))}
        />
        {tensorfoldCap != null && (tensorfoldFullWindow || nativeFit) ? (
          <p className="perf-preview__advice" role="note">
            {tensorfoldFullWindow
              ? t("tensorfold.contextCapped", {
                  limitGb: tensorfoldFullWindow.limitGb.toFixed(1),
                  weightsGb: tensorfoldFullWindow.weightsGb.toFixed(1),
                  marginGb: TENSORFOLD_MARGIN_GB,
                  budgetGb: Math.max(0, tensorfoldFullWindow.budgetGb).toFixed(0),
                  needGb: tensorfoldFullWindow.needGb.toFixed(0),
                  maxContext: formatContextK(tensorfoldCap),
                  defaultValue:
                    "TensorFold keeps its own caches. This Mac's GPU limit is {limitGb} GB; the {weightsGb} GB model and a {marginGb} GB margin leave {budgetGb} GB, and the full window would need {needGb} GB. The window is capped at {maxContext} so TensorFold starts.",
                })
              : t("tensorfold.contextCappedVram", {
                  needGb: (nativeFit?.needGb ?? 0).toFixed(0),
                  freeGb: (nativeFit?.freeGb ?? 0).toFixed(0),
                  maxContext: formatContextK(tensorfoldCap),
                  defaultValue:
                    "TensorFold needs about {needGb} GB of GPU memory at the full window and the card has {freeGb} GB free. The window is capped at {maxContext} so TensorFold starts.",
                })}
          </p>
        ) : null}
        <SliderField
          label={t("sliders.maxTokens", { defaultValue: "Max tokens" })}
          value={settings.maxTokens}
          min={256} max={32768} step={256}
          ticks={[
            { value: 256, label: "256" },
            { value: 2048, label: "2K" },
            { value: 4096, label: "4K" },
            { value: 8192, label: "8K" },
            { value: 16384, label: "16K" },
            { value: 32768, label: "32K" },
          ]}
          formatValue={(v) => v >= 1024 ? `${(v / 1024).toFixed(0)}K` : String(v)}
          onChange={(v) => onChange("maxTokens", v)}
        />
        {showTemperature ? (
          <SliderField
            label={t("sliders.temperature", { defaultValue: "Temperature" })}
            value={settings.temperature}
            min={0} max={2} step={0.1}
            ticks={[{ value: 0, label: "0" }, { value: 0.5, label: "0.5" }, { value: 1, label: "1.0" }, { value: 1.5, label: "1.5" }, { value: 2, label: "2.0" }]}
            formatValue={(v) => v.toFixed(1)}
            onChange={(v) => onChange("temperature", v)}
          />
        ) : null}
      </div>

      <div className="toggle-column">
        {/* Only llama.cpp acts on these two. MLX and vLLM record Fit in memory
            without using it, and Fused attention only reaches an MLX cache
            strategy that is not Native, so showing them elsewhere offered
            switches that did nothing. */}
        {isGgufBackend ? (<>
        <div className="check-row">
          <label className="check-row" style={{ margin: 0 }}>
            <input
              type="checkbox"
              checked={settings.fitModelInMemory}
              onChange={(event) => onChange("fitModelInMemory", event.target.checked)}
            />
            <span>{t("controls.fitInMemory", { defaultValue: "Fit in memory" })}</span>
          </label>
          <button
            type="button"
            className="cache-strategy-info-btn"
            onClick={() => setExpandedInfo(expandedInfo === "fit-memory" ? null : "fit-memory")}
            title={t("fitInMemory.aboutTitle", { defaultValue: "About fit in memory" })}
          >
            i
          </button>
        </div>
        {expandedInfo === "fit-memory" ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("fitInMemory.body", {
                defaultValue:
                  "Fit in memory asks ChaosEngineAI to choose a runtime/cache profile that keeps the model and KV cache within available memory. Disable it only when you want to force a larger or more aggressive profile and accept possible swapping or load failure.",
              })}
            </p>
          </div>
        ) : null}
        </>) : null}
        {isGgufBackend || settings.cacheStrategy !== "native" ? (<>
        <div className="check-row">
          <label className="check-row" style={{ margin: 0 }}>
            <input
              type="checkbox"
              checked={settings.fusedAttention}
              onChange={(event) => onChange("fusedAttention", event.target.checked)}
            />
            <span>{t("fusedAttention.label", { defaultValue: "Fused attention" })}</span>
          </label>
          <button
            type="button"
            className="cache-strategy-info-btn"
            onClick={() => setExpandedInfo(expandedInfo === "fused-attention" ? null : "fused-attention")}
            title={t("fusedAttention.aboutTitle", { defaultValue: "About fused attention" })}
          >
            i
          </button>
        </div>
        {expandedInfo === "fused-attention" ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("fusedAttention.body", {
                defaultValue:
                  "Fused attention uses optimized attention kernels when the selected backend supports them. It can improve throughput and reduce overhead, but some model/backend combinations may prefer the standard attention path for compatibility.",
              })}
            </p>
          </div>
        ) : null}
        </>) : null}
        {/* FU-034 (2026-05-10): hide the DFlash toggle entirely when the
            selected model has no draft in DRAFT_MODEL_MAP, or when the
            engine is GGUF (DFlash requires MLX/vLLM). Both cases give
            the user no in-app path to recover, so a disabled checkbox
            with an "N/A" badge added confusion without value. The
            "DFlash package not installed but model would be supported"
            case stays visible — the install button gets the user to
            ready in one click. ``canInstallDflashForModel`` is True
            whenever the model is in the draft map AND the runtime gap
            is the missing pip package. */}
        {!mtplxSupersedesDflash && (dflashAvailable || canInstallDflashForModel) ? (
        <div className="check-row">
          <label
            className="check-row"
            style={{ margin: 0 }}
            title={t("dflash.tooltip", {
              defaultValue: "DFlash speculative decoding: 3-5x faster generation with zero quality loss.",
            })}
          >
            <input
              type="checkbox"
              checked={settings.speculativeDecoding && dflashAvailable}
              disabled={!dflashAvailable}
              onChange={(event) => {
                const enabled = event.target.checked;
                onChange("speculativeDecoding", enabled);
                if (enabled) {
                  onChange("cacheStrategy", "native");
                  onChange("cacheBits", 0);
                  onChange("fp16Layers", 0);
                }
              }}
            />
            <span>{t("dflash.label", { defaultValue: "DFlash" })}</span>
          </label>
          {!dflashInstalled && !isGgufBackend && canInstallDflashForModel && onInstallPackage ? (() => {
            // FU-056 Phase 5: pick the right pip package by backend.
            // MLX backend → ``dflash-mlx`` (Apple Silicon git+url);
            // vLLM backend → ``dflash`` (PyPI CUDA wheel). Previously
            // hard-coded to ``dflash-mlx`` which silently installed
            // the wrong package on Windows / Linux CUDA boxes.
            const pkg = dflashPackageFor(selectedBackend);
            const inFlight = installingPackage === pkg;
            return (
              <button
                type="button"
                className="cache-strategy-install-btn"
                disabled={installingPackage != null}
                onClick={() => onInstallPackage(pkg)}
              >
                {inFlight
                  ? t("dflash.installing", { defaultValue: "Installing..." })
                  : t("dflash.installButton", { defaultValue: "Install DFlash" })}
              </button>
            );
          })() : null}
          <button
            type="button"
            className="cache-strategy-info-btn"
            onClick={() => setExpandedInfo(expandedInfo === "dflash" ? null : "dflash")}
            title={t("dflash.aboutTitle", { defaultValue: "About DFlash speculative decoding" })}
          >
            i
          </button>
        </div>
        ) : null}
        {expandedInfo === "dflash" && !mtplxSupersedesDflash && (dflashAvailable || canInstallDflashForModel) ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("dflash.body", {
                defaultValue:
                  "DFlash uses a small draft model to propose multiple tokens in parallel, then verifies them in a single forward pass. This gives 3-5x faster generation with zero quality loss.",
              })}
            </p>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("dflash.requiresLabel", { defaultValue: "Requires:" })}</span>
              <span>
                {t("dflash.requiresBody", {
                  defaultValue:
                    "Apple Silicon + dflash-mlx, or Linux/CUDA + dflash. Compatible draft model for the target.",
                })}
              </span>
            </div>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("dflash.currentModelLabel", { defaultValue: "Current model:" })}</span>
              <span>{dflashSupport.matchedModel
                ? t("dflash.supportedVia", { model: dflashSupport.matchedModel, defaultValue: `Supported via ${dflashSupport.matchedModel}` })
                : dflashUnavailableReason ?? t("dflash.compatibilityUnresolved", { defaultValue: "Compatibility not resolved yet." })}</span>
            </div>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("dflash.registeredTargetsLabel", { defaultValue: "Registered targets:" })}</span>
              <span>{t("dflash.targetModelsCount", { count: dflashInfo?.supportedModels?.length ?? 0, defaultValue: "{count} target models" })}</span>
            </div>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("dflash.ddtreeLabel", { defaultValue: "DDTree:" })}</span>
              <span>{ddtreeAvailable
                ? t("dflash.ddtreeAvailable", { defaultValue: "Available" })
                : t("dflash.ddtreeUnavailable", { defaultValue: "Not available yet; linear DFlash runs instead." })}</span>
            </div>
            {!dflashInstalled && canInstallDflashForModel ? (
              <div className="cache-strategy-install">
                <span className="cache-strategy-meta-label">{t("dflash.installLabel", { defaultValue: "Install:" })}</span>
                {/* Pin string mirrors pyproject.toml + scripts/stage-runtime.mjs.
                    Update all three together when bumping (FU-033 pin-sync probe
                    catches drift between the latter two). */}
                <code>./.venv/bin/python3 -m pip install "dflash-mlx @ git+https://github.com/bstnxbt/dflash-mlx.git@9ca002898b48e14c9727dec17299f497e8467870"</code>
              </div>
            ) : null}
          </div>
        ) : null}
        {showDflashInstallTerminal && !mtplxSupersedesDflash ? (
          <StrategyInstallTerminal label="DFlash" log={dflashInstallLog} />
        ) : null}
        {settings.speculativeDecoding && dflashAvailable && ddtreeAvailable && !mtplxSupersedesDflash ? (
          <div className="slider-row" style={{ marginTop: 6 }}>
            <label
              className="slider-label"
              title={t("dflash.treeBudgetTooltip", {
                defaultValue: "DDTree: tree-based speculative decoding. 0 = linear DFlash, >0 = explore multiple draft paths in parallel for higher acceptance rates.",
              })}
            >
              {t("dflash.treeBudgetLabel", { defaultValue: "Tree budget (DDTree)" })}
            </label>
            <input
              type="range"
              min={0}
              max={64}
              step={4}
              value={settings.treeBudget ?? 0}
              disabled={!ddtreeAvailable}
              onChange={(event) => onChange("treeBudget", parseInt(event.target.value, 10))}
            />
            <span className="slider-value">{settings.treeBudget ?? 0}</span>
          </div>
        ) : null}
        {/* TensorFold: exact speculative decoding for the checkpoints it serves
            (Apple Silicon only; hidden for every other model). Replaces the
            DFlash / MTPLX toggles once installed — they share this flag. */}
        {tensorfoldShown && tensorfoldInfo ? (
          <TensorfoldLaunchControl
            launch={tensorfoldInfo}
            speculativeDecoding={settings.speculativeDecoding}
            onSpeculativeChange={(enabled) => {
              onChange("speculativeDecoding", enabled);
              if (enabled) {
                onChange("cacheStrategy", "native");
                onChange("cacheBits", 0);
                onChange("fp16Layers", 0);
              }
            }}
            onInstall={onInstallTensorfold}
            installing={installingTensorfold}
            job={tensorfoldJob}
            totalMemoryGb={totalMemoryGb}
          />
        ) : null}
        {/* MTPLX: native in-model MTP speculative decoding. Apple-Silicon-only —
            the engine runs in an isolated venv at ~/.chaosengine/mtplx-venv
            and requires the MLX framework which has no Linux/Windows build.
            Hidden entirely off-platform (FU-056 follow-up): the install
            button would error + the checkbox would render disabled with no
            user-actionable recovery path. Apple Silicon hosts still need the
            model itself to advertise MTP heads (``modelSupported``) — no
            install button rescues a model without baked-in MTP heads. */}
        {isAppleSilicon && mtplxInfo?.modelSupported && !tensorfoldActive ? (
          <div className="check-row">
            <label
              className="check-row"
              style={{ margin: 0 }}
              title={t("mtplx.tooltip", {
                defaultValue: "MTPLX: native MTP speculative decoding. Uses baked-in prediction heads for ~1.8–2.2x faster generation with zero quality loss.",
              })}
            >
              <input
                type="checkbox"
                checked={settings.speculativeDecoding && (mtplxInfo?.available ?? false)}
                disabled={!mtplxInfo?.available}
                onChange={(event) => {
                  const enabled = event.target.checked;
                  onChange("speculativeDecoding", enabled);
                  if (enabled) {
                    onChange("cacheStrategy", "native");
                    onChange("cacheBits", 0);
                    onChange("fp16Layers", 0);
                  }
                }}
              />
              <span>{t("mtplx.label", { defaultValue: "MTPLX" })}</span>
            </label>
            {!mtplxInfo.available && onInstallMtplx ? (
              <button
                type="button"
                className="cache-strategy-install-btn"
                disabled={installingMtplx}
                onClick={onInstallMtplx}
              >
                {installingMtplx
                  ? t("mtplx.installing", { defaultValue: "Installing..." })
                  : t("mtplx.installButton", { defaultValue: "Install MTPLX" })}
              </button>
            ) : null}
            <button
              type="button"
              className="cache-strategy-info-btn"
              onClick={() => setExpandedInfo(expandedInfo === "mtplx" ? null : "mtplx")}
              title={t("mtplx.aboutTitle", { defaultValue: "About MTPLX speculative decoding" })}
            >
              i
            </button>
          </div>
        ) : null}
        {/* Show terminal during install + on error. Hide on "done" so a
            completed install doesn't keep re-appearing on every modal open
            — capabilities probe already surfaces the installed state via
            the MTPLX section's status copy. */}
        {mtplxJob && mtplxJob.phase !== "idle" && mtplxJob.phase !== "done" ? (
          <InstallLogPanel job={mtplxJob} variant="mtplx" />
        ) : null}
        {isAppleSilicon && expandedInfo === "mtplx" && mtplxInfo?.modelSupported && !tensorfoldActive ? (
          <div className="cache-strategy-info-panel" style={{ marginTop: 4 }}>
            <p>
              {t("mtplx.body", {
                defaultValue:
                  "MTPLX uses baked-in Multi-Token Prediction (MTP) heads trained directly into the model. " +
                  "At inference time the heads draft 1–3 tokens per forward pass, which are verified in the same pass — " +
                  "no separate draft model needed. Gives ~1.8–2.2x faster generation with zero quality loss.",
              })}
            </p>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("mtplx.requiresLabel", { defaultValue: "Requires:" })}</span>
              <span>
                {t("mtplx.requiresBody", {
                  defaultValue: "Apple Silicon + MTPLX isolated venv. Model must have baked-in MTP heads (Qwen3.5/3.6, DeepSeek V3/R1, Qwen3-Coder-Next).",
                })}
              </span>
            </div>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("mtplx.statusLabel", { defaultValue: "Status:" })}</span>
              <span>
                {mtplxInfo.available
                  ? t("mtplx.statusInstalled", { defaultValue: "Installed — active when speculative decoding is ticked." })
                  : mtplxInfo.outdated
                    ? t("mtplx.statusOutdated", { defaultValue: "Installed version is too old for current MTPLX models. Click Install MTPLX to update the isolated venv (~500 MB)." })
                    : t("mtplx.statusNotInstalled", { defaultValue: "Not installed. Click Install MTPLX to set up the isolated venv (~500 MB)." })}
              </span>
            </div>
          </div>
        ) : null}
        {/* FU-074: GGUF MTP speculative decoding (FU-047 backend). Shown
            only for a llama.cpp model whose repo carries baked-in MTP
            heads — the one spec-dec lane available on the GGUF backend
            (DFlash is MLX/vLLM-only, MTPLX is MLX-only). Binds to the
            same speculativeDecoding flag the backend reads to emit
            --spec-type draft-mtp. No cache-strategy lock: GGUF KV cache
            is orthogonal to MTP draft decode. */}
        {ggufSpecSupported ? (
          <div className="check-row">
            <label
              className="check-row"
              style={{ margin: 0 }}
              title={ggufMtpModelSupported
                ? t("ggufMtp.tooltip", {
                    defaultValue: "GGUF MTP speculative decoding: uses the model's baked-in MTP heads via llama.cpp --spec-type draft-mtp for ~1.8-2.2x faster generation with zero quality loss.",
                  })
                : t("ggufSpec.tooltip", {
                    defaultValue: "llama.cpp speculative decoding: uses a DFlash / DFlash 2 / EAGLE-3 / MTP drafter shipped beside this GGUF when present, otherwise draft-free n-gram lookup. Lossless — output is verified by the model.",
                  })}
            >
              <input
                type="checkbox"
                checked={settings.speculativeDecoding}
                onChange={(event) => onChange("speculativeDecoding", event.target.checked)}
              />
              <span>{ggufMtpModelSupported
                ? t("ggufMtp.label", { defaultValue: "GGUF MTP" })
                : t("ggufSpec.label", { defaultValue: "Speculative decoding" })}</span>
            </label>
            <button
              type="button"
              className="cache-strategy-info-btn"
              onClick={() => setExpandedInfo(expandedInfo === "ggufMtp" ? null : "ggufMtp")}
              title={t("ggufSpec.aboutTitle", { defaultValue: "About llama.cpp speculative decoding" })}
            >
              i
            </button>
          </div>
        ) : null}
        {expandedInfo === "ggufMtp" && ggufSpecSupported ? (
          <div className="cache-strategy-info">
            <p>
              {ggufMtpModelSupported
                ? t("ggufMtp.body", {
                    defaultValue:
                      "This GGUF ships baked-in Multi-Token Prediction (MTP) heads. llama.cpp runs them via --spec-type draft-mtp (PR #22673) — lossless speculative decoding with no separate draft model.",
                  })
                : t("ggufSpec.body", {
                    defaultValue:
                      "If the model folder has a drafter file (mtp-, dflash-, dspark- or eagle3-*.gguf — DFlash 2 drafters use the dflash- prefix), llama.cpp drafts with it. Otherwise it falls back to ngram-mod, which reuses repeated text (code edits, summaries, reasoning echoed into the answer) with no extra model. Every drafted token is verified, so output is unchanged.",
                  })}
            </p>
            <div className="cache-strategy-meta">
              <span className="cache-strategy-meta-label">{t("ggufMtp.requiresLabel", { defaultValue: "Requires:" })}</span>
              <span>
                {t("ggufSpec.requiresBody", {
                  defaultValue: "A current llama-server, such as the one the app ships or the build Setup installs. Older builds fall back to standard decoding with a note.",
                })}
              </span>
            </div>
          </div>
        ) : null}
      </div>
      </TuningSlot>
      {showPreview ? (
        <PerformancePreview
          preview={preview}
          availableMemoryGb={availableMemoryGb}
          totalMemoryGb={totalMemoryGb}
          gpuVramTotalGb={gpuVramTotalGb}
          actualDiskSizeGb={diskSizeGb}
          compact={compact}
          fitCacheGb={tensorfoldRuns ? tensorfoldCacheGb : undefined}
        />
      ) : null}
      {showPreview && tensorfoldRuns ? (
        <p className="perf-preview__advice" role="note">
          {t("tensorfold.cacheNote", {
            cacheGb: tensorfoldCacheGb.toFixed(1),
            defaultValue:
              "TensorFold holds about {cacheGb} GB of cache here (its own caches and the draft model's), more than the standard estimate shown.",
          })}
        </p>
      ) : null}
    </>
  );
}
