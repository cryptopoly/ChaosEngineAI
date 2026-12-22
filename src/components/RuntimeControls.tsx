/**
 * Launch settings for a chat model: the cache strategy cards, the four presets, the sliders and switches (through
 * `renderTuning` when a caller wraps them, e.g. Benchmarks' Expert group), the speculative decoding switches and the
 * memory preview. This file keeps the state and the rules that keep the settings valid; the parts are siblings.
 */
import { useEffect, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";
import type { LaunchPreferences, PreviewMetrics, StrategyInstallLog } from "../types";
import type { MtplxJobState, TensorfoldExtra, TensorfoldJobState } from "../api";
import { tensorfoldContextFit, tensorfoldEngaged, TENSORFOLD_CACHE_FACTOR, type TensorfoldLaunchInfo } from "./tensorfoldSupport";
import { PerformancePreview } from "./PerformancePreview";
import { moeCpuLayersForLoad } from "./MoeOffloadField";
import { isMtpGgufRepo, isStrategyCompatible, resolveDflashSupport } from "./runtimeSupport";
import {
  LAUNCH_PRESETS, activePresetId, cacheBudgetGb, presetContext, presetExpertShare, presetSpeculative, type CacheStrategyOption, type DFlashInfo,
} from "./runtimeControlsData";
import { CacheStrategyCards } from "./CacheStrategyCards";
import { LaunchTuningSliders } from "./LaunchTuningSliders";
import { LaunchMemorySwitches } from "./LaunchMemorySwitches";
import { SpeculativeDecodingToggles } from "./SpeculativeDecodingToggles";
import { useTurboUpdateCheck } from "./useTurboUpdateCheck";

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
  /** What the library scan read in the selected model's file: false when it has no MTP heads, null when unknown. */
  selectedMtpHeads?: boolean | null;
  /** The selected GGUF has a vision projector beside it: offer the Vision switch. */
  visionProjector?: boolean;
  /** Whether llama-server-turbo is installed (for RotorQuant/TurboQuant GGUF support). */
  turboInstalled?: boolean;
  /** Whether an update is available for llama-server-turbo. Omitted: asked of the backend once (B1362). */
  turboUpdateAvailable?: boolean;
  /** MTPLX install state + model compatibility for the current selection. */
  mtplxInfo?: {
    /** A venv from before MTPLX 3.1.0 exists: reinstall to update it. */
    outdated?: boolean;
    available: boolean;
    modelSupported: boolean;
    /** Set when an install is there whose Python is gone. */
    reason?: string | null;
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
  selectedMtpHeads,
  visionProjector,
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
  const isGgufBackend = selectedBackend ? (selectedBackend.includes("gguf") || selectedBackend.includes("llama")) : false;
  const probedTurboUpdate = useTurboUpdateCheck(
    turboUpdateAvailable === undefined && Boolean(turboInstalled) && isGgufBackend && Boolean(onInstallPackage),
    installingPackage != null,
  );
  const dflashInstalled = dflashInfo?.available ?? false;
  const dflashSupport = resolveDflashSupport({
    dflashInfo,
    selectedBackend,
    modelRef: selectedModelRef,
    canonicalRepo: selectedCanonicalRepo,
    modelName: selectedModelName,
  });
  const dflashAvailable = dflashSupport.enabled;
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
  // A name can say MTP while the file has no such heads: what the library scan read in it wins.
  const ggufMtpModelSupported = isGgufBackend && selectedMtpHeads !== false && isMtpGgufRepo(selectedCanonicalRepo ?? selectedModelRef);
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
  // llama.cpp's native cache takes a KV type (f16 / q8_0 / q4_0), which the presets set.
  const nativeKv = isGgufBackend && settings.cacheStrategy === "native" && !tensorfoldRuns;
  // The presets turn speculative decoding on only where the model has a lane for it (the switch is offered).
  const presetSpeculativeSupported = dflashAvailable || ggufSpecSupported || tensorfoldActive
    || ((mtplxInfo?.modelSupported ?? false) && (mtplxInfo?.available ?? false));
  const currentPreset = activePresetId(settings, { maxContext: sliderMaxContext, nativeKv, speculativeSupported: presetSpeculativeSupported });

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
    // The window: the largest of the preset's that fits beside the weights, with a few of a mixture of experts'
    // experts in system RAM (more for Max Quality, presetExpertShare); the experts go back to Automatic.
    const kvBits = nativeKv ? preset.kvBits : 0;
    const f16PerToken = preview.contextTokens > 0 ? preview.baselineCacheGb / preview.contextTokens : null;
    const strategyShare = !nativeKv && settings.cacheStrategy !== "native" && preview.baselineCacheGb > 0
      ? preview.optimizedCacheGb / preview.baselineCacheGb
      : 1;
    onChange("contextTokens", presetContext(preset, {
      maxContext: sliderMaxContext,
      f16CacheGbPerToken: f16PerToken == null ? null : f16PerToken * strategyShare,
      budgetGb: cacheBudgetGb(preview, { diskSizeGb, availableMemoryGb, expertShare: presetExpertShare(preset) }),
      kvBits,
    }));
    onChange("moeCpuLayers", null);
    onChange("moeCpuLayersFor", null);
    const speculative = presetSpeculative(preset, presetSpeculativeSupported);
    if (speculative != null && speculative !== settings.speculativeDecoding) onChange("speculativeDecoding", speculative);
    if (preset.vision === false && settings.vision) onChange("vision", false);
    if (nativeKv) {
      onChange("cacheBits", preset.kvBits);
      onChange("fp16Layers", 0);
      return;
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
      <CacheStrategyCards
        strategies={strategies}
        selectedId={settings.cacheStrategy}
        specActive={specActive}
        tensorfoldRuns={tensorfoldRuns}
        selectedBackend={selectedBackend}
        isGgufBackend={isGgufBackend}
        turboInstalled={turboInstalled}
        turboUpdateAvailable={turboUpdateAvailable ?? probedTurboUpdate}
        isStrategyRuntimeAvailable={isStrategyRuntimeAvailable}
        onSelect={selectStrategy}
        onInstallPackage={onInstallPackage}
        installingPackage={installingPackage}
        installLogs={installLogs}
        expandedInfo={expandedInfo}
        onExpandedInfoChange={setExpandedInfo}
      />

      <div className="preset-row">
        {LAUNCH_PRESETS.map((preset) => (
          <button
            key={preset.id}
            className={`preset-button${currentPreset === preset.id ? " preset-button--active" : ""}`}
            type="button"
            aria-pressed={currentPreset === preset.id}
            onClick={() => applyPreset(preset.id)}
          >
            <strong>{t(preset.labelKey, { defaultValue: preset.labelFallback })}</strong>
            <small>{t(preset.hintKey, { defaultValue: preset.hintFallback })}</small>
          </button>
        ))}
        {/* CHAT-18: say so when the settings match no preset, so an unmarked row does not read as a missing state.
            Inside the row (on a line of its own), since some forms lay their children out in a grid. */}
        {currentPreset == null ? (
          <p className="preset-row__custom muted-text">
            {t("presets.custom", { defaultValue: "Custom settings: no preset matches them." })}
          </p>
        ) : null}
      </div>

      <TuningSlot render={renderTuning}>
      <LaunchTuningSliders
        settings={settings}
        onChange={onChange}
        selectedStrategy={selectedStrategy}
        isGgufBackend={isGgufBackend}
        tensorfoldRuns={tensorfoldRuns}
        showMoeOffload={showMoeOffload}
        preview={preview}
        selectedModelRef={selectedModelRef}
        fp16LayersSupported={fp16LayersSupported}
        clampedContext={clampedContext}
        contextMin={contextMin}
        contextStep={contextStep}
        sliderMaxContext={sliderMaxContext}
        tensorfoldCap={tensorfoldCap}
        tensorfoldFullWindow={tensorfoldFullWindow}
        nativeFit={nativeFit}
        showTemperature={showTemperature}
      />

      <div className="toggle-column">
        <LaunchMemorySwitches
          settings={settings}
          onChange={onChange}
          isGgufBackend={isGgufBackend}
          visionProjector={visionProjector}
          expandedInfo={expandedInfo}
          onExpandedInfoChange={setExpandedInfo}
        />
        <SpeculativeDecodingToggles
          settings={settings}
          onChange={onChange}
          expandedInfo={expandedInfo}
          onExpandedInfoChange={setExpandedInfo}
          selectedBackend={selectedBackend}
          isGgufBackend={isGgufBackend}
          dflashInfo={dflashInfo}
          dflashSupport={dflashSupport}
          dflashInstalled={dflashInstalled}
          canInstallDflashForModel={canInstallDflashForModel}
          mtplxSupersedesDflash={mtplxSupersedesDflash}
          showDflashInstallTerminal={showDflashInstallTerminal}
          dflashInstallLog={dflashInstallLog}
          onInstallPackage={onInstallPackage}
          installingPackage={installingPackage}
          tensorfoldShown={tensorfoldShown}
          tensorfoldActive={tensorfoldActive}
          tensorfoldInfo={tensorfoldInfo}
          onInstallTensorfold={onInstallTensorfold}
          installingTensorfold={installingTensorfold}
          tensorfoldJob={tensorfoldJob}
          totalMemoryGb={totalMemoryGb}
          isAppleSilicon={isAppleSilicon}
          mtplxInfo={mtplxInfo}
          onInstallMtplx={onInstallMtplx}
          installingMtplx={installingMtplx}
          mtplxJob={mtplxJob}
          ggufSpecSupported={ggufSpecSupported}
          ggufMtpModelSupported={ggufMtpModelSupported}
          selectedModelNames={[selectedCanonicalRepo, selectedModelRef, selectedModelName]}
        />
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
          moeCpuLayers={showMoeOffload && selectedModelRef ? moeCpuLayersForLoad(settings, selectedModelRef) : null}
          fitEnabled={settings.fitModelInMemory}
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
