import { useEffect, useRef, useState, type CSSProperties } from "react";
import i18next from "i18next";
import { useTranslation } from "react-i18next";
import { RichMarkdown } from "../../components/RichMarkdown";
import { apiFetch, getCachePreview, readErrorDetail } from "../../api";
import type { MtplxJobState } from "../../api";
import {
  tensorfoldEngaged,
  tensorfoldLaunchInfoFor,
  type TensorfoldLaunchControls,
} from "../../components/tensorfoldSupport";
import { candidateKeys } from "../../components/runtimeSupport";
import { ModelLaunchModal } from "../../components/ModelLaunchModal";
import { moeCpuLayersForLoad } from "../../components/MoeOffloadField";
import { Panel } from "../../components/Panel";
import { CompareSlotFit } from "./CompareSlotFit";
import { ReasoningPanel } from "../../components/ReasoningPanel";
import { emptyPreview } from "../../defaults";
import type { GenerationMetrics, LaunchPreferences, PreviewMetrics, StrategyInstallLog, SystemStats } from "../../types";
import type { ChatModelOption } from "../../types/chat";
import {
  detectBitsPerWeight,
  estimateArchFromParams,
  estimateParamsBFromDisk,
  number,
  sizeLabel,
} from "../../utils";
import {
  requestedSpeculativeMode,
  resolvedDraftModel,
  resolvedSpeculativeMode,
  tensorfoldFellBack,
  runtimeOutcomeWarning,
  runtimeValueText,
} from "./runtimeDetails";
import { newStickyScroll, stickToBottom, updateStickyScroll, type StickyScroll } from "../../utils/stickyScroll";
import { composerEnterKey } from "./ChatComposer";
import { Kept, useKept } from "./compareRun";
import "./compareView.css";

export const compareTargets = ["a", "b", "c", "d"] as const;
export type CompareTarget = typeof compareTargets[number];

export const compareTargetLabels: Record<CompareTarget, string> = {
  a: "Model A",
  b: "Model B",
  c: "Model C",
  d: "Model D",
};

/** The slot names in the app's language; ``t`` is the chat namespace's (keys ``compareView.slot.*``). */
export function compareSlotLabels(
  t: (key: string, options: { defaultValue: string }) => string,
): Record<CompareTarget, string> {
  return Object.fromEntries(
    compareTargets.map((id) => [id, t(`compareView.slot.${id}`, { defaultValue: compareTargetLabels[id] })]),
  ) as Record<CompareTarget, string>;
}

interface CompareSlot {
  id: CompareTarget;
  modelKey: string;
  settings: LaunchPreferences;
}

interface CompareModelState {
  text: string;
  reasoning: string;
  reasoningDone: boolean;
  done: boolean;
  loading: boolean;
  loadingMessage?: string;
  appliedSummary?: string;
  runtimeNote?: string;
  tokS: number;
  promptTokens: number;
  completionTokens: number;
  responseSeconds: number;
  loadSeconds: number;
  totalSeconds: number;
  metrics: GenerationMetrics | null;
  error?: string;
}

interface CompareViewProps {
  modelOptions: ChatModelOption[];
  launchSettings: LaunchPreferences;
  availableMemoryGb: number;
  totalMemoryGb: number;
  gpuVramTotalGb?: number | null;
  availableCacheStrategies?: SystemStats["availableCacheStrategies"];
  dflashInfo?: SystemStats["dflash"];
  turboInstalled?: boolean;
  mtplxSystemInfo?: SystemStats["mtplx"];
  onInstallMtplx?: () => void;
  installingMtplx?: boolean;
  mtplxJob?: MtplxJobState | null;
  tensorfold?: TensorfoldLaunchControls;
  /** FU-056 follow-up: hide MTPLX block on non-Apple-Silicon hosts. */
  isAppleSilicon?: boolean;
  onInstallPackage?: (strategyId: string) => void;
  installingPackage?: string | null;
  installLogs?: Record<string, StrategyInstallLog>;
}

interface CompareStreamEvent extends Partial<GenerationMetrics> {
  model?: CompareTarget;
  loading?: boolean;
  loaded?: boolean;
  message?: string;
  token?: string;
  text?: string;
  done?: boolean;
  error?: string;
  appliedSummary?: string;
  allDone?: boolean;
  reasoning?: string;
  reasoningDone?: boolean;
  loadSeconds?: number;
  totalSeconds?: number;
}

const emptyModelState = (): CompareModelState => ({
  text: "",
  reasoning: "",
  reasoningDone: true,
  done: false,
  loading: false,
  tokS: 0,
  promptTokens: 0,
  completionTokens: 0,
  responseSeconds: 0,
  loadSeconds: 0,
  totalSeconds: 0,
  metrics: null,
});

function emptyModelStates(): Record<CompareTarget, CompareModelState> {
  return {
    a: emptyModelState(),
    b: emptyModelState(),
    c: emptyModelState(),
    d: emptyModelState(),
  };
}

const kept = {
  slots: new Kept<CompareSlot[]>([]),
  prompt: new Kept(""),
  busy: new Kept(false),
  modelStates: new Kept(emptyModelStates()),
  abort: null as AbortController | null,
};

/** The kept slots, two empty ones the first time. A slot without a model follows the launch settings. */
function openSlots(launchSettings: LaunchPreferences): void {
  const slots = kept.slots.get();
  const open: CompareSlot[] = slots.length > 0 ? slots : compareTargets.slice(0, 2).map((id) => ({ id, modelKey: "", settings: launchSettings }));
  kept.slots.set(open.map((slot) => slot.modelKey ? slot : { ...slot, settings: cloneLaunchSettings(launchSettings) }));
}

function emptyAtBottom(): Record<CompareTarget, boolean> {
  return { a: true, b: true, c: true, d: true };
}

const compareMetricKeys = [
  "finishReason",
  "promptTokens",
  "completionTokens",
  "totalTokens",
  "tokS",
  "responseSeconds",
  "runtimeNote",
  "dflashAcceptanceRate",
  "modelRef",
  "canonicalRepo",
  "backend",
  "engineLabel",
  "cacheLabel",
  "cacheStrategy",
  "cacheBits",
  "fp16Layers",
  "fusedAttention",
  "fitModelInMemory",
  "requestedCacheLabel",
  "requestedCacheStrategy",
  "requestedCacheBits",
  "requestedFp16Layers",
  "requestedFitModelInMemory",
  "requestedSpeculativeDecoding",
  "requestedTreeBudget",
  "speculativeDecoding",
  "dflashDraftModel",
  "treeBudget",
  "modelSource",
  "modelPath",
  "contextTokens",
  "generatedAt",
] as const;

function defaultCompareMetrics(): GenerationMetrics {
  return {
    finishReason: "stop",
    promptTokens: 0,
    completionTokens: 0,
    totalTokens: 0,
    tokS: 0,
    runtimeNote: null,
  };
}

function mergeCompareMetrics(
  current: GenerationMetrics | null,
  event: CompareStreamEvent,
): GenerationMetrics | null {
  let hasPatch = false;
  const next: Record<string, unknown> = { ...(current ?? defaultCompareMetrics()) };

  for (const key of compareMetricKeys) {
    if (!(key in event)) continue;
    hasPatch = true;
    next[key] = event[key];
  }

  return hasPatch ? next as unknown as GenerationMetrics : current;
}

export function cloneLaunchSettings(settings: LaunchPreferences): LaunchPreferences {
  return { ...settings };
}

function formatTokenSetting(value: number) {
  if (value >= 1024) return `${Math.round(value / 1024)}K`;
  return String(value);
}

/**
 * Returns true when the backend will route this (option, settings) combo
 * through MtplxEngine — model has baked-in MTP heads + MTPLX venv present
 * + speculative decoding enabled. Mirrors `_select_engine` in
 * controller.py so the summary label matches what actually runs.
 */
export function modelUsesMtplx(
  option: { modelRef?: string | null; canonicalRepo?: string | null; label?: string | null; model?: string | null } | null | undefined,
  settings: LaunchPreferences,
  mtplxInfo: SystemStats["mtplx"] | undefined,
): boolean {
  if (!settings.speculativeDecoding) return false;
  if (!mtplxInfo?.available) return false;
  if (!mtplxInfo.supportedModels?.length) return false;
  const optionKeys = candidateKeys([
    option?.modelRef,
    option?.canonicalRepo,
    option?.model,
    option?.label,
  ]);
  if (optionKeys.length === 0) return false;
  return mtplxInfo.supportedModels.some((ref) => {
    const refKeys = candidateKeys([ref]);
    return refKeys.some((k) => optionKeys.includes(k));
  });
}

/**
 * True when the backend will route this (option, settings) combo through
 * TensorFold: it is installed and the checkpoint is either exclusive to it
 * or served with speculative decoding ticked. Mirrors
 * ``RuntimeController._select_tensorfold``; TensorFold outranks MTPLX.
 */
export function modelUsesTensorfold(
  option: { modelRef?: string | null; canonicalRepo?: string | null } | null | undefined,
  settings: LaunchPreferences,
  tensorfold: TensorfoldLaunchControls | undefined,
): boolean {
  const launch = tensorfoldLaunchInfoFor(tensorfold, [option?.canonicalRepo, option?.modelRef]);
  return tensorfoldEngaged(launch, settings.speculativeDecoding);
}

export function summarizeLaunchSettings(
  settings: LaunchPreferences,
  options?: { usesMtplx?: boolean; usesTensorfold?: boolean },
) {
  const t = (key: string, defaultValue: string, value?: string | number, strategy?: string) =>
    i18next.t(`chat:launchSummary.${key}`, { defaultValue, value, strategy });
  const cacheLabel = settings.cacheStrategy === "native"
    ? t("nativeF16", "Native f16")
    : t("strategyBits", "{strategy} {value}-bit", settings.cacheBits, settings.cacheStrategy);
  // Backend `_select_engine` routes MLX + speculativeDecoding + MTP heads +
  // mtplxAvailable to MtplxEngine regardless of UI label. The summary must
  // reflect what will actually run, so the caller computes ``usesMtplx``
  // from the selected model + mtplxInfo and we honour it here.
  const speculativeLabel = settings.speculativeDecoding
    ? options?.usesTensorfold
      ? "TensorFold"
      : options?.usesMtplx
        ? "MTPLX"
        : settings.treeBudget > 0
          ? t("ddtree", "DDTree {value}", settings.treeBudget)
          : t("speculative", "Speculative")
    : null;
  return [
    cacheLabel,
    t("ctx", "{value} context", formatTokenSetting(settings.contextTokens)),
    t("max", "{value} max", formatTokenSetting(settings.maxTokens)),
    t("temp", "temp {value}", number(settings.temperature)),
    settings.fusedAttention ? t("fusedAttention", "Fused attention") : null,
    speculativeLabel,
    settings.vision ? t("vision", "Vision") : null,
  ].filter(Boolean).join(" · ");
}

function estimatePreviewShape(option: ChatModelOption | null) {
  if (!option) return null;
  let paramsB = option.paramsB ?? 0;
  if (!paramsB && option.sizeGb) {
    const bitsPerWeight = detectBitsPerWeight(`${option.label} ${option.format ?? ""} ${option.quantization ?? ""}`);
    paramsB = estimateParamsBFromDisk(option.sizeGb, bitsPerWeight);
  }
  if (!paramsB) return null;
  return { paramsB, ...estimateArchFromParams(paramsB) };
}

export function useLaunchPreview(option: ChatModelOption | null, settings: LaunchPreferences) {
  const [preview, setPreview] = useState<PreviewMetrics>(emptyPreview);

  useEffect(() => {
    const shape = estimatePreviewShape(option);
    if (!shape) {
      setPreview({
        ...emptyPreview,
        bits: settings.cacheBits,
        fp16Layers: settings.fp16Layers,
        contextTokens: settings.contextTokens,
        summary: option ? i18next.t("chat:compareView.noCachePreview", { defaultValue: "Cache preview unavailable for this model." }) : "",
      });
      return;
    }

    let cancelled = false;
    const timeout = window.setTimeout(() => {
      void (async () => {
        const nextPreview = await getCachePreview({
          bits: settings.cacheBits,
          fp16Layers: settings.fp16Layers,
          numLayers: shape.numLayers,
          numHeads: shape.numHeads,
          numKvHeads: shape.numKvHeads,
          hiddenSize: shape.hiddenSize,
          contextTokens: settings.contextTokens,
          paramsB: shape.paramsB,
          strategy: settings.cacheStrategy,
          // The model's own files, as the chat dialog sends them: without them the backend sized the cache from a
          // generic shape for the parameter count (about 64 GB at 256K for a 27B) and had no card or expert split.
          modelPath: option?.path ?? null,
          modelRepo: option?.canonicalRepo ?? (option?.modelRef.includes("/") ? option.modelRef : null),
          weightsGb: option?.sizeGb ?? null,
          speculative: settings.speculativeDecoding,
          vision: settings.vision ?? false,
        });
        if (!cancelled) setPreview(nextPreview);
      })();
    }, 220);

    return () => {
      cancelled = true;
      window.clearTimeout(timeout);
    };
  }, [
    option?.key,
    option?.label,
    option?.format,
    option?.quantization,
    option?.paramsB,
    option?.sizeGb,
    option?.path,
    option?.canonicalRepo,
    option?.modelRef,
    settings.speculativeDecoding,
    settings.cacheBits,
    settings.fp16Layers,
    settings.contextTokens,
    settings.cacheStrategy,
  ]);

  return preview;
}

export function buildComparePayload(option: ChatModelOption, settings: LaunchPreferences) {
  // The experts-in-RAM count goes only with the model it was chosen for, as for a chat load.
  const launch: LaunchPreferences = { ...settings, moeCpuLayers: moeCpuLayersForLoad(settings, option.modelRef) };
  return {
    modelRef: option.modelRef,
    modelName: option.model,
    displayLabel: option.label,
    displayDetail: option.detail,
    format: option.format ?? undefined,
    quantization: option.quantization ?? undefined,
    sizeGb: option.sizeGb ?? undefined,
    contextWindow: option.contextWindow ?? undefined,
    canonicalRepo: option.canonicalRepo ?? undefined,
    source: option.source,
    path: option.path ?? undefined,
    backend: option.backend,
    launch,
  };
}

/** The slot count as the CSS custom property the grids read (`compareView.css`): two to four columns. */
function slotColumns(count: number) {
  return { "--compare-columns": Math.min(Math.max(count, 2), 4) } as CSSProperties;
}

export function CompareView({
  modelOptions,
  launchSettings,
  availableMemoryGb,
  totalMemoryGb,
  gpuVramTotalGb,
  availableCacheStrategies,
  dflashInfo,
  turboInstalled,
  mtplxSystemInfo,
  onInstallMtplx,
  installingMtplx,
  mtplxJob,
  tensorfold,
  isAppleSilicon = false,
  onInstallPackage,
  installingPackage,
  installLogs,
}: CompareViewProps) {
  const { t } = useTranslation("chat");
  useState(() => openSlots(launchSettings)); // once, before the slots are read
  const [slots, setSlots] = useKept(kept.slots);
  const [prompt, setPrompt] = useKept(kept.prompt);
  const [busy, setBusy] = useKept(kept.busy);
  const [modelStates, setModelStates] = useKept(kept.modelStates);
  const [pickerTarget, setPickerTarget] = useState<CompareTarget | null>(null);
  const [pickerSearch, setPickerSearch] = useState("");
  const [pickerDraftKey, setPickerDraftKey] = useState("");
  const [pickerDraftSettings, setPickerDraftSettings] = useState<LaunchPreferences>(() => cloneLaunchSettings(launchSettings));
  const [resultAtBottom, setResultAtBottom] = useState<Record<CompareTarget, boolean>>(emptyAtBottom);
  const resultSticky = useRef<Record<string, StickyScroll>>({});
  const resultRefs = useRef<Record<CompareTarget, HTMLDivElement | null>>({
    a: null,
    b: null,
    c: null,
    d: null,
  });

  const textModelOptions = modelOptions.filter((option) => {
    const backend = (option.backend ?? "").toLowerCase();
    const format = (option.format ?? option.detail ?? "").toLowerCase();
    const label = option.label.toLowerCase();
    return backend !== ""
      && !format.includes("diffuser")
      && !label.includes("stable-diffusion")
      && !label.includes("flux")
      && !label.includes("sana");
  });

  const selectedBySlot = Object.fromEntries(
    slots.map((slot) => [slot.id, textModelOptions.find((option) => option.key === slot.modelKey) ?? null]),
  ) as Record<CompareTarget, ChatModelOption | null>;
  const pickerDraftOption =
    textModelOptions.find((option) => option.key === pickerDraftKey)
    ?? (pickerTarget ? textModelOptions[0] ?? null : null);
  const pickerDraftPreview = useLaunchPreview(pickerDraftOption, pickerDraftSettings);
  const installPackage = onInstallPackage ?? (() => {});
  const allSelected = slots.every((slot) => selectedBySlot[slot.id] != null);
  const duplicateSelected = (() => {
    const keys = slots.map((slot) => slot.modelKey).filter(Boolean);
    return new Set(keys).size < keys.length;
  })();

  useEffect(() => {
    const handles = slots
      .filter((slot) => resultSticky.current[slot.id]?.stuck ?? true)
      .map((slot) => requestAnimationFrame(() => scrollResultToBottom(slot.id)));
    return () => handles.forEach((handle) => cancelAnimationFrame(handle));
    // modelStates changes on each streamed token; that is intentional so
    // panels auto-scroll only while their latest-content lock is active.
  }, [slots, modelStates, resultAtBottom]);

  function updateSlot(slotId: CompareTarget, patch: Partial<CompareSlot>) {
    setSlots((current) => current.map((slot) => slot.id === slotId ? { ...slot, ...patch } : slot));
  }

  function addSlot() {
    if (busy || slots.length >= 4) return;
    const nextId = compareTargets[slots.length];
    if (!nextId) return;
    setSlots((current) => [
      ...current,
      { id: nextId, modelKey: "", settings: cloneLaunchSettings(launchSettings) },
    ]);
  }

  function removeLastSlot() {
    if (busy || slots.length <= 2) return;
    setSlots((current) => current.slice(0, -1));
  }

  function handleResultScroll(target: CompareTarget) {
    const element = resultRefs.current[target];
    if (!element) return;
    const sticky = (resultSticky.current[target] ??= newStickyScroll());
    const atBottom = updateStickyScroll(element, sticky);
    setResultAtBottom((current) => current[target] === atBottom ? current : { ...current, [target]: atBottom });
  }

  function scrollResultToBottom(target: CompareTarget) {
    const element = resultRefs.current[target];
    if (!element) return;
    stickToBottom(element, (resultSticky.current[target] ??= newStickyScroll()));
    setResultAtBottom((current) => current[target] ? current : { ...current, [target]: true });
  }

  function applyStreamEvent(event: CompareStreamEvent) {
    if (event.allDone) {
      setBusy(false);
      return;
    }
    const target = event.model;
    if (!target) return;
    setModelStates((current) => {
      const prev = current[target];
      let next: CompareModelState = prev;
      if (event.reasoning) {
        next = { ...next, reasoning: next.reasoning + event.reasoning, reasoningDone: false };
      }
      if (event.reasoningDone) {
        next = { ...next, reasoningDone: true };
      }
      if (event.loading) {
        next = { ...next, loading: true, loadingMessage: event.message };
      }
      if (event.loaded) {
        next = {
          ...next,
          loading: false,
          loadSeconds: event.loadSeconds ?? next.loadSeconds,
          appliedSummary: event.appliedSummary ?? next.appliedSummary,
          runtimeNote: event.runtimeNote ?? next.runtimeNote,
          metrics: mergeCompareMetrics(next.metrics, event),
        };
      }
      if (event.token) {
        next = { ...next, loading: false, text: next.text + event.token };
      }
      if (event.done) {
        next = {
          ...next,
          done: true,
          loading: false,
          reasoningDone: true,
          tokS: event.tokS ?? 0,
          promptTokens: event.promptTokens ?? 0,
          completionTokens: event.completionTokens ?? 0,
          responseSeconds: event.responseSeconds ?? 0,
          loadSeconds: event.loadSeconds ?? next.loadSeconds,
          totalSeconds: event.totalSeconds ?? next.totalSeconds,
          appliedSummary: event.appliedSummary ?? next.appliedSummary,
          runtimeNote: event.runtimeNote ?? next.runtimeNote,
          metrics: mergeCompareMetrics(next.metrics, event),
        };
      }
      if (event.error) {
        next = { ...next, error: event.error, done: true, loading: false, reasoningDone: true };
      }
      return { ...current, [target]: next };
    });
  }

  async function handleCompare() {
    if (!prompt.trim() || !allSelected) return;

    setBusy(true);
    setResultAtBottom(emptyAtBottom());
    setModelStates(emptyModelStates());

    const controller = new AbortController();
    kept.abort = controller;

    try {
      const response = await apiFetch("/api/chat/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: prompt.trim(),
          models: slots.map((slot) => buildComparePayload(selectedBySlot[slot.id]!, slot.settings)),
        }),
        signal: controller.signal,
      });

      if (!response.ok) {
        const error = await readErrorDetail(response, t("compareView.requestFailed", { defaultValue: "Request failed" }));
        const firstSlot = slots[0]?.id ?? "a";
        setModelStates((current) => ({
          ...current,
          [firstSlot]: { ...current[firstSlot], error },
        }));
        setBusy(false);
        return;
      }

      const reader = response.body?.getReader();
      if (!reader) return;

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          try {
            applyStreamEvent(JSON.parse(line.slice(6)) as CompareStreamEvent);
          } catch {
            // Skip malformed chunks.
          }
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      const firstSlot = slots[0]?.id ?? "a";
      setModelStates((current) => ({
        ...current,
        [firstSlot]: { ...current[firstSlot], error: String(err) },
      }));
    } finally {
      setBusy(false);
    }
  }

  function handleCancel() {
    kept.abort?.abort();
    setBusy(false);
  }

  function openPicker(target: CompareTarget) {
    const slot = slots.find((item) => item.id === target);
    setPickerSearch("");
    setPickerDraftKey(slot?.modelKey ?? "");
    setPickerDraftSettings(cloneLaunchSettings(slot?.settings ?? launchSettings));
    setPickerTarget(target);
  }

  const slotLabels = compareSlotLabels(t);
  const slotName = (id: CompareTarget) => slotLabels[id];

  function renderModelCard(slot: CompareSlot) {
    const option = selectedBySlot[slot.id];
    const slotLabel = slotName(slot.id);
    return (
      <div key={slot.id}>
        <span className="eyebrow">{slotLabel}</span>
        <div className={`model-selected-card${option ? "" : " compare-slot--empty"}`} style={{ minHeight: 104 }}>
          <div className="model-selected-info">
            <strong>{option?.label ?? t("compareView.selectModel", { defaultValue: "Select a model" })}</strong>
            <div className="model-selected-meta">
              {option?.format ? <span className="badge muted">{option.format}</span> : null}
              {option?.quantization ? <span className="badge muted">{option.quantization}</span> : null}
              {option?.sizeGb ? <span className="badge muted">{sizeLabel(option.sizeGb)}</span> : null}
              {option?.contextWindow ? <span className="badge muted">{option.contextWindow}</span> : null}
              <CompareSlotFit option={option} settings={slot.settings} totalMemoryGb={totalMemoryGb} gpuVramTotalGb={gpuVramTotalGb} />
            </div>
            <small className="muted-text">{summarizeLaunchSettings(slot.settings, { usesMtplx: modelUsesMtplx(option, slot.settings, mtplxSystemInfo), usesTensorfold: modelUsesTensorfold(option, slot.settings, tensorfold) })}</small>
          </div>
          <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
            {slots.length > 2 && slot.id === slots[slots.length - 1]?.id ? (
              <button
                className="secondary-button"
                type="button"
                onClick={removeLastSlot}
                disabled={busy}
                title={t("compareView.removeSlotTitle", { slot: slotLabel, defaultValue: `Remove ${slotLabel}` })}
              >
                {t("compareView.remove", { defaultValue: "Remove" })}
              </button>
            ) : null}
            <button
              className="secondary-button"
              type="button"
              onClick={() => openPicker(slot.id)}
              disabled={busy}
            >
              {option
                ? t("compareView.change", { defaultValue: "Change" })
                : t("compareView.select", { defaultValue: "Select" })}
            </button>
          </div>
        </div>
      </div>
    );
  }

  function renderResultPanel(slot: CompareSlot, index: number) {
    const option = selectedBySlot[slot.id];
    const settings = slot.settings;
    const modelState = modelStates[slot.id];
    const atBottom = resultAtBottom[slot.id];
    const metrics = modelState.metrics;
    const actualSpeculativeMode = metrics ? resolvedSpeculativeMode(metrics) : null;
    const requestedSpecMode = metrics ? requestedSpeculativeMode(metrics) : null;
    const draftModel = metrics ? resolvedDraftModel(metrics) : null;
    const runtimeWarning = metrics ? runtimeOutcomeWarning(metrics) : null;
    const speculativeActive = actualSpeculativeMode != null
      && actualSpeculativeMode !== "Off"
      && actualSpeculativeMode !== "Requested, no compatible draft"
      && !tensorfoldFellBack(metrics?.runtimeNote);
    // The mode that only says that it is speculative needs no "Speculative:" before it.
    const speculativeText = (mode: string) => mode === "Speculative decoding"
      ? runtimeValueText(mode)
      : t("compareView.speculative", { mode: runtimeValueText(mode), defaultValue: "Speculative: {mode}" });
    const speculativeSummary = speculativeActive
      ? [
          speculativeText(actualSpeculativeMode),
          draftModel ? t("compareView.draft", { model: draftModel, defaultValue: "draft {model}" }) : null,
          metrics?.dflashAcceptanceRate != null ? t("compareView.accepted", { value: number(metrics.dflashAcceptanceRate), defaultValue: "{value} avg accepted" }) : null,
        ].filter(Boolean).join(" · ")
      : requestedSpecMode && requestedSpecMode !== "Off" && runtimeWarning
        ? speculativeText(requestedSpecMode)
        : null;
    const showLatestButton = !atBottom && (
      Boolean(modelState.text)
      || Boolean(modelState.reasoning)
      || modelState.loading
      || modelState.done
    );
    const subtitle = modelState.done
      ? `${number(modelState.tokS)} tok/s | ${number(modelState.responseSeconds)}s`
      : modelState.loading
        ? t("compareView.loading", { defaultValue: "Loading..." })
        : modelState.text ? t("compareView.generating", { defaultValue: "Generating..." }) : "";
    const waitingLabel = index === 0
      ? t("compareView.waiting", { defaultValue: "Waiting..." })
      : t("compareView.waitingFor", { defaultValue: "Waiting for {slot} to finish...", slot: slotName(slots[index - 1]?.id ?? "a") });

    return (
      <Panel
        key={slot.id}
        title={slotName(slot.id)}
        subtitle={subtitle}
        actions={showLatestButton ? (
          <button className="secondary-button" type="button" onClick={() => scrollResultToBottom(slot.id)}>
            {t("compare.latest", { defaultValue: "Latest" })}
          </button>
        ) : null}
      >
        <div
          ref={(element) => { resultRefs.current[slot.id] = element; }}
          onScroll={() => handleResultScroll(slot.id)}
          style={{ overflow: "auto", flex: 1, padding: 8 }}
        >
          {option ? <p className="muted-text" style={{ fontSize: 11, margin: "0 0 6px" }}>{option.label} · {option.detail}</p> : null}
          {option ? (
            <p className="muted-text" style={{ fontSize: 11, margin: "0 0 10px" }}>
              {modelState.appliedSummary ?? summarizeLaunchSettings(settings, { usesMtplx: modelUsesMtplx(option, settings, mtplxSystemInfo), usesTensorfold: modelUsesTensorfold(option, settings, tensorfold) })}
            </p>
          ) : null}
          {modelState.loadSeconds > 0 ? (
            <p className="muted-text" style={{ fontSize: 11, margin: "0 0 8px" }}>
              {t("compareView.loadSeconds", { seconds: number(modelState.loadSeconds), defaultValue: "Load {seconds}s" })}
              {modelState.totalSeconds > 0 ? ` · ${t("compareView.totalSeconds", { seconds: number(modelState.totalSeconds), defaultValue: "Total {seconds}s" })}` : ""}
            </p>
          ) : null}
          {runtimeWarning ? (
            <p style={{ fontSize: 11, margin: "0 0 8px", color: "var(--warning, #e4be75)" }}>
              {runtimeWarning}
            </p>
          ) : null}
          {speculativeSummary ? (
            <p className="muted-text" style={{ fontSize: 11, margin: "0 0 8px" }}>
              {speculativeSummary}
            </p>
          ) : null}
          {modelState.runtimeNote ? (
            <p className="muted-text" style={{ fontSize: 11, margin: "0 0 10px" }}>
              {modelState.runtimeNote}
            </p>
          ) : null}
          <ReasoningPanel text={modelState.reasoning} streaming={!modelState.reasoningDone} />
          {modelState.error ? (
            <p style={{ color: "var(--red-1)" }}>{modelState.error}</p>
          ) : modelState.text ? (
            <div className="markdown-content">
              <RichMarkdown>{modelState.text}</RichMarkdown>
            </div>
          ) : modelState.loading ? (
            <p className="muted-text" style={{ fontSize: 13 }}>{modelState.loadingMessage ?? t("compareView.loadingModel", { defaultValue: "Loading model..." })}</p>
          ) : busy ? (
            <p className="muted-text" style={{ fontSize: 13 }}>{waitingLabel}</p>
          ) : !option ? (
            <p className="muted-text compare-result__hint">
              {t("compareView.pickModelHint", { defaultValue: "Pick a model above." })}
            </p>
          ) : null}
        </div>
      </Panel>
    );
  }

  return (
    <div className="compare-view" style={{ display: "flex", flexDirection: "column", height: "100%", gap: 12, overflowY: "auto" }}>
      {/* CHAT-19: the page title already says Compare and the sidebar goes back to Chat, so only the how-it-runs line stays. */}
      <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "0 4px", flexWrap: "wrap" }}>
        <small style={{ color: "var(--ink-dim)", fontSize: 12 }}>
          {t("compareView.subtitle", {
            defaultValue:
              "Queue 2-4 models. Each slot loads exclusively, runs, and unloads before the next slot starts.",
          })}
        </small>
      </div>

      <div className="compare-view__slots" style={slotColumns(slots.length)}>
        {slots.map((slot) => renderModelCard(slot))}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "0 4px", minHeight: 28 }}>
        <button className="secondary-button" type="button" onClick={addSlot} disabled={busy || slots.length >= 4}>
          {t("compareView.addModel", { defaultValue: "Add model" })}
        </button>
        <span className="muted-text" style={{ fontSize: 11 }}>
          {t("compareView.queued", { count: slots.length, defaultValue: "{count}/4 queued" })}
        </span>
        {duplicateSelected ? (
          <span className="muted-text" style={{ fontSize: 11 }}>
            {t("compareView.duplicateNote", {
              defaultValue: "Same model selected in multiple slots; useful for runtime-profile A/B tests.",
            })}
          </span>
        ) : null}
      </div>

      <div className="compare-view__prompt">
        <textarea
          rows={3}
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          onKeyDown={(event) => {
            const isComposing = event.nativeEvent.isComposing || event.keyCode === 229;
            const enter = composerEnterKey({ key: event.key, shiftKey: event.shiftKey, isComposing }, true);
            if (enter !== "send") return;
            event.preventDefault();
            void handleCompare();
          }}
          placeholder={t("compareView.promptPlaceholder", { defaultValue: "Enter a prompt to compare... (Enter to compare, Shift+Enter for new line)" })}
          aria-label={t("compareView.promptLabel", { defaultValue: "Prompt to compare" })}
          className="text-area"
          disabled={busy}
        />
        {busy ? (
          <button className="secondary-button" type="button" onClick={handleCancel}>{t("compareView.cancel", { defaultValue: "Cancel" })}</button>
        ) : (
          <button
            className="primary-button"
            type="button"
            onClick={() => void handleCompare()}
            disabled={!prompt.trim() || !allSelected}
          >
            {t("compareView.compareButton", { defaultValue: "Compare" })}
          </button>
        )}
      </div>

      <div className="compare-view__results" style={slotColumns(slots.length)}>
        {slots.map((slot, index) => renderResultPanel(slot, index))}
      </div>

      <ModelLaunchModal
        open={pickerTarget != null}
        title={pickerTarget
          ? t("compareView.pickerTitleForSlot", { defaultValue: "Select {slot}", slot: slotName(pickerTarget) })
          : t("compareView.pickerTitle", { defaultValue: "Select model" })}
        confirmLabel={pickerTarget
          ? t("compareView.useForSlot", { defaultValue: "Use for {slot}", slot: slotName(pickerTarget) })
          : t("compareView.useModel", { defaultValue: "Use model" })}
        selectedKey={pickerDraftKey}
        collapseOnOpen={Boolean(pickerDraftKey)}
        search={pickerSearch}
        options={textModelOptions}
        settings={pickerDraftSettings}
        preview={pickerDraftPreview}
        availableMemoryGb={availableMemoryGb}
        totalMemoryGb={totalMemoryGb}
        gpuVramTotalGb={gpuVramTotalGb}
        availableCacheStrategies={availableCacheStrategies}
        dflashInfo={dflashInfo}
        installingPackage={installingPackage ?? null}
        installLogs={installLogs}
        turboInstalled={turboInstalled}
        mtplxSystemInfo={mtplxSystemInfo}
        onInstallMtplx={onInstallMtplx}
        installingMtplx={installingMtplx}
        mtplxJob={mtplxJob}
        tensorfold={tensorfold}
        isAppleSilicon={isAppleSilicon}
        onSelectedKeyChange={setPickerDraftKey}
        onSearchChange={setPickerSearch}
        onSettingChange={(key, value) => {
          setPickerDraftSettings((current) => ({ ...current, [key]: value }));
        }}
        onConfirm={(selectedKey) => {
          if (pickerTarget) {
            updateSlot(pickerTarget, {
              modelKey: selectedKey,
              settings: cloneLaunchSettings(pickerDraftSettings),
            });
          }
          setPickerSearch("");
          setPickerTarget(null);
        }}
        onClose={() => {
          setPickerSearch("");
          setPickerTarget(null);
        }}
        onInstallPackage={installPackage}
        pickOnlyNote={t("compareView.pickNote", {
          defaultValue:
            "Nothing loads now. Compare loads one model at a time and unloads your chat model first, so each model only shares memory with what stays loaded: image, video and audio models and other apps.",
        })}
      />
    </div>
  );
}
