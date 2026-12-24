import { useEffect, useId, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { RuntimeControls } from "./RuntimeControls";
import { number, sizeLabel } from "../utils";
import type { BusyAdvice, LaunchPreferences, LoadedModel, ModelCapabilities, PreviewMetrics, StrategyInstallLog, SystemStats } from "../types";
import { loadedModelMatchesRuntimeProfile, resolveChatRuntimeProfile } from "../utils/chatRuntime";
import type { ChatModelOption } from "../types/chat";
import { fetchBusyAdvice, type MtplxJobState } from "../api";
import { BusyAdviceNotice } from "./BusyAdviceNotice";
import { useDialogFocus } from "../hooks/useDialogFocus";
import { isVisibleAdvice, needsConfirmation } from "./busyAdvice";
import { candidateKeys } from "./runtimeSupport";
import { Disclosure } from "./Disclosure";
import { LlamaCudaNotice } from "./LlamaCudaNotice";
import { cardSplitFor, moeCpuLayersForLoad } from "./MoeOffloadField";
import { LAUNCH_SETTING_KEYS, cacheLabel, contextLabel, launchDefaultsFor, launchSettingsChanged } from "./launchSettingsSummary";
import { getCacheFitStatus, usableCardGb } from "../utils/cache";
import { backdropDismiss } from "../utils/backdropDismiss";
import "./modelLaunchModal.css";
import { tensorfoldLaunchInfoFor, tensorfoldNotOffered, type TensorfoldLaunchControls } from "./tensorfoldSupport";
import { TensorfoldNotOffered } from "./TensorfoldNotOffered";

/**
 * Phase 2.11: typed capability badges for the picker. Mirrors the
 * map in ChatHeader so the same flag surfaces with the same label
 * across the loaded-model header and the picker.
 */
const CAPABILITY_BADGES: Array<{
  flag: keyof Omit<ModelCapabilities, "tags">;
  labelKey: string;
  labelDefault: string;
  titleKey: string;
  titleDefault: string;
}> = [
  { flag: "supportsVision", labelKey: "modelLaunchModal.capability.vision.label", labelDefault: "Vision", titleKey: "modelLaunchModal.capability.vision.title", titleDefault: "Model accepts image input" },
  { flag: "supportsTools", labelKey: "modelLaunchModal.capability.tools.label", labelDefault: "Tools", titleKey: "modelLaunchModal.capability.tools.title", titleDefault: "Model supports tool / function calling" },
  { flag: "supportsReasoning", labelKey: "modelLaunchModal.capability.reasoning.label", labelDefault: "Reasoning", titleKey: "modelLaunchModal.capability.reasoning.title", titleDefault: "Model emits a reasoning trace" },
  { flag: "supportsCoding", labelKey: "modelLaunchModal.capability.code.label", labelDefault: "Code", titleKey: "modelLaunchModal.capability.code.title", titleDefault: "Model is tuned for code generation" },
  { flag: "supportsAgents", labelKey: "modelLaunchModal.capability.agents.label", labelDefault: "Agents", titleKey: "modelLaunchModal.capability.agents.title", titleDefault: "Model is tuned for multi-step agentic flows" },
  { flag: "supportsAudio", labelKey: "modelLaunchModal.capability.audio.label", labelDefault: "Audio", titleKey: "modelLaunchModal.capability.audio.title", titleDefault: "Model accepts audio input" },
  { flag: "supportsVideo", labelKey: "modelLaunchModal.capability.video.label", labelDefault: "Video", titleKey: "modelLaunchModal.capability.video.title", titleDefault: "Model accepts video input" },
];

function CapabilityBadges({ capabilities }: { capabilities: ModelCapabilities | null | undefined }) {
  const { t } = useTranslation("common");
  if (!capabilities) return null;
  const active = CAPABILITY_BADGES.filter((entry) => capabilities[entry.flag]);
  if (active.length === 0) return null;
  return (
    <span className="capability-badges" aria-label={t("modelLaunchModal.capabilityBadgesAriaLabel", { defaultValue: "Model capabilities" })}>
      {active.map((entry) => (
        <span
          key={entry.flag}
          className="capability-badge"
          title={t(entry.titleKey, { defaultValue: entry.titleDefault })}
        >
          {t(entry.labelKey, { defaultValue: entry.labelDefault })}
        </span>
      ))}
    </span>
  );
}

export interface ModelLaunchModalProps {
  open: boolean;
  title?: string;
  confirmLabel: string;
  selectedKey?: string;
  collapseOnOpen?: boolean;
  search: string;
  options: ChatModelOption[];
  settings: LaunchPreferences;
  preview: PreviewMetrics;
  availableMemoryGb: number;
  totalMemoryGb: number;
  gpuVramTotalGb?: number | null;
  availableCacheStrategies: SystemStats["availableCacheStrategies"] | undefined;
  dflashInfo?: SystemStats["dflash"];
  installingPackage: string | null;
  installLogs?: Record<string, StrategyInstallLog>;
  turboInstalled?: boolean;
  mtplxSystemInfo?: SystemStats["mtplx"];
  onInstallMtplx?: () => void;
  installingMtplx?: boolean;
  mtplxJob?: MtplxJobState | null;
  /** TensorFold engine state; the launch settings show its block for the
   * selected checkpoint only when TensorFold serves it. */
  tensorfold?: TensorfoldLaunchControls;
  /** FU-056 follow-up: forwarded to ``RuntimeControls`` so the MTPLX
   * block hides on non-Apple-Silicon hosts where MTPLX can't run. */
  isAppleSilicon?: boolean;
  onSelectedKeyChange: (key: string) => void;
  onSearchChange: (value: string) => void;
  /** ``heldFrom``: the model cannot take that much context, so ``value`` is not what the person chose. */
  onSettingChange: <K extends keyof LaunchPreferences>(key: K, value: LaunchPreferences[K], heldFrom?: number) => void;
  onConfirm: (selectedKey: string) => void;
  onClose: () => void;
  onInstallPackage: (strategyId: string) => void;
  /** The dialog only picks a model for later (Compare): this note replaces the busy-machine advice, and the
   * confirm button is never held back by memory, since nothing loads now. */
  pickOnlyNote?: string;
  /** The model loaded now, when confirming would load it again (Load for Chat / Server; CHAT-11): its card says
   * Loaded with the name the composer shows, and the button reloads only when the settings differ. */
  loadedModel?: LoadedModel | null;
  /** Opens Chat Models: offered in the window while there is no chat model to pick. */
  onBrowseModels?: () => void;
}

export function ModelLaunchModal({
  open,
  title,
  confirmLabel,
  selectedKey,
  collapseOnOpen = false,
  search,
  options,
  settings,
  preview,
  availableMemoryGb,
  totalMemoryGb,
  gpuVramTotalGb,
  availableCacheStrategies,
  dflashInfo,
  installingPackage,
  installLogs,
  turboInstalled,
  mtplxSystemInfo,
  onInstallMtplx,
  installingMtplx,
  mtplxJob,
  tensorfold,
  isAppleSilicon = false,
  onSelectedKeyChange,
  onSearchChange,
  onSettingChange,
  onConfirm,
  onClose,
  onInstallPackage,
  pickOnlyNote,
  loadedModel = null,
  onBrowseModels,
}: ModelLaunchModalProps) {
  const { t } = useTranslation("common");
  const resolvedTitle = title ?? t("modelLaunchModal.defaultTitle", { defaultValue: "Select model" });
  const [showList, setShowList] = useState(true);

  useEffect(() => {
    if (!open) {
      setShowList(true);
      return;
    }
    setShowList(!collapseOnOpen);
  }, [open, collapseOnOpen]);

  // The slider already caps at the model's own context window, but the stored
  // setting kept an earlier, larger value, so the memory estimate below was
  // computed for (say) 262K tokens on a 32K model and warned about RAM wrongly.
  useEffect(() => {
    if (!open) return;
    const maxContext = (options.find((option) => option.key === selectedKey) ?? options[0])?.maxContext;
    if (maxContext && settings.contextTokens > maxContext) {
      onSettingChange("contextTokens", maxContext, settings.contextTokens);
    }
  }, [open, options, selectedKey, settings.contextTokens, onSettingChange]);

  // Busy-machine advice for the selected model, read when the dialog opens or the selection changes. It counts
  // the system RAM the load takes: on an NVIDIA card only the part kept off the card (the whole file read as RAM
  // made a 33 GB model on a 24 GB card "not enough memory"), and the chat model loaded now is left out, since the
  // load unloads it first. A pick for later (Compare) loads nothing, so it asks nothing.
  const adviceOption = options.find((option) => option.key === selectedKey) ?? options[0];
  const adviceHostGb = cardSplitFor(preview, moeCpuLayersForLoad(settings, adviceOption?.modelRef))?.ramGb;
  const sizeGbForAdvice = adviceHostGb != null ? Math.round(adviceHostGb * 2) / 2 : adviceOption?.sizeGb;
  const [busyAdvice, setBusyAdvice] = useState<BusyAdvice | null>(null);
  const [busyConfirmed, setBusyConfirmed] = useState(false);
  useEffect(() => {
    setBusyConfirmed(false);
    if (!open || pickOnlyNote) {
      setBusyAdvice(null);
      return;
    }
    let live = true;
    void fetchBusyAdvice(sizeGbForAdvice, { replacesChat: true }).then((advice) => {
      if (live) setBusyAdvice(isVisibleAdvice(advice) ? advice : null);
    });
    return () => {
      live = false;
    };
  }, [open, sizeGbForAdvice, pickOnlyNote]);

  // Escape closes it (the same as a click outside), Tab stays inside and focus goes back to the opener.
  const dialog = useRef<HTMLDivElement>(null);
  const launchSettings = useRef<HTMLDivElement>(null);
  const titleId = useId();
  useDialogFocus(dialog, { active: open, onEscape: onClose });
  // The search field and the picked row go with the list, and the focus went to the page behind (CHAT-22). After a
  // choice the load button is next (AA-25).
  useEffect(() => {
    if (!open || showList || dialog.current?.contains(document.activeElement)) return;
    (dialog.current?.querySelector<HTMLElement>(".modal-footer .primary-button:not([disabled])")
      ?? dialog.current?.querySelector<HTMLElement>("button"))?.focus();
  }, [open, showList]);

  if (!open) return null;

  const searchLower = search.toLowerCase();
  const filteredOptions = options.filter(
    (option) =>
      !searchLower
      || option.label.toLowerCase().includes(searchLower)
      || option.detail.toLowerCase().includes(searchLower),
  );
  const selectedOption = options.find((option) => option.key === selectedKey) ?? options[0] ?? null;
  const resolvedSelectedKey = selectedOption?.key ?? "";
  const listVisible = showList || !selectedOption || search.length > 0;

  const tensorfoldLaunch = tensorfoldLaunchInfoFor(tensorfold, [
    selectedOption?.canonicalRepo,
    selectedOption?.modelRef,
  ]);

  const tensorfoldMissing = tensorfoldNotOffered(tensorfold?.info, selectedOption, options, isAppleSilicon);

  const mtplxModelSupported = (() => {
    if (!mtplxSystemInfo?.supportedModels?.length) return false;
    const modelKeys = candidateKeys([selectedOption?.canonicalRepo, selectedOption?.modelRef]);
    // The name list covers every conversion of a family; a checkpoint the library scan found
    // without MTP weights (a stock 4-bit conversion) is not an MTPLX model.
    if (selectedOption?.mtpHeads === false) return false;
    return mtplxSystemInfo.supportedModels.some((ref) =>
      candidateKeys([ref]).some((k) => modelKeys.includes(k))
    );
  })();

  const moeLayers = moeCpuLayersForLoad(settings, selectedOption?.modelRef);
  const selectedIsLoaded = Boolean(
    loadedModel && selectedOption
      && (loadedModel.ref === selectedOption.modelRef || (loadedModel.path != null && loadedModel.path === selectedOption.path)),
  );
  const loadedSettingsMatch = selectedIsLoaded
    && loadedModelMatchesRuntimeProfile(loadedModel, resolveChatRuntimeProfile(undefined, settings));
  const effectiveConfirmLabel = selectedIsLoaded
    ? loadedSettingsMatch
      ? t("modelLaunchModal.alreadyLoaded", { defaultValue: "Already loaded" })
      : t("modelLaunchModal.reloadWithSettings", { defaultValue: "Reload with these settings" })
    : confirmLabel;
  // The closed Launch settings group says what will be used: cache, context and whether it fits (D0177).
  const launchSummary = [
    tensorfoldLaunch ? null : cacheLabel(settings, availableCacheStrategies),
    t("modelLaunchModal.launchSummaryContext", {
      defaultValue: "{context} context",
      context: contextLabel(settings.contextTokens),
    }),
    selectedOption && !tensorfoldLaunch
      ? getCacheFitStatus(
        preview.optimizedCacheGb, selectedOption.sizeGb ?? preview.diskSizeGb, totalMemoryGb, preview.bits, gpuVramTotalGb,
        cardSplitFor(preview, moeLayers)?.gpuGb, cardSplitFor(preview, moeLayers) ? usableCardGb(preview) : null,
      ).label
      : null,
  ].filter(Boolean).join(" · ");
  const resetLaunchSettings = () => {
    const defaults = launchDefaultsFor(); // the model's own limit holds the context after that, as above
    const put = <K extends keyof typeof defaults>(key: K) => onSettingChange(key, defaults[key]);
    LAUNCH_SETTING_KEYS.forEach((key) => put(key));
    onSettingChange("moeCpuLayers", null);
    onSettingChange("moeCpuLayersFor", null);
  };

  return (
    <div className="modal-overlay" {...backdropDismiss(onClose)}>
      <div
        ref={dialog}
        className="modal-content modal-wide model-launch-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h3 id={titleId}>{resolvedTitle}</h3>
        </div>
        <div className="modal-body">
          {selectedOption ? (
            <div className="model-selected-card">
              <div className="model-selected-info">
                <strong>{selectedIsLoaded && loadedModel?.name ? loadedModel.name : selectedOption.label}</strong>
                {selectedIsLoaded && loadedModel?.name && loadedModel.name !== selectedOption.label ? (
                  <small className="muted-text model-selected-ref">{selectedOption.label}</small>
                ) : null}
                <div className="model-selected-meta">
                  {selectedIsLoaded ? (
                    <span className="badge success model-selected-loaded">
                      {t("modelLaunchModal.loadedBadge", { defaultValue: "Loaded" })}
                    </span>
                  ) : null}
                  {selectedOption.paramsB ? <span className="badge muted">{number(selectedOption.paramsB)}B</span> : null}
                  <span className="badge muted">{selectedOption.format ?? selectedOption.detail}</span>
                  {selectedOption.quantization ? <span className="badge muted">{selectedOption.quantization}</span> : null}
                  {selectedOption.sizeGb ? <span className="badge muted">{sizeLabel(selectedOption.sizeGb)}</span> : null}
                  {selectedOption.contextWindow ? <span className="badge muted">{selectedOption.contextWindow}</span> : null}
                  <span className={`badge ${selectedOption.source === "library" ? "success" : "accent"}`}>{selectedOption.source === "library" ? t("modelLaunchModal.localLibrary", { defaultValue: "Local library" }) : selectedOption.group}</span>
                </div>
                <CapabilityBadges capabilities={selectedOption.capabilities} />
              </div>
              <button
                className="secondary-button"
                type="button"
                onClick={() => {
                  onSearchChange("");
                  setShowList(true);
                }}
              >
                {t("modelLaunchModal.changeButton", { defaultValue: "Change" })}
              </button>
            </div>
          ) : null}

          {listVisible ? (
            <>
              <input
                className="text-input"
                type="search"
                placeholder={t("modelLaunchModal.searchPlaceholder", { defaultValue: "Search models..." })}
                value={search}
                onChange={(event) => onSearchChange(event.target.value)}
                autoFocus
              />
              <div className="model-select-list">
                {filteredOptions.map((option) => (
                  <button
                    key={option.key}
                    className={`model-select-item${option.key === resolvedSelectedKey ? " active" : ""}`}
                    type="button"
                    onClick={() => {
                      onSelectedKeyChange(option.key);
                      onSearchChange("");
                      setShowList(false);
                    }}
                  >
                    <div className="model-select-item-info">
                      <strong>{option.label}</strong>
                      <div className="model-select-item-meta">
                        {option.paramsB ? <span>{number(option.paramsB)}B</span> : null}
                        <span>{option.format ?? option.detail}</span>
                        {option.quantization ? <span>{option.quantization}</span> : null}
                        {option.sizeGb ? <span>{sizeLabel(option.sizeGb)}</span> : null}
                        {/* The context read from the model's own files wins; the catalogue's figure
                            beside it showed one window twice ("262K  256K detected") or two that disagree. */}
                        {option.contextWindow && !option.maxContext ? <span>{option.contextWindow}</span> : null}
                        {option.maxContext ? (
                          <span>
                            {t("modelLaunchModal.contextDetected", {
                              defaultValue: "{contextLabel} detected",
                              contextLabel: option.maxContext >= 1_000_000
                                ? (option.maxContext / 1_048_576).toFixed(1) + "M"
                                : Math.round(option.maxContext / 1024) + "K",
                            })}
                          </span>
                        ) : null}
                      </div>
                      <CapabilityBadges capabilities={option.capabilities} />
                    </div>
                    <span className={`badge ${option.source === "library" ? "success" : "accent"}`}>{option.source === "library" ? t("modelLaunchModal.localLibrary", { defaultValue: "Local library" }) : option.group}</span>
                  </button>
                ))}
                {filteredOptions.length === 0 ? (
                  <div className="model-select-empty">
                    <p>
                      {options.length === 0
                        ? t("modelLaunchModal.emptyLibrary", {
                            defaultValue: "No chat models downloaded yet. Download one under Chat > Models, then come back here.",
                          })
                        : t("modelLaunchModal.emptyState", { defaultValue: "No models match your search." })}
                    </p>
                    {options.length === 0 && onBrowseModels ? (
                      <button className="primary-button" type="button" onClick={onBrowseModels}>
                        {t("chat:emptyBanner.browseDiscover", { defaultValue: "Browse models" })}
                      </button>
                    ) : null}
                  </div>
                ) : null}
              </div>
            </>
          ) : null}

          {selectedOption && /gguf|llama/i.test(selectedOption.backend) ? <LlamaCudaNotice /> : null}

          <div className="model-select-settings" ref={launchSettings}>
            <Disclosure
              id="launch-settings"
              title={t("modelLaunchModal.launchSettings", { defaultValue: "Launch settings" })}
              summary={launchSummary}
              changed={launchSettingsChanged(settings, selectedOption?.maxContext, moeLayers)}
              onReset={resetLaunchSettings}
              resetLabel={t("modelLaunchModal.launchReset", { defaultValue: "Reset launch settings to the app's defaults" })}
              // Opened below a long list, the settings would be out of sight in the dialog's scroll box.
              onToggle={(next) => {
                if (next) requestAnimationFrame(() => launchSettings.current?.scrollIntoView({ block: "start" }));
              }}
            >
            <RuntimeControls
              settings={settings}
              onChange={onSettingChange}
              maxContext={selectedOption?.maxContext}
              diskSizeGb={selectedOption?.sizeGb}
              preview={preview}
              availableMemoryGb={availableMemoryGb}
              totalMemoryGb={totalMemoryGb}
              gpuVramTotalGb={gpuVramTotalGb}
              availableCacheStrategies={availableCacheStrategies}
              onInstallPackage={onInstallPackage}
              installingPackage={installingPackage}
              installLogs={installLogs}
              dflashInfo={dflashInfo}
              selectedBackend={selectedOption?.backend}
              selectedModelRef={selectedOption?.modelRef}
              selectedCanonicalRepo={selectedOption?.canonicalRepo}
              selectedModelName={selectedOption?.model}
              selectedMtpHeads={selectedOption?.mtpHeads}
              visionProjector={selectedOption?.visionProjector === true}
              turboInstalled={turboInstalled}
              mtplxInfo={mtplxSystemInfo ? { available: mtplxSystemInfo.available, outdated: mtplxSystemInfo.outdated, modelSupported: mtplxModelSupported, reason: mtplxSystemInfo.reason } : undefined}
              onInstallMtplx={onInstallMtplx}
              installingMtplx={installingMtplx}
              mtplxJob={mtplxJob}
              tensorfoldInfo={tensorfoldLaunch}
              onInstallTensorfold={tensorfold?.onInstall}
              installingTensorfold={tensorfold?.installing}
              tensorfoldJob={tensorfold?.job}
              isAppleSilicon={isAppleSilicon}
              showMoeOffload
              // Numbers for no model (speed, disk, quality, fit) are not shown (D-105 C).
              showPreview={selectedOption !== null}
              compact
            />
            {tensorfoldMissing && selectedOption ? (
              <TensorfoldNotOffered
                modelName={selectedOption.label}
                served={tensorfoldMissing.served}
                onSelect={onSelectedKeyChange}
              />
            ) : null}
            {pickOnlyNote ? null : (
              <p className="muted-text">
                {t("launchSettingsKept.note", {
                  defaultValue: "When the model has loaded, these settings are kept for every model you load after it, also after a restart.",
                })}
              </p>
            )}
            {selectedOption === null ? (
              <p className="muted-text model-select-preview-hint">
                {t("modelLaunchModal.previewNeedsModel", {
                  defaultValue: "Pick a model to see its expected speed, memory and fit.",
                })}
              </p>
            ) : null}
            </Disclosure>
          </div>
        </div>
        {pickOnlyNote ? (
          <p className="modal-busy-advice muted-text model-launch-pick-note">{pickOnlyNote}</p>
        ) : busyAdvice ? (
          <div className="modal-busy-advice">
            <BusyAdviceNotice advice={busyAdvice} />
            {needsConfirmation(busyAdvice) ? (
              <label className="check-row">
                <input type="checkbox" checked={busyConfirmed} onChange={(event) => setBusyConfirmed(event.target.checked)} />
                {t("modelLaunchModal.busyConfirm", { defaultValue: "Load anyway" })}
              </label>
            ) : null}
          </div>
        ) : null}
        <div className="modal-footer">
          <button
            className="primary-button"
            type="button"
            disabled={!resolvedSelectedKey || loadedSettingsMatch || (needsConfirmation(busyAdvice) && !busyConfirmed)}
            title={loadedSettingsMatch
              ? t("modelLaunchModal.alreadyLoadedHint", { defaultValue: "This model is loaded with these settings. Change a launch setting to reload it." })
              : undefined}
            onClick={() => onConfirm(resolvedSelectedKey)}
          >
            {effectiveConfirmLabel}
          </button>
          <button className="secondary-button" type="button" onClick={onClose}>
            {t("modelLaunchModal.cancelButton", { defaultValue: "Cancel" })}
          </button>
        </div>
      </div>
    </div>
  );
}
