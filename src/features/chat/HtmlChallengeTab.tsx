import { type CSSProperties, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { apiFetch } from "../../api";
import type { MtplxJobState } from "../../api";
import type { TensorfoldLaunchControls } from "../../components/tensorfoldSupport";
import type { LaunchPreferences, StrategyInstallLog, SystemStats } from "../../types";
import type { ChatModelOption } from "../../types/chat";
import {
  buildComparePayload,
  cloneLaunchSettings,
  compareSlotLabels,
  compareTargets,
  modelUsesMtplx,
  modelUsesTensorfold,
  summarizeLaunchSettings,
  type CompareTarget,
} from "./CompareView";
import {
  type ChallengeSlot,
  type ChallengeSlotState,
  type HtmlChallengeLayoutMode,
  type HtmlChallengeManifest,
  type HtmlChallengeStreamEvent,
  type HtmlChallengeReasoningEffort,
  type HtmlChallengeThinkingMode,
  type HtmlValidation,
  challengeGridColumns,
  clampNumber,
  defaultChallengeSlot,
  type HtmlChallengeManifestSlot,
  displayChallengeTitle,
  emptyCodeViews,
  emptyPreviewBackgrounds,
  emptySlotState,
  emptySlotStates,
  emptyStreamAtBottom,
  htmlValidationForState,
  isTextModelOption,
  normalizeReasoningEffort,
  normalizeThinkingMode,
  randomChallengeSeed,
  settingsFromManifest,
} from "./htmlChallengeHelpers";
import {
  type HtmlChallengeModelPayload,
  applySlotStreamEvent,
  buildRetryModelPayload,
  compactSettingsSummary,
  isRepairableState,
  isRetryableState,
  modelKeyFromManifestSlot,
  slotBusyMessage,
  slotSubtitle,
  stateFromManifestSlot,
} from "./html_challenge/htmlChallengeTabHelpers";
import {
  deleteChallenge,
  fetchChallenge,
  fetchChallengeFile,
  fetchChallengeList,
  patchSlotValidation,
  readChallengeStream,
} from "./html_challenge/challengeApi";
import { ChallengeModelCard } from "./html_challenge/ChallengeModelCard";
import { ChallengePickerModal } from "./html_challenge/ChallengePickerModal";
import { ChallengePromptLibraryModal } from "./html_challenge/ChallengePromptLibraryModal";
import { ChallengeSetupPanel } from "./html_challenge/ChallengeSetupPanel";
import { ChallengeSlotPanel } from "./html_challenge/ChallengeSlotPanel";
import { useChallengePreview } from "./html_challenge/useChallengePreview";
import { usePreviewValidation } from "./html_challenge/usePreviewValidation";
import "./htmlChallenge.css";
import { appConfirmAction } from "../../utils/appConfirm";

interface HtmlChallengeTabProps {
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
  fileRevealLabel: string;
  onRevealPath: (path: string) => void;
  onOpenFilePath: (path: string) => void;
}

export function HtmlChallengeTab({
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
  fileRevealLabel,
  onRevealPath,
  onOpenFilePath,
}: HtmlChallengeTabProps) {
  const { t } = useTranslation("chat");
  const [title, setTitle] = useState("");
  const [prompt, setPrompt] = useState("");
  const [promptLibraryOpen, setPromptLibraryOpen] = useState(false);
  const [slots, setSlots] = useState<ChallengeSlot[]>(() => [
    defaultChallengeSlot("a", launchSettings),
    defaultChallengeSlot("b", launchSettings),
  ]);
  const [slotStates, setSlotStates] = useState<Record<CompareTarget, ChallengeSlotState>>(emptySlotStates);
  const [busy, setBusy] = useState(false);
  const [manifest, setManifest] = useState<HtmlChallengeManifest | null>(null);
  const [challenges, setChallenges] = useState<HtmlChallengeManifest[]>([]);
  const [selectedChallengeId, setSelectedChallengeId] = useState("");
  const [historySearch, setHistorySearch] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [loadingChallengeId, setLoadingChallengeId] = useState<string | null>(null);
  const [layoutMode, setLayoutMode] = useState<HtmlChallengeLayoutMode>("row");
  const [expandedHtmlSlot, setExpandedHtmlSlot] = useState<CompareTarget | null>(null);
  const [codeViewSlots, setCodeViewSlots] = useState<Record<CompareTarget, boolean>>(emptyCodeViews);
  const [pickerTarget, setPickerTarget] = useState<CompareTarget | null>(null);
  // When true, confirming the picker re-runs the slot's challenge with the
  // newly chosen model so manifest filename + metadata stay consistent.
  const [pickerAutoRetry, setPickerAutoRetry] = useState(false);
  const [pickerInitialKey, setPickerInitialKey] = useState("");
  const [pickerInitialSettings, setPickerInitialSettings] = useState<LaunchPreferences>(() => cloneLaunchSettings(launchSettings));
  const abortRef = useRef<AbortController | null>(null);

  const textModelOptions = modelOptions.filter(isTextModelOption);
  const selectedBySlot = Object.fromEntries(
    slots.map((slot) => [slot.id, textModelOptions.find((option) => option.key === slot.modelKey) ?? null]),
  ) as Record<CompareTarget, ChatModelOption | null>;
  const allSelected = slots.every((slot) => selectedBySlot[slot.id] != null);
  const installPackage = onInstallPackage ?? (() => {});
  const completedChallenge = Boolean(
    manifest?.slots.length
      && manifest.slots.every((slot) => slot.status === "done" || slot.status === "error"),
  );
  const completedValidChallenge = Boolean(
    manifest
      && completedChallenge
      && slots.every((slot) => htmlValidationForState(slotStates[slot.id])?.status === "valid"),
  );
  const selectedChallenge = challenges.find((challenge) => challenge.id === selectedChallengeId) ?? null;
  const visibleSlots = expandedHtmlSlot
    ? slots.filter((slot) => slot.id === expandedHtmlSlot)
    : slots;
  const {
    streamAtBottom, setStreamAtBottom, previewBackgrounds, setPreviewBackgrounds, handleStreamScroll, scrollStreamToBottom,
    attachStream, attachFrame, attachFrameShell, markPreviewActive, focusPreviewFrame, forwardPreviewKey,
  } = useChallengePreview(slots, slotStates, expandedHtmlSlot);

  useEffect(() => {
    void refreshChallengeHistory();
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  usePreviewValidation(manifest?.id, setSlotStates, persistSlotValidation);

  function updateSlot(slotId: CompareTarget, patch: Partial<ChallengeSlot>) {
    setSlots((current) => current.map((slot) => slot.id === slotId ? { ...slot, ...patch } : slot));
  }

  function addSlot() {
    if (busy || slots.length >= 4) return;
    const nextId = compareTargets[slots.length];
    if (!nextId) return;
    setSlots((current) => [
      ...current,
      defaultChallengeSlot(nextId, launchSettings),
    ]);
  }

  function removeLastSlot() {
    if (busy || slots.length <= 2) return;
    setSlots((current) => current.slice(0, -1));
  }

  function consumeChallengeStream(response: Response) {
    return readChallengeStream(response, applyStreamEvent);
  }

  function retryPayloadForSlot(slot: ChallengeSlot, manifestSlot?: HtmlChallengeManifestSlot) {
    return buildRetryModelPayload(slot, selectedBySlot[slot.id], manifestSlot);
  }

  /** Every slot's output, code view, preview colour and scroll follow back to empty (or to ``states``). */
  function clearSlotViews(states = emptySlotStates()) {
    setSlotStates(states);
    setStreamAtBottom(emptyStreamAtBottom());
    setCodeViewSlots(emptyCodeViews());
    setPreviewBackgrounds(emptyPreviewBackgrounds());
  }

  function newChallenge() {
    if (busy) return;
    setTitle("");
    setPrompt("");
    setManifest(null);
    setExpandedHtmlSlot(null);
    setSelectedChallengeId("");
    setHistorySearch("");
    setHistoryOpen(false);
    clearSlotViews();
    setSlots([
      defaultChallengeSlot("a", launchSettings),
      defaultChallengeSlot("b", launchSettings),
    ]);
  }

  function usePromptInNewChallenge() {
    if (busy || !manifest) return;
    setManifest(null);
    setExpandedHtmlSlot(null);
    setSelectedChallengeId("");
    setHistorySearch("");
    setHistoryOpen(false);
    clearSlotViews();
    setSlots((current) => current.map((slot) => ({
      ...slot,
      settings: cloneLaunchSettings(slot.settings),
      seed: slot.seed ?? randomChallengeSeed(),
    })));
  }

  async function refreshChallengeHistory(selectId?: string) {
    const nextChallenges = await fetchChallengeList();
    setChallenges(nextChallenges);
    setSelectedChallengeId((current) => {
      if (selectId) return selectId;
      return current && nextChallenges.some((challenge) => challenge.id === current)
        ? current
        : "";
    });
    return nextChallenges;
  }

  async function deleteChallengeById(challengeId: string, label?: string) {
    if (busy || !challengeId) return;
    const display = label
      || (manifest?.id === challengeId ? displayChallengeTitle(manifest) : "")
      || (selectedChallenge?.id === challengeId ? displayChallengeTitle(selectedChallenge) : "")
      || (challenges.find((c) => c.id === challengeId)
        ? displayChallengeTitle(challenges.find((c) => c.id === challengeId)!)
        : t("htmlChallenge.thisChallengeFallback", { defaultValue: "this challenge" }));
    const confirmed = await appConfirmAction(t("htmlChallenge.deleteConfirm", {
      defaultValue: "Move \"{title}\" to the .trash folder? You can restore it from disk if needed.",
      title: display,
    }), "delete");
    if (!confirmed) return;
    const result = await deleteChallenge(challengeId);
    if (!result.ok) {
      const firstSlot = slots[0]?.id ?? "a";
      setSlotStates((current) => ({
        ...current,
        [firstSlot]: {
          ...current[firstSlot],
          error: result.error ?? t("htmlChallenge.errors.deleteFailed", { defaultValue: "Delete challenge failed." }),
          done: true,
        },
      }));
      return;
    }
    if (manifest?.id === challengeId || selectedChallengeId === challengeId) {
      newChallenge();
    }
    await refreshChallengeHistory();
  }

  async function persistSlotValidation(challengeId: string, target: CompareTarget, validation: HtmlValidation) {
    const updated = await patchSlotValidation(challengeId, target, validation);
    if (updated) setManifest(updated);
  }

  async function loadChallenge(challengeId: string) {
    if (busy || !challengeId) return;
    setLoadingChallengeId(challengeId);
    try {
      const challenge = await fetchChallenge(challengeId);
      if (!challenge) return;

      const manifestSlots = challenge.slots
        .filter((slot) => compareTargets.includes(slot.slotId))
        .slice(0, 4);
      const nextSlots = manifestSlots.length >= 2
        ? manifestSlots.map((slot) => ({
          id: slot.slotId,
          modelKey: modelKeyFromManifestSlot(slot, textModelOptions),
          settings: settingsFromManifest(slot.settings, launchSettings),
          thinkingMode: normalizeThinkingMode(slot.thinkingMode ?? challenge.thinkingMode),
          reasoningEffort: normalizeReasoningEffort(slot.reasoningEffort ?? challenge.reasoningEffort),
          seed: typeof slot.seed === "number" ? slot.seed : null,
        }))
        : [
          defaultChallengeSlot("a", launchSettings),
          defaultChallengeSlot("b", launchSettings),
        ];
      const nextStates = emptySlotStates();

      for (const slot of manifestSlots) {
        const nextState = stateFromManifestSlot(slot);
        if (slot.filename) {
          const fileResult = await fetchChallengeFile(challenge.id, slot.slotId);
          nextState.done = true;
          if (fileResult.status === "ok") {
            nextState.html = fileResult.html ?? "";
            nextState.deleted = false;
          } else if (fileResult.status === "deleted") {
            nextState.deleted = true;
          } else {
            nextState.error = fileResult.error;
          }
        }
        nextStates[slot.slotId] = nextState;
      }

      setTitle(displayChallengeTitle(challenge));
      setPrompt(challenge.prompt);
      setSlots(nextSlots);
      clearSlotViews(nextStates);
      setManifest(challenge);
      setExpandedHtmlSlot(null);
      setSelectedChallengeId(challenge.id);
      setHistorySearch("");
      setHistoryOpen(false);
    } finally {
      setLoadingChallengeId(null);
    }
  }

  function openPicker(target: CompareTarget) {
    const slot = slots.find((item) => item.id === target);
    setPickerInitialKey(slot?.modelKey ?? "");
    setPickerInitialSettings(cloneLaunchSettings(slot?.settings ?? launchSettings));
    setPickerAutoRetry(false);
    setPickerTarget(target);
  }

  // Used after a challenge has run (manifest exists). Confirming the picker
  // automatically re-runs that slot so filename + metadata + rendered HTML
  // all reflect the newly-chosen model — no orphan files or stale labels.
  function openPickerForChangeModel(target: CompareTarget) {
    const slot = slots.find((item) => item.id === target);
    setPickerInitialKey(slot?.modelKey ?? "");
    setPickerInitialSettings(cloneLaunchSettings(slot?.settings ?? launchSettings));
    setPickerAutoRetry(true);
    setPickerTarget(target);
  }

  function applyStreamEvent(event: HtmlChallengeStreamEvent) {
    if (event.challenge) {
      setManifest(event.challenge);
      setSelectedChallengeId(event.challenge.id);
      setTitle(displayChallengeTitle(event.challenge));
    }
    if (event.challengeDone) {
      setBusy(false);
      return;
    }
    setSlotStates((current) => applySlotStreamEvent(current, event));
  }

  async function runChallenge() {
    if (!title.trim() || !prompt.trim() || !allSelected) return;
    setBusy(true);
    setManifest(null);
    clearSlotViews();
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      let finalChallengeId = "";
      const response = await apiFetch("/api/chat/html-challenges", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: title.trim(),
          prompt: prompt.trim(),
          models: slots.map((slot) => retryPayloadForSlot(slot)!),
        }),
        signal: controller.signal,
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        const firstSlot = slots[0]?.id ?? "a";
        setSlotStates((current) => ({
          ...current,
          [firstSlot]: {
            ...current[firstSlot],
            error: detail?.detail ?? t("htmlChallenge.errors.challengeFailed", { defaultValue: "Challenge failed" }),
          },
        }));
        setBusy(false);
        return;
      }
      finalChallengeId = await consumeChallengeStream(response);
      await refreshChallengeHistory(finalChallengeId || undefined);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      const firstSlot = slots[0]?.id ?? "a";
      setSlotStates((current) => ({
        ...current,
        [firstSlot]: { ...current[firstSlot], error: String(err), done: true },
      }));
    } finally {
      setBusy(false);
    }
  }

  async function retryChallengeSlot(slot: ChallengeSlot, overridePayload?: HtmlChallengeModelPayload) {
    await runSlotRequest(slot, "retry", {}, overridePayload,
      t("htmlChallenge.status.queuedRetry", { defaultValue: "Queued retry..." }),
      t("htmlChallenge.errors.retryFailed", { defaultValue: "Retry failed" }));
  }

  async function repairChallengeSlot(slot: ChallengeSlot, mode: "continue" | "repair") {
    await runSlotRequest(slot, "repair", { mode }, undefined,
      mode === "continue"
        ? t("htmlChallenge.status.queuedContinuation", { defaultValue: "Queued continuation..." })
        : t("htmlChallenge.status.queuedRepair", { defaultValue: "Queued repair..." }),
      t("htmlChallenge.errors.repairFailed", { defaultValue: "Repair failed" }));
  }

  /** Runs one slot again (``retry``) or asks it to continue or repair its page (``repair``), streaming the result. */
  async function runSlotRequest(
    slot: ChallengeSlot,
    action: "retry" | "repair",
    extraBody: Record<string, unknown>,
    overridePayload: HtmlChallengeModelPayload | undefined,
    queuedMessage: string,
    failedMessage: string,
  ) {
    const challengeId = manifest?.id;
    const manifestSlot = manifest?.slots.find((item) => item.slotId === slot.id);
    const modelPayload = overridePayload ?? retryPayloadForSlot(slot, manifestSlot);
    if (busy || !challengeId || !modelPayload) return;

    setBusy(true);
    setStreamAtBottom((current) => ({ ...current, [slot.id]: true }));
    setSlotStates((current) => ({
      ...current,
      [slot.id]: { ...emptySlotState(), loading: true, loadingMessage: queuedMessage },
    }));
    const failSlot = (error: string) => setSlotStates((current) => ({
      ...current,
      [slot.id]: { ...current[slot.id], error, done: true, loading: false },
    }));

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const response = await apiFetch(
        `/api/chat/html-challenges/${encodeURIComponent(challengeId)}/slots/${encodeURIComponent(slot.id)}/${action}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...extraBody, model: modelPayload }),
          signal: controller.signal,
        },
      );
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        failSlot(detail?.detail ?? failedMessage);
        return;
      }
      const finalChallengeId = await consumeChallengeStream(response);
      await refreshChallengeHistory(finalChallengeId || challengeId);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      failSlot(String(err));
    } finally {
      setBusy(false);
    }
  }

  function cancelChallenge() {
    abortRef.current?.abort();
    setBusy(false);
  }

  function updateSlotThinking(
    slotId: CompareTarget,
    thinkingMode: HtmlChallengeThinkingMode,
    reasoningEffort?: HtmlChallengeReasoningEffort,
  ) {
    updateSlot(slotId, {
      thinkingMode,
      reasoningEffort: reasoningEffort ?? slots.find((slot) => slot.id === slotId)?.reasoningEffort ?? "medium",
    });
  }

  function updateSlotTemperature(slotId: CompareTarget, value: number) {
    updateSlot(slotId, {
      settings: {
        ...(slots.find((slot) => slot.id === slotId)?.settings ?? cloneLaunchSettings(launchSettings)),
        temperature: clampNumber(value, 0, 2),
      },
    });
  }

  function updateSlotSeed(slotId: CompareTarget, value: number | null) {
    updateSlot(slotId, {
      seed: value == null ? null : Math.round(clampNumber(value, 0, 2147483647)),
    });
  }

  function toggleCodeView(slotId: CompareTarget) {
    setCodeViewSlots((current) => ({ ...current, [slotId]: !current[slotId] }));
  }

  function shouldRenderChallengeSlot(slot: ChallengeSlot) {
    const state = slotStates[slot.id];
    return Boolean(
      manifest
        || busy
        || state.loading
        || state.text
        || state.reasoning
        || state.done
        || state.deleted
        || state.error
        || state.html
        || state.filename
        || state.filePath,
    );
  }

  function renderChallengeCard(slot: ChallengeSlot, index: number) {
    const state = slotStates[slot.id];
    const option = selectedBySlot[slot.id];
    const manifestSlot = manifest?.slots.find((item) => item.slotId === slot.id);
    const modelLabel = option?.label ?? manifestSlot?.displayLabel ?? manifestSlot?.modelName ?? "";
    const subtitle = slotSubtitle(state) || manifestSlot?.status || "";
    const waitingLabel = slotBusyMessage(slot, index, manifestSlot, slots, slotStates, manifest?.slots, compareSlotLabels(t));
    const showLatestButton = !streamAtBottom[slot.id] && Boolean(state.text) && !state.html;
    const retryable = isRetryableState(state);
    const repairable = isRepairableState(state);
    const retryPayload = retryable ? retryPayloadForSlot(slot, manifestSlot) : null;
    const isExpanded = expandedHtmlSlot === slot.id;
    // Show Change Model on every manifested slot (any status) so a wrongly
    // picked or retried-into-the-wrong-model slot can be swapped without
    // first having to fail / repair. Confirming the picker auto-retries to
    // keep filename + manifest + rendered HTML consistent.
    const canChangeModel = Boolean(manifest && manifestSlot);
    // Bind the option + mtplx context so the summary label reflects which
    // engine the backend will actually route to.
    const summarizeForSlot = (settings: ChallengeSlot["settings"]) =>
      summarizeLaunchSettings(settings, {
        usesMtplx: modelUsesMtplx(option, settings, mtplxSystemInfo),
        usesTensorfold: modelUsesTensorfold(option, settings, tensorfold),
      });
    const settingsSummary = compactSettingsSummary(slot, state, summarizeForSlot);

    return (
      <div key={slot.id} className="html-challenge-card-stack">
        {!busy && !completedChallenge ? (
          <ChallengeModelCard
            slot={slot}
            option={option}
            manifestSlot={manifestSlot}
            busy={busy}
            completedChallenge={completedChallenge}
            isLastSlot={slot.id === slots[slots.length - 1]?.id}
            canRemove={slots.length > 2}
            summary={summarizeForSlot(slot.settings)}
            onUpdateThinking={updateSlotThinking}
            onUpdateTemperature={updateSlotTemperature}
            onUpdateSeed={updateSlotSeed}
            onRemoveLastSlot={removeLastSlot}
            onOpenPicker={openPicker}
          />
        ) : null}
        {shouldRenderChallengeSlot(slot) ? (
          <ChallengeSlotPanel
            slot={slot}
            state={state}
            manifest={manifest}
            manifestSlot={manifestSlot}
            modelLabel={modelLabel}
            subtitle={subtitle}
            waitingLabel={waitingLabel}
            busy={busy}
            isExpanded={isExpanded}
            showLatestButton={showLatestButton}
            retryable={retryable}
            repairable={repairable}
            hasRetryPayload={Boolean(retryPayload)}
            canChangeModel={canChangeModel}
            isCodeView={codeViewSlots[slot.id]}
            previewBackground={previewBackgrounds[slot.id]}
            fileRevealLabel={fileRevealLabel}
            settingsSummary={settingsSummary}
            onSetExpanded={setExpandedHtmlSlot}
            onScrollStreamToBottom={scrollStreamToBottom}
            onToggleCodeView={toggleCodeView}
            onChangeModel={openPickerForChangeModel}
            onRetrySlot={() => void retryChallengeSlot(slot)}
            onRepairSlot={(mode) => void repairChallengeSlot(slot, mode)}
            onRevealPath={onRevealPath}
            onOpenFilePath={onOpenFilePath}
            onAttachStream={attachStream}
            onAttachFrame={attachFrame}
            onAttachFrameShell={attachFrameShell}
            onStreamScroll={handleStreamScroll}
            onMarkPreviewActive={markPreviewActive}
            onFocusPreviewFrame={focusPreviewFrame}
            onForwardPreviewKey={forwardPreviewKey}
          />
        ) : null}
      </div>
    );
  }

  return (
    <div className="html-challenge-layout">
      {!expandedHtmlSlot ? (
        <ChallengeSetupPanel
          title={title}
          prompt={prompt}
          busy={busy}
          manifest={manifest}
          challenges={challenges}
          selectedChallengeId={selectedChallengeId}
          historySearch={historySearch}
          historyOpen={historyOpen}
          loadingChallengeId={loadingChallengeId}
          layoutMode={layoutMode}
          slotCount={slots.length}
          completedChallenge={completedChallenge}
          completedValidChallenge={completedValidChallenge}
          canRunChallenge={Boolean(title.trim() && prompt.trim() && allSelected)}
          modelsPicked={allSelected}
          onTitleChange={setTitle}
          onPromptChange={setPrompt}
          onLayoutModeChange={setLayoutMode}
          onHistorySearchChange={setHistorySearch}
          onHistoryOpenChange={setHistoryOpen}
          onLoadChallenge={(id) => void loadChallenge(id)}
          onDeleteChallenge={(id, label) => void deleteChallengeById(id, label)}
          onNewChallenge={newChallenge}
          onAddSlot={addSlot}
          onCancelChallenge={cancelChallenge}
          onRunChallenge={() => void runChallenge()}
          onUsePromptInNewChallenge={usePromptInNewChallenge}
          onRevealPath={onRevealPath}
          onOpenFilePath={onOpenFilePath}
          onBrowsePrompts={() => setPromptLibraryOpen(true)}
        />
      ) : null}

      <div
        className={`html-challenge-grid html-challenge-grid--${expandedHtmlSlot ? "expanded" : layoutMode}`}
        style={{ "--challenge-columns": expandedHtmlSlot ? "minmax(0, 1fr)" : challengeGridColumns(slots.length, layoutMode) } as CSSProperties}
      >
        {visibleSlots.map((slot, index) => renderChallengeCard(slot, index))}
      </div>

      <ChallengePickerModal
        target={pickerTarget}
        initialKey={pickerInitialKey}
        initialSettings={pickerInitialSettings}
        textModelOptions={textModelOptions}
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
        onConfirm={(selectedKey, newSettings) => {
          if (pickerTarget) {
            const target = pickerTarget;
            const slot = slots.find((item) => item.id === target);
            updateSlot(target, {
              modelKey: selectedKey,
              settings: newSettings,
            });
            if (pickerAutoRetry && slot && manifest?.id) {
              const option = textModelOptions.find((item) => item.key === selectedKey);
              if (option) {
                const payload: HtmlChallengeModelPayload = {
                  ...buildComparePayload(option, newSettings),
                  thinkingMode: slot.thinkingMode,
                  reasoningEffort: slot.thinkingMode === "auto" ? slot.reasoningEffort : undefined,
                  seed: slot.seed,
                };
                // Run after state flush so the slot's modelKey reflects the
                // newly chosen option in any subsequent UI reads.
                window.setTimeout(() => {
                  void retryChallengeSlot({ ...slot, modelKey: selectedKey, settings: newSettings }, payload);
                }, 0);
              }
            }
          }
          setPickerAutoRetry(false);
          setPickerTarget(null);
        }}
        onClose={() => {
          setPickerAutoRetry(false);
          setPickerTarget(null);
        }}
        onInstallPackage={installPackage}
      />

      <ChallengePromptLibraryModal
        open={promptLibraryOpen}
        onSelect={(entry) => {
          setTitle(entry.title);
          setPrompt(entry.prompt);
          setPromptLibraryOpen(false);
        }}
        onClose={() => setPromptLibraryOpen(false)}
      />
    </div>
  );
}
