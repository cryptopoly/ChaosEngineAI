import i18next from "i18next";
import { useTranslation } from "react-i18next";
import type { ChatSession, ModelCapabilities, ModelLoadingState, WarmModel } from "../../types";
import { MidThreadSwapMenu } from "./MidThreadSwapMenu";
import { cacheLabel, contextLabel } from "../../components/launchSettingsSummary";
import { useComposerPopover } from "./composerPopover";

/**
 * D0177: the model in the composer row. The name opens Select Model (click to change). The arrow beside it opens
 * the model details: whether it is ready, what it can do (the capability chips the thread header used to carry),
 * the launch summary, Unload, and "Send next via" for one turn through another warm model. A thread whose model is
 * not loaded gets its Load model button next to the name, and while a model loads Cancel load is there (SC-15).
 */
const CAPABILITY_BADGES: Array<{
  flag: keyof ModelCapabilities;
  id: string;
  label: string;
  title: string;
}> = [
  { flag: "supportsVision", id: "vision", label: "Vision", title: "Model accepts image input" },
  { flag: "supportsTools", id: "tools", label: "Tools", title: "Model supports tool / function calling" },
  { flag: "supportsReasoning", id: "reasoning", label: "Reasoning", title: "Model emits a reasoning trace" },
  { flag: "supportsCoding", id: "coding", label: "Code", title: "Model is tuned for code generation" },
  { flag: "supportsAgents", id: "agents", label: "Agents", title: "Model is tuned for multi-step agentic flows" },
  { flag: "supportsAudio", id: "audio", label: "Audio", title: "Model accepts audio input" },
  { flag: "supportsVideo", id: "video", label: "Video", title: "Model accepts video input" },
];

export type LoadModelHandler = (payload: {
  modelRef: string;
  modelName?: string;
  canonicalRepo?: string | null;
  source?: string;
  backend?: string;
  path?: string;
  busyLabel?: string;
  cacheStrategy?: string;
  cacheBits?: number;
  fp16Layers?: number;
  fusedAttention?: boolean;
  fitModelInMemory?: boolean;
  contextTokens?: number;
  speculativeDecoding?: boolean;
  treeBudget?: number;
}) => void;

export interface ChatModelControlProps {
  activeChat: ChatSession | undefined;
  activeThreadOptionKey: string | undefined;
  loadedModelRef: string | undefined;
  loadedModelName?: string | null;
  loadedModelCapabilities?: ModelCapabilities | null;
  serverLoading: ModelLoadingState | null;
  loadingModelName?: string | null;
  /** A load is being cancelled, or the model unloaded: once is enough. */
  endingLoad?: boolean;
  modelBusyLabel: string | null;
  busy: boolean;
  /** This thread's turn is running: no one-turn swap now. */
  turnBusy?: boolean;
  warmModels: WarmModel[];
  oneTurnOverride: WarmModel | null;
  onOneTurnOverrideChange: (warm: WarmModel | null) => void;
  onOpenModelSelector: (action: "chat" | "server" | "thread", preselectedKey?: string) => void;
  onLoadModel: LoadModelHandler;
  onUnloadModel: () => void;
}

/** The thread's launch summary ("Native f16 · 8K context · DFlash"), or null when the thread has none. Cache and
 * context are spelled as in Select Model's launch settings (CHAT-17). */
export function threadRuntimeSummary(chat: ChatSession | undefined): string | null {
  if (!chat?.cacheStrategy) return null;
  const t = (key: string, defaultValue: string, value?: string | number) =>
    i18next.t(`chat:launchSummary.${key}`, { defaultValue, value });
  return [
    cacheLabel({ cacheStrategy: chat.cacheStrategy, cacheBits: chat.cacheBits ?? 0 }, undefined),
    chat.contextTokens
      ? ` · ${i18next.t("common:modelLaunchModal.launchSummaryContext", { defaultValue: "{context} context", context: contextLabel(chat.contextTokens) })}`
      : "",
    chat.speculativeDecoding
      ? (chat.treeBudget ? ` · DDTree(${chat.treeBudget})` : chat.dflashDraftModel ? " · DFlash" : ` · ${t("speculativeLower", "speculative")}`)
      : "",
    chat.speculativeDecoding && chat.dflashDraftModel ? ` (${chat.dflashDraftModel.split("/").pop()})` : "",
  ].join("");
}

export function ChatModelControl({
  activeChat,
  activeThreadOptionKey,
  loadedModelRef,
  loadedModelName = null,
  loadedModelCapabilities,
  serverLoading,
  loadingModelName = null,
  endingLoad = false,
  modelBusyLabel,
  busy,
  turnBusy = false,
  warmModels,
  oneTurnOverride,
  onOneTurnOverrideChange,
  onOpenModelSelector,
  onLoadModel,
  onUnloadModel,
}: ChatModelControlProps) {
  const { t } = useTranslation("chat");
  const popover = useComposerPopover();
  const loading = Boolean(serverLoading || modelBusyLabel || loadingModelName);
  // SC-10: with no thread yet, or one without a model of its own, the message goes to the model that is loaded.
  const ready = Boolean(loadedModelRef) && (activeChat?.modelRef ? activeChat.modelRef === loadedModelRef : !loading);
  const modelName = (activeChat?.modelRef ? activeChat.model : null) ?? loadingModelName ?? loadedModelName ?? activeChat?.model;
  const needsLoad = !ready && !loading && Boolean(activeChat?.modelRef);
  const runtimeSummary = threadRuntimeSummary(activeChat);
  const otherLoaded = loadedModelRef && !ready ? loadedModelName ?? loadedModelRef : null;

  const loadThreadModel = () => {
    if (!activeChat?.modelRef) return;
    void onLoadModel({
      modelRef: activeChat.modelRef,
      modelName: activeChat.model,
      canonicalRepo: activeChat.canonicalRepo,
      source: activeChat.modelSource ?? "library",
      backend: activeChat.modelBackend ?? "auto",
      path: activeChat.modelPath ?? undefined,
      cacheStrategy: activeChat.cacheStrategy ?? undefined,
      cacheBits: activeChat.cacheBits ?? undefined,
      fp16Layers: activeChat.fp16Layers ?? undefined,
      fusedAttention: activeChat.fusedAttention ?? undefined,
      fitModelInMemory: activeChat.fitModelInMemory ?? undefined,
      contextTokens: activeChat.contextTokens ?? undefined,
      speculativeDecoding: activeChat.speculativeDecoding ?? undefined,
      treeBudget: activeChat.treeBudget ?? undefined,
    });
  };

  return (
    <div className="composer-model" ref={popover.wrapRef}>
      <div className="composer-model__split">
        <button
          className="secondary-button composer-model__button"
          type="button"
          title={t("composer.model.change", { defaultValue: "Change model" })}
          onClick={() => {
            popover.close(false);
            onOpenModelSelector("chat", activeThreadOptionKey);
          }}
        >
          {ready ? (
            <span className="composer-model__dot composer-model__dot--ready" aria-hidden="true" />
          ) : loading ? (
            <span className="busy-dot" aria-hidden="true" />
          ) : null}
          <span className="composer-model__name">
            {modelName ?? t("header.selectModel", { defaultValue: "Select model" })}
          </span>
          {oneTurnOverride ? (
            <span className="composer-model__next">
              {t("composer.model.nextVia", { name: oneTurnOverride.name, defaultValue: "next: {name}" })}
            </span>
          ) : null}
          {ready ? <span className="sr-only">{t("header.ready", { defaultValue: "Ready" })}</span> : null}
          {loading ? (
            <span className="composer-model__state">{t("header.loading", { defaultValue: "Loading..." })}</span>
          ) : null}
        </button>
        <button
          ref={popover.buttonRef}
          className="secondary-button composer-model__details"
          type="button"
          aria-haspopup="dialog"
          aria-expanded={popover.open}
          aria-label={t("composer.model.details", { defaultValue: "Model details" })}
          title={t("composer.model.details", { defaultValue: "Model details" })}
          onClick={() => popover.setOpen((value) => !value)}
        >
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <polyline points="6 15 12 9 18 15" />
          </svg>
        </button>
      </div>
      {needsLoad ? (
        <button
          className="primary-button action-convert composer-model__load"
          type="button"
          disabled={busy}
          title={t("header.loadChatModel", { defaultValue: "Load this chat's model" })}
          onClick={loadThreadModel}
        >
          {busy
            ? t("header.loading", { defaultValue: "Loading..." })
            : t("header.loadModel", { defaultValue: "Load model" })}
        </button>
      ) : null}
      {loading ? (
        <button
          className="secondary-button composer-model__load"
          type="button"
          disabled={endingLoad}
          title={t("header.cancelLoadTitle", { defaultValue: "Stop loading and free the memory" })}
          onClick={onUnloadModel}
        >
          {endingLoad
            ? t("header.cancellingLoad", { defaultValue: "Cancelling..." })
            : t("header.cancelLoad", { defaultValue: "Cancel load" })}
        </button>
      ) : null}
      {popover.open ? (
        <div
          ref={popover.panelRef}
          className="composer-popover composer-model__popover"
          style={popover.panelStyle}
          role="dialog"
          aria-label={t("composer.model.details", { defaultValue: "Model details" })}
        >
          <div className="composer-model__head">
            <strong>{modelName ?? t("composer.model.none", { defaultValue: "No model selected" })}</strong>
            {ready ? (
              <span className="badge success">{t("header.ready", { defaultValue: "Ready" })}</span>
            ) : serverLoading ? (
              <div className="badge accent chat-loading-pill">
                <span className="busy-dot" />
                Loading {serverLoading.modelName}... {serverLoading.elapsedSeconds}s
                {serverLoading.progressPhase ? ` (${serverLoading.progressPhase})` : ""}
              </div>
            ) : modelBusyLabel ? (
              <div className="badge accent chat-loading-pill">
                <span className="busy-dot" />
                {modelBusyLabel}
              </div>
            ) : activeChat?.modelRef ? (
              <span className="badge muted">{t("composer.model.notLoaded", { defaultValue: "Not loaded" })}</span>
            ) : null}
          </div>
          {otherLoaded && activeChat?.modelRef ? (
            <p className="composer-model__note">
              {t("composer.model.otherLoaded", { name: otherLoaded, defaultValue: "Loaded now: {name}" })}
            </p>
          ) : null}
          {ready && loadedModelCapabilities ? (
            <span className="capability-badges" aria-label={t("header.modelCapabilities", { defaultValue: "Model capabilities" })}>
              {CAPABILITY_BADGES.filter((entry) => loadedModelCapabilities[entry.flag]).map((entry) => (
                <span
                  key={entry.flag}
                  className="capability-badge"
                  title={t(`header.capabilityBadges.${entry.id}.title`, { defaultValue: entry.title })}
                >
                  {t(`header.capabilityBadges.${entry.id}.label`, { defaultValue: entry.label })}
                </span>
              ))}
            </span>
          ) : null}
          {runtimeSummary ? (
            <div className="thread-runtime-summary">
              <small>{runtimeSummary}</small>
            </div>
          ) : null}
          <div className="composer-model__actions">
            <button
              className="secondary-button"
              type="button"
              onClick={() => {
                popover.close(false);
                onOpenModelSelector("chat", activeThreadOptionKey);
              }}
            >
              {t("composer.model.change", { defaultValue: "Change model" })}
            </button>
            {needsLoad ? (
              <button className="primary-button action-convert" type="button" disabled={busy} onClick={loadThreadModel}>
                {t("header.loadModel", { defaultValue: "Load model" })}
              </button>
            ) : null}
            {loadedModelRef && !loading ? (
              <button
                className="secondary-button"
                type="button"
                disabled={endingLoad}
                title={t("header.unloadTitle", { defaultValue: "Unload the model and free its memory" })}
                onClick={onUnloadModel}
              >
                {t("header.unload", { defaultValue: "Unload" })}
              </button>
            ) : null}
            <MidThreadSwapMenu
              warmModels={warmModels}
              sessionModelRef={activeChat?.modelRef ?? undefined}
              overrideRef={oneTurnOverride?.ref ?? null}
              onSelect={onOneTurnOverrideChange}
              disabled={turnBusy}
            />
          </div>
        </div>
      ) : null}
    </div>
  );
}
