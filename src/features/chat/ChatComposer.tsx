import { useEffect, useRef, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";
import { useTranslation } from "react-i18next";
import { ComposerMicButton } from "../voice/ComposerMicButton";
import type { ChatSession, ChatThinkingMode, LaunchPreferences, ModelCapabilities, SamplerOverrides, SystemStats } from "../../types";
import type { KvStrategyOverride } from "./kvStrategyOverride";
import type { SlashCommand } from "./slashCommands";
import { ChatComposerDflashHint } from "./ChatComposerDflashHint";
import { ChatComposerSettings } from "./ChatComposerSettings";
import { ChatComposerThinking } from "./ChatComposerThinking";
import "./chatComposer.css";
import { CHAT_IMAGE_TYPES } from "../../utils/chatImageTypes";
import { PaperclipIcon } from "../../components/icons/ActionIcons";

/**
 * Phase 2.1: extracted from ChatTab.tsx. The composer area — image
 * previews, slash-command popover, textarea, and one row of controls:
 * attach, the model (D0177: its name opens Select Model), thinking
 * level, one Settings button (temperature, samplers, KV cache, tools,
 * prompts) and Send / Stop.
 *
 * Slash-menu state and the per-thread overrides are owned by the
 * parent (ChatTab) so the data flow stays unidirectional.
 */
export type ReasoningEffortLevel = "low" | "medium" | "high";

/**
 * FU-193: the one busy rule for the Send button, Enter and dictation's auto-send. A message can go only with a
 * model loaded and idle and no turn running: ``chatBusySessionId`` covers this window's own turn and a detached
 * turn (a background turn or a Keep going nudge), so a second turn never starts on a chat that is answering.
 */
export function canSendNow(loadedModelRef: string | null | undefined, modelLoading: boolean,
  chatBusySessionId: string | null): boolean {
  return Boolean(loadedModelRef) && !modelLoading && chatBusySessionId === null;
}

/** Which placeholder the composer shows. While a model is still loading it says so, not "Type a message", because
 * Send and Enter stay off until the load finishes (review D, L-18). */
export function composerPlaceholderKind(loadedModelRef: string | null | undefined, modelLoading: boolean): "loading" | "ready" | "noModel" {
  if (modelLoading) return "loading";
  return loadedModelRef ? "ready" : "noModel";
}

/** What Enter does in the composer: send, swallow (busy: no send and no newline), or the browser default
 * (Shift+Enter inserts a newline; Enter during IME composition confirms the composition). */
export function composerEnterKey(key: { key: string; shiftKey: boolean; isComposing: boolean },
  canSend: boolean): "send" | "swallow" | "default" {
  if (key.key !== "Enter" || key.shiftKey || key.isComposing) return "default";
  return canSend ? "send" : "swallow";
}

/** D0276: Esc stops the streaming reply, the same as the Stop button, but only while a reply streams, the composer
 * is empty (no text, no image) and nothing else took the key: a dialog or menu that handles Esc marks it handled,
 * an IME composition is open, or the key went to another text field. */
export function escapeStopsReply(key: {
  key: string;
  defaultPrevented: boolean;
  isComposing: boolean;
  inOtherField: boolean;
}, busy: boolean, draftMessage: string, imageCount: number, modalOpen: boolean): boolean {
  if (key.key !== "Escape" || key.defaultPrevented || key.isComposing || key.inOtherField) return false;
  return busy && !modalOpen && draftMessage.trim() === "" && imageCount === 0;
}

function isTextField(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
}

/** A GGUF loaded with Vision off (a reload is offered) holds its attached images: no send until it reloads. */
export function visionBlocksSend(canReloadWithVision: boolean, imageCount: number): boolean {
  return canReloadWithVision && imageCount > 0;
}

/** Says why the attached image waits and offers the reload with Vision on. */
export function ComposerVisionOffNotice({ onReload, disabled }: { onReload: () => void; disabled?: boolean }) {
  const { t } = useTranslation("chat");
  return (
    <div className="composer-vision-off" role="status">
      <span>
        {t("composer.visionOff", {
          defaultValue: "This model reads images only with Vision on. It was loaded with Vision off, so the image waits here.",
        })}
      </span>
      <button type="button" className="secondary-button composer-vision-off__reload" disabled={disabled} onClick={onReload}>
        {t("composer.reloadWithVision", { defaultValue: "Reload with Vision on" })}
      </button>
    </div>
  );
}

export interface ChatComposerProps {
  draftMessage: string;
  pendingImages: string[];
  loadedModelRef: string | undefined;
  /** A model is loading or reloading; sending would hit the previous model. */
  modelLoading?: boolean;
  loadedModelCapabilities?: ModelCapabilities | null;
  thinkingMode: ChatThinkingMode;
  reasoningEffort: ReasoningEffortLevel;
  enableTools: boolean;
  chatBusySessionId: string | null;
  activeChat: ChatSession | undefined;
  launchSettings: LaunchPreferences;
  temperatureOverride: number | null;
  samplerOverrides: SamplerOverrides;
  /** Phase 3.2: per-thread KV strategy override (null = use session default). */
  kvStrategyOverride: KvStrategyOverride | null;
  onKvStrategyOverrideChange: (override: KvStrategyOverride | null) => void;
  /** Phase 3.2: list of installable cache strategies for the picker. */
  availableCacheStrategies: SystemStats["availableCacheStrategies"];
  /** Phase 3.2 hotfix: loaded model's engine, used to filter the picker. */
  loadedModelEngine?: string | null;
  showSlashMenu: boolean;
  slashMatches: SlashCommand[];
  slashIndex: number;
  setSlashIndex: Dispatch<SetStateAction<number>>;
  onDraftMessageChange: (message: string) => void;
  onPendingImagesChange: Dispatch<SetStateAction<string[]>>;
  onSendMessage: (overrideText?: string) => void;
  onCancelGeneration: () => void;
  onClearDraft: () => void;
  onChatFileDrop: (files: FileList) => void;
  onToggleTools: (enabled: boolean) => void;
  onSetError: (msg: string | null) => void;
  onTemperatureOverrideChange: (value: number | null) => void;
  onSamplerOverridesChange: (overrides: SamplerOverrides) => void;
  runSlashCommand: (cmd: SlashCommand) => void;
  handleEffortOff: () => void;
  handleEffortChange: (level: ReasoningEffortLevel) => void;
  // FU-056 Phase 5: optional DFlash install nudge. The composer shows
  // an inline "Install DFlash" hint when (a) the loaded model has a
  // registered draft, (b) the package isn't installed yet on the
  // active backend, and (c) the user is on a backend that supports
  // it. All three props must be present for the hint to render —
  // omit any to silently hide the affordance.
  dflashInfo?: SystemStats["dflash"];
  loadedModelCanonicalRepo?: string | null;
  loadedModelName?: string | null;
  onInstallPackage?: (pipPackage: string) => void;
  installingPackage?: string | null;
  /** D0177: the model's name and details, after the attach button. */
  modelControl?: ReactNode;
  /** The loaded GGUF has a vision projector but was loaded with Vision off: reload it with Vision on. Images can
   * still be attached; they wait (never sent, never dropped) until the model can read them. */
  onReloadWithVision?: () => void;
}

export function ChatComposer({
  draftMessage,
  pendingImages,
  loadedModelRef,
  modelLoading = false,
  loadedModelCapabilities,
  thinkingMode,
  reasoningEffort,
  enableTools,
  chatBusySessionId,
  activeChat,
  launchSettings,
  temperatureOverride,
  samplerOverrides,
  kvStrategyOverride,
  onKvStrategyOverrideChange,
  availableCacheStrategies,
  loadedModelEngine,
  showSlashMenu,
  slashMatches,
  slashIndex,
  setSlashIndex,
  onDraftMessageChange,
  onPendingImagesChange,
  onSendMessage,
  onCancelGeneration,
  onClearDraft,
  onChatFileDrop,
  onToggleTools,
  onSetError,
  onTemperatureOverrideChange,
  onSamplerOverridesChange,
  runSlashCommand,
  handleEffortOff,
  handleEffortChange,
  dflashInfo,
  loadedModelCanonicalRepo,
  loadedModelName,
  onInstallPackage,
  installingPackage,
  modelControl,
  onReloadWithVision,
}: ChatComposerProps) {
  // FU-042: chat surface uses the ``chat`` namespace for prompt /
  // affordance copy, falling back to literal English when a key isn't
  // present yet.  Hook lives at the top so every render gets a stable
  // ``t`` reference (re-renders only when the active language flips).
  const { t } = useTranslation("chat");
  // The dictated draft, for auto-send (the draft prop updates a render later).
  const dictatedRef = useRef("");
  // Phase 2.11: when capabilities are known, hide affordances the loaded
  // model can't honour. When capabilities are absent (unknown model or
  // freshly downloaded HF entry without a catalog mapping) all
  // affordances stay visible so the user isn't blocked from trying.
  const visionBlocked = visionBlocksSend(Boolean(onReloadWithVision), pendingImages.length);
  const canSend = canSendNow(loadedModelRef, modelLoading, chatBusySessionId) && !visionBlocked;
  const showImageAttach = !loadedModelCapabilities || loadedModelCapabilities.supportsVision || Boolean(onReloadWithVision);
  const attachLabel = t("attachments.image", { defaultValue: "Attach image" });
  const showToolsToggle = !loadedModelCapabilities || loadedModelCapabilities.supportsTools;
  const showThinkingControl = !loadedModelCapabilities || loadedModelCapabilities.supportsReasoning;
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const busy = chatBusySessionId !== null;
  const imageCount = pendingImages.length;
  // D0276: listen on the window, so Esc works after Send moved focus off the textarea. Dialogs listen on the
  // document and mark Esc handled before it reaches here.
  useEffect(() => {
    if (!busy) return undefined;
    const onKey = (event: KeyboardEvent) => {
      const inOtherField = isTextField(event.target) && event.target !== textareaRef.current;
      const modalOpen = document.querySelector('[aria-modal="true"], dialog[open]') !== null;
      if (!escapeStopsReply({ key: event.key, defaultPrevented: event.defaultPrevented,
        isComposing: event.isComposing || event.keyCode === 229, inOtherField }, busy, draftMessage, imageCount, modalOpen)) return;
      event.preventDefault();
      onCancelGeneration();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, draftMessage, imageCount, onCancelGeneration]);
  return (
    <div className="composer">
      {pendingImages.length > 0 ? (
        <div className="composer-image-previews">
          {pendingImages.map((img, i) => (
            <div key={i} className="composer-image-thumb">
              <img src={`data:image/png;base64,${img}`} alt={`Attachment ${i + 1}`} />
              <button
                className="composer-image-remove"
                type="button"
                onClick={() => onPendingImagesChange((prev) => prev.filter((_, j) => j !== i))}
              >
                &times;
              </button>
            </div>
          ))}
        </div>
      ) : null}
      {visionBlocked && onReloadWithVision ? <ComposerVisionOffNotice onReload={onReloadWithVision} disabled={modelLoading} /> : null}
      <div className="composer-input-wrap">
        {showSlashMenu ? (
          <div
            className="slash-command-menu"
            role="listbox"
            aria-label={t("slashCommands.menuAriaLabel", { defaultValue: "Slash commands" })}
          >
            {slashMatches.map((cmd, idx) => (
              <button
                key={cmd.command}
                type="button"
                role="option"
                aria-selected={idx === slashIndex}
                className={`slash-command-menu__item${idx === slashIndex ? " slash-command-menu__item--active" : ""}`}
                onMouseEnter={() => setSlashIndex(idx)}
                onClick={() => runSlashCommand(cmd)}
              >
                <span className="slash-command-menu__command">{cmd.command}</span>
                <span className="slash-command-menu__desc">{cmd.description}</span>
              </button>
            ))}
          </div>
        ) : null}
        {/* FU-056 Phase 5: DFlash install nudge above the textarea.
            Self-gating — renders nothing when conditions aren't met
            (no draft for this model, package already installed,
            unsupported backend, missing dispatcher). */}
        <ChatComposerDflashHint
          dflashInfo={dflashInfo}
          loadedModelEngine={loadedModelEngine}
          loadedModelRef={loadedModelRef}
          loadedModelCanonicalRepo={loadedModelCanonicalRepo}
          loadedModelName={loadedModelName}
          onInstallPackage={onInstallPackage}
          installingPackage={installingPackage}
        />
        <textarea
          className="text-area"
          aria-label={t("composer.messageLabel", { defaultValue: "Message" })}
          placeholder={
            composerPlaceholderKind(loadedModelRef, modelLoading) === "loading"
              ? t("composer.sendLoadingTooltip", { defaultValue: "Wait for the model to finish loading" })
              : composerPlaceholderKind(loadedModelRef, modelLoading) === "ready"
              ? t("composer.placeholderReady", {
                  defaultValue: "Type a message... (Enter to send, Shift+Enter for new line, / for commands)",
                })
              : t("composer.placeholderNoModel", {
                  defaultValue: "Load a model first: click Select model below.",
                })
          }
          ref={textareaRef}
          rows={3}
          value={draftMessage}
          onChange={(event) => onDraftMessageChange(event.target.value)}
          onKeyDown={(event) => {
            // FU-042: when an IME composition is active (Japanese / Pinyin
            // Chinese / Korean Hangul), the Enter key confirms the
            // composition and must NOT trigger send / slash-pick.  Browsers
            // surface this via `event.nativeEvent.isComposing` (modern path)
            // or `event.keyCode === 229` (legacy Webkit / older Safari).
            // Guard both for safety — premature send on a half-typed
            // Japanese sentence is the canonical "this app feels broken on
            // CJK" experience and easy to ship by accident.
            const isComposing = event.nativeEvent.isComposing || event.keyCode === 229;
            if (showSlashMenu) {
              if (event.key === "ArrowDown") {
                event.preventDefault();
                setSlashIndex((current) => (current + 1) % slashMatches.length);
                return;
              }
              if (event.key === "ArrowUp") {
                event.preventDefault();
                setSlashIndex((current) => (current - 1 + slashMatches.length) % slashMatches.length);
                return;
              }
              if (event.key === "Enter" && !event.shiftKey && !isComposing) {
                event.preventDefault();
                const target = slashMatches[slashIndex];
                if (target) runSlashCommand(target);
                return;
              }
              if (event.key === "Escape") {
                event.preventDefault();
                onDraftMessageChange("");
                return;
              }
              if (event.key === "Tab") {
                event.preventDefault();
                const target = slashMatches[slashIndex];
                if (target) onDraftMessageChange(`${target.command} `);
                return;
              }
            }
            const enter = composerEnterKey({ key: event.key, shiftKey: event.shiftKey, isComposing }, canSend);
            if (enter === "default") return;
            event.preventDefault();
            if (enter === "send") void onSendMessage();
          }}
          onDrop={(event) => {
            const files = event.dataTransfer?.files;
            if (!files?.length) return;
            event.preventDefault();
            void onChatFileDrop(files);
          }}
          onDragOver={(event) => event.preventDefault()}
        />
      </div>
      <div className="button-row composer-button-row">
        <div className="composer-button-group composer-button-group--left">
          {showImageAttach ? (
            <label
              className="secondary-button composer-attach-btn"
              title={attachLabel}
            >
              {/* Visually hidden, not `hidden`: the input stays in the Tab order and the label shows its focus. */}
              <input
                type="file"
                accept={CHAT_IMAGE_TYPES.join(",")}
                multiple
                className="sr-only"
                aria-label={attachLabel}
                onChange={(event) => {
                  const files = event.target.files;
                  if (!files) return;
                  for (const file of Array.from(files)) {
                    // The picker's filter is only a hint, so check the type too.
                    if (!showImageAttach || !CHAT_IMAGE_TYPES.includes(file.type)) {
                      onSetError(t("attachments.unsupported", { defaultValue: "{name} is not a file this chat can read", name: file.name }));
                      continue;
                    }
                    if (file.size > 10 * 1024 * 1024) {
                      onSetError(t("attachments.imageTooLarge", { defaultValue: "Image must be under 10MB" }));
                      continue;
                    }
                    const reader = new FileReader();
                    reader.onload = () => {
                      const b64 = (reader.result as string).split(",")[1];
                      if (b64) onPendingImagesChange((prev) => [...prev, b64]);
                    };
                    reader.readAsDataURL(file);
                  }
                  event.target.value = "";
                }}
              />
              <PaperclipIcon />
            </label>
          ) : null}
          {modelControl}
          {showThinkingControl ? (
            <ChatComposerThinking
              thinkingMode={thinkingMode}
              reasoningEffort={reasoningEffort}
              disabled={chatBusySessionId === activeChat?.id}
              handleEffortOff={handleEffortOff}
              handleEffortChange={handleEffortChange}
            />
          ) : null}
          <ChatComposerSettings
            sessionId={activeChat?.id}
            disabled={chatBusySessionId === activeChat?.id}
            showTools={showToolsToggle}
            enableTools={enableTools}
            onToggleTools={onToggleTools}
            defaultTemperature={launchSettings.temperature}
            temperatureOverride={temperatureOverride}
            onTemperatureOverrideChange={onTemperatureOverrideChange}
            samplerOverrides={samplerOverrides}
            onSamplerOverridesChange={onSamplerOverridesChange}
            kvStrategyOverride={kvStrategyOverride}
            onKvStrategyOverrideChange={onKvStrategyOverrideChange}
            defaultCacheStrategy={activeChat?.cacheStrategy ?? launchSettings.cacheStrategy}
            defaultCacheBits={activeChat?.cacheBits ?? launchSettings.cacheBits}
            availableCacheStrategies={availableCacheStrategies}
            loadedModelEngine={loadedModelEngine}
          />
        </div>
        <div className="composer-button-group composer-button-group--right">
          <ComposerMicButton
            disabled={chatBusySessionId === activeChat?.id}
            onTranscript={(text) => {
              const next = draftMessage.trim() ? `${draftMessage.trimEnd()} ${text}` : text;
              dictatedRef.current = next;
              onDraftMessageChange(next);
            }}
            onAutoSend={() => {
              if (canSend) onSendMessage(dictatedRef.current);
            }}
          />
          {draftMessage || pendingImages.length > 0 ? (
            <button className="secondary-button" type="button" onClick={onClearDraft}>
              {t("composer.clear", { defaultValue: "Clear" })}
            </button>
          ) : null}
          {chatBusySessionId !== null ? (
            <button
              className="secondary-button"
              type="button"
              onClick={onCancelGeneration}
              title={t("composer.stopTooltip", { defaultValue: "Stop the reply (Esc)" })}
              style={{ background: "var(--stop-bg)", borderColor: "#dc2626", color: "var(--red-2)" }}
            >
              {t("composer.stop", { defaultValue: "Stop" })}
            </button>
          ) : (
            <button
              className="primary-button"
              type="button"
              onClick={() => void onSendMessage()}
              disabled={!canSend}
              title={
                modelLoading
                  ? t("composer.sendLoadingTooltip", {
                      defaultValue: "Wait for the model to finish loading",
                    })
                  : !loadedModelRef
                  ? t("composer.sendDisabledTooltip", {
                      defaultValue: "Load a model first to send messages",
                    })
                  : undefined
              }
            >
              {t("composer.send", { defaultValue: "Send" })}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
