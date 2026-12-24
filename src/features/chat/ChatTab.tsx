import type { ReactNode, Ref } from "react";
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Panel } from "../../components/Panel";
import type { ChatMessage, ChatSession, ChatThinkingMode, ModelCapabilities, ModelLoadingState, LaunchPreferences, SystemStats, WarmModel } from "../../types";

/**
 * Phase 2.12: imported here so the type appears in the ChatTab module
 * surface and is forwarded as a prop to consumers like the ChatComposer.
 */
type WarmModelType = WarmModel;
import type { DetachedTurn } from "./detachedTurn";
import { ChatSidebar, ChatThreadList } from "./ChatSidebar";
import { Drawer } from "../../components/Drawer";
import { ChatHeader } from "./ChatHeader";
import { ChatThread } from "./ChatThread";
import { SpeechPlayerBar } from "../voice/ReadAloud";
import { speechPlayer } from "../voice/speechPlayer";
import { useVoice } from "../voice/VoiceContext";
import { VoiceCallOverlay } from "../voice/conversation/VoiceCallOverlay";
import { VoicePopover, type VoiceRequirement } from "../voice/VoicePopover";
import { cancelChatGeneration } from "../../api";
import type { SendMessageOptions } from "../../hooks/useChat";
import { ComposerWithDraft } from "./ComposerWithDraft";
import type { DraftText } from "./draftText";
import { BusyAdviceNotice } from "../../components/BusyAdviceNotice";
import { pickChatAdvice } from "../../components/busyAdvice";
import { ChatModelControl } from "./ChatModelControl";
import { replyEnded } from "./chatTurns";
import { placeOf } from "./messageUndo";
import { useChatThreadOverrides } from "./useChatThreadOverrides";
import type { SlashCommandContext } from "./slashCommands";
import type { LoadModelRequest } from "./turnPayload";

/**
 * Phase 2.1: ChatTab is now a thin composition root that owns the
 * cross-cutting state (sidebar collapse, per-thread temperature
 * override, per-thread reasoning effort) and threads it
 * through the four extracted subcomponents:
 *   - ChatSidebar   — session list + search + actions
 *   - ChatHeader    — title editor + export + call and voice
 *   - ChatThread    — message list + reasoning + banners + metrics
 *   - ChatComposer  — textarea + slash menu + model + thinking + settings + send
 *
 * State that any future Phase 2 feature will need (branching, multi-
 * model compare in-thread, @mentions, etc.) lives here; the children
 * receive narrow prop slices.
 */

/** Below this width the thread list is a drawer, so the conversation keeps the window's height (CHAT-1). */
const NARROW_CHAT_QUERY = "(max-width: 1180px)";
/** How long a deleted thread can be brought back before it is deleted for good (CHAT-2). */
const DELETE_UNDO_MS = 8000;
/** The keyboard goes on from here after New thread, a chat opened, Retry and Undo, whose buttons go or stay behind. */
const focusComposer = () => document.querySelector<HTMLTextAreaElement>(".composer textarea")?.focus();

function useNarrowChat(): boolean {
  const query = typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia(NARROW_CHAT_QUERY)
    : null;
  const [narrow, setNarrow] = useState(() => query?.matches ?? false);
  useEffect(() => {
    if (!query) return;
    const onChange = () => setNarrow(query.matches);
    onChange();
    query.addEventListener?.("change", onChange);
    return () => query.removeEventListener?.("change", onChange);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return narrow;
}

export interface ChatTabProps {
  sortedChatSessions: ChatSession[];
  activeChat: ChatSession | undefined;
  threadTitleDraft: string;
  /** The composer's text, which only the composer reads (PF-7). */
  draftMessage: DraftText;
  pendingImages: string[];
  chatBusySessionId: string | null;
  /** S-J: this thread's turn that runs on after a window reload, with the plan cards it waits on. */
  detachedTurn?: DetachedTurn | null;
  busy: boolean;
  busyAction: string | null;
  chatScrollRef: Ref<HTMLDivElement>;
  serverLoading: ModelLoadingState | null;
  /** The model that is loading, also before the workspace says so. */
  loadingModelName?: string | null;
  endingLoad?: boolean;
  loadedModelRef: string | undefined;
  loadedModelCapabilities?: ModelCapabilities | null;
  /** Phase 3.2 hotfix: engine name for the currently-loaded model.
   * Used by the KV strategy chip to filter strategies the substrate
   * can actually run. */
  loadedModelEngine?: string | null;
  engineLabel: string;
  launchSettings: LaunchPreferences;
  warmModels: WarmModel[];
  activeThreadOptionKey: string | undefined;
  thinkingMode: ChatThinkingMode;
  onSetActiveChatId: (id: string) => void;
  onThreadTitleDraftChange: (title: string) => void;
  onThinkingModeChange: (mode: ChatThinkingMode) => void;
  onDraftMessageChange: (message: string) => void;
  onPendingImagesChange: React.Dispatch<React.SetStateAction<string[]>>;
  onCreateSession: () => void | string | Promise<void | string>;
  onToggleThreadPin: (session: ChatSession) => void;
  onDeleteSession: (sessionId: string) => void;
  onRenameActiveThread: () => void;
  onOpenModelSelector: (action: "chat" | "server" | "thread", preselectedKey?: string) => void;
  onLoadModel: (payload: LoadModelRequest) => void;
  onChatFileDrop: (files: FileList) => void;
  /** The loaded GGUF was loaded with Vision off although it has a projector: reload it with Vision on. */
  onReloadWithVision?: () => void;
  onDeleteSessionDocument: (sessionId: string, docId: string) => Promise<void>;
  onRefreshWorkspace: (preferredChatId?: string) => Promise<void>;
  onCopyMessage: (text: string) => void;
  onRetryMessage: (index: number) => void;
  /** Answers with what puts the message back (Undo), once it is deleted. */
  onDeleteMessage: (index: number) => Promise<(() => void) | null>;
  /** Phase 2.4: fork the thread at this assistant message index. */
  onForkAtMessage: (index: number) => void;
  /** Phase 2.5: kick off a sibling variant for an assistant message. */
  onAddVariant: (messageIndex: number, warm: WarmModel) => void;
  /** Phase 3.6: run the message through a critique pass. */
  onDelveMessage: (messageIndex: number) => void;
  onDetailsToggle: (opened: boolean) => void;
  onSendMessage: (overrideText?: string, options?: SendMessageOptions) => Promise<void> | void;
  onSetError: (msg: string | null) => void;
  onUnloadModel: () => void;
  enableTools: boolean;
  onToggleTools: (enabled: boolean) => void;
  onCancelGeneration: () => void;
  /**
   * Phase 2.12: lifted to the parent so it survives across re-renders
   * and so useChat can read it without prop drilling. The "warm model
   * to send the next turn through" — null means use the session
   * default. Cleared after a successful onDone in useChat.
   */
  oneTurnOverride: WarmModelType | null;
  onOneTurnOverrideChange: (warm: WarmModelType | null) => void;
  /** Phase 3.2: cache strategies the system advertises so the chip
   * popover lists matching options. */
  availableCacheStrategies: SystemStats["availableCacheStrategies"];
  /** FU-056 Phase 5: pieces the composer needs to render the
   * inline "Install DFlash" hint above the textarea. All optional —
   * the composer hides the affordance when any are missing. */
  dflashInfo?: SystemStats["dflash"];
  loadedModelCanonicalRepo?: string | null;
  loadedModelName?: string | null;
  onInstallPackage?: (pipPackage: string) => void;
  installingPackage?: string | null;
  /** FU-056 follow-up: empty-state banner pieces. Threads the
   * "library has no chat models?" bit + the two tab-change handlers
   * so the banner can point users at Discover (fresh install) or
   * Models (have models, none loaded). */
  noChatModelsInstalled?: boolean;
  /** Without a chat model: the buttons that get a first one (FS-07). */
  firstModels?: ReactNode;
  onBrowseDiscover?: () => void;
  onOpenModels?: () => void;
}

export function ChatTab({
  sortedChatSessions: allChatSessions,
  activeChat: activeChatFromState,
  threadTitleDraft,
  draftMessage,
  pendingImages,
  chatBusySessionId,
  detachedTurn = null,
  busy,
  busyAction,
  chatScrollRef,
  serverLoading,
  loadingModelName = null,
  endingLoad = false,
  loadedModelRef,
  loadedModelCapabilities,
  loadedModelEngine,
  engineLabel,
  launchSettings,
  warmModels,
  activeThreadOptionKey,
  thinkingMode,
  onSetActiveChatId,
  onThreadTitleDraftChange,
  onThinkingModeChange,
  onDraftMessageChange,
  onPendingImagesChange,
  onCreateSession,
  onToggleThreadPin,
  onDeleteSession,
  onRenameActiveThread,
  onOpenModelSelector,
  onLoadModel,
  onReloadWithVision,
  onChatFileDrop,
  onDeleteSessionDocument,
  onRefreshWorkspace,
  onCopyMessage,
  onRetryMessage,
  onDeleteMessage,
  onForkAtMessage,
  onAddVariant,
  onDelveMessage,
  onDetailsToggle,
  onSendMessage,
  onSetError,
  onUnloadModel,
  enableTools,
  onToggleTools,
  onCancelGeneration,
  oneTurnOverride,
  onOneTurnOverrideChange,
  availableCacheStrategies,
  dflashInfo,
  loadedModelCanonicalRepo,
  loadedModelName,
  onInstallPackage,
  installingPackage,
  noChatModelsInstalled = false,
  firstModels,
  onBrowseDiscover,
  onOpenModels,
}: ChatTabProps) {
  const { t } = useTranslation("chat");
  const narrow = useNarrowChat();
  const [threadDrawerOpen, setThreadDrawerOpen] = useState(false);
  // After the render: a drawer that closes gives the focus back to its button first.
  const [composerAsked, askForComposer] = useReducer((count: number) => count + 1, 0);
  useEffect(() => {
    if (composerAsked > 0) focusComposer();
  }, [composerAsked]);
  const openChat = (id: string) => {
    onSetActiveChatId(id);
    askForComposer();
  };
  const startThread = () => {
    void onCreateSession();
    askForComposer();
  };
  useEffect(() => {
    if (!narrow) setThreadDrawerOpen(false);
  }, [narrow]);

  // CHAT-2: a deleted thread leaves the list at once and is deleted for good after a few seconds, unless Undo
  // brings it back. Leaving Chat deletes it at once.
  const [pendingDelete, setPendingDelete] = useState<{ id: string; title: string; wasActive: boolean } | null>(null);
  const attachRef = useRef<(files: FileList) => void>(null);
  const deleteTimerRef = useRef<number | null>(null);
  const pendingDeleteRef = useRef(pendingDelete);
  pendingDeleteRef.current = pendingDelete;
  const onDeleteSessionRef = useRef(onDeleteSession);
  onDeleteSessionRef.current = onDeleteSession;
  const commitPendingDelete = useCallback(() => {
    if (deleteTimerRef.current != null) window.clearTimeout(deleteTimerRef.current);
    deleteTimerRef.current = null;
    const pending = pendingDeleteRef.current;
    pendingDeleteRef.current = null;
    if (pending) void onDeleteSessionRef.current(pending.id);
    setPendingDelete(null);
  }, []);
  useEffect(() => () => {
    if (deleteTimerRef.current != null) window.clearTimeout(deleteTimerRef.current);
    const pending = pendingDeleteRef.current;
    if (pending) void onDeleteSessionRef.current(pending.id);
  }, []);
  const sortedChatSessions = pendingDelete
    ? allChatSessions.filter((session) => session.id !== pendingDelete.id)
    : allChatSessions;
  const activeChat = pendingDelete && activeChatFromState?.id === pendingDelete.id ? undefined : activeChatFromState;
  const requestDeleteSession = useCallback((sessionId: string) => {
    if (pendingDeleteRef.current) commitPendingDelete();
    const session = allChatSessions.find((item) => item.id === sessionId);
    if (!session) return;
    const wasActive = activeChatFromState?.id === sessionId;
    if (wasActive) {
      const next = allChatSessions.find((item) => item.id !== sessionId);
      if (next) onSetActiveChatId(next.id);
      else void onCreateSession();
    }
    const pending = { id: sessionId, title: session.title, wasActive };
    pendingDeleteRef.current = pending;
    setPendingDelete(pending);
    deleteTimerRef.current = window.setTimeout(commitPendingDelete, DELETE_UNDO_MS);
  }, [activeChatFromState?.id, allChatSessions, commitPendingDelete, onCreateSession, onSetActiveChatId]);
  const undoDelete = useCallback(() => {
    focusComposer();
    if (deleteTimerRef.current != null) window.clearTimeout(deleteTimerRef.current);
    deleteTimerRef.current = null;
    const pending = pendingDeleteRef.current;
    pendingDeleteRef.current = null;
    setPendingDelete(null);
    if (pending?.wasActive) onSetActiveChatId(pending.id);
  }, [onSetActiveChatId]);

  // SC-18: a deleted message is gone at once, for the backend too. Undo puts it back.
  const [messageUndo, setMessageUndo] = useState<{ chatId: string; after?: ChatMessage; putBack: () => void } | null>(null);
  // Its place is after that message. A Retry may take that one away, and then the place is gone with it.
  const canUndoMessage = messageUndo !== null && messageUndo.chatId === activeChat?.id
    && (!messageUndo.after || placeOf(activeChat.messages, messageUndo.after) >= 0);
  useEffect(() => {
    if (!messageUndo) return undefined;
    const timer = window.setTimeout(() => setMessageUndo(null), DELETE_UNDO_MS);
    return () => window.clearTimeout(timer);
  }, [messageUndo]);
  const deleteMessage = async (index: number) => {
    const chatId = activeChat?.id;
    const after = activeChat?.messages[index - 1];
    const putBack = await onDeleteMessage(index);
    if (chatId && putBack) setMessageUndo({ chatId, after, putBack });
  };

  const voice = useVoice();
  const [callOpen, setCallOpen] = useState(false);
  const [dismissedAdviceKey, setDismissedAdviceKey] = useState<string | null>(null);
  const voiceRuntime = voice.runtime;
  const callRequirements: VoiceRequirement[] = [
    { label: t("header.callNeedModel", { defaultValue: "a chat model loaded" }), ready: Boolean(loadedModelRef) },
    { label: t("header.callNeedDictation", { defaultValue: "dictation" }), ready: Boolean(voiceRuntime?.sttAvailable), fixOnModels: true },
    { label: t("header.callNeedVoice", { defaultValue: "a voice" }), ready: Boolean(voiceRuntime?.ttsAvailable), fixOnModels: true },
    { label: t("header.callNeedTurns", { defaultValue: "turn detection" }), ready: Boolean(voiceRuntime?.vadAvailable), fixOnModels: true },
  ];
  const voiceReady = Boolean(voiceRuntime?.sttAvailable && voiceRuntime.ttsAvailable && voiceRuntime.vadAvailable);

  // Auto-read: speak a reply once it has finished streaming.
  const busyBeforeRef = useRef<string | null>(null);
  useEffect(() => {
    const wasBusy = busyBeforeRef.current;
    busyBeforeRef.current = chatBusySessionId;
    if (!voice.settings.autoRead || !voice.runtime?.ttsAvailable || callOpen) return;
    if (!activeChat || !replyEnded(wasBusy, chatBusySessionId, activeChat.id)) return;
    const index = activeChat.messages.length - 1;
    const last = activeChat.messages[index];
    if (last?.role === "assistant" && last.text.trim()) {
      void speechPlayer.play(`${activeChat.id}-${index}`, last.text, voice.settings.ttsVoice, voice.settings.speed);
    }
  }, [activeChat, callOpen, chatBusySessionId, voice.runtime?.ttsAvailable, voice.settings]);
  const modelBusyLabel =
    busyAction === "Loading model..." || busyAction === "Reloading model for updated launch settings..."
      ? busyAction
      : null;

  // Sidebar collapse — persisted in localStorage so the choice survives
  // navigation between tabs and app restarts.
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    try {
      return window.localStorage.getItem("chat.sidebarCollapsed") === "1";
    } catch {
      return false;
    }
  });
  const toggleSidebar = useCallback(() => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("chat.sidebarCollapsed", next ? "1" : "0");
      } catch {
        // localStorage may be unavailable; collapse still works in-memory
      }
      return next;
    });
  }, []);

  // Sidebar session-search query — local-only, resets on remount.
  const [sessionSearchQuery, setSessionSearchQuery] = useState("");

  const onClearDraft = useCallback(() => {
    onDraftMessageChange("");
    onPendingImagesChange([]);
  }, [onDraftMessageChange, onPendingImagesChange]);

  const slashContext = useMemo<SlashCommandContext>(() => ({
    args: "",
    activeChat,
    loadedModelRef,
    enableTools,
    chatBusySessionId,
    onClearDraft,
    onThinkingModeChange,
    onToggleTools,
    onOpenModelSelector,
    onCancelGeneration,
    activeThreadOptionKey,
  }), [
    activeChat,
    loadedModelRef,
    enableTools,
    chatBusySessionId,
    onClearDraft,
    onThinkingModeChange,
    onToggleTools,
    onOpenModelSelector,
    onCancelGeneration,
    activeThreadOptionKey,
  ]);

  const {
    temperatureOverride,
    handleTemperatureOverrideChange,
    reasoningEffort,
    handleEffortChange,
    handleEffortOff,
    samplerOverrides,
    handleSamplerOverridesChange,
    kvStrategyOverride,
    handleKvStrategyOverrideChange,
  } = useChatThreadOverrides(activeChat, thinkingMode, onThinkingModeChange);

  // One model answers one chat at a time: while another chat's reply is written, this one says so.
  const writingChat = chatBusySessionId !== null && chatBusySessionId !== activeChat?.id
    ? allChatSessions.find((session) => session.id === chatBusySessionId)
    : undefined;

  const busyNotice = activeChat
    ? pickChatAdvice(activeChat.id, activeChat.messages, chatBusySessionId === activeChat.id)
    : null;

  const threadListProps = {
    sortedChatSessions,
    activeChat,
    warmModels,
    searchQuery: sessionSearchQuery,
    onSearchQueryChange: setSessionSearchQuery,
    onToggleThreadPin,
    onDeleteSession: requestDeleteSession,
  };
  const showSidebar = !narrow && !sidebarCollapsed;

  return (
    <div className={`chat-layout-2col${showSidebar ? "" : " chat-layout-2col--sidebar-collapsed"}`}>
      {showSidebar ? (
        <ChatSidebar
          {...threadListProps}
          onSetActiveChatId={openChat}
          onCreateSession={startThread}
          onToggleCollapsed={toggleSidebar}
        />
      ) : null}
      {narrow && threadDrawerOpen ? (
        <Drawer
          title={t("sidebar.title", { defaultValue: "Chats" })}
          onClose={() => setThreadDrawerOpen(false)}
          className="chat-threads-drawer"
        >
          <button
            className="secondary-button chat-threads-drawer__new"
            type="button"
            onClick={() => {
              setThreadDrawerOpen(false);
              startThread();
            }}
          >
            {t("sidebar.newThread", { defaultValue: "New thread" })}
          </button>
          <ChatThreadList
            {...threadListProps}
            onSetActiveChatId={(id) => {
              openChat(id);
              setThreadDrawerOpen(false);
            }}
          />
        </Drawer>
      ) : null}
      <Panel className="chat-thread">
        <ChatHeader
          activeChat={activeChat}
          threadTitleDraft={threadTitleDraft}
          sidebarCollapsed={sidebarCollapsed}
          onToggleSidebar={toggleSidebar}
          onThreadTitleDraftChange={onThreadTitleDraftChange}
          onRenameActiveThread={onRenameActiveThread}
          onDeleteSessionDocument={onDeleteSessionDocument}
          onRefreshWorkspace={onRefreshWorkspace}
          onSetError={onSetError}
          onStartCall={() => {
            if (voiceReady) setCallOpen(true);
            else voice.openVoiceModels();
          }}
          callBlockedReason={
            !loadedModelRef || modelBusyLabel
              ? t("header.callNeedsModel", { defaultValue: "Load a chat model to start a voice call" })
              : null
          }
          voiceControl={<VoicePopover requirements={callRequirements} />}
          onOpenThreadList={narrow ? () => setThreadDrawerOpen(true) : undefined}
        />
        <ChatThread
          activeChat={activeChat}
          chatBusySessionId={chatBusySessionId}
          detachedTurn={detachedTurn}
          chatScrollRef={chatScrollRef}
          serverLoading={serverLoading}
          loadingModelName={loadingModelName}
          engineLabel={engineLabel}
          launchSettings={launchSettings}
          busy={busy}
          onChatFileDrop={(files) => attachRef.current?.(files)}
          onCopyMessage={onCopyMessage}
          onRetryMessage={(index) => {
            focusComposer(); // first: the question before a Retry gives the focus back to where it was
            onRetryMessage(index);
          }}
          onDeleteMessage={(index) => void deleteMessage(index)}
          onForkAtMessage={onForkAtMessage}
          warmModels={warmModels}
          onAddVariant={onAddVariant}
          onDelveMessage={onDelveMessage}
          onDetailsToggle={onDetailsToggle}
          onCancelGeneration={onCancelGeneration}
          onLoadModel={onLoadModel}
          noChatModelsInstalled={noChatModelsInstalled}
          firstModels={firstModels}
          loadedModelRef={loadedModelRef}
          onBrowseDiscover={onBrowseDiscover}
          // "Load model" opens the same library picker as Select Model, not the catalogue page.
          onOpenModels={onOpenModels ? () => onOpenModelSelector("chat") : undefined}
        />
        <SpeechPlayerBar />
        {busyNotice && busyNotice.key !== dismissedAdviceKey ? (
          <BusyAdviceNotice advice={busyNotice.advice} onDismiss={() => setDismissedAdviceKey(busyNotice.key)} />
        ) : null}
        <ComposerWithDraft
          slashContext={slashContext}
          modelControl={
            <ChatModelControl
              activeChat={activeChat}
              activeThreadOptionKey={activeThreadOptionKey}
              loadedModelRef={loadedModelRef}
              loadedModelName={loadedModelName}
              loadedModelCapabilities={loadedModelCapabilities ?? null}
              serverLoading={serverLoading}
              loadingModelName={loadingModelName}
              endingLoad={endingLoad}
              modelBusyLabel={modelBusyLabel}
              busy={busy}
              turnBusy={chatBusySessionId === activeChat?.id}
              warmModels={warmModels}
              oneTurnOverride={oneTurnOverride}
              onOneTurnOverrideChange={onOneTurnOverrideChange}
              onOpenModelSelector={onOpenModelSelector}
              onLoadModel={onLoadModel}
              onUnloadModel={onUnloadModel}
            />
          }
          draft={draftMessage}
          pendingImages={pendingImages}
          loadedModelRef={loadedModelRef}
          modelLoading={modelBusyLabel !== null}
          loadedModelCapabilities={loadedModelCapabilities ?? null}
          thinkingMode={thinkingMode}
          reasoningEffort={reasoningEffort}
          enableTools={enableTools}
          chatBusySessionId={chatBusySessionId}
          activeChat={activeChat}
          otherChatTitle={writingChat?.title}
          onOpenOtherChat={writingChat && writingChat.id !== pendingDelete?.id ? () => onSetActiveChatId(writingChat.id) : undefined}
          launchSettings={launchSettings}
          temperatureOverride={temperatureOverride}
          samplerOverrides={samplerOverrides}
          kvStrategyOverride={kvStrategyOverride}
          onKvStrategyOverrideChange={handleKvStrategyOverrideChange}
          availableCacheStrategies={availableCacheStrategies}
          loadedModelEngine={loadedModelEngine ?? null}
          onDraftMessageChange={onDraftMessageChange}
          onPendingImagesChange={onPendingImagesChange}
          onSendMessage={onSendMessage}
          onCancelGeneration={onCancelGeneration}
          onClearDraft={onClearDraft}
          onChatFileDrop={onChatFileDrop}
          attachRef={attachRef}
          onCreateSession={onCreateSession}
          onToggleTools={onToggleTools}
          onSetError={onSetError}
          onTemperatureOverrideChange={handleTemperatureOverrideChange}
          onSamplerOverridesChange={handleSamplerOverridesChange}
          handleEffortOff={handleEffortOff}
          handleEffortChange={handleEffortChange}
          dflashInfo={dflashInfo}
          loadedModelCanonicalRepo={loadedModelCanonicalRepo}
          loadedModelName={loadedModelName}
          onInstallPackage={onInstallPackage}
          installingPackage={installingPackage}
          onReloadWithVision={onReloadWithVision}
        />
        {canUndoMessage ? (
          <div className="chat-undo-toast" role="status">
            <span>{t("thread.messageDeleted", { defaultValue: "Message deleted" })}</span>
            <button
              type="button"
              className="secondary-button"
              onClick={() => {
                focusComposer();
                messageUndo.putBack();
                setMessageUndo(null);
              }}
            >
              {t("sidebar.undo", { defaultValue: "Undo" })}
            </button>
          </div>
        ) : null}
        {pendingDelete ? (
          <div className="chat-undo-toast" role="status">
            <span>
              {t("sidebar.threadDeleted", { title: pendingDelete.title, defaultValue: "Deleted \"{title}\"" })}
            </span>
            <button type="button" className="secondary-button" onClick={undoDelete}>
              {t("sidebar.undo", { defaultValue: "Undo" })}
            </button>
          </div>
        ) : null}
        {callOpen ? (
          <VoiceCallOverlay
            messages={activeChat?.messages ?? []}
            modelName={loadedModelName ?? null}
            send={(text) => onSendMessage(text, { voice: true })}
            // Only flag the backend: the stream then ends on its own and the
            // cut-off reply is saved, so the model sees it next turn.
            cancel={() => {
              if (chatBusySessionId && chatBusySessionId === activeChat?.id) void cancelChatGeneration(chatBusySessionId).catch(() => {});
            }}
            onEnd={() => setCallOpen(false)}
          />
        ) : null}
      </Panel>
    </div>
  );
}
