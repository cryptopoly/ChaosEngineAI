import type { Ref } from "react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { ModelLoadingProgress } from "../../components/ModelLoadingProgress";
import { ChatEmptyStateBanner } from "./ChatEmptyStateBanner";
import type { DetachedTurn } from "./detachedTurn";
import { DetachedTurnBubble } from "./DetachedTurnBubble";
import type { ChatSession, GenerationMetrics, LaunchPreferences, ModelLoadingState, WarmModel } from "../../types";
import { retryTurn } from "../../utils";
import { useSteady } from "../../utils/useSteady";
import { ChatMessageBubble, type MessageActions } from "./ChatMessageBubble";
import { oldStudioThread, openAppTab } from "./studioChat";
import { firstOwnMessage, suggestBrief } from "../storyboard/lead/briefSuggestion";
import { openProjectAt } from "../storyboard/projectRoute";
import "./chatThread.css";

/**
 * Phase 2.1: extracted from ChatTab.tsx. Renders the streaming message
 * list including assistant reasoning panels, prompt-phase indicator,
 * panic / thermal banners, tool calls, citations, the per-turn metrics
 * fold-out, and the model-loading placeholder. Drag-drop on the scroll
 * container forwards files via `onChatFileDrop`.
 */
export interface ChatThreadProps extends Omit<MessageActions, "onReloadSettings"> {
  activeChat: ChatSession | undefined;
  chatBusySessionId: string | null;
  /** S-J: this thread's turn that runs on after a window reload, with the plan cards it waits on. */
  detachedTurn?: DetachedTurn | null;
  chatScrollRef: Ref<HTMLDivElement>;
  serverLoading: ModelLoadingState | null;
  loadingModelName?: string | null;
  engineLabel: string;
  launchSettings: LaunchPreferences;
  busy: boolean;
  /** FU-056 follow-up: when true, the empty-state CTA points the
   * user at Discover. When false (models present), it points at
   * Models. Always renders inside the empty thread when there are
   * no messages — so users on a fresh install never see a blank
   * Chat tab with no path forward. */
  noChatModelsInstalled?: boolean;
  loadedModelRef?: string | null;
  onBrowseDiscover?: () => void;
  onOpenModels?: () => void;
  onChatFileDrop: (files: FileList) => void;
  /** Phase 2.5: warm models available for variant generation. */
  warmModels: WarmModel[];
  onLoadModel: (payload: {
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
}

export function ChatThread({
  activeChat,
  chatBusySessionId,
  detachedTurn = null,
  chatScrollRef,
  serverLoading,
  loadingModelName = null,
  engineLabel,
  launchSettings,
  busy,
  onChatFileDrop,
  onCopyMessage,
  onRetryMessage,
  onDeleteMessage,
  onForkAtMessage,
  warmModels,
  onAddVariant,
  onDelveMessage,
  onDetailsToggle,
  onCancelGeneration,
  onLoadModel,
  noChatModelsInstalled = false,
  loadedModelRef = null,
  onBrowseDiscover,
  onOpenModels,
}: ChatThreadProps) {
  const { t } = useTranslation("chat");
  const oldStudio = oldStudioThread(activeChat?.messages);
  // Both would change the thread under the reply being written in it.
  const replying = activeChat !== undefined && chatBusySessionId === activeChat.id;
  const steadyWarmModels = useSteady(warmModels);
  const day = new Date().toDateString();

  const reloadSettings = (metrics: GenerationMetrics) => {
    const ref = metrics.modelRef ?? activeChat?.modelRef;
    if (!ref) return;
    void onLoadModel({
      modelRef: ref,
      modelName: metrics.model ?? activeChat?.model,
      canonicalRepo: metrics.canonicalRepo ?? activeChat?.canonicalRepo ?? null,
      source: metrics.modelSource ?? activeChat?.modelSource ?? "library",
      backend: metrics.backend ?? activeChat?.modelBackend ?? "auto",
      path: metrics.modelPath ?? activeChat?.modelPath ?? undefined,
      cacheStrategy: metrics.cacheStrategy ?? activeChat?.cacheStrategy ?? undefined,
      cacheBits: metrics.cacheBits ?? activeChat?.cacheBits ?? undefined,
      fp16Layers: metrics.fp16Layers ?? activeChat?.fp16Layers ?? undefined,
      fusedAttention: metrics.fusedAttention ?? activeChat?.fusedAttention ?? undefined,
      fitModelInMemory: metrics.fitModelInMemory ?? activeChat?.fitModelInMemory ?? undefined,
      contextTokens: metrics.contextTokens ?? activeChat?.contextTokens ?? undefined,
      speculativeDecoding: metrics.speculativeDecoding ?? activeChat?.speculativeDecoding ?? undefined,
      treeBudget: metrics.treeBudget ?? activeChat?.treeBudget ?? undefined,
    });
  };
  // The messages get one object whose functions call those of the latest render, which know the chat as it is now.
  const latest = useRef<MessageActions>(null!);
  latest.current = {
    onCopyMessage, onRetryMessage, onDeleteMessage, onForkAtMessage, onAddVariant, onDelveMessage, onDetailsToggle,
    onCancelGeneration, onReloadSettings: reloadSettings,
  };
  const [actions] = useState<MessageActions>(() => ({
    onCopyMessage: (text) => latest.current.onCopyMessage(text),
    onRetryMessage: (index) => latest.current.onRetryMessage(index),
    onDeleteMessage: (index) => latest.current.onDeleteMessage(index),
    onForkAtMessage: (index) => latest.current.onForkAtMessage(index),
    onAddVariant: (index, warm) => latest.current.onAddVariant(index, warm),
    onDelveMessage: (index) => latest.current.onDelveMessage(index),
    onDetailsToggle: (opened) => latest.current.onDetailsToggle(opened),
    onCancelGeneration: () => latest.current.onCancelGeneration(),
    onReloadSettings: (metrics) => latest.current.onReloadSettings(metrics),
  }));
  return (
    <div
      className="message-list message-scroll"
      ref={chatScrollRef}
      onDragOver={(event) => {
        event.preventDefault();
        event.currentTarget.classList.add("drag-over");
      }}
      onDragLeave={(event) => {
        event.currentTarget.classList.remove("drag-over");
      }}
      onDrop={(event) => {
        event.preventDefault();
        event.currentTarget.classList.remove("drag-over");
        if (event.dataTransfer?.files) {
          void onChatFileDrop(event.dataTransfer.files);
        }
      }}
    >
      {oldStudio ? (
        <div className="chat-studio-banner" role="note">
          <p>
            {t("studioChat.moved.text", {
              defaultValue: "This chat used the Studio tools. They now work inside a project, where Do the rest for me makes the film.",
            })}
          </p>
          <button type="button" className="secondary-button"
            onClick={() => {
              // The chat's first message was the brief: offered on Overview if the project has none.
              suggestBrief(oldStudio.projectId, firstOwnMessage(activeChat?.messages));
              openProjectAt(oldStudio.projectId, "overview");
              openAppTab("storyboard");
            }}>
            {oldStudio.projectId
              ? t("studioChat.moved.openProject", { defaultValue: "Open its project" })
              : t("studioChat.moved.openProjects", { defaultValue: "Open Projects" })}
          </button>
        </div>
      ) : null}
      {activeChat?.messages.length ? (
        activeChat.messages.map((message, index, messages) => {
          const last = index === messages.length - 1;
          return (
            <ChatMessageBubble
              key={`${message.role}-${index}`}
              message={message}
              index={index}
              last={last}
              isStreamingMessage={replying && last && !message.metrics}
              replying={replying}
              cannotRetry={replying || !retryTurn(messages, index)}
              chatId={activeChat.id}
              chatModel={activeChat.model}
              chatModelRef={activeChat.modelRef ?? null}
              chatBackend={activeChat.modelBackend}
              engineLabel={engineLabel}
              defaultContextTokens={launchSettings.contextTokens}
              busy={busy}
              warmModels={steadyWarmModels}
              day={day}
              actions={actions}
            />
          );
        })
      ) : activeChat?.unread ? (
        <ReadingChat key={activeChat.id} />
      ) : (
        <div className="empty-state chat-thread-empty">
          {/* FU-056 follow-up: redirect users with no installed chat
              model to Discover, and users with no loaded model to
              Models. The auto-load-largest-MLX-variant behaviour was
              both confusing on Apple Silicon (15+ GB silent download)
              and broken on Windows/Linux (MLX backend doesn't exist
              there). Banner stays visible until a model is loaded, but
              hides during the active load — the ModelLoadingProgress
              bubble below conveys state and a "Load model" CTA next to
              a live progress bar reads as broken. */}
          {!loadedModelRef && !serverLoading && !loadingModelName && onBrowseDiscover && onOpenModels ? (
            <ChatEmptyStateBanner
              noChatModelsInstalled={noChatModelsInstalled}
              onBrowseDiscover={onBrowseDiscover}
              onOpenModels={onOpenModels}
            />
          ) : !loadedModelRef ? (
            loadingModelName && !serverLoading
              ? <p role="status">{t("thread.loadingModel", { name: loadingModelName, defaultValue: "Loading {name}..." })}</p>
              : null
          ) : (
            <p>{t("thread.emptyState", { defaultValue: "Send a message to start the conversation." })}</p>
          )}
        </div>
      )}
      {detachedTurn && detachedTurn.sessionId === activeChat?.id ? (
        <DetachedTurnBubble turn={detachedTurn} sessionId={activeChat?.id} />
      ) : null}
      {serverLoading ? (
        <div className="message-bubble assistant">
          <span className="eyebrow">{t("thread.roleAgent", { defaultValue: "Agent" })}</span>
          <div className="model-loading-chat">
            <ModelLoadingProgress loading={serverLoading} />
          </div>
        </div>
      ) : null}
    </div>
  );
}

/** The messages of a chat just opened are on their way, which takes a moment nobody should see. */
function ReadingChat() {
  const { t: tCommon } = useTranslation("common");
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 400);
    return () => clearTimeout(timer);
  }, []);
  return (
    <div className="empty-state chat-thread-empty">
      {slow ? <p role="status">{tCommon("status.loading", { defaultValue: "Loading…" })}</p> : null}
    </div>
  );
}
