import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { refusalText, sortAttachments } from "../features/chat/chatAttachments";
import { DraftText } from "../features/chat/draftText";
import { ChatTurns, shownBusyChat, type ChatTurn } from "../features/chat/chatTurns";
import {
  addMessageVariant,
  checkBackend,
  createSession,
  deleteSession,
  delveMessage,
  forkChatSession,
  generateChatStream,
  getChat,
  getTauriBackendInfo,
  restartManagedBackend,
  uploadSessionDocument,
  DocumentWithoutText,
  updateSession,
} from "../api";
import {
  isUnsavedEmptySession,
  retryTurn,
  updateSessionCopy,
  upsertSession,
  sortSessions,
  titleFromPrompt,
} from "../utils";
import {
  loadedModelMatchesRuntimeProfile,
  resolveChatRuntimeProfile,
} from "../utils/chatRuntime";
import { appConfirm } from "../utils/appConfirm";
import { readKvStrategyOverride } from "../features/chat/kvStrategyOverride";
import { isOwnPicture, ownPicture, picturesToSendAgain } from "../features/chat/sentPictures";
import { putMessageBack } from "../features/chat/messageUndo";
import { useOpenChatMessages } from "../features/chat/openChat";
import {
  appendOptimisticTurn,
  followTitle,
  mergeSessionMetadata,
  newMessageId,
  replaceOptimisticAssistant,
  rollbackOptimisticTurn,
} from "../features/chat/optimisticTurns";
import { readReasoningEffort } from "../features/chat/reasoningEffort";
import { readSamplerOverrides } from "../features/chat/samplerOverrides";
import { readTemperatureOverride } from "../features/chat/temperatureOverride";
import { readChatSkillsEnabled } from "../features/chat/skillsChat";
import { useDetachedTurn } from "../features/chat/detachedTurn";
import { offlineChat, offlineReplyText } from "../features/chat/offlineReply";
import { patchLastAssistant, streamHandlers, turnErrorText } from "../features/chat/streamHandlers";
import {
  isLoaded, loadRequest, streamPayload, turnModel, type ChatOverrides, type LoadModelRequest,
} from "../features/chat/turnPayload";
import { useOwnError } from "./useOwnError";
import type {
  ChatMessage,
  ChatSession,
  ChatThinkingMode,
  LaunchPreferences,
  LoadModelActionResult,
  ModelVariant,
  UpdateSessionPayload,
  WarmModel,
  WorkspaceData,
} from "../types";

function readOverrides(sessionId: string): ChatOverrides {
  return {
    temperature: readTemperatureOverride(sessionId),
    reasoningEffort: readReasoningEffort(sessionId),
    samplers: readSamplerOverrides(sessionId),
    kvStrategy: readKvStrategyOverride(sessionId),
    skills: readChatSkillsEnabled(sessionId),
  };
}

export interface SendMessageOptions {
  /** Sent from a voice call: spoken-style answer, no thinking pass. */
  voice?: boolean;
  /** The message at ``index`` of ``thread`` is sent once more. The thread comes back when no reply takes its place. */
  retry?: { thread: ChatMessage[]; index: number };
}

type RestoreMessagePayload = UpdateSessionPayload & { restoreMessage: { message: ChatMessage; before: string[] } };

export function useChat(
  workspace: WorkspaceData,
  setWorkspace: React.Dispatch<React.SetStateAction<WorkspaceData>>,
  backendOnline: boolean,
  setBackendOnline: (online: boolean) => void,
  setError: (msg: string | null, only?: string) => void,
  launchSettings: LaunchPreferences,
  handleLoadModel: (payload: LoadModelRequest) => Promise<LoadModelActionResult>,
  defaultChatVariant: ModelVariant | null,
  launchCacheLabel: string,
  loadedModelCacheLabel: string,
  refreshWorkspace: (preferredChatId?: string) => Promise<unknown>,
  endLoad: (send: () => Promise<unknown>) => unknown,
) {
  const { t } = useTranslation("chat");
  const [activeChatId, setActiveChatId] = useState("");
  const [threadTitleDraft, setThreadTitleDraft] = useState("");
  const [draftMessage] = useState(() => new DraftText());
  const setDraftMessage = draftMessage.set;
  // A chat is deleted some seconds after the click: what came up since then stays.
  const tellDeleteError = useOwnError(setError);
  const [busySessionIds, setBusySessionIds] = useState<string[]>([]);
  const [turns] = useState(() => new ChatTurns(setBusySessionIds));
  const [pendingImages, setPendingImages] = useState<string[]>([]);
  const [enableTools, setEnableTools] = useState(false);
  const chatScrollRef = useRef<HTMLDivElement>(null);
  // Phase 2.12: one-turn model override. Survives across re-renders so
  // the ChatComposer dropdown can pre-select; cleared in onDone after
  // a successful turn so the next plain message goes back to the
  // session default. Nulling pre-stream cancels also clears it.
  const [oneTurnOverride, setOneTurnOverride] = useState<WarmModel | null>(null);
  // The thread whose reply this window just stopped. Its last message has no reply, but the page knows why, so it does
  // not look for a turn that runs elsewhere.
  const [stoppedSessionId, setStoppedSessionId] = useState<string | null>(null);
  // A model whose engine ended by itself in the middle of a reply, and the thread that was using it.
  const [stoppedModel, setStoppedModel] = useState<{ name: string; sessionId: string } | null>(null);
  const loadedModelNow = workspace.runtime.loadedModel;
  useEffect(() => {
    if (loadedModelNow) setStoppedModel(null);
  }, [loadedModelNow]);

  const sortedChatSessions = sortSessions(workspace.chatSessions).filter((session) => !isUnsavedEmptySession(session));
  const activeChat = workspace.chatSessions.find((session) => session.id === activeChatId) ?? sortedChatSessions[0];
  // S-J: a studio turn of this thread that runs on after a window reload: its waiting cards show again, the
  // thread counts as busy (Stop cancels it) and the reply is loaded when it is saved.
  const ownStream = activeChat && busySessionIds.includes(activeChat.id) ? activeChat.id : stoppedSessionId;
  const detachedTurn = useDetachedTurn(activeChat, ownStream, (sessionId) => void refreshWorkspace(sessionId));
  useOpenChatMessages(activeChat, backendOnline, setWorkspace);
  const busySessionId = shownBusyChat(busySessionIds, activeChat?.id, detachedTurn?.sessionId);
  const activeThinkingMode: ChatThinkingMode = activeChat?.thinkingMode === "auto" ? "auto" : "off";
  const activeRuntimeProfile = resolveChatRuntimeProfile(activeChat, launchSettings);
  const activeRuntimeProfileMatchesLaunchSettings = (() => {
    return loadedModelMatchesRuntimeProfile(workspace.runtime.loadedModel, activeRuntimeProfile);
  })();

  function discardUnsavedEmptyDrafts(exceptId?: string) {
    setWorkspace((current) => ({
      ...current,
      chatSessions: current.chatSessions.filter(
        (session) => session.id === exceptId || !isUnsavedEmptySession(session),
      ),
    }));
  }

  function handleSetActiveChatId(nextId: string) {
    setActiveChatId(nextId);
    discardUnsavedEmptyDrafts(nextId || undefined);
  }

  // Chat session validity
  useEffect(() => {
    if (!workspace.chatSessions.some((session) => session.id === activeChatId)) {
      setActiveChatId(workspace.chatSessions[0]?.id ?? "");
    }
  }, [workspace.chatSessions, activeChatId]);

  // Active chat title sync: a new chat's draft follows the thread's title when the first message names it, unless the
  // person has started editing the name.
  const activeTitle = (workspace.chatSessions.find((session) => session.id === activeChatId) ?? workspace.chatSessions[0])?.title ?? "";
  const syncedTitle = useRef({ chatId: "", title: "" });
  useEffect(() => {
    const previous = syncedTitle.current;
    syncedTitle.current = { chatId: activeChatId, title: activeTitle };
    if (previous.chatId !== activeChatId) {
      setThreadTitleDraft(activeTitle);
      return;
    }
    setThreadTitleDraft((draft) => followTitle(draft, previous.title, activeTitle));
  }, [activeChatId, activeTitle]);

  const modelOf = (session: ChatSession | null | undefined) => turnModel(session, workspace.runtime.loadedModel, defaultChatVariant);

  function showMessages(sessionId: string, messages: ChatMessage[]) {
    setWorkspace((current) => ({
      ...current,
      chatSessions: current.chatSessions.map((s) => (s.id === sessionId ? { ...s, messages } : s)),
    }));
  }

  async function persistSessionChanges(sessionId: string, patch: Partial<ChatSession>) {
    const currentSession = workspace.chatSessions.find((session) => session.id === sessionId);
    const skipBackendPersist = currentSession ? isUnsavedEmptySession(currentSession) : sessionId.startsWith("draft-");

    setError(null);
    setWorkspace((current) => ({
      ...current,
      chatSessions: current.chatSessions.map((session) =>
        session.id === sessionId ? mergeSessionMetadata(session, patch) : session,
      ),
    }));

    if (!backendOnline || skipBackendPersist) return;

    try {
      const session = await updateSession(sessionId, {
        title: patch.title,
        model: patch.model,
        modelRef: patch.modelRef,
        canonicalRepo: patch.canonicalRepo,
        modelSource: patch.modelSource,
        modelPath: patch.modelPath,
        modelBackend: patch.modelBackend,
        thinkingMode: patch.thinkingMode,
        pinned: patch.pinned,
        cacheStrategy: patch.cacheStrategy,
        cacheBits: patch.cacheBits,
        fp16Layers: patch.fp16Layers,
        fusedAttention: patch.fusedAttention,
        fitModelInMemory: patch.fitModelInMemory,
        contextTokens: patch.contextTokens,
        speculativeDecoding: patch.speculativeDecoding,
        dflashDraftModel: patch.dflashDraftModel,
        treeBudget: patch.treeBudget,
      });
      setWorkspace((current) => ({
        ...current,
        chatSessions: updateSessionCopy(current.chatSessions, session),
      }));
    } catch (actionError) {
      setError(actionError instanceof Error ? actionError.message : t("thread.failed.update", { defaultValue: "Failed to update thread." }));
    }
  }

  async function handleCreateSession() {
    const loaded = workspace.runtime.loadedModel;
    // The loaded model before the open thread's: with another one, the first message would swap models (SC-16).
    const fallbackModel = modelOf(loaded ? null : activeChat);
    const localSession: ChatSession = {
      id: `draft-${Date.now()}`,
      title: "New chat",
      updatedAt: new Date().toLocaleString(),
      pinned: false,
      model: fallbackModel?.modelName ?? "Choose a model",
      modelRef: fallbackModel?.modelRef ?? null,
      canonicalRepo: fallbackModel?.canonicalRepo ?? null,
      modelSource: fallbackModel?.source ?? "catalog",
      modelPath: fallbackModel?.path ?? null,
      modelBackend: fallbackModel?.backend ?? "auto",
      thinkingMode: activeThinkingMode,
      cacheLabel: loaded ? loadedModelCacheLabel : launchCacheLabel,
      cacheStrategy: loaded?.cacheStrategy ?? launchSettings.cacheStrategy,
      cacheBits: loaded?.cacheBits ?? launchSettings.cacheBits,
      fp16Layers: loaded?.fp16Layers ?? launchSettings.fp16Layers,
      fusedAttention: loaded?.fusedAttention ?? launchSettings.fusedAttention,
      fitModelInMemory: loaded?.fitModelInMemory ?? launchSettings.fitModelInMemory,
      contextTokens: loaded?.contextTokens ?? launchSettings.contextTokens,
      speculativeDecoding: loaded?.speculativeDecoding ?? launchSettings.speculativeDecoding,
      dflashDraftModel: loaded?.dflashDraftModel ?? null,
      treeBudget: loaded?.treeBudget ?? launchSettings.treeBudget,
      messages: [],
    };
    setWorkspace((current) => ({
      ...current,
      chatSessions: [
        localSession,
        ...current.chatSessions.filter((session) => !isUnsavedEmptySession(session)),
      ],
    }));
    setActiveChatId(localSession.id);
    setThreadTitleDraft(localSession.title);
    return localSession.id;
  }

  async function ensureBackendAvailable(preferredChatId?: string): Promise<{
    online: boolean;
    startupError: string | null;
  }> {
    if (backendOnline) {
      return { online: true, startupError: null };
    }

    let online = await checkBackend();
    if (online) {
      setBackendOnline(true);
      return { online: true, startupError: null };
    }

    const runtimeInfo = await getTauriBackendInfo(true);
    if (!runtimeInfo?.managedByTauri) {
      return { online: false, startupError: runtimeInfo?.startupError ?? null };
    }

    const restartInfo = await restartManagedBackend();
    const startupError = restartInfo?.startupError ?? runtimeInfo.startupError ?? null;
    if (!restartInfo) {
      return { online: false, startupError };
    }

    for (let attempt = 0; attempt < 5; attempt += 1) {
      online = await checkBackend();
      if (online) {
        setBackendOnline(true);
        await refreshWorkspace(preferredChatId);
        return { online: true, startupError: null };
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }

    return { online: false, startupError };
  }

  async function handleRenameActiveThread() {
    if (!activeChat) return;
    const nextTitle = threadTitleDraft.trim();
    if (!nextTitle || nextTitle === activeChat.title) {
      setThreadTitleDraft(activeChat.title);
      return;
    }
    await persistSessionChanges(activeChat.id, { title: nextTitle, updatedAt: new Date().toLocaleString() });
  }

  async function handleToggleThreadPin(session: ChatSession) {
    await persistSessionChanges(session.id, {
      pinned: !session.pinned,
      updatedAt: new Date().toLocaleString(),
    });
  }

  async function handleThinkingModeChange(nextMode: ChatThinkingMode) {
    if (!activeChat) return;
    if ((activeChat.thinkingMode ?? "off") === nextMode) return;
    await persistSessionChanges(activeChat.id, {
      thinkingMode: nextMode,
      updatedAt: new Date().toLocaleString(),
    });
  }

  async function handleDeleteSession(sessionId: string) {
    try {
      await deleteSession(sessionId);
      tellDeleteError(null);
      draftMessage.forget(sessionId);
      setWorkspace((current) => ({
        ...current,
        chatSessions: current.chatSessions.filter((s) => s.id !== sessionId),
      }));
      if (activeChatId === sessionId) {
        const remaining = workspace.chatSessions.filter((s) => s.id !== sessionId);
        setActiveChatId(remaining[0]?.id ?? "");
      }
      if (busySessionIds.includes(sessionId)) turns.stop(sessionId, endLoad); // nobody will read its reply
    } catch {
      tellDeleteError(t("thread.failed.delete", { defaultValue: "Failed to delete the chat." }));
    }
  }

  /** "Load again" after the engine of a thread's model ended by itself. */
  async function handleLoadStoppedModel() {
    const session = workspace.chatSessions.find((item) => item.id === stoppedModel?.sessionId) ?? activeChat;
    if (session) handleSetActiveChatId(session.id);
    await loadThreadModel(session, resolveChatRuntimeProfile(session, launchSettings));
  }

  async function loadThreadModel(session: ChatSession | undefined, profile: typeof activeRuntimeProfile) {
    const modelSelection = modelOf(session);
    if (!modelSelection) {
      setError(t("thread.failed.noModel", { defaultValue: "Choose a model for this thread before loading it." }));
      return;
    }
    await handleLoadModel({ ...loadRequest(modelSelection, profile), nextTab: "chat" });
  }

  function handleCopyMessage(text: string) {
    void navigator.clipboard.writeText(text).catch(() => {});
  }

  /** Delete a message, now and for good. Returns what puts it back at its place (SC-18), or null: it is still there. */
  async function handleDeleteMessage(index: number): Promise<(() => void) | null> {
    const message = activeChat?.messages[index];
    if (!activeChat || !message || busySessionId === activeChat.id) return null;
    const chatId = activeChat.id;
    const { id } = message;
    const earlier = activeChat.messages.slice(0, index);
    const showAgain = () => setWorkspace((current) => ({
      ...current,
      chatSessions: current.chatSessions.map((s) => (
        s.id === chatId ? { ...s, messages: putMessageBack(s.messages, message, earlier) } : s
      )),
    }));
    const showSaved = (session: ChatSession) => setWorkspace((current) => ({
      ...current,
      chatSessions: updateSessionCopy(current.chatSessions, session),
    }));
    if (!id) { // it never reached the backend, so only this window has it
      showMessages(chatId, activeChat.messages.filter((_, i) => i !== index));
      return showAgain;
    }
    let saved = message;
    setError(null);
    try {
      if (message.images?.some(isOwnPicture)) { // Undo names its pictures, and only the saved message has the names yet
        saved = (await getChat(chatId)).messages.find((m) => m.id === id) ?? message;
      }
      showSaved(await updateSession(chatId, { deleteMessage: id }));
    } catch (err) {
      setError(err instanceof Error ? err.message : t("thread.failed.deleteMessage", { defaultValue: "The message was not deleted" }));
      return null;
    }
    return () => {
      setError(null);
      const undo: RestoreMessagePayload = { restoreMessage: { message: saved, before: earlier.flatMap((m) => m.id ?? []) } };
      void updateSession(chatId, undo)
        .then((session) => {
          if (!session.messages.some((m) => m.id === id)) throw new Error("not restored");
          showAgain(); // a thread that streams keeps the messages it shows
          showSaved(session);
        })
        .catch(() => setError(t("thread.messageNotRestored", { defaultValue: "The message could not be put back." })));
    };
  }

  /** The id a request names a shown message by. Empty for one that never reached the backend, which then says that the
   * chat has no such message. */
  const shownId = (index: number) => activeChat?.messages[index]?.id ?? "";

  async function handleAddVariant(messageIndex: number, warm: WarmModel): Promise<void> {
    // Phase 2.5: generate a sibling response using a different
    // currently-loaded model. Variant is attached to the assistant
    // message at `messageIndex`. Caller (ChatThread hover action)
    // restricts the picker to warm models so the backend's
    // already-loaded check passes; we still surface backend errors
    // through the standard chat error path.
    if (!activeChat) return;
    if (messageIndex < 0 || messageIndex >= activeChat.messages.length) return;
    setError(null);
    try {
      const updated = await addMessageVariant(activeChat.id, {
        messageIndex,
        messageId: shownId(messageIndex),
        modelRef: warm.ref,
        modelName: warm.name,
        backend: warm.engine,
        maxTokens: launchSettings.maxTokens,
        temperature: launchSettings.temperature,
      });
      setWorkspace((current) => ({
        ...current,
        chatSessions: updateSessionCopy(current.chatSessions, updated),
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : t("thread.failed.variant", { defaultValue: "Variant generation failed" }));
    }
  }

  async function handleDelveMessage(messageIndex: number): Promise<void> {
    // Phase 3.6: ask the loaded model to re-read its own answer with a
    // reviewer's framing. Result attaches as a "Delve critique" variant
    // on the message so the existing variant card surfaces it.
    if (!activeChat) return;
    if (messageIndex < 0 || messageIndex >= activeChat.messages.length) return;
    setError(null);
    try {
      const updated = await delveMessage(activeChat.id, messageIndex, shownId(messageIndex));
      setWorkspace((current) => ({
        ...current,
        chatSessions: updateSessionCopy(current.chatSessions, updated),
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : t("thread.failed.delve", { defaultValue: "Delve failed" }));
    }
  }

  async function handleForkAtMessage(index: number): Promise<void> {
    // Phase 2.4: fork the active thread at the given message index.
    // Backend deep-copies messages [0..index] into a new session and
    // returns it; we swap activeChatId to land the user inside the
    // fork so their next message diverges. Parent linkage stays on
    // `parentSessionId` for the sidebar hint.
    if (!activeChat) return;
    if (index < 0 || index >= activeChat.messages.length) return;
    setError(null);
    try {
      const fork = await forkChatSession(activeChat.id, index, shownId(index));
      setWorkspace((current) => ({
        ...current,
        chatSessions: upsertSession(current.chatSessions, fork),
      }));
      setActiveChatId(fork.id);
      setThreadTitleDraft(fork.title);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("thread.failed.fork", { defaultValue: "Fork failed" }));
    }
  }

  /** Send a message once more, for a new reply in place of the old one. The saved thread stays as it is until the new
   * reply has words; the backend then puts both in the place of the old ones and of what came after them. */
  async function handleRetryMessage(index: number) {
    if (!activeChat || busySessionId === activeChat.id) return;
    const thread = activeChat.messages;
    const again = retryTurn(thread, index);
    if (!again) return;
    if (again.later > 0 && !(await appConfirm(
      t("thread.retryConfirm.text", {
        count: again.later,
        defaultValue: "{count, plural, one {The message after it goes} other {The # messages after it go}} too, once the new reply has begun. If you stop before that, everything stays.",
      }),
      {
        title: t("thread.retryConfirm.title", { defaultValue: "Write this reply again?" }),
        confirmLabel: t("thread.retryConfirm.confirm", { defaultValue: "Retry" }),
        tone: "danger",
      },
    ))) return;
    // The text goes straight to sendMessage, which avoids state-timing races.
    await sendMessage(thread[again.question].text, { retry: { thread, index: again.question } });
  }

  async function handleChatFileDrop(files: FileList) {
    if (!files?.length || !activeChat) return;
    const loaded = workspace.runtime.loadedModel;
    // A GGUF loaded with Vision off keeps the image: the composer offers to reload with Vision on.
    const visionOff = Boolean(loaded?.visionAvailable && !loaded.visionEnabled);
    const { usable, refused } = sortAttachments(Array.from(files), loaded?.capabilities?.supportsVision !== false || visionOff);
    if (refused.length > 0) setError(refusalText(refused, t));
    for (const file of usable) {
      if (file.type.startsWith("image/")) {
        await new Promise<void>((resolve) => {
          const reader = new FileReader();
          reader.onload = () => {
            const b64 = (reader.result as string).split(",")[1];
            if (b64) setPendingImages((prev) => [...prev, b64]);
            resolve();
          };
          reader.readAsDataURL(file);
        });
      } else {
        try {
          await uploadSessionDocument(activeChat.id, file);
        } catch (err) {
          if (err instanceof DocumentWithoutText) {
            refused.push({ name: file.name, reason: "noText" });
            setError(refusalText(refused, t));
          } else {
            setError(err instanceof Error ? err.message : t("thread.failed.upload", { defaultValue: "Upload failed" }));
          }
        }
      }
    }
    await refreshWorkspace(activeChat.id);
  }

  /** Load the model a message needs. Stop ends the load, which then counts as not loaded, without an error. */
  async function loadForTurn(turn: ChatTurn, payload: LoadModelRequest) {
    const load = handleLoadModel(payload);
    turn.loading = load;
    const result = await load;
    turn.loading = null;
    if (!turn.stopping) return result;
    setError(null);
    return { ...result, ok: false };
  }

  async function sendMessage(overrideText?: string, options: SendMessageOptions = {}) {
    const rawPrompt = overrideText ?? draftMessage.get();
    const trimmed = rawPrompt.trim();
    if (!trimmed) return;

    const sendingSessionId = activeChat?.id ?? null;
    const threadModel = modelOf(activeChat);
    const { retry } = options;
    const fromComposer = !retry && !options.voice; // typed there, or dictated into it
    const messageId = newMessageId();
    // What waits in the composer goes with the message written there, not with one sent again.
    const pendingImagesSnapshot = retry ? [] : [...pendingImages];
    const shownImages = retry ? retry.thread[retry.index].images : pendingImagesSnapshot.map(ownPicture);
    const threadModelLoaded = isLoaded(threadModel, workspace.runtime.loadedModel);
    let streamStarted = false;

    // The turn never started (its model did not load, or the backend did not take the message): the message goes back
    // to the composer, before what was typed there meanwhile, and a retried reply back to its thread.
    const takeBackTurn = (sessionId = sendingSessionId) => {
      if (retry) {
        if (sessionId) showMessages(sessionId, retry.thread);
        return;
      }
      if (sessionId) rollbackOptimisticTurn(setWorkspace, sessionId, messageId);
      // To its own chat, also when another one is open by now.
      const isNew = activeChat ? isUnsavedEmptySession(activeChat) : !sessionId;
      const here = draftMessage.putBack(sessionId ?? undefined, isNew, fromComposer ? rawPrompt : "", pendingImagesSnapshot);
      setPendingImages((added) => [...here, ...added]);
    };

    if (fromComposer) setDraftMessage("");
    if (!retry) setPendingImages([]);
    const turn = turns.begin(sendingSessionId, Boolean(retry));
    setStoppedSessionId((stopped) => (stopped === sendingSessionId ? null : stopped));
    setStoppedModel(null);
    setError(null);

    // The message shows at once, also while its model still has to load.
    if (sendingSessionId) {
      appendOptimisticTurn(setWorkspace, sendingSessionId, trimmed, messageId, retry?.thread.slice(0, retry.index), shownImages);
    }

    const { online: isOnline, startupError } = await ensureBackendAvailable(sendingSessionId ?? undefined);

    if (!isOnline) {
      const reply = offlineReplyText(startupError, t);
      if (startupError) {
        setError(t("replyFailed.restartFailed", { defaultValue: "API service restart failed: {error}", error: startupError }));
      }
      if (retry) {
        takeBackTurn();
        if (!startupError) setError(reply); // a retry has no place for it in its thread
      } else if (sendingSessionId) {
        replaceOptimisticAssistant(setWorkspace, sendingSessionId, trimmed, messageId, reply, shownImages);
        setActiveChatId(sendingSessionId);
      } else {
        const chat = offlineChat({
          title: titleFromPrompt(trimmed, workspace.chatSessions),
          prompt: trimmed,
          images: shownImages ?? [],
          reply,
          model: threadModel,
          thinkingMode: activeThinkingMode,
          cacheLabel: launchCacheLabel,
          launch: launchSettings,
        });
        setWorkspace((current) => ({ ...current, chatSessions: upsertSession(current.chatSessions, chat) }));
        setActiveChatId(chat.id);
      }
      turns.end(turn);
      return;
    }

    try {
      let sessionId = activeChat?.id;

      if (threadModel && !(threadModelLoaded && activeRuntimeProfileMatchesLaunchSettings)) {
        const loadResult = await loadForTurn(turn, {
          ...loadRequest(threadModel, activeRuntimeProfile),
          busyLabel: threadModelLoaded ? "Reloading model for updated launch settings..." : undefined,
        });
        if (!loadResult.ok) {
          takeBackTurn();
          return;
        }
      }
      if (!sessionId) {
        const session = await createSession(activeChat?.title ?? "New chat");
        setWorkspace((current) => ({ ...current, chatSessions: upsertSession(current.chatSessions, session) }));
        setActiveChatId(session.id);
        sessionId = session.id;
        turns.setSession(turn, session.id);
        appendOptimisticTurn(setWorkspace, session.id, trimmed, messageId, undefined, shownImages);
      }
      const chatId = sessionId;
      if (turn.stopping) { // before there was a stream to end
        takeBackTurn(chatId);
        return;
      }

      const payload = streamPayload({
        sessionId: chatId,
        title: threadTitleDraft.trim() || activeChat?.title,
        prompt: trimmed,
        messageId,
        replaces: retry?.thread.slice(retry.index),
        images: retry ? picturesToSendAgain(shownImages) : pendingImagesSnapshot,
        voice: Boolean(options.voice),
        model: threadModel,
        oneTurnModel: oneTurnOverride,
        thinkingMode: activeThinkingMode,
        profile: activeRuntimeProfile,
        launch: launchSettings,
        overrides: readOverrides(chatId),
        logprobs: Boolean(workspace.settings?.advancedLogprobs),
        tools: enableTools,
      });

      const streamAbort = new AbortController();
      turn.stream = streamAbort;
      streamStarted = true;
      await generateChatStream(payload, streamHandlers({
        chatId,
        setWorkspace,
        setError,
        t,
        onNoWords: retry && (() => takeBackTurn(chatId)),
        onRefused: () => takeBackTurn(chatId),
        onModelStopped: (name) => setStoppedModel({ name, sessionId: chatId }),
        onSaved: (saved) => {
          setOneTurnOverride(null);
          // The person may have opened another chat meanwhile, and stays there.
          setActiveChatId((current) => (current === chatId ? saved.id : current));
        },
      }), streamAbort);
    } catch (actionError) {
      if (!streamStarted) takeBackTurn();
      // Aborted by user — not a real error
      if (actionError instanceof DOMException && actionError.name === "AbortError") return;
      const detail = actionError instanceof Error ? actionError.message : t("common:actionErrors.unknown", { defaultValue: "Unknown error" });
      if (detail.includes("Load a model") || detail.includes("409")) {
        setError(t("replyFailed.noModel", { defaultValue: "No model is loaded. Select a model and try again." }));
      } else {
        setError(turnErrorText(detail, t));
      }
      if (sendingSessionId && streamStarted && !retry) {
        // The empty reply goes, the user's message stays.
        patchLastAssistant(setWorkspace, sendingSessionId, (reply) => (reply.text ? reply : null));
      }
    } finally {
      turns.end(turn);
    }
  }

  function cancelGeneration() {
    if (busySessionId && turns.stop(busySessionId, endLoad)) setStoppedSessionId(busySessionId);
  }

  return {
    activeChatId,
    setActiveChatId: handleSetActiveChatId,
    threadTitleDraft,
    setThreadTitleDraft,
    draftMessage,
    setDraftMessage,
    chatBusySessionId: busySessionId,
    detachedTurn,
    pendingImages,
    setPendingImages,
    enableTools,
    setEnableTools,
    chatScrollRef,
    sortedChatSessions,
    activeChat,
    activeThinkingMode,
    persistSessionChanges,
    handleCreateSession,
    handleRenameActiveThread,
    handleToggleThreadPin,
    handleThinkingModeChange,
    handleDeleteSession,
    stoppedModel,
    dismissStoppedModel: () => setStoppedModel(null),
    handleLoadStoppedModel,
    handleCopyMessage,
    handleAddVariant,
    handleDeleteMessage,
    handleDelveMessage,
    handleForkAtMessage,
    handleRetryMessage,
    handleChatFileDrop,
    sendMessage,
    cancelGeneration,
    oneTurnOverride,
    setOneTurnOverride,
  };
}
